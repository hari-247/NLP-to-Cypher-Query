"""Prepare Text2Cypher data, benchmark generation, and try a terminal prompt."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import time

MODEL = "mlx-community/Qwen3-0.6B-4bit"
DATA = Path("data")
SYSTEM = "Translate the question into one read-only Neo4j Cypher query. Use only the given schema. Return Cypher only."
FIELDS = ("question", "schema", "cypher")
TOKEN = re.compile(r"""'(?:\\.|''|[^'])*'|"(?:\\.|""|[^"])*"|`(?:``|[^`])*`|\w+|[^\s]""")
CLAUSES = re.compile(r"\b(?:MATCH|WHERE|WITH|RETURN|UNWIND|UNION|ORDER\s+BY|LIMIT|SKIP|DISTINCT|COUNT|COLLECT)\b", re.I)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def messages(schema, question):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion:\n{question}"}]


def normalize(query):
    return tuple(TOKEN.findall(query.strip().rstrip(";")))


def key(row):
    return (" ".join(row["schema"].split()), " ".join(row["question"].casefold().split()))


def schema_key(row):
    return " ".join(row["schema"].split())


def query_key(row):
    return (schema_key(row), normalize(row["cypher"]))


def load_source(args):
    if not args.full:
        return read_jsonl(DATA / "viewer.jsonl")
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    rows = []
    for split in ("train", "test"):
        path = hf_hub_download("neo4j/text2cypher-2024v1", f"data/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision="d9f1554")
        rows.extend(dict(row, split=split) for row in parquet.read_table(path).to_pylist())
    return rows


def prepare(args):
    raw = load_source(args)
    report = {"input": dict(Counter(row["split"] for row in raw))}
    groups = {"train": {}, "test": {}}
    conflicts = {"train": set(), "test": set()}
    skipped = Counter()
    rng = random.Random(42)
    tokenizer = None
    if args.token_check:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    for row in raw:
        split = row["split"]
        if any(not isinstance(row.get(field), str) or not row[field].strip() for field in FIELDS):
            skipped["missing"] += 1
            continue
        # This small pilot focuses on MATCH/RETURN queries and excludes long schemas up front.
        if len(row["schema"]) > 4500 or len(row["cypher"]) > 900:
            skipped["long_text"] += 1
            continue
        query = row["cypher"].strip()
        terms = [term.upper() for term in TOKEN.findall(query)]
        if not re.match(r"^(?:OPTIONAL\s+)?MATCH\b", query, re.I) or "RETURN" not in terms:
            skipped["outside_match_return_scope"] += 1
            continue
        if {"CREATE", "MERGE", "DELETE", "SET", "REMOVE", "DROP", "CALL", "FOREACH", "LOAD"} & set(terms):
            skipped["excluded_clause"] += 1
            continue
        if tokenizer is not None:
            chat = messages(row["schema"], row["question"])
            chat.append({"role": "assistant", "content": query})
            if len(tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False)) > 1024:
                skipped["over_1024_tokens"] += 1
                continue
        row_key = key(row)
        previous = groups[split].get(row_key)
        if previous is not None:
            skipped["repeated_question_in_schema"] += 1
            if normalize(previous["cypher"]) != normalize(query):
                conflicts[split].add(row_key)
        else:
            groups[split][row_key] = row

    report["screened_out"] = dict(skipped)
    report["conflicting_question_groups"] = {split: len(keys) for split, keys in conflicts.items()}
    clean = {split: [row for k, row in group.items() if k not in conflicts[split]]
             for split, group in groups.items()}
    test_keys = set(groups["test"])
    test_queries = {query_key(row) for row in clean["test"]}
    train_candidates = [row for row in clean["train"] if key(row) not in test_keys and query_key(row) not in test_queries]
    report["cross_split_rows_removed"] = len(clean["train"]) - len(train_candidates)

    rng.shuffle(train_candidates)
    validation = []
    training = []
    valid_queries = set()
    train_queries = set()
    goal = min(64, max(1, len(train_candidates) // 10))
    for row in train_candidates:
        fingerprint = query_key(row)
        if fingerprint in valid_queries:
            continue
        if len(validation) < goal and fingerprint not in train_queries:
            validation.append(row)
            valid_queries.add(fingerprint)
        else:
            training.append(row)
            train_queries.add(fingerprint)
    training = training[:args.train_size]
    test = clean["test"]
    rng.shuffle(test)
    test = test[:args.test_size]
    if not training or not validation or not test:
        raise SystemExit("The selected source yielded an empty split.")
    out = DATA / "prepared"
    out.mkdir(exist_ok=True)
    for name, rows in (("train", training), ("valid", validation)):
        write_jsonl(out / f"{name}.jsonl", [
            {"messages": messages(row["schema"], row["question"]) +
             [{"role": "assistant", "content": row["cypher"].strip()}]} for row in rows
        ])
    write_jsonl(out / "benchmark.jsonl", test)
    report["token_checked"] = args.token_check
    report["prepared"] = {}
    train_schemas = {schema_key(row) for row in training}
    report["test_rows_with_schema_seen_in_training"] = sum(schema_key(row) in train_schemas for row in test)
    for name, rows in (("train", training), ("valid", validation), ("test", test)):
        report["prepared"][name] = {
            "rows": len(rows),
            "schemas": len({schema_key(row) for row in rows}),
            "sources": dict(Counter(row["data_source"] for row in rows)),
            "variable_length_pattern_rows": sum(bool(re.search(r"\[[^\]]*\*[^\]]*\]", row["cypher"])) for row in rows),
        }
    (out / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def output_query(response):
    response = re.sub(r"^\s*(?:<think>)?.*?</think>\s*", "", response, count=1, flags=re.S)
    fenced = re.fullmatch(r"\s*```(?:cypher)?\s*(.*?)\s*```\s*", response, flags=re.S | re.I)
    return (fenced.group(1) if fenced else response).strip()


def inference(args):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=0)
    example = [
        {"role": "user", "content": "Schema:\n(:Album)-[:HAS_TRACK]->(:Track), Album.title STRING, Track.name STRING\n\nQuestion:\nWhich track names are on the album Winter?"},
        {"role": "assistant", "content": "MATCH (:Album {title: 'Winter'})-[:HAS_TRACK]->(t:Track) RETURN DISTINCT t.name"},
    ]

    def predict(schema, question):
        chat = messages(schema, question)
        if args.few_shot:
            chat[1:1] = example
        prompt = tokenizer.apply_chat_template(chat, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        return output_query(generate(model, tokenizer, prompt=prompt, max_tokens=384,
                                     sampler=sampler, verbose=False))

    if args.command == "ask":
        print(predict(Path(args.schema).read_text(), args.question))
        return
    cases = read_jsonl(args.cases)
    if not cases:
        raise SystemExit("Benchmark has no cases.")
    traces = []
    for row in cases:
        start = time.perf_counter()
        predicted = predict(row["schema"], row["question"])
        traces.append({"id": row["instance_id"], "question": row["question"],
                       "generated": predicted, "reference": row["cypher"],
                       "ordered": row.get("ordered", False),
                       **({"expected_rows": row["expected_rows"]} if "expected_rows" in row else {}),
                       "exact": normalize(predicted) == normalize(row["cypher"]),
                       "has_match_and_return": {"MATCH", "RETURN"} <= set(
                           m.group(0).upper() for m in CLAUSES.finditer(predicted)),
                       "seconds": time.perf_counter() - start})
    report = {"model": args.model, "adapter": args.adapter, "few_shot": args.few_shot, "cases": len(traces),
              "exact_matches": sum(row["exact"] for row in traces),
              "match_and_return_outputs": sum(row["has_match_and_return"] for row in traces),
              "mean_generation_seconds": sum(row["seconds"] for row in traces) / len(traces)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, traces)
    Path(args.output).with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--full", action="store_true")
    prep.add_argument("--token-check", action="store_true")
    prep.add_argument("--model", default=MODEL)
    prep.add_argument("--train-size", type=int, default=1200)
    prep.add_argument("--test-size", type=int, default=80)
    for name in ("ask", "bench"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", default=MODEL)
        sub.add_argument("--adapter")
        sub.add_argument("--few-shot", action="store_true")
        if name == "ask":
            sub.add_argument("--schema", required=True)
            sub.add_argument("question")
        else:
            sub.add_argument("--cases", default=str(DATA / "prepared/benchmark.jsonl"))
            sub.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        inference(args)


if __name__ == "__main__":
    main()
