"""Build separate, execution-checked dependency training and validation splits."""
from collections import defaultdict
import json
import os
from pathlib import Path
from random import Random

from cypher_lab import messages, read_jsonl, write_jsonl

TRAIN_ROOTS = (("express", "4.21.2"), ("webpack", "5.98.0"), ("vite", "5.4.14"))
VALID_ROOTS = (("eslint", "8.57.1"),)
OUTPUT = Path("data/domain-sft")


def candidates(payload):
    from dependency_cases import graph

    key = next(node["versionKey"] for node in payload["nodes"] if node["relation"] == "SELF")
    snapshot = f'{key["name"]}@{key["version"]}'
    nodes, edges = graph(snapshot, payload)
    root = next(node for node in nodes if node["root"])
    by_id = {node["id"]: node for node in nodes}
    children = defaultdict(set)
    for edge in edges:
        children[edge["source"]].add(edge["target"])
    direct = sorted({(by_id[node]["package"], by_id[node]["version"]) for node in children[root["id"]]})
    reachable = {}
    frontier = {root["id"]}
    seen = set(frontier)
    for depth in range(1, 7):
        frontier = {target for node in frontier for target in children[node]} - seen
        seen.update(frontier)
        for node in frontier:
            reachable[node] = depth
    start = f"(r:Release {{snapshot: {json.dumps(snapshot)}, root: true}})"
    for limit in (2, 3, 5, 8):
        yield (
            f"For {snapshot}, list the first {limit} distinct direct dependencies, sorted by package then version. Return both fields.",
            f"MATCH {start}-[:DEPENDS_ON]->(d:Release) RETURN DISTINCT d.package, d.version ORDER BY d.package, d.version LIMIT {limit}",
            [list(row) for row in direct[:limit]],
        )
    for depth in (1, 2, 3, 4, 6):
        packages = sorted({by_id[node]["package"] for node, dist in reachable.items() if dist <= depth})
        match = f"MATCH {start}-[:DEPENDS_ON*1..{depth}]->(d:Release) WHERE d <> r"
        yield (
            f"How many distinct dependency packages are reachable within {depth} hops of {snapshot}?",
            f"{match} RETURN count(DISTINCT d.package)",
            [[len(packages)]],
        )
        yield (
            f"List the distinct dependency packages reachable within {depth} hops of {snapshot}, sorted by name.",
            f"{match} RETURN DISTINCT d.package ORDER BY d.package",
            [[package] for package in packages],
        )
    targets = sorted({by_id[node]["package"] for node, depth in reachable.items() if 2 <= depth <= 4})[:28]
    for target in targets:
        expected = min(depth for node, depth in reachable.items() if by_id[node]["package"] == target)
        yield (
            f"What is the shortest dependency distance in hops from {snapshot} to {target}, within four hops? Return one value.",
            f"MATCH p={start}-[:DEPENDS_ON*1..4]->(d:Release {{package: {json.dumps(target)}}}) WHERE d <> r RETURN min(length(p))",
            [[expected]],
        )


def main():
    from neo4j import GraphDatabase, Query

    schema = Path("dependency-schema.txt").read_text()
    uri = os.environ["CYPHER_NEO4J_URI"]
    password = os.environ["CYPHER_READER_PASSWORD"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    with GraphDatabase.driver(uri, auth=("neo4j", password), max_transaction_retry_time=0) as driver:
        for split, roots in (("train", TRAIN_ROOTS), ("valid", VALID_ROOTS)):
            verified = []
            for package, version in roots:
                payload = json.loads(Path(f"data/deps/{package}@{version}.json").read_text())
                for question, query, expected in candidates(payload):
                    records, _, _ = driver.execute_query(Query(query, timeout=10), database_="neo4j", routing_="r")
                    actual = [record.values() for record in records]
                    if actual != expected:
                        raise RuntimeError(f"Neo4j and the independent graph calculation disagree for {question}: {actual!r} vs {expected!r}")
                    if actual:
                        verified.append({"messages": messages(schema, question) + [{"role": "assistant", "content": query}]})
            if not verified:
                raise RuntimeError(f"No verified examples for {split}")
            counts[split] = len(verified)
            if split == "train":
                # Keep a small set of the original general queries alongside the domain examples.
                verified.extend(read_jsonl("data/prepared/train.jsonl")[: max(1, len(verified) // 3)])
                Random(42).shuffle(verified)
            write_jsonl(OUTPUT / f"{split}.jsonl", verified)
    (OUTPUT / "quality.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(f"Execution-verified dependency examples: {counts}")


if __name__ == "__main__":
    main()
