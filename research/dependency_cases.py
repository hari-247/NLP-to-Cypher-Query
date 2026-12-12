"""Import two real npm snapshots and write a small local execution benchmark."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from cypher_lab import write_jsonl
from dependency_training import TRAIN_ROOTS, VALID_ROOTS

ROOTS = (("chalk", "4.1.2"), ("chalk", "5.3.0"))
HELD_OUT_ROOTS = (("mkdirp", "0.5.6"), ("mkdirp", "1.0.4"))
COUNT_HOLDOUT_ROOTS = (("axios", "1.7.9"), ("debug", "4.3.7"))


def fetch(package, version):
    url = f"https://api.deps.dev/v3/systems/npm/packages/{quote(package, safe='')}/versions/{quote(version, safe='')}:dependencies"
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def graph(snapshot, payload):
    if payload.get("error") or any(node.get("errors") for node in payload["nodes"]):
        raise ValueError(f"Dependency resolution returned errors for {snapshot}")
    nodes = [
        {"id": f"{snapshot}:{index}", "snapshot": snapshot, "root": node["relation"] == "SELF",
         "package": node["versionKey"]["name"], "version": node["versionKey"]["version"]}
        for index, node in enumerate(payload["nodes"])
    ]
    if sum(node["root"] for node in nodes) != 1:
        raise ValueError(f"Expected one root in {snapshot}")
    edges = [{"source": nodes[edge["fromNode"]]["id"], "target": nodes[edge["toNode"]]["id"]}
             for edge in payload["edges"]]
    return nodes, edges


def cases(roots=ROOTS):
    schema = Path("dependency-schema.txt").read_text()
    templates = (
        ("List the direct dependency names and versions for {snapshot}.",
         "MATCH (:Release {{snapshot: '{snapshot}', root: true}})-[:DEPENDS_ON]->(d:Release) RETURN DISTINCT d.package, d.version"),
        ("Which distinct dependency package names are reachable within three hops of {snapshot}?",
         "MATCH (:Release {{snapshot: '{snapshot}', root: true}})-[:DEPENDS_ON*1..3]->(d:Release) RETURN DISTINCT d.package"),
        ("How many distinct dependency package names are reachable within six hops of {snapshot}?",
         "MATCH (:Release {{snapshot: '{snapshot}', root: true}})-[:DEPENDS_ON*1..6]->(d:Release) RETURN count(DISTINCT d.package)"),
        ("List the distinct package names that require {direct} directly within the {snapshot} snapshot.",
         "MATCH (p:Release {{snapshot: '{snapshot}'}})-[:DEPENDS_ON]->(:Release {{package: '{direct}'}}) RETURN DISTINCT p.package"),
        ("List each distinct path to {target} from {snapshot} within six hops. Return a single column containing the package names along each path.",
         "MATCH p=(:Release {{snapshot: '{snapshot}', root: true}})-[:DEPENDS_ON*1..6]->(:Release {{package: '{target}'}}) RETURN DISTINCT [n IN nodes(p) | n.package]"),
        ("What is the largest distance in hops on a dependency path of at most six hops from {snapshot}? Return one value.",
         "MATCH p=(:Release {{snapshot: '{snapshot}', root: true}})-[:DEPENDS_ON*1..6]->(:Release) RETURN max(length(p))"),
        ("Starting at {snapshot}, list the direct dependency names in alphabetical order. Return distinct names.",
         "MATCH (:Release {{snapshot: '{snapshot}', root: true}})-[:DEPENDS_ON]->(d:Release) RETURN DISTINCT d.package ORDER BY d.package"),
    )
    return [
        {"instance_id": f"deps-{package}-{version}-{index}", "schema": schema,
         "question": question.format(**params), "cypher": reference.format(**params),
         "ordered": " ORDER BY " in reference}
        for package, version in roots for snapshot in [f"{package}@{version}"]
        for params in [dict(snapshot=snapshot, direct="ansi-styles" if package == "chalk" else "minimist",
                            target="color-convert" if package == "chalk" else "minimist")]
        for index, (question, reference) in enumerate(templates)
    ]


def main():
    from getpass import getpass

    from neo4j import GraphDatabase

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--database", default="neo4j")
    args = parser.parse_args()
    Path("data/deps").mkdir(exist_ok=True)
    graphs = []
    count_check = os.environ.get("CYPHER_EVALUATION") == "count"
    roots = ROOTS + TRAIN_ROOTS + VALID_ROOTS + (COUNT_HOLDOUT_ROOTS if count_check else HELD_OUT_ROOTS)
    for package, version in roots:
        snapshot = f"{package}@{version}"
        path = Path("data/deps") / f"{snapshot}.json"
        payload = json.loads(path.read_text()) if path.exists() else fetch(package, version)
        nodes, edges = graph(snapshot, payload)
        path.write_text(json.dumps(payload, indent=2) + "\n")
        graphs.append((nodes, edges))
    password = os.environ.get("CYPHER_IMPORT_PASSWORD") or getpass("Neo4j import password: ")
    with GraphDatabase.driver(args.uri, auth=(args.user, password)) as driver:
        def ingest(tx):
            for nodes, edges in graphs:
                tx.run("UNWIND $nodes AS row MERGE (n:Release {id: row.id}) SET n += row", nodes=nodes).consume()
                tx.run(
                    "UNWIND $edges AS row MATCH (a:Release {id: row.source}), (b:Release {id: row.target}) "
                    "MERGE (a)-[:DEPENDS_ON]->(b)", edges=edges
                ).consume()

        with driver.session(database=args.database) as session:
            session.execute_write(ingest)
    if count_check:
        from dependency_training import candidates

        schema = Path("dependency-schema.txt").read_text()
        for name, selected in (("count-dev", ROOTS[:1]), ("count-holdout", COUNT_HOLDOUT_ROOTS)):
            tests = []
            for package, version in selected:
                snapshot = f"{package}@{version}"
                payload = json.loads(Path(f"data/deps/{snapshot}.json").read_text())
                for index, (question, query, expected) in enumerate(candidates(payload)):
                    if not (question.startswith("How many") or question.startswith("List the distinct")):
                        continue
                    tests.append({"instance_id": f"deps-{snapshot}-contrast-{index}", "schema": schema,
                                  "question": question, "cypher": query, "ordered": " ORDER BY " in query,
                                  "expected_rows": expected})
            write_jsonl(f"data/deps/{name}.jsonl", tests)
    else:
        write_jsonl("data/deps/benchmark.jsonl", cases())
        write_jsonl("data/deps/heldout.jsonl", cases(HELD_OUT_ROOTS))


if __name__ == "__main__":
    main()
