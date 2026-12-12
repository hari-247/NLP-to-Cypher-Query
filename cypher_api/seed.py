"""Load only the verified deps.dev snapshots into a disposable local Neo4j."""
import argparse
import json
import os
import re
from pathlib import Path
from neo4j import GraphDatabase, Query

from .app import SNAPSHOT, Settings

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = ["axios@1.7.9.json", "chalk@4.1.2.json", "debug@4.3.7.json"]


def snapshot_rows(path: Path):
    snapshot = path.stem
    if not re.fullmatch(SNAPSHOT, snapshot):
        raise ValueError("Invalid snapshot file")
    raw = json.loads(path.read_text())
    if raw.get("error"):
        raise ValueError(f"deps.dev reported an error for {snapshot}")
    nodes, edges = [], []
    for i, node in enumerate(raw["nodes"]):
        key = node["versionKey"]
        if key["system"] != "NPM" or node.get("errors"):
            raise ValueError(f"unexpected node in {snapshot}")
        is_root = node["relation"] == "SELF"
        if is_root and snapshot != f"{key['name']}@{key['version']}":
            raise ValueError(f"unexpected root in {snapshot}")
        nodes.append({
            "id": f"{snapshot}:{i}", "snapshot": snapshot, "package": key["name"],
            "version": key["version"], "root": is_root,
        })
    if sum(n["root"] for n in nodes) != 1:
        raise ValueError("expected exactly one snapshot root")
    for edge in raw["edges"]:
        a, b = edge["fromNode"], edge["toNode"]
        if not (0 <= a < len(nodes) and 0 <= b < len(nodes)):
            raise ValueError(f"bad edge index in {snapshot}")
        edges.append({"source": nodes[a]["id"], "target": nodes[b]["id"]})
    return nodes, edges


def load(allow_write: bool = False):
    if not allow_write:
        raise ValueError("Seeding requires --demo-db to confirm this is your disposable database")
    cfg = Settings.from_env()
    auth = (cfg.neo_user, cfg.neo_pass) if cfg.neo_pass else None
    with GraphDatabase.driver(cfg.neo_uri, auth=auth, connection_timeout=3, max_transaction_retry_time=0) as driver:
        with driver.session(database="neo4j") as session:
            session.run(Query("CREATE CONSTRAINT cypher_demo_release_id IF NOT EXISTS FOR (r:Release) REQUIRE r.id IS UNIQUE", timeout=12)).consume()
            session.run(Query("CREATE INDEX cypher_demo_snapshot IF NOT EXISTS FOR (r:Release) ON (r.snapshot)", timeout=12)).consume()
            for name in FILES:
                nodes, edges = snapshot_rows(DATA / name)
                with session.begin_transaction(timeout=12) as tx:
                    tx.run(
                        "UNWIND $rows AS row MERGE (r:Release {id: row.id}) SET r += row",
                        rows=nodes,
                    ).consume()
                    tx.run(
                        "UNWIND $rows AS row MATCH (a:Release {id: row.source}), (b:Release {id: row.target}) MERGE (a)-[:DEPENDS_ON]->(b)",
                        rows=edges,
                    ).consume()
                    tx.commit()
                print(f"Loaded {name[:-5]}: {len(nodes)} nodes, {len(edges)} edges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-db", action="store_true", required=True)
    load(parser.parse_args().demo_db)
