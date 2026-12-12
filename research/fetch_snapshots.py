"""Fetch upstream source snapshots for the research generators; does not contact a database."""
import argparse
import json
from pathlib import Path

from dependency_cases import COUNT_HOLDOUT_ROOTS, ROOTS, fetch, graph
from dependency_training import TRAIN_ROOTS, VALID_ROOTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-expansion", action="store_true", help="also fetch candidate graph releases from the study manifest")
    args = parser.parse_args()
    roots = ROOTS + TRAIN_ROOTS + VALID_ROOTS + COUNT_HOLDOUT_ROOTS
    if args.include_expansion:
        roots += tuple(tuple(line.split()) for line in Path("train-snapshots.tsv").read_text().splitlines() if line.strip())
    out = Path("data/deps")
    out.mkdir(parents=True, exist_ok=True)
    for package, version in dict.fromkeys(roots):
        name = f"{package}@{version}"
        path = out / f"{name}.json"
        payload = json.loads(path.read_text()) if path.exists() else fetch(package, version)
        nodes, edges = graph(name, payload)
        if not path.exists():
            path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"{name}: {len(nodes)} nodes; {len(edges)} edges")


if __name__ == "__main__":
    main()
