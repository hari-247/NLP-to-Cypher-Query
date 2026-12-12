# NLP to Cypher Query: API and data specification

## Scope

One npm dependency graph schema. Each node is a package version within a pinned root release snapshot. The direction is `(:Release)-[:DEPENDS_ON]->(:Release)`, from a package to its dependency. The `root` flag marks the input release; edges never cross snapshots. Package names, not package-version pairs, are the distinct unit for the count/list operations. A traversal never counts the starting root itself.

## HTTP API

Base URL: `http://127.0.0.1:8086`. All endpoints use JSON.

| Endpoint | Input | Output |
| --- | --- | --- |
| GET /health | None | Process liveness |
| GET /ready | None | Inference available and Neo4j confirmed read-only; 503 if either is unavailable |
| POST /generate | `{"question":"..."}` | Raw draft, engine source, truncation flag, `validated:false`, `executed:false` |
| POST /query | Exactly one count/list plan or a documented question form | Validated plan, parameterized Cypher, parameters and rows |

A typed plan requires `operation` (`count` or `list`), `snapshot` (`package@version`, canonical npm syntax), and an integer `max_hops` in 1–6. `limit` is optional for lists only, 1–100, default 25. Lists return alphabetically ordered distinct names. Counts return one integer, including zero for a known release with no matching dependencies. Unknown snapshots get 404; unsupported inputs get 422. Unavailable/unsafe database state gets 503. Preview upstream failures get 502; timeouts get 504.

## Execution boundary

`/generate` sends schema and question to a separate loopback model runtime, up to 112 generated tokens. The model never connects to Neo4j. `/query` uses an allowlisted template keyed by intent and hop count; snapshot and row limit are bound parameters. Neo4j must report read-only before execution. The app uses local URLs, a short transaction timeout, bounded requested results, and no proxy headers. The standalone seed command is the only write path; it writes only to the configured local demo and returns it to read-only.

The default recipe binds services to localhost. It does not include public hosting, tenant isolation, or authentication for remote users.
