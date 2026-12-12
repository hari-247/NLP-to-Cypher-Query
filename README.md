# NLP to Cypher Query

Turn English questions about npm dependencies into Neo4j Cypher using a fine-tuned Qwen3-0.6B adapter.

[Local setup](docs/SETUP.md) · [API spec](docs/SPEC.md) · [Examples](docs/EXAMPLES.md) · [Training](research/README.md) · [Model](https://huggingface.co/Torquey247/qwen3-0.6b-npm-cypher-lora) · [Dataset](https://huggingface.co/datasets/Torquey247/npm-dependency-text-to-cypher)

## Demo

**How many distinct dependency packages are reachable within six hops of `chalk@4.1.2`?**

| Endpoint | What happens |
| --- | --- |
| `POST /generate` | Qwen3 drafts Cypher for preview. The response includes `validated: false` and `executed: false`. |
| `POST /query` | The API runs a parameterized count query in read-only Neo4j and returns `{"rows":[{"count":5}]}` in the response. |

Open Swagger UI at [localhost:8086/docs](http://127.0.0.1:8086/docs) after starting the API.

![Swagger UI showing POST /query, the natural-language request, and a live HTTP 200 response with the Cypher and a count of 5](docs/images/swagger-query.png)

## Architecture

```mermaid
flowchart TD
  A["FastAPI"] -->|"/generate"| M["llama.cpp · Qwen3 + LoRA"]
  M --> P["Cypher preview"]
  A -->|"/query"| T["Validate plan · compile Cypher"]
  T --> N["Read-only Neo4j"]
```

The graph holds pinned npm dependency snapshots from [Google Open Source Insights (deps.dev)](https://docs.deps.dev/api/v3/#getdependencies). Queries accept count or list plans with one to six hops. The API and its backends bind to loopback.

## Quickstart

The graph-only demo requires Python 3.11+ and Docker Compose. Use the password already associated with the volume when restarting an existing demo.

```bash
git clone https://github.com/hari-247/NLP-to-Cypher-Query.git
cd NLP-to-Cypher-Query
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export CYPHER_NEO_PASS="$(openssl rand -hex 16)"
./bin/seed-demo
./bin/run-api
```

From another terminal:

```bash
curl -fsS http://127.0.0.1:8086/query -H 'Content-Type: application/json' \
  -d '{"operation":"count","snapshot":"chalk@4.1.2","max_hops":6}'
```

### Enable model previews

To enable `/generate`, follow the [adapter and llama.cpp setup](docs/SETUP.md#2-get-the-companion-adapter). The guide also covers the optional vLLM-Metal recipe. The live runtime check used **llama.cpp**. [Verification record](validation/REAL-RUNTIMES.md)

