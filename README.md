# NLP to Cypher Query

Turn plain-English questions about npm dependencies into Neo4j Cypher. A fine-tuned Qwen3-0.6B drafts Cypher, while a separate, bounded path runs dependency queries against read-only Neo4j. No paid inference endpoint, cloud credentials or public listener are required.

## Architecture

```mermaid
flowchart LR
    U["HTTP client / Swagger UI"] --> A["FastAPI · 127.0.0.1:8086"]
    A -->|POST /generate| P["Schema + question"]
    P --> L["Local inference · llama.cpp"]
    L --> V["Cypher preview · never executed"]
    A -->|POST /query| T["Validate count/list plan"]
    T --> C["Bound parameters + fixed traversal"]
    C --> N["Read-only Neo4j"]
    D["deps.dev snapshots"] -->|One-time verified seed| N
```

These are separate paths. `/generate` is the learned model; `/query` is deterministic and **never executes model-generated Cypher**. The app swaps inference engines through loopback HTTP without changing the execution contract. See the [API and data specification](docs/SPEC.md) and [example requests and responses](docs/EXAMPLES.md).

## Clone and verify

```bash
git clone https://github.com/hari-247/NLP-to-Cypher-Query.git
cd NLP-to-Cypher-Query
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m pytest -q
```

The tests need no graph, weights, accounts, or AWS credentials. Run the next steps to exercise the real services locally.

## Run the local stack

You'll need Python 3.11+ and a running Docker Desktop or Docker Engine with the Compose plugin. The commands below use Bash on macOS or Linux. Open a Terminal at the root of this repository. Python 3.12 is recommended. A fresh checkout can run contract tests and the read-only query path without model weights.

### 1. Python environment and demo graph

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export CYPHER_NEO_PASS="$(openssl rand -hex 16)"
./bin/seed-demo
```

The seed command waits for Neo4j to report read-only before returning. It uses a separate Compose project, binds Bolt to `127.0.0.1:17689`, and downloads and verifies the pinned Axios, Chalk, and Debug snapshots from deps.dev before loading them. The raw files are not committed. A hash mismatch is a deliberate error rather than a silent dataset change. It recreates the container in read-only mode immediately after seeding, even if seeding fails. Use this password for the demo volume; keep it private and reuse it on subsequent launches of the same volume. See [Neo4j's Docker setting reference](https://neo4j.com/docs/operations-manual/current/docker/ref-settings/) for the read-only flag. This isn't an existing graph migration.

### 2. Get the companion adapter

This repository is source-only. It contains neither base-model weights nor fine-tuned adapter weights. If you have the project's separately supplied serving release, copy these files into the matching local paths:

- `models/cypher-scale5-adapter.gguf` for llama.cpp.
- `models/adapters-scale5/adapters.safetensors` and `models/adapters-scale5/adapter_config.json` for MLX fusion.

The companion release is maintained on [Hugging Face](https://huggingface.co/Torquey247/qwen3-0.6b-npm-cypher-lora). Download and assemble the published MLX adapter from the repository root. The assembler pins a resolved model revision and validates each file part and the complete adapter. Use the script and checksums supplied by that model repository:

```bash
python3 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r research/requirements-mlx.txt
mkdir -p models
ADAPTER_REV=4939af44674c5f49224ced87050bde4b94c7928e
.venv-mlx/bin/hf download Torquey247/qwen3-0.6b-npm-cypher-lora assemble_adapter.py --revision "$ADAPTER_REV" --local-dir models
.venv-mlx/bin/python models/assemble_adapter.py --revision "$ADAPTER_REV" --out models/adapters-scale5
grep 'safetensors$' validation/adapter-sha256.txt | shasum -a 256 -c
```

On Linux, also install the MLX CPU backend with `.venv-mlx/bin/python -m pip install "mlx[cpu]==0.32.5"` before converting. For llama.cpp, convert the assembled MLX adapter weights to GGUF:

```bash
.venv-mlx/bin/python research/convert.py models/adapters-scale5 models/cypher-scale5-adapter.gguf
grep 'gguf$' validation/adapter-sha256.txt | shasum -a 256 -c
```

Want to run only `/query`? Skip the weights and model server, run `./bin/run-api` after seeding, then use the query examples below. `/generate` and full readiness require a model.

### 3A. Default backend: llama.cpp

This is the backend exercised end to end in the cloud. Install llama.cpp with `brew install llama.cpp` on Mac, or put the official [llama-server release binary](https://github.com/ggml-org/llama.cpp/releases) on PATH on Linux. Then run in a separate shell:

```bash
mkdir -p models
NAME=Qwen_Qwen3-0.6B-Q4_K_M.gguf
REV=60b85c0e3d8fe0f6474f406922a26d12aca4550d
curl --fail --location "https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/resolve/$REV/$NAME" -o "models/$NAME"
printf '%s  %s\n' '9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14' "models/$NAME" | shasum -a 256 -c
export CYPHER_GGUF="$PWD/models/$NAME"
./bin/run-llama
```

The roughly 484 MB base model is downloaded above; the local companion adapter is loaded explicitly. Model source: [pinned Qwen3 Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/tree/60b85c0e3d8fe0f6474f406922a26d12aca4550d). Use the current [llama.cpp Homebrew formula](https://formulae.brew.sh/formula/llama.cpp) or a compatible [official release](https://github.com/ggml-org/llama.cpp/releases).

### 3B. Alternative: vLLM-Metal on Apple Silicon

The API supports the OpenAI-compatible **`/v1/completions`** contract. [vLLM-Metal's official install guide](https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/) requires macOS 15+ and provides a Homebrew install. Its [supported models](https://docs.vllm.ai/projects/vllm-metal/en/stable/supported_models/) include Qwen3-0.6B. This path is **not tested on the user's Mac**; do not relabel the llama.cpp benchmark as a vLLM benchmark.

Use a fused MLX checkpoint rather than loading the MLX adapter files as if they were PEFT, or assuming that a separate GGUF adapter works in this engine:

```bash
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
python3 -m venv .venv-fuse
.venv-fuse/bin/python -m pip install 'mlx-lm==0.32.2'
.venv-fuse/bin/hf download mlx-community/Qwen3-0.6B-4bit \
  --revision 73e3e38d981303bc594367cd910ea6eb48349da8 \
  --local-dir models/mlx-base
.venv-fuse/bin/mlx_lm.fuse --model models/mlx-base \
  --adapter-path models/adapters-scale5 --save-path models/qwen-cypher-fused
export CYPHER_FUSED_MLX="$PWD/models/qwen-cypher-fused"
./bin/run-vllm-metal
```

Cloud MLX CPU verified that the exact pinned base and companion adapter fused and reloaded as a 4-bit Qwen checkpoint; see [the verification record](validation/REAL-RUNTIMES.md). The fusion path can change generation compared with Q4_K_M plus a live adapter; re-run execution evaluation when comparing model quality. See [Apple MLX-LM's fusion guidance](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md). The same API contract can also target another compatible local server with the compiled Qwen prompt; a new engine and checkpoint should be smoke-tested independently.

### 4. API process and requests

Run the API from the shell that still has `CYPHER_NEO_PASS` exported. For llama.cpp, run `./bin/run-api`. For vLLM-Metal, run `CYPHER_INFERENCE_API=openai ./bin/run-api`. Keep the backend on localhost port 18089 (or set `CYPHER_LLAMA_URL` to the actual loopback URL and `CYPHER_INFERENCE_MODEL` to its served model name).

```bash
curl -fsS http://127.0.0.1:8086/ready

curl -fsS http://127.0.0.1:8086/generate -H 'Content-Type: application/json' \
  -d '{"question":"How many distinct dependency packages are reachable within six hops of chalk@4.1.2?"}'

curl -fsS http://127.0.0.1:8086/query -H 'Content-Type: application/json' \
  -d '{"operation":"count","snapshot":"chalk@4.1.2","max_hops":6}'

curl -fsS http://127.0.0.1:8086/query -H 'Content-Type: application/json' \
  -d '{"operation":"list","snapshot":"chalk@4.1.2","max_hops":6,"limit":3}'
```

The count response contains `"rows":[{"count":5}]`; one hop returns 2. The list returns sorted distinct package names, defaults to a 25-row limit, and accepts a limit of 1–100. The natural-language `question` form accepts “How many distinct dependency packages are reachable within six hops of chalk@4.1.2?” or “List the distinct dependency packages reachable within six hops of chalk@4.1.2, sorted by name.” Replace the release and hop count (one to six). Unsupported questions get HTTP 422; unknown snapshots get 404. The docs are at `http://127.0.0.1:8086/docs`.

Stop model and API processes with Ctrl+C in their terminals. Use `docker compose -p cypher-api-demo stop` to pause the database without deleting its volume.

## Validation and limits

- Tested real loopback HTTP on Linux x86_64: llama.cpp b13006, Qwen3-0.6B Q4_K_M with the 60-step LoRA, FastAPI/Uvicorn, and read-only Neo4j 5.26.0. The actual model preview was sensible for the six-hop Chalk count prompt, but was **not executed**. The secure deterministic endpoint returned the expected count and list. See [the verification record](validation/REAL-RUNTIMES.md).
- The OpenAI-compatible mode was exercised against llama.cpp's real `/v1/completions` endpoint. That validates the transport, not the upstream vLLM or SGLang runtime.
- Request and safety tests: `.venv/bin/python -m pip install -r requirements-test.txt && .venv/bin/python -m pytest -q`.
- To rerun the live smoke, after starting all services: `.venv/bin/python tests/smoke_http.py` (add `SMOKE_EXPECTED_SOURCE=openai-compatible` for a vLLM-style backend).
- Service is intentionally loopback only, no multi-user authentication, no automatic execution of model-generated text, no public deployment. Neo4j must report read-only before a query is sent. Parameters are bound; traversal depth and result size are bounded, with transaction and model timeouts.

## Research and evaluation

See the [training and evaluation guide](research/README.md) for the data generators, masked-loss LoRA recipe, checkpoint limits, and offline result-row scoring.

| Read-only execution benchmark | Starting adapter | 12-step LoRA | 60-step LoRA | GPT-6.2 Sol |
| --- | ---: | ---: | ---: | ---: |
| Same 20 held-out npm questions | 8/20 | 10/20 | 13/20 | 20/20 |

The 60-step model scored 10/10 on lists and 3/10 on counts. On a separate 12-question [Mind the Query](https://aclanthology.org/2025.emnlp-industry.133/) smoke test across OpenStreetMap and Women's World Cup, the tuned and untuned 0.6B models both scored 0/12, while Sol scored 11/12. These small tests measure returned rows, not exact Cypher wording or general accuracy. They are not vLLM benchmarks.

## Data and model provenance

- Dependency graphs: [deps.dev (Google Open Source Insights)](https://docs.deps.dev/api/v3/#getdependencies), npm Axios 1.7.9, Chalk 4.1.2, and Debug 4.3.7. The [API documentation](https://docs.deps.dev/api/v3/#data) licenses its generated resolved-dependency data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader converts those responses into Neo4j nodes and relationships; other upstream data retains its original terms. The downloader checks the same canonical SHA-256 digests as the validation fixtures. This is not the same as querying the current registry or your lockfile.
- The [npm Dependency Text-to-Cypher dataset](https://huggingface.co/datasets/Torquey247/npm-dependency-text-to-cypher) is the exact final-stage train/validation split. Held-out answers and earlier mixed training inputs are not published there. It is not downloaded by the serving app. Consult its dataset card for split and licensing details.
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) is the base family. Runtime recipes above pin the specific public GGUF and 4-bit MLX conversions. The project adapter is a separate fine-tuning artifact, identified by hash, not redistributed in source.
- No software license is asserted by this source package. Select and add a source-code license before releasing it as open source; that choice does not change third-party model or data terms.
