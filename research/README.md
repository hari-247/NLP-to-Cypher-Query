# Training and evaluation

The model was tuned to write Cypher over one npm dependency graph schema, not arbitrary Neo4j schemas. Serving and training are independent: generated Cypher is a preview; the serving app compiles allowlisted dependency plans for live graph queries.

## What the training measured

The original focused pool of 68 was expanded to 340 examples from 29 training root releases: 225 count, 75 list, 40 other. The independent validation set has 20 examples. Axios and Debug were held out for the result-row test. The 60-update run consumed 60 example instances at batch size one; it did not make an epoch over 340 examples. Source graph resolution is credited to deps.dev as described in the [project README](../README.md#tests-and-provenance).

The expanded run changed data size and update count together. Original, 12-update, and 60-update adapters returned correct Neo4j rows on 8/20, 10/20, and 13/20 of the same held-out prompts, respectively; count scored 0/10, 3/10, 3/10 and list scored 8/10, 7/10, 10/10. The development Chalk score went from 8/10 to 4/10 in the final comparison. These are scoped held-out results, not claims about arbitrary Cypher. Use the base, tuned checkpoint and identical held-out split to measure any further change.

## Get the public dataset and run a fresh LoRA experiment

From the repository root, on Apple Silicon:

```bash
python3 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r research/requirements-mlx.txt
mkdir -p models research/data/focus5
.venv-mlx/bin/hf download Torquey247/npm-dependency-text-to-cypher train.jsonl valid.jsonl --repo-type dataset --local-dir research/data/focus5
.venv-mlx/bin/hf download mlx-community/Qwen3-0.6B-4bit --revision 73e3e38d981303bc594367cd910ea6eb48349da8 --local-dir models/mlx-base
MODEL="$PWD/models/mlx-base" ./research/reproduce-scale5.sh
```

This starts a **new** rank-8 LoRA run using the published dataset and final-stage settings (last eight layers, learning rate 0.00015, batch one, 384-token limit, prompt loss masked, 60 updates). The released adapter continued from an earlier local iteration checkpoint that is **not** part of the public source or model release. If you have that archived starting file, export its absolute path as `STARTER_ADAPTER` before running. The recorded experiment ran on Linux MLX CPU with the quantized base expanded to float32; the default command above uses native MLX. `DENSE_PARITY=1` opts into the original prefix-skipping CPU training code, which checks agreement with MLX's default masked loss on one example. Neither the native Mac run nor exact byte-for-byte reproduction with a fresh start is claimed.

## Source inventory

- `fetch_snapshots.py`, `dependency_cases.py`, `dependency_training.py`, `train-snapshots.tsv`: snapshot collection, expected rows from graph traversal, and fixed query generation. For a new set of raw inputs, run `cd research && python fetch_snapshots.py --include-expansion`; current upstream snapshots may differ from the archived research inputs. The historical database import is a separate explicit research command, not part of the serving quickstart.
- `scale_data.py`: original 68-to-340 expansion and split-overlap checks. It expects the archived focused inputs and paraphrase holdout in `research/data`; those benchmark/old inputs are not shipped. Use the published MLX dataset to rerun training without those inputs. Some earlier research utilities also expect the original general training corpus.
- `cypher_lab.py`, `infer.py`, `dense_infer.py`: training data, local inference and trace generation utilities. Run from `research/`; `infer.py` expects a local tokenizer in `research/mlx` and a llama.cpp API on loopback port 18089. Neither script sends generated text to Neo4j.
- `convert.py`: original Qwen3 LoRA exporter. It converts the assembled MLX LoRA matrices to llama.cpp-compatible GGUF without re-training. Follow the [local setup guide](../docs/SETUP.md#2-get-the-companion-adapter) to assemble and convert the published adapter.
- `score_execution.py`: offline evaluation with exact result-row comparison. It keeps ordering when required and otherwise compares multisets, preserving duplicate rows. Missing results, failed queries, and wrong rows stay separate. It never connects to a database.

## Score results already obtained from an isolated test harness

`gold.jsonl`, one record per case:

```json
{"id":"chalk-count","kind":"count","expected_rows":[[5]],"ordered":false}
```

`observed.jsonl`, one record per run result:

```json
{"id":"chalk-count","rows":[[5]]}
```

Report failed queries as `{"id":"chalk-count","status":"execution_error"}` instead of dropping them. Run:

```bash
python research/score_execution.py gold.jsonl observed.jsonl
```

Generate observed rows in a separate, disposable read-only graph when comparing a new model. Don't use the production-serving path or connect this research work to a live graph with user data. The original held-out prompts/traces are not in the public dataset; this scorer is for your own fixed test files.
