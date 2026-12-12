# Example requests and responses

The examples use the pinned Chalk 4.1.2 demo graph. The parts of the responses shown below are verified result fields; the API also includes its plan and bound parameters.

## Count unique package names

```bash
curl -fsS http://127.0.0.1:8086/query -H 'Content-Type: application/json' \
  -d '{"operation":"count","snapshot":"chalk@4.1.2","max_hops":6}'
```

```json
{
  "source": "bounded_template",
  "rows": [{"count": 5}]
}
```

At one hop, the same count returns `2`.

## Show the first three names

```bash
curl -fsS http://127.0.0.1:8086/query -H 'Content-Type: application/json' \
  -d '{"operation":"list","snapshot":"chalk@4.1.2","max_hops":6,"limit":3}'
```

```json
{
  "source": "bounded_template",
  "rows": [
    {"package": "ansi-styles"},
    {"package": "color-convert"},
    {"package": "color-name"}
  ]
}
```

## Preview the model's Cypher

```bash
curl -fsS http://127.0.0.1:8086/generate -H 'Content-Type: application/json' \
  -d '{"question":"How many distinct dependency packages are reachable within six hops of chalk@4.1.2?"}'
```

A preview contains `cypher`, `source`, `validated: false`, `executed: false`, and `truncated`. Exact text can vary with the runtime. Sending raw Cypher to `/query` returns HTTP 422.
