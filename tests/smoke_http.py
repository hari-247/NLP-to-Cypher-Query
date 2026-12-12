"""Exercise running services on loopback, not mocked FastAPI calls."""
import json
import os
import time
from pathlib import Path
import httpx

COUNT = "How many distinct dependency packages are reachable within six hops of chalk@4.1.2?"
LIST = "List the distinct dependency packages reachable within six hops of chalk@4.1.2, sorted by name."
EXPECTED = ["ansi-styles", "color-convert", "color-name", "has-flag", "supports-color"]
api = os.environ.get("SMOKE_API", "http://127.0.0.1:8086")
alternate = os.getenv("SMOKE_ALTERNATE")
result = {}

with httpx.Client(timeout=75, trust_env=False, base_url=api) as client:
    ready = client.get("/ready")
    assert ready.status_code == 200, ready.text
    result["ready"] = ready.json()

    start = time.monotonic()
    response = client.post("/generate", json={"question": COUNT})
    response.raise_for_status()
    preview = response.json()
    assert preview["source"] == os.getenv("SMOKE_EXPECTED_SOURCE", "llama.cpp") and preview["executed"] is False and preview["validated"] is False
    assert preview["cypher"].strip() and "RETURN" in preview["cypher"]
    result["actual_model_preview"] = preview
    result["actual_model_preview_wall_ms"] = round((time.monotonic()-start)*1000)

    response = client.post("/query", json={"question": COUNT})
    response.raise_for_status()
    result["chalk_count"] = response.json()
    assert result["chalk_count"]["rows"] == [{"count": 5}]
    assert result["chalk_count"]["source"] == "bounded_template"
    assert "chalk@4.1.2" not in result["chalk_count"]["cypher"] and "$snapshot" in result["chalk_count"]["cypher"]

    response = client.post("/query", json={"question": LIST})
    response.raise_for_status()
    result["chalk_list"] = response.json()
    assert [row["package"] for row in result["chalk_list"]["rows"]] == EXPECTED

    checks = [
        ({"operation": "count", "snapshot": "chalk@4.1.2", "max_hops": 1}, 200, [{"count": 2}]),
        ({"operation": "list", "snapshot": "chalk@4.1.2", "max_hops": 6, "limit": 1}, 200, [{"package": "ansi-styles"}]),
        ({"operation": "count", "snapshot": "debug@4.3.7", "max_hops": 6}, 200, [{"count": 1}]),
        ({"operation": "count", "snapshot": "chalk@1.0.0", "max_hops": 6}, 404, None),
        ({"operation": "count", "snapshot": "chalk@4.1.2", "max_hops": 7}, 422, None),
        ({"cypher": preview["cypher"]}, 422, None),
        ({"question": "Find packages with some unrelated query format"}, 422, None),
    ]
    result["query_checks"] = []
    for payload, expected_status, expected_rows in checks:
        response = client.post("/query", json=payload)
        assert response.status_code == expected_status, response.text
        if expected_rows is not None:
            assert response.json()["rows"] == expected_rows, response.text
        result["query_checks"].append({"request": payload, "status": expected_status, "rows": expected_rows})

if alternate:
    with httpx.Client(timeout=75, trust_env=False, base_url=alternate) as client:
        response = client.post("/generate", json={"question": COUNT})
        response.raise_for_status()
        preview = response.json()
        assert preview["source"] == "openai-compatible" and preview["executed"] is False and preview["cypher"].strip()
        result["openai_compatible_preview_via_llama_cpp"] = preview

report = json.dumps(result, indent=2)
if output := os.getenv("SMOKE_OUTPUT"):
    Path(output).write_text(report + "\n")
print(report)
