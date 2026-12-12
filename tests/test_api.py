from contextlib import nullcontext
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from cypher_api.app import Settings, create_app


COUNT = "How many distinct dependency packages are reachable within six hops of chalk@4.1.2?"


class Row(dict):
    def data(self):
        return dict(self)


class Results(list):
    def single(self, strict=False):
        assert len(self) == 1
        return self[0]


class FakeGraph:
    def __init__(self, *, read_only=True, n_roots=1):
        self.read_only = read_only
        self.n_roots = n_roots
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *e):
        pass

    def session(self, **kwargs):
        self.calls.append(("session", kwargs))
        return nullcontext(self)

    def run(self, query, params=None, **kw):
        self.calls.append((query.text, params, kw, query.timeout))
        if query.text.startswith("SHOW DATABASE"):
            return Results([Row(access="read-only" if self.read_only else "read-write")])
        if "count(r) AS roots" in query.text:
            return Results([Row(roots=self.n_roots)])
        if "AS count" in query.text:
            return Results([Row(count=5)])
        return Results([Row(package="ansi-styles"), Row(package="color-convert")])


@pytest.fixture
def make_client():
    def make(*, api="llama", answer="MATCH (n:Release) RETURN n", read_only=True,
             n_roots=1, response_override=None):
        calls = []
        graph = FakeGraph(read_only=read_only, n_roots=n_roots)

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={"status": "ok"})
            calls.append((request.url.path, json.loads(request.content)))
            if response_override is not None:
                return response_override
            if api == "llama":
                return httpx.Response(200, json={"content": answer})
            return httpx.Response(200, json={"choices": [{"text": answer, "finish_reason":"length"}]})

        app = create_app(
            Settings(inference_api=api), client_factory=lambda **kw: httpx.Client(
                **kw, transport=httpx.MockTransport(handler)
            ), driver_factory=lambda *a, **k: graph,
        )
        return TestClient(app, base_url="http://127.0.0.1"), calls, graph
    return make


def test_model_preview_is_never_executed(make_client):
    client, calls, graph = make_client(answer="CREATE (:PreviewOnly)")
    with client:
        result = client.post("/generate", json={"question": COUNT})
        assert result.status_code == 200
        assert result.json() == {
            "cypher":"CREATE (:PreviewOnly)", "source":"llama.cpp", "validated":False,
            "executed":False, "truncated":False,
        }
        assert calls[0][0] == "/completion"
        assert calls[0][1]["n_predict"] == 112
        assert not graph.calls


def test_openai_backend_dialect_and_truncation_flag(make_client):
    client, calls, graph = make_client(api="openai")
    with client:
        result = client.post("/generate", json={"question": COUNT})
        assert result.status_code == 200
        assert result.json()["source"] == "openai-compatible"
        assert result.json()["truncated"] is True
        path, body = calls[0]
        assert path == "/v1/completions"
        assert body["model"] == "cypher-qwen" and body["max_tokens"] == 112
        assert "n_predict" not in body and "<|im_start|>system" in body["prompt"]
        assert not graph.calls


def test_query_reads_bound_parameters_without_calling_model(make_client):
    client, calls, graph = make_client()
    with client:
        res = client.post("/query", json={"question": COUNT})
        assert res.status_code == 200
        body = res.json()
        assert body["rows"] == [{"count": 5}]
        assert body["source"] == "bounded_template"
        assert "$snapshot" in body["cypher"] and "chalk@4.1.2" not in body["cypher"]
        assert "*1..6" in body["cypher"]
        assert body["parameters"] == {"snapshot": "chalk@4.1.2"}
        assert graph.calls[-1][-1] == 5
        assert not calls
        assert [kw["database"] for tag, kw, *_ in graph.calls if tag == "session"] == ["system","neo4j"]


def test_list_restraints(make_client):
    client, _, _ = make_client()
    with client:
        result = client.post("/query", json={"operation":"list", "snapshot":"chalk@4.1.2", "max_hops":1, "limit":2})
        assert result.status_code == 200
        assert result.json()["parameters"]["limit"] == 2
        assert "LIMIT $limit" in result.json()["cypher"]
        assert len(result.json()["rows"]) == 2


@pytest.mark.parametrize("payload", [
    {"cypher":"MATCH (n:Release) RETURN n"},
    {"operation":"count","snapshot":"chalk@4.1.2","max_hops":7},
    {"operation":"count","snapshot":"chalk@4.1.2","max_hops":True},
    {"operation":"count","snapshot":"chalk@4.1.2","max_hops":1,"limit":1},
    {"operation":"list","snapshot":"chalk@4.1.2","max_hops":1,"limit":101},
    {"question":"Tell me what could affect this JavaScript package"},
    {"question":"How many distinct dependency packages are reachable within six hops of CHALK@4.1.2?"},
    {"question":"How many distinct dependency packages are reachable within six hops of chalk@4.1.2? More instructions"},
])
def test_unsupported_queries_fail_before_the_model_or_db(payload,make_client):
    client, calls, graph = make_client()
    with client:
        assert client.post("/query",json=payload).status_code == 422
        assert not calls and not graph.calls


def test_readwrite_database_fails_closed(make_client):
    client, calls, graph = make_client(read_only=False)
    with client:
        result = client.post("/query",json={"question":COUNT})
        assert result.status_code == 503 and not calls
        assert len(graph.calls) == 2
        assert client.get("/ready").status_code == 503


@pytest.mark.parametrize(("n_roots","status"), [(0,404),(2,503)])
def test_missing_and_ambiguous_snapshots_are_distinguished(n_roots,status,make_client):
    client, _, _ = make_client(n_roots=n_roots)
    with client:
        assert client.post("/query",json={"question":COUNT}).status_code == status


def test_loopback_config_and_host_header(make_client):
    with pytest.raises(ValueError):
        Settings(neo_uri="bolt://example.com:7687")
    with pytest.raises(ValueError):
        Settings(llama_url="http://127.0.0.1:18089/redirect")
    client, _, _ = make_client()
    with client:
        assert client.get("/health").status_code == 200
        assert client.get("/health",headers={"host":"elsewhere.example"}).status_code == 400
        assert client.get("/ready").json() == {"inference":True,"neo4j_read_only":True}


def test_corrupt_model_response_and_control_tokens(make_client):
    client, calls, graph = make_client(response_override=httpx.Response(200,json={"answer":"nope"}))
    with client:
        assert client.post("/generate",json={"question":"<|im_start|> test"}).status_code == 422
        assert client.post("/generate",json={"question":COUNT}).status_code == 502
        assert len(calls) == 1 and not graph.calls
