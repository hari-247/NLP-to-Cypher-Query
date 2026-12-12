from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal, Union
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from neo4j import GraphDatabase, Query, READ_ACCESS
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator

PACKAGE = r"(?:@[a-z0-9_.-]+/)?[a-z0-9_.-]+"
SNAPSHOT = rf"{PACKAGE}@[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?"
HOPS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
PHRASE = re.compile(
    r"(?P<intent>How many distinct dependency packages are reachable|List the distinct dependency packages reachable)"
    rf" within (?P<hops>[1-6]|one|two|three|four|five|six) hops? of (?P<snapshot>{SNAPSHOT})(?:, sorted by name)?[?.]?",
    re.IGNORECASE,
)
SYSTEM = "Translate the question into one read-only Neo4j Cypher query. Use only the given schema. Return Cypher only."
SCHEMA = (
    "Node label Release\n"
    "Properties: id STRING, snapshot STRING, package STRING, version STRING, root BOOLEAN\n"
    "Relationship: (:Release)-[:DEPENDS_ON]->(:Release)\n"
    "Each snapshot identifies the dependency graph of one root release. All edges stay within their snapshot. A node with root=true is the root release.\n"
)
FOUND = "MATCH (r:Release {snapshot: $snapshot, root: true}) RETURN count(r) AS roots"
ACCESS = "SHOW DATABASE neo4j YIELD access RETURN access"
TEMPLATES = {
    (operation, hops): (
        "MATCH (r:Release {snapshot: $snapshot, root: true}) "
        f"-[:DEPENDS_ON*1..{hops}]->(d:Release) "
        "WHERE d <> r AND d.snapshot = $snapshot "
        + (
            "RETURN count(DISTINCT d.package) AS count"
            if operation == "count"
            else "RETURN DISTINCT d.package AS package ORDER BY package LIMIT $limit"
        )
    )
    for operation in ("count", "list")
    for hops in range(1, 7)
}


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Question(Input):
    question: str = Field(min_length=1, max_length=700)


class Plan(Input):
    operation: Literal["count", "list"]
    snapshot: str = Field(pattern=rf"^{SNAPSHOT}$", max_length=180)
    max_hops: StrictInt = Field(ge=1, le=6)
    limit: StrictInt | None = Field(default=None, ge=1, le=100)

    @model_validator(mode="after")
    def check_limit(self):
        if self.operation == "count" and self.limit is not None:
            raise ValueError("limit is only supported for a list")
        return self


@dataclass(frozen=True)
class Settings:
    inference_api: str = "llama"
    inference_model: str = "cypher-qwen"
    llama_url: str = "http://127.0.0.1:18089"
    neo_uri: str = "bolt://127.0.0.1:17689"
    neo_user: str = "neo4j"
    neo_pass: str | None = None

    @classmethod
    def from_env(cls):
        return cls(
            inference_api=os.getenv("CYPHER_INFERENCE_API", cls.inference_api),
            inference_model=os.getenv("CYPHER_INFERENCE_MODEL", cls.inference_model),
            llama_url=os.getenv("CYPHER_LLAMA_URL", cls.llama_url),
            neo_uri=os.getenv("CYPHER_NEO_URI", cls.neo_uri),
            neo_user=os.getenv("CYPHER_NEO_USER", cls.neo_user),
            neo_pass=os.getenv("CYPHER_NEO_PASS"),
        )

    def __post_init__(self):
        if self.inference_api not in {"llama", "openai"} or not self.inference_model.strip():
            raise ValueError("Set CYPHER_INFERENCE_API to llama or openai and supply a model name")
        for uri, schemes in ((self.llama_url, {"http"}), (self.neo_uri, {"bolt"})):
            u = urlsplit(uri)
            if (
                u.scheme not in schemes
                or u.hostname not in {"127.0.0.1", "::1"}
                or u.port is None
                or u.username is not None
                or u.password is not None
                or u.path not in {"", "/"}
                or u.query
                or u.fragment
            ):
                raise ValueError("Use an explicit loopback URL with port and no credentials or path")


def parse_question(text: str) -> Plan:
    m = PHRASE.fullmatch(text)
    if not m:
        raise HTTPException(422, "Unsupported question. Use a typed count/list plan, or the documented count/list question form with 1–6 hops.")
    raw = m["hops"].lower()
    try:
        return Plan(
            operation="count" if m["intent"].lower().startswith("how") else "list",
            snapshot=m["snapshot"],
            max_hops=int(raw) if raw.isdigit() else HOPS[raw],
        )
    except ValidationError:
        raise HTTPException(422, "Invalid npm release snapshot") from None


def compile_plan(plan: Plan) -> tuple[str, dict]:
    params = {"snapshot": plan.snapshot}
    if plan.operation == "list":
        params["limit"] = plan.limit or 25
    return TEMPLATES[(plan.operation, plan.max_hops)], params


def render_prompt(question: str) -> str:
    # Keep control markers out of user text without removing valid npm @-scopes.
    if "<|" in question or "|>" in question or "<think>" in question or "</think>" in question:
        raise HTTPException(422, "Model control markers are not allowed in a question")
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\nSchema:\n{SCHEMA}\n\nQuestion:\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def assert_read_only(driver) -> None:
    with driver.session(database="system", default_access_mode=READ_ACCESS) as session:
        row = session.run(Query(ACCESS, timeout=3)).single(strict=True)
    if row["access"] != "read-only":
        raise HTTPException(503, "Neo4j is not in read-only mode; refusing to execute")


def create_app(settings: Settings | None = None, *, client_factory=httpx.Client, driver_factory=GraphDatabase.driver) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with client_factory(
            base_url=settings.llama_url,
            timeout=httpx.Timeout(65.0, connect=3.0, pool=3.0),
            follow_redirects=False,
            trust_env=False,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        ) as client, driver_factory(
            settings.neo_uri, auth=(settings.neo_user, settings.neo_pass) if settings.neo_pass else None,
            connection_timeout=3, connection_acquisition_timeout=4, max_transaction_retry_time=0,
            max_connection_pool_size=6,
        ) as driver:
            app.state.llama = client
            app.state.driver = driver
            yield

    app = FastAPI(
        title="Local Dependency Cypher API",
        version="0.1.0",
        lifespan=lifespan,
        description="Model previews are never executed. Query execution accepts only scoped count/list dependency plans.",
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        status = {"inference": False, "neo4j_read_only": False}
        try:
            response = app.state.llama.get("/health", timeout=3)
            status["inference"] = response.status_code == 200
        except httpx.HTTPError:
            pass
        try:
            assert_read_only(app.state.driver)
            status["neo4j_read_only"] = True
        except (DriverError, Neo4jError, HTTPException):
            pass
        return JSONResponse(status, status_code=200 if all(status.values()) else 503)

    @app.post("/generate")
    def generate(body: Question):
        prompt = render_prompt(body.question)
        try:
            common = {"prompt": prompt, "temperature": 0, "stop": ["<|im_end|>"], "stream": False}
            if settings.inference_api == "llama":
                response = app.state.llama.post("/completion", json={
                    **common, "n_predict": 112, "top_k": 1, "cache_prompt": True,
                })
                response.raise_for_status()
                parsed = response.json()
                if not isinstance(parsed, dict):
                    raise ValueError("expected an object")
                content = parsed["content"]
                truncated = bool(
                    parsed.get("truncated") or parsed.get("stopped_limit") or parsed.get("stop_type") == "limit"
                )
            else:
                response = app.state.llama.post("/v1/completions", json={
                    **common, "model": settings.inference_model, "max_tokens": 112,
                })
                response.raise_for_status()
                parsed = response.json()
                if not isinstance(parsed, dict) or not isinstance(parsed.get("choices"), list) or len(parsed["choices"]) != 1:
                    raise ValueError("expected one completion")
                choice = parsed["choices"][0]
                if not isinstance(choice, dict):
                    raise ValueError("invalid completion shape")
                content = choice["text"]
                truncated = choice.get("finish_reason") == "length"
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty completion")
            cypher = content.strip()
        except httpx.TimeoutException:
            raise HTTPException(504, "Local model timed out") from None
        except (httpx.HTTPError, ValueError, KeyError):
            raise HTTPException(502, "Local model is unavailable or returned an invalid response") from None
        return {
            "cypher": cypher,
            "source": "llama.cpp" if settings.inference_api == "llama" else "openai-compatible",
            "validated": False,
            "executed": False,
            "truncated": truncated,
        }

    @app.post("/query")
    def query(body: Union[Plan, Question]):
        plan = parse_question(body.question) if isinstance(body, Question) else body
        cypher, params = compile_plan(plan)
        try:
            assert_read_only(app.state.driver)
            with app.state.driver.session(database="neo4j", default_access_mode=READ_ACCESS) as session:
                found = session.run(Query(FOUND, timeout=4), snapshot=plan.snapshot).single(strict=True)["roots"]
                if found == 0:
                    raise HTTPException(404, "Snapshot not loaded")
                if found != 1:
                    raise HTTPException(503, "Snapshot has more than one root; refusing to execute")
                rows = [record.data() for record in session.run(Query(cypher, timeout=5), params)]
        except (DriverError, Neo4jError):
            raise HTTPException(503, "Read-only graph is unavailable or query timed out") from None

        return {
            "source": "bounded_template",
            "plan": plan.model_dump(),
            "cypher": cypher,
            "parameters": params,
            "rows": rows,
        }

    return app


app = create_app()
