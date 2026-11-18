"""
Checks on the real app rather than a test app: every API route needs the
Node backend's service token, the tenant comes only from that token, and
the docs and test routes stay off. A router added without the `protected`
dependency in main.py fails here.
"""

import re
import time

import tests._stubs  # noqa: F401  (must come before importing app modules)

import jwt
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import main
import routers.agent_router as agent_router
from services.rag_service import rag_service
from utils.auth import TOKEN_AUDIENCE, TOKEN_ISSUER, require_internal_auth
from utils.config import settings


SECRET = "s" * 48
PUBLIC_PATHS = {"/", "/health"}

# Without `with`, startup (model downloads, re-indexing) does not run
client = TestClient(main.app)


def _token(secret=SECRET, **claims):
    now = int(time.time())
    payload = {"sub": "node-backend", "iss": TOKEN_ISSUER, "aud": TOKEN_AUDIENCE, "iat": now, "exp": now + 300, **claims}
    return jwt.encode(payload, secret, algorithm="HS256")


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _api_routes():
    return [r for r in main.app.routes if isinstance(r, APIRoute) and r.path not in PUBLIC_PATHS]


def _uses(dependant, dependency) -> bool:
    return any(d.call is dependency or _uses(d, dependency) for d in dependant.dependencies)


class _RecordingGraph:
    def __init__(self):
        self.states = []

    async def ainvoke(self, state, config=None):
        self.states.append(state)
        return {"final_response": "ok"}


def setup_module(_module=None):
    settings.PYTHON_BACKEND_SECRETKEY = SECRET


# ── Service token ────────────────────────────────────────────────────────────

def test_every_api_route_requires_the_service_token():
    routes = _api_routes()
    assert routes
    assert [r.path for r in routes if not _uses(r.dependant, require_internal_auth)] == []


def test_unsigned_and_forged_calls_are_rejected_on_every_route():
    forged = _auth(_token(secret="f" * 48, tenant="lawyer:A"))

    for route in _api_routes():
        path = re.sub(r"\{[^}]+\}", "x", route.path)
        for method in route.methods:
            for headers in ({}, forged):
                status = client.request(method, path, headers=headers).status_code
                assert status == 401, (method, path, status)


def test_docs_and_test_routes_are_off_by_default():
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path
    assert [r.path for r in _api_routes() if "/rag-test" in r.path] == []


# ── Tenant ───────────────────────────────────────────────────────────────────

def test_tenant_comes_from_the_token_not_the_request():
    graph, original = _RecordingGraph(), agent_router.agent_graph
    agent_router.agent_graph = graph
    try:
        res = client.post(
            "/api/v3/agent/chat",
            headers=_auth(_token(role="LAWYER", tenant="lawyer:B")),
            json={"query": "Summarise this", "document_id": "doc-a", "tenant_id": "lawyer:A"},
        )
    finally:
        agent_router.agent_graph = original

    assert res.status_code == 200
    assert graph.states[0]["tenant_id"] == "lawyer:B"
    # No role in the request, so the answer is pitched at the role in the token
    assert graph.states[0]["user_role"] == "LAWYER"


def test_document_questions_without_a_tenant_are_refused():
    res = client.post("/api/v3/agent/chat", headers=_auth(_token()), json={"query": "q", "document_id": "doc-a"})
    assert res.status_code == 403


def test_owner_backfill_waits_for_a_completed_reindex():
    saved = (rag_service.initialized, rag_service.reindexing_in_progress, rag_service.reindexing_complete)
    rag_service.initialized, rag_service.reindexing_in_progress, rag_service.reindexing_complete = True, False, False
    try:
        res = client.post(
            "/api/v3/documents/owners",
            headers=_auth(_token()),
            json={"documents": [{"storage_url": "https://hf.co/resolve/main/uploads/doc-a.pdf", "tenant_id": "lawyer:A"}]},
        )
    finally:
        rag_service.initialized, rag_service.reindexing_in_progress, rag_service.reindexing_complete = saved

    assert res.status_code == 409


if __name__ == "__main__":
    # Lets the suite run without pytest installed: python -m tests.test_api_security
    setup_module()
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
