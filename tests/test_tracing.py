import asyncio
import logging
import sys
import types
from typing import TypedDict

import tests._stubs  # noqa: F401  (must come before importing app modules)

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, StateGraph

import utils.tracing as tracing
from utils.config import settings
from utils.logger import RequestIdFilter
from utils.request_context import REQUEST_ID_HEADER, get_request_id, request_id_middleware


app = FastAPI()
app.middleware("http")(request_id_middleware)


@app.get("/whoami")
async def whoami():
    await asyncio.sleep(0)
    return {"seen": get_request_id()}


client = TestClient(app)


def _reset_langfuse(public="", secret="", base_url=""):
    settings.LANGFUSE_PUBLIC_KEY = public
    settings.LANGFUSE_SECRET_KEY = secret
    settings.LANGFUSE_BASE_URL = base_url
    tracing._langfuse_unavailable = False
    tracing._langfuse_used = False


class _FakeHandler:
    pass


def _install_fake_langfuse(handler_factory=_FakeHandler):
    module = types.ModuleType("langfuse.langchain")
    module.CallbackHandler = handler_factory
    sys.modules["langfuse"] = types.ModuleType("langfuse")
    sys.modules["langfuse.langchain"] = module


def _remove_fake_langfuse():
    sys.modules.pop("langfuse.langchain", None)
    sys.modules.pop("langfuse", None)


# ── Request IDs ──────────────────────────────────────────────────────────────

def test_request_id_is_generated_when_missing():
    res = client.get("/whoami")
    request_id = res.headers[REQUEST_ID_HEADER]
    assert len(request_id) == 32
    assert res.json()["seen"] == request_id


def test_request_id_from_node_is_kept():
    res = client.get("/whoami", headers={REQUEST_ID_HEADER: "node-req-7"})
    assert res.headers[REQUEST_ID_HEADER] == "node-req-7"
    assert res.json()["seen"] == "node-req-7"


def test_unsafe_request_id_is_replaced():
    res = client.get("/whoami", headers={REQUEST_ID_HEADER: "a" * 200})
    assert res.headers[REQUEST_ID_HEADER] != "a" * 200


def test_logs_carry_the_request_id_only_inside_a_request():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "msg", None, None)
    RequestIdFilter().filter(record)
    assert record.request_id == "-"


# ── Run config and Langfuse ──────────────────────────────────────────────────

def test_run_config_without_langfuse_has_metadata_but_no_tracer():
    _reset_langfuse()
    config = tracing.run_config(run_name="agent_chat", tenant_id="lawyer:A", session_id="s1", tags=["matter_workspace"])

    assert "callbacks" not in config
    assert config["run_name"] == "agent_chat"
    assert config["metadata"] == {"request_id": "-", "tenant_id": "lawyer:A", "session_id": "s1"}


def test_keys_without_base_url_keep_tracing_off():
    _reset_langfuse(public="pk", secret="sk")
    _install_fake_langfuse()
    try:
        assert "callbacks" not in tracing.run_config(run_name="x")
    finally:
        _remove_fake_langfuse()


def test_langfuse_labels_the_trace_when_configured():
    _reset_langfuse(public="pk", secret="sk", base_url="https://langfuse.internal")
    _install_fake_langfuse()
    try:
        config = tracing.run_config(run_name="agent_chat", tenant_id="lawyer:A", session_id="s1", tags=["upload"])
    finally:
        _remove_fake_langfuse()
        _reset_langfuse()

    assert isinstance(config["callbacks"][0], _FakeHandler)
    assert config["metadata"]["langfuse_user_id"] == "lawyer:A"
    assert config["metadata"]["langfuse_session_id"] == "s1"
    assert config["metadata"]["langfuse_tags"] == ["upload"]
    assert config["metadata"]["langfuse_trace_name"] == "agent_chat"


def test_broken_langfuse_disables_tracing_without_failing_requests():
    def broken():
        raise RuntimeError("bad credentials")

    _reset_langfuse(public="pk", secret="sk", base_url="https://langfuse.internal")
    _install_fake_langfuse(broken)
    try:
        assert "callbacks" not in tracing.run_config(run_name="x")
        assert tracing._langfuse_unavailable is True
    finally:
        _remove_fake_langfuse()
        _reset_langfuse()


# ── The assumption the design relies on ──────────────────────────────────────

def test_chains_called_inside_graph_nodes_inherit_the_tracer():
    class Recorder(AsyncCallbackHandler):
        def __init__(self):
            self.runs = []

        async def on_chain_start(self, serialized, inputs, *, name=None, **kwargs):
            self.runs.append(name or kwargs.get("run_name"))

    class State(TypedDict, total=False):
        text: str

    inner_chain = RunnableLambda(lambda text: text.upper()).with_config(run_name="inner_chain")

    async def node(state):
        # Called without config, as the existing nodes and services do
        return {"text": await inner_chain.ainvoke(state["text"])}

    builder = StateGraph(State)
    builder.add_node("node", node)
    builder.set_entry_point("node")
    builder.add_edge("node", END)
    graph = builder.compile()

    recorder = Recorder()
    result = asyncio.run(graph.ainvoke({"text": "hi"}, config={"callbacks": [recorder]}))

    assert result["text"] == "HI"
    assert "inner_chain" in recorder.runs


if __name__ == "__main__":
    # Lets the suite run without pytest installed: python -m tests.test_tracing
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
