import asyncio

import tests._stubs  # noqa: F401  (must come before importing app modules)

import pytest
from langchain_core.messages import AIMessage

from utils import llm_service


class FakeLLM:
    def __init__(self, content):
        self.content = content

    async def ainvoke(self, prompt):
        return AIMessage(content=self.content)


def generate(monkeypatch, content):
    monkeypatch.setattr(llm_service, "chat_llm", FakeLLM(content))
    return asyncio.run(llm_service.llm_generate("prompt"))


def test_string_content(monkeypatch):
    assert generate(monkeypatch, "  hello  ") == "hello"


def test_list_of_content_blocks(monkeypatch):
    blocks = [
        {"type": "text", "text": '```json\n{"intent": '},
        {"type": "text", "text": '"chat"}\n```', "extras": {"signature": "abc"}},
    ]
    assert generate(monkeypatch, blocks) == '{"intent": "chat"}'


@pytest.mark.parametrize("content", ["", "   ", []])
def test_empty_content_raises(monkeypatch, content):
    with pytest.raises(ValueError):
        generate(monkeypatch, content)
