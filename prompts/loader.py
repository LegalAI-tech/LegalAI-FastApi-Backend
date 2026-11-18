"""
Loads prompt text from the Markdown files in this folder.

Placeholders are written {{name}}. Every placeholder in a file must be filled
and nothing else may be passed, so a renamed or mistyped placeholder fails at
startup or in tests instead of reaching the model. Values are inserted in a
single pass: text inside a value (such as a user's message) is never itself
treated as a placeholder.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from langchain_core.prompts import ChatPromptTemplate

PROMPTS_DIR = Path(__file__).parent

_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_RUNTIME_MARK = re.compile(r"\x00(\w+)\x00")


class PromptPlaceholderError(ValueError):
    pass


@lru_cache(maxsize=None)
def load(name: str) -> str:
    """Text of prompts/<name>.md, without its final newline."""
    text = (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


def placeholders(text: str) -> set:
    return set(_PLACEHOLDER.findall(text))


def _check(name: str, found: set, given: Iterable[str]) -> None:
    given = set(given)
    missing, unknown = found - given, given - found
    if missing or unknown:
        raise PromptPlaceholderError(
            f"Prompt '{name}': missing values for {sorted(missing)}, "
            f"unknown values {sorted(unknown)}"
        )


def render(name: str, **values: object) -> str:
    """The prompt prompts/<name>.md with every placeholder filled."""
    text = load(name)
    _check(name, placeholders(text), values)
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), text)


def chat_template(
    *messages: Tuple[str, str],
    static: Optional[Dict[str, object]] = None,
    variables: Iterable[str] = (),
) -> ChatPromptTemplate:
    """
    A LangChain prompt from (role, file) pairs, e.g. ("system", "chat/system").
    `static` values are filled in now; `variables` are left for LangChain to
    fill on each call. Together they must cover every placeholder exactly.
    """
    static = static or {}
    variables = set(variables)
    texts = [(role, name, load(name)) for role, name in messages]

    found = set().union(*(placeholders(text) for _, _, text in texts))
    label = "+".join(name for _, name, _ in texts)
    _check(label, found, set(static) | variables)

    def to_langchain(text: str) -> str:
        # Fill static values, mark runtime variables, then escape every other
        # brace so LangChain treats it literally (e.g. JSON examples).
        text = _PLACEHOLDER.sub(
            lambda m: str(static[m.group(1)]) if m.group(1) in static else f"\x00{m.group(1)}\x00",
            text,
        )
        text = text.replace("{", "{{").replace("}", "}}")
        return _RUNTIME_MARK.sub(r"{\1}", text)

    return ChatPromptTemplate.from_messages([(role, to_langchain(text)) for role, _, text in texts])
