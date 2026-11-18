"""
Run configuration for agent and chain calls, with optional Langfuse tracing.

Every run carries the request ID, tenant and session in its metadata. When
Langfuse is configured, the same values label the trace, so a request can be
found in Langfuse by the ID shown in both services' logs.

Tracing stays off unless LANGFUSE_BASE_URL is set explicitly: the SDK would
otherwise default to Langfuse Cloud, and traces contain full prompts,
including client documents. Point it at a self-hosted instance.
"""

import importlib.util
from typing import Any, Dict, List, Optional

from utils.config import settings
from utils.logger import logger
from utils.request_context import get_request_id

_langfuse_unavailable = False
_langfuse_used = False


def langfuse_enabled() -> bool:
    return bool(
        settings.LANGFUSE_PUBLIC_KEY
        and settings.LANGFUSE_SECRET_KEY
        and settings.LANGFUSE_BASE_URL
    )


def check_tracing_configuration() -> None:
    if langfuse_enabled() and importlib.util.find_spec("langfuse") is None:
        logger.warning("Langfuse settings are present but the langfuse package is not installed — tracing stays off")
    elif langfuse_enabled():
        logger.info(f"Langfuse tracing enabled ({settings.LANGFUSE_BASE_URL})")
    elif settings.LANGFUSE_PUBLIC_KEY or settings.LANGFUSE_SECRET_KEY:
        logger.warning(
            "Langfuse keys are set but LANGFUSE_BASE_URL is not — tracing stays off "
            "so prompts are not sent to Langfuse Cloud by default"
        )


def _langfuse_handler():
    """A fresh Langfuse callback handler, or None when tracing is off or broken."""
    global _langfuse_unavailable, _langfuse_used

    if _langfuse_unavailable or not langfuse_enabled():
        return None

    try:
        from langfuse.langchain import CallbackHandler
        handler = CallbackHandler()
        _langfuse_used = True
        return handler

    except Exception as e:
        _langfuse_unavailable = True
        logger.error(f"Langfuse tracing disabled: {e}")
        return None


def run_config(
    *,
    run_name: str,
    tenant_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """`config` for a LangGraph/LangChain invoke. Nested chain calls inherit it."""

    tags = list(tags or [])
    metadata: Dict[str, Any] = {"request_id": get_request_id()}

    if tenant_id:
        metadata["tenant_id"] = tenant_id
    if session_id:
        metadata["session_id"] = session_id

    config: Dict[str, Any] = {"run_name": run_name, "tags": tags, "metadata": metadata}

    handler = _langfuse_handler()

    if handler:
        config["callbacks"] = [handler]
        metadata["langfuse_trace_name"] = run_name
        metadata["langfuse_tags"] = tags
        if tenant_id:
            metadata["langfuse_user_id"] = tenant_id
        if session_id:
            metadata["langfuse_session_id"] = session_id

    return config


def shutdown_tracing() -> None:
    """Send any buffered traces before the process exits."""
    if not _langfuse_used:
        return

    try:
        from langfuse import get_client
        get_client().shutdown()
    except Exception as e:
        logger.warning(f"Langfuse shutdown failed: {e}")
