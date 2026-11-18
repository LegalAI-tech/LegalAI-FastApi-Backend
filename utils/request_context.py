"""
The current request's ID, available anywhere during that request: in logs,
in tracing metadata, and in the response header.

Node sends its own ID in X-Request-Id, so one ID follows a request through
both services. Kept free of app imports so the logger can use it.
"""

import contextvars
import re
import uuid
from typing import Optional

REQUEST_ID_HEADER = "X-Request-Id"

# Accept a caller's ID only if it is short and header-safe; otherwise mint one
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


def get_request_id() -> str:
    return _request_id.get()


def resolve_request_id(incoming: Optional[str]) -> str:
    return incoming if incoming and _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex


async def request_id_middleware(request, call_next):
    """Sets the request ID for the duration of the request and echoes it back."""
    request_id = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
    token = _request_id.set(request_id)

    try:
        response = await call_next(request)
    finally:
        _request_id.reset(token)

    response.headers[REQUEST_ID_HEADER] = request_id
    return response
