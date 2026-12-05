from typing import Optional

import jwt
from fastapi import HTTPException, Request, status
from pydantic import BaseModel, Field

from utils.config import settings
from utils.logger import logger


# Must match the Node backend's generatePythonServiceToken()
TOKEN_ISSUER = "legalai-node"
TOKEN_AUDIENCE = "legalai-python"
TOKEN_ALGORITHM = "HS256"
CLOCK_SKEW_SECONDS = 30

# HS256 needs a key of at least 256 bits (RFC 7518). A random base64url
# string carries 6 bits per character, so 256 bits is 43 characters.
MIN_SECRET_LENGTH = 43


class ServiceCaller(BaseModel):
    """
    Identity carried by the Node backend's service token.
    tenant_id / matter_id are optional until Node sends them per request.
    """

    upload_id: Optional[str] = Field(default=None, exclude=True)
    subject: str
    user_role: Optional[str] = None
    tenant_id: Optional[str] = None
    matter_id: Optional[str] = None


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def check_secret_configuration() -> None:
    secret = settings.PYTHON_BACKEND_SECRETKEY

    if not secret:
        logger.error(
            "PYTHON_BACKEND_SECRETKEY is not set — every API request will be rejected"
        )
    elif len(secret) < MIN_SECRET_LENGTH:
        logger.warning(
            f"PYTHON_BACKEND_SECRETKEY is shorter than {MIN_SECRET_LENGTH} characters "
            f"(256 bits); generate a new one with secrets.token_urlsafe(48)"
        )


async def require_internal_auth(request: Request) -> ServiceCaller:
    """
    FastAPI dependency: accept only requests signed by the Node backend.
    Fails closed when the shared secret is missing.
    """

    secret = settings.PYTHON_BACKEND_SECRETKEY

    if not secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service authentication is not configured.",
        )

    scheme, _, token = request.headers.get("Authorization", "").partition(" ")

    if scheme.lower() != "bearer" or not token:
        raise _unauthorized("Missing service token.")

    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[TOKEN_ALGORITHM],
            audience=TOKEN_AUDIENCE,
            issuer=TOKEN_ISSUER,
            leeway=CLOCK_SKEW_SECONDS,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )

    except jwt.ExpiredSignatureError:
        raise _unauthorized("Service token expired.")

    except jwt.InvalidTokenError as e:
        logger.warning(f"Rejected service token: {type(e).__name__}")
        raise _unauthorized("Invalid service token.")

    caller = ServiceCaller(
        subject=claims["sub"],
        upload_id=claims.get("upload"),
        user_role=claims.get("role"),
        tenant_id=claims.get("tenant"),
        matter_id=claims.get("matter"),
    )

    request.state.caller = caller

    return caller
