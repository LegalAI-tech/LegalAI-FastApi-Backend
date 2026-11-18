import os
import time

# Settings are read at import time; give the required ones dummy values.
for _key in ("GEMINI_API_KEY", "HF_SPACE_API_URL", "HF_SPACE_API_KEY", "HF_USERNAME", "HF_WRITE_TOKEN"):
    os.environ.setdefault(_key, "test")

import jwt
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from utils.auth import TOKEN_AUDIENCE, TOKEN_ISSUER, ServiceCaller, require_internal_auth
from utils.config import settings


SECRET = "s" * 48

app = FastAPI()


@app.get("/protected")
async def protected(caller: ServiceCaller = Depends(require_internal_auth)):
    return caller.model_dump()


client = TestClient(app)


def _token(secret=SECRET, **overrides):
    now = int(time.time())
    claims = {
        "sub": "node-backend",
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "iat": now,
        "exp": now + 300,
        **overrides,
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def _get(token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.get("/protected", headers=headers)


def setup_module(_module=None):
    settings.PYTHON_BACKEND_SECRETKEY = SECRET


def test_valid_token_is_accepted_and_claims_are_exposed():
    res = _get(_token(role="LAWYER", tenant="lawyer_1", matter="matter_9"))

    assert res.status_code == 200
    assert res.json() == {
        "subject": "node-backend",
        "user_role": "LAWYER",
        "tenant_id": "lawyer_1",
        "matter_id": "matter_9",
    }


def test_missing_token_is_rejected():
    assert _get().status_code == 401


def test_wrong_secret_is_rejected():
    assert _get(_token(secret="x" * 48)).status_code == 401


def test_expired_token_is_rejected():
    past = int(time.time()) - 3600
    assert _get(_token(iat=past, exp=past + 60)).status_code == 401


def test_wrong_audience_is_rejected():
    assert _get(_token(aud="someone-else")).status_code == 401


def test_unsigned_token_is_rejected():
    unsigned = jwt.encode(
        {"sub": "x", "iss": TOKEN_ISSUER, "aud": TOKEN_AUDIENCE, "exp": int(time.time()) + 60},
        key=None,
        algorithm="none",
    )
    assert _get(unsigned).status_code == 401


def test_requests_fail_closed_when_secret_is_unset():
    settings.PYTHON_BACKEND_SECRETKEY = ""
    try:
        assert _get(_token()).status_code == 503
    finally:
        settings.PYTHON_BACKEND_SECRETKEY = SECRET


if __name__ == "__main__":
    # Lets the suite run without pytest installed: python -m tests.test_auth
    setup_module()
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
