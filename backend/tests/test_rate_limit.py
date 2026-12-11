from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.utils.rate_limiter import limiter


def test_rate_limit_rejects_requests_over_limit():
    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)

    @app.get("/rate-limit-test")
    @limiter.limit("1/minute")
    async def limited_endpoint(request: Request):
        return {"ok": True}

    client = TestClient(app)

    assert client.get("/rate-limit-test").status_code == 200
    assert client.get("/rate-limit-test").status_code == 429