from __future__ import annotations

import logging
import shlex
import sys
from typing import Any

import httpx
import pytest
from asgiref.typing import ASGIReceiveCallable as Receive
from asgiref.typing import ASGISendCallable as Send
from asgiref.typing import Scope

from asgi_logger import AccessLoggerMiddleware


class Match:
    def __eq__(self, other: Any) -> bool:
        return True


async def success_app(scope: Scope, receive: Receive, send: Send) -> None:
    await receive()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/plain")],
        }
    )
    await send({"type": "http.response.body", "body": b"", "more_body": False})


async def failure_app(scope: Scope, receive: Receive, send: Send) -> None:
    raise RuntimeError()


async def invalid_status_code_app(scope: Scope, receive: Receive, send: Send) -> None:
    await receive()
    await send({"type": "http.response.start", "status": 700, "headers": []})
    await send({"type": "http.response.body", "body": b"", "more_body": False})


async def exception_before_response_app(scope: Scope, receive: Receive, send: Send) -> None:
    """App that raises an exception before sending any response."""
    await receive()
    # Raise exception before sending http.response.start
    raise RuntimeError("Error before response")


async def exception_caught_by_outer_middleware_app(scope: Scope, receive: Receive, send: Send) -> None:
    """Middleware that catches exceptions and sends a response, wrapping an app that fails."""
    async def inner_app(scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        # Raise exception before inner app sends http.response.start
        raise RuntimeError("Inner app error")

    try:
        await inner_app(scope, receive, send)
    except RuntimeError:
        # Outer middleware catches the exception but doesn't send a response
        # This simulates a buggy error handler that swallows exceptions
        pass


@pytest.mark.anyio
async def test_default_format_200_response(caplog: pytest.LogCaptureFixture) -> None:
    app = AccessLoggerMiddleware(success_app)
    async with httpx.AsyncClient(app=app, base_url="http://testserver") as client:
        res = await client.get("/")
    assert res.status_code == 200
    messages = [record.msg % record.args for record in caplog.records]
    assert len(messages) == 1
    assert shlex.split(messages[0]) == [Match(), "-", "GET / HTTP/1.1", "200", "OK"]


@pytest.mark.anyio
async def test_default_format_500_response(caplog: pytest.LogCaptureFixture) -> None:
    app = AccessLoggerMiddleware(failure_app)
    async with httpx.AsyncClient(app=app, base_url="http://testserver") as client:
        with pytest.raises(RuntimeError):
            await client.get("/")
    messages = [record.msg % record.args for record in caplog.records]
    assert len(messages) == 1
    assert shlex.split(messages[0]) == [
        Match(),
        "-",
        "GET / HTTP/1.1",
        "500",
        "Internal",
        "Server",
        "Error",
    ]


@pytest.mark.anyio
async def test_logger_argument(caplog: pytest.LogCaptureFixture) -> None:
    custom_logger = logging.getLogger("customLogger")
    custom_logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(message)s"))
    custom_logger.addHandler(handler)

    app = AccessLoggerMiddleware(success_app, logger=custom_logger)
    async with httpx.AsyncClient(app=app, base_url="http://testserver") as client:
        res = await client.get("/")
    assert res.status_code == 200
    messages = [record.msg % record.args for record in caplog.records]
    assert len(messages) == 1
    assert shlex.split(messages[0]) == [Match(), "-", "GET / HTTP/1.1", "200", "OK"]


@pytest.mark.anyio
async def test_invalid_status_code(caplog: pytest.LogCaptureFixture) -> None:
    app = AccessLoggerMiddleware(invalid_status_code_app)
    async with httpx.AsyncClient(app=app, base_url="http://testserver") as client:
        res = await client.get("/")
    assert res.status_code == 700
    messages = [record.msg % record.args for record in caplog.records]
    assert len(messages) == 1
    assert shlex.split(messages[0]) == [Match(), "-", "GET / HTTP/1.1", "700", "-"]


@pytest.mark.anyio
async def test_exception_before_response_start(caplog: pytest.LogCaptureFixture) -> None:
    """Test that middleware handles exceptions raised before http.response.start is sent.

    This reproduces the issue from https://github.com/Kludex/asgi-logger/issues/42
    where a KeyError: 'status' is raised when an exception occurs before the application
    sends the http.response.start message.
    """
    app = AccessLoggerMiddleware(exception_before_response_app)
    async with httpx.AsyncClient(app=app, base_url="http://testserver") as client:
        with pytest.raises(RuntimeError, match="Error before response"):
            await client.get("/")
    messages = [record.msg % record.args for record in caplog.records]
    assert len(messages) == 1
    assert shlex.split(messages[0]) == [
        Match(),
        "-",
        "GET / HTTP/1.1",
        "500",
        "Internal",
        "Server",
        "Error",
    ]


@pytest.mark.anyio
async def test_exception_caught_by_outer_middleware(caplog: pytest.LogCaptureFixture) -> None:
    """Test that middleware handles case where no response is sent and no exception raised.

    This reproduces the issue from https://github.com/Kludex/asgi-logger/issues/42
    where a KeyError: 'status' is raised when an outer middleware catches an exception
    but doesn't send a response, resulting in info["response"] being an empty dict
    without a "status" key.
    """
    app = AccessLoggerMiddleware(exception_caught_by_outer_middleware_app)

    # Create a minimal ASGI scope
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "query_string": b"",
        "headers": [],
        "http_version": "1.1",
        "root_path": "",
        "client": ("127.0.0.1", 123),
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": b""}

    async def send(message: dict) -> None:
        pass

    # This should not raise an exception - the middleware should handle the case
    # where no response was sent gracefully, defaulting to status "-" or similar
    await app(scope, receive, send)

    # Should have logged something (even if the status is unknown)
    messages = [record.msg % record.args for record in caplog.records]
    assert len(messages) == 1
    # Should handle missing status gracefully (e.g., with "-" or "000")
    assert "GET / HTTP/1.1" in messages[0]
