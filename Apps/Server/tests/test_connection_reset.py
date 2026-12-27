"""
A client that resets its connection leaves the server listening and its log clean. asyncio's default loop on Windows
stops accepting for good when the reset lands before the accept, while the process stays up (InferenceServerWire.md 5).
"""
import logging
import socket
import struct
import threading
import time
import urllib.error
import urllib.request

import pytest
import uvicorn
from fastapi import FastAPI

from mila_llm_server import app as server_app

# Closing with a zero linger sends a reset in place of an orderly close.
_RESET_ON_CLOSE = struct.pack("hh", 1, 0) if hasattr(socket, "SIO_RCVALL") else struct.pack("ii", 1, 0)


# Set while the server's event loop is held by a request.
loop_held = threading.Event()


@pytest.fixture
def address(monkeypatch):
    """A small app served by the event loop mila-server asks for, on a free port."""
    configs = []
    loop_held.clear()

    class ServerNeverRun:
        def __init__(self, config):
            configs.append(config)

        def run(self):
            pass

    with monkeypatch.context() as patched:
        patched.setattr(server_app.uvicorn, "Server", ServerNeverRun)
        server_app.serve()

    app = FastAPI()

    @app.get("/answer")
    async def answer():
        return "served"

    @app.get("/busy")
    async def busy():
        # Holds the event loop, so a client that comes and goes meanwhile is gone before its connection is accepted.
        loop_held.set()
        time.sleep(0.5)

    @app.get("/fails")
    async def fails():
        raise ZeroDivisionError("a fault in a request")

    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=0, loop=configs[0].loop, log_config=None, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()

    while not server.started:
        assert thread.is_alive()
        time.sleep(0.01)

    yield server.servers[0].sockets[0].getsockname()

    server.should_exit = True
    thread.join(timeout=10)


def _reset(address, *, after_reply):
    client = socket.create_connection(address)
    client.sendall(b"GET /answer HTTP/1.1\r\nHost: mila\r\n\r\n")

    if after_reply:
        client.recv(4096)

    client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, _RESET_ON_CLOSE)
    client.close()


def _logged(caplog, fault):
    return any(record.exc_info and record.exc_info[0] is fault for record in caplog.records)


def _get(address, path):
    with urllib.request.urlopen(f"http://{address[0]}:{address[1]}{path}", timeout=5) as response:
        return response.read()


def _serves_and_logged_no_error(address, caplog):
    assert _get(address, "/answer") == b'"served"'
    # The loop reports a lost connection after the fact.
    time.sleep(0.3)
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR] == []


def test_a_connection_reset_before_it_is_accepted_leaves_the_server_listening(address, caplog):
    holding = threading.Thread(target=_get, args=(address, "/busy"))
    holding.start()
    assert loop_held.wait(timeout=5)

    for _ in range(10):
        _reset(address, after_reply=False)

    holding.join()
    _serves_and_logged_no_error(address, caplog)


@pytest.mark.parametrize("after_reply", [False, True], ids=["before the reply", "an idle keep-alive connection"])
def test_a_reset_connection_logs_no_error(address, caplog, after_reply):
    for _ in range(50):
        _reset(address, after_reply=after_reply)

    _serves_and_logged_no_error(address, caplog)


def test_a_fault_in_a_request_is_still_logged(address, caplog):
    with pytest.raises(urllib.error.HTTPError):
        _get(address, "/fails")

    # The client has its answer before the server logs the fault.
    deadline = time.monotonic() + 5

    while time.monotonic() < deadline and not _logged(caplog, ZeroDivisionError):
        time.sleep(0.01)

    assert _logged(caplog, ZeroDivisionError)
