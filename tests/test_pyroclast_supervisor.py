"""Tests for pyroclast/pyroclast_supervisor.py: running Pyroclast on demand behind one port."""

import socket
import sys
from pathlib import Path

import pyroclast_supervisor as sup
import pytest
from aiohttp import ClientSession

FAKE_PYROCLAST = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send({"status": "ok"})
            return
        self._send({"object": "list", "data": [{"id": "internal"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send({"model": body.get("model"), "path": self.path, "echo": "hello"})

HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


def _free_port() -> int:
    """Return a loopback port nothing is listening on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
async def make_supervisor(aiohttp_client, tmp_path: Path):
    """Return a factory serving the Pyroclast supervisor over a fake child process."""
    children: list[sup.Child] = []
    sessions: list[ClientSession] = []

    async def _make(command: list[str] | None = None, model_id: str = "nemochonk"):
        port = _free_port()
        if command is None:
            script = tmp_path / "fake_pyroclast.py"
            script.write_text(FAKE_PYROCLAST)
            command = [sys.executable, str(script), str(port)]
        child = sup.Child(command, port, start_timeout=10.0)
        session = ClientSession()
        children.append(child)
        sessions.append(session)
        client = await aiohttp_client(sup.build_app(child, model_id, session))
        return child, client

    yield _make
    for child in children:
        child.inflight = 0
        await child.stop()
    for session in sessions:
        await session.close()


def test_child_command_listens_privately_on_loopback():
    """Pyroclast serve listens on loopback with a localhost allowlist followed by engine args."""
    command = sup.child_command("/usr/local/bin/pyroclast", ["--slots", "3", "--ram", "44"], 8081)

    assert command == [
        "/usr/local/bin/pyroclast",
        "serve",
        "--bind",
        "127.0.0.1",
        "--port",
        "8081",
        "--hosts",
        "localhost,127.0.0.1",
        "--slots",
        "3",
        "--ram",
        "44",
    ]


@pytest.mark.parametrize("flag", ["--bind", "--port=9000", "--hosts"])
def test_child_command_rejects_supervisor_owned_flags(flag: str):
    """Engine args may not override the listen address, port, or host allowlist."""
    with pytest.raises(ValueError, match="the supervisor provides these"):
        sup.child_command("pyroclast", [flag, "x"], 8081)


async def test_idle_supervisor_answers_health_and_models_without_starting_child(make_supervisor):
    """Health and model listing answer while Pyroclast is stopped."""
    child, client = await make_supervisor(model_id="nemochonk-mxfp4")

    health = await (await client.get("/health")).json()
    models = await (await client.get("/v1/models")).json()

    assert health == {"status": "ok", "loaded": False}
    assert models == {
        "object": "list",
        "data": [
            {
                "id": "nemochonk-mxfp4",
                "object": "model",
                "status": {"value": "unloaded"},
            }
        ],
    }
    assert not child.loaded


async def test_chat_starts_pyroclast_proxies_request_and_unload_stops_it(make_supervisor):
    """First inference request starts the child process, proxies JSON, and unload stops it."""
    child, client = await make_supervisor(model_id="nemochonk-mxfp4")

    response = await client.post("/v1/chat/completions", json={"model": "nemochonk-mxfp4"})
    payload = await response.json()
    loaded_health = await (await client.get("/health")).json()
    loaded_models = await (await client.get("/v1/models")).json()

    assert response.status == 200
    assert payload == {"model": "nemochonk-mxfp4", "path": "/v1/chat/completions", "echo": "hello"}
    assert loaded_health == {"status": "ok", "loaded": True}
    assert loaded_models["data"][0]["status"]["value"] == "loaded"

    unload = await client.post("/unload", json={})

    assert unload.status == 200
    assert await unload.json() == {"status": "unloaded"}
    assert not child.loaded
    assert await (await client.get("/health")).json() == {"status": "ok", "loaded": False}


async def test_unload_returns_409_while_request_is_inflight(make_supervisor):
    """In-flight requests block unload with HTTP 409 while Pyroclast stays running."""
    child, client = await make_supervisor()
    async with ClientSession() as session:
        await child.acquire(session)

    response = await client.post("/unload", json={})

    assert response.status == 409
    assert await response.json() == {"status": "busy"}
    assert child.loaded
    child.release()


async def test_failed_child_startup_returns_502_with_exit_code(make_supervisor):
    """A Pyroclast process exiting during startup returns HTTP 502 with its exit code."""
    _, client = await make_supervisor([sys.executable, "-c", "raise SystemExit(7)"])

    response = await client.post("/v1/chat/completions", json={"model": "nemochonk"})
    body = await response.json()

    assert response.status == 502
    assert body["error"]["message"] == "Pyroclast exited with code 7 during startup"
