"""Run Pyroclast on demand so an idle engine frees GPU VRAM and pinned host RAM.

Pyroclast pins tens of gigabytes of host RAM and fills its assigned GPU with hot
experts while serving, with no built-in HTTP unload route. This supervisor owns
port 8080, starts ``pyroclast serve`` on a private loopback port on the first
inference request, streams OpenAI responses back to the gateway, and stops the
child process group on ``POST /unload``. ``GET /health`` and ``GET /v1/models``
answer without starting Pyroclast.
"""

import asyncio
import contextlib
import logging
import os
import signal
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from aiohttp import ClientError, ClientSession, ClientTimeout, web

log = logging.getLogger(__name__)

PYROCLAST_BIN = "/usr/local/bin/pyroclast"
PUBLIC_PORT = 8080
CHILD_PORT = 8081
START_TIMEOUT = 300.0
STOP_TIMEOUT = 15.0
OWNED_FLAGS = ("--bind", "--port", "--hosts")
HOP_BY_HOP = frozenset(
    {
        "connection",
        "content-length",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)


def child_command(exe: str, args: list[str], port: int) -> list[str]:
    """Build the ``pyroclast serve`` command line listening privately on ``port``.

    Parameters
    ----------
    exe : str
        Path to the ``pyroclast`` binary.
    args : list of str
        Extra ``pyroclast serve`` arguments from the engine configuration.
    port : int
        Loopback port Pyroclast listens on.

    Returns
    -------
    list of str
        Command line for ``asyncio.create_subprocess_exec``.

    Raises
    ------
    ValueError
        If ``args`` configures a listen address or host allowlist owned by the
        supervisor.

    Examples
    --------
    >>> child_command("pyroclast", ["--slots", "3"], 8081)[:7]
    ['pyroclast', 'serve', '--bind', '127.0.0.1', '--port', '8081', '--hosts']
    """
    owned = sorted({arg.split("=")[0] for arg in args} & set(OWNED_FLAGS))
    if owned:
        raise ValueError(f"engine args configure {', '.join(owned)}; the supervisor provides these")
    return [
        exe,
        "serve",
        "--bind",
        "127.0.0.1",
        "--port",
        str(port),
        "--hosts",
        "localhost,127.0.0.1",
        *args,
    ]


@dataclass
class Child:
    """One ``pyroclast serve`` process started on demand and stopped on unload.

    Parameters
    ----------
    command : list of str
        Command line that starts Pyroclast on ``port``.
    port : int
        Loopback port Pyroclast listens on.
    start_timeout : float, optional
        Seconds to wait for Pyroclast to report healthy. Default is
        ``START_TIMEOUT``.
    """

    command: list[str]
    port: int
    start_timeout: float = START_TIMEOUT
    process: asyncio.subprocess.Process | None = None
    state: str = "stopped"
    inflight: int = 0
    _start_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def url(self) -> str:
        """Base URL of Pyroclast's loopback HTTP API."""
        return f"http://127.0.0.1:{self.port}"

    @property
    def loaded(self) -> bool:
        """Report whether Pyroclast is starting or ready."""
        return self.state != "stopped" and self._alive()

    def _alive(self) -> bool:
        """Report whether the child process exists and has not exited."""
        return self.process is not None and self.process.returncode is None

    async def _healthy(self, session: ClientSession) -> bool:
        """Report whether Pyroclast answers its health check as ready."""
        try:
            async with session.get(self.url + "/health", timeout=ClientTimeout(total=2)) as resp:
                if resp.status != 200:
                    return False
                body = await resp.json()
                return isinstance(body, dict) and body.get("status") in ("ok", "ready")
        except (ClientError, TimeoutError, ValueError, OSError):
            return False

    async def acquire(self, session: ClientSession) -> None:
        """Start Pyroclast when stopped, wait until ready, and count one request in flight.

        Raises
        ------
        RuntimeError
            If the process exits during startup or does not become healthy
            before ``start_timeout``.
        """
        async with self._start_lock:
            if not (self.state == "ready" and self._alive()):
                self.process = await asyncio.create_subprocess_exec(
                    *self.command, start_new_session=True
                )
                self.state = "starting"
                log.info("starting Pyroclast (pid %d)", self.process.pid)
                began = time.monotonic()
                deadline = began + self.start_timeout
                while time.monotonic() < deadline:
                    if self.process.returncode is not None:
                        code = self.process.returncode
                        self.state = "stopped"
                        self.process = None
                        raise RuntimeError(f"Pyroclast exited with code {code} during startup")
                    if await self._healthy(session):
                        self.state = "ready"
                        log.info("Pyroclast ready after %.1f s", time.monotonic() - began)
                        break
                    await asyncio.sleep(0.3)
                else:
                    await self._terminate()
                    raise RuntimeError(
                        f"Pyroclast did not become healthy within {self.start_timeout:.0f} s"
                    )
            self.inflight += 1

    def release(self) -> None:
        """Decrement the count of in-flight requests."""
        self.inflight = max(0, self.inflight - 1)

    async def _terminate(self) -> None:
        """Stop the Pyroclast process group cleanly, escalating to SIGKILL on timeout."""
        process, self.process, self.state = self.process, None, "stopped"
        if process is None or process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=STOP_TIMEOUT)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()

    async def stop(self) -> bool:
        """Stop Pyroclast when no request is in flight.

        Returns
        -------
        bool
            ``True`` when Pyroclast is stopped, ``False`` when requests are in
            flight.
        """
        async with self._start_lock:
            if self.inflight:
                return False
            await self._terminate()
            return True


def _error(status: int, message: str, kind: str = "server_error") -> web.Response:
    """Build an OpenAI-style JSON error response."""
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


def build_app(child: Child, model_id: str, session: ClientSession) -> web.Application:
    """Create the aiohttp supervisor application around ``child``.

    Parameters
    ----------
    child : Child
        Managed Pyroclast process.
    model_id : str
        Model id published at ``GET /v1/models``.
    session : ClientSession
        Shared client session for loopback requests to Pyroclast.

    Returns
    -------
    aiohttp.web.Application
        Configured web application.
    """

    async def handle_health(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "loaded": child.loaded})

    async def handle_models(_: web.Request) -> web.Response:
        status = "loaded" if child.loaded else "unloaded"
        return web.json_response(
            {
                "object": "list",
                "data": [{"id": model_id, "object": "model", "status": {"value": status}}],
            }
        )

    async def handle_unload(request: web.Request) -> web.Response:
        await request.read()
        if await child.stop():
            return web.json_response({"status": "unloaded"})
        return web.json_response({"status": "busy"}, status=409)

    async def handle_proxy(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        try:
            await child.acquire(session)
        except (OSError, RuntimeError) as exc:
            return _error(502, str(exc))

        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        response: web.StreamResponse | None = None
        try:
            async with session.request(
                request.method,
                child.url + request.rel_url.path_qs,
                headers=headers,
                data=body,
                auto_decompress=False,
            ) as upstream:
                response = web.StreamResponse(status=upstream.status, reason=upstream.reason)
                for key, value in upstream.headers.items():
                    if key.lower() not in HOP_BY_HOP:
                        response.headers.add(key, value)
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await response.write(chunk)
        except (ClientError, TimeoutError) as exc:
            if response is None:
                return _error(502, f"Pyroclast request failed: {exc}")
            log.warning("Pyroclast stream ended early: %s", exc)
            return response
        finally:
            child.release()
        await response.write_eof()
        return response

    app = web.Application(client_max_size=64 * 1024**2)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/unload", handle_unload)
    for path in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
        app.router.add_post(path, handle_proxy)
    return app


def main() -> None:
    """Serve the Pyroclast supervisor on port 8080 until SIGTERM."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    model_id = os.environ.get("PYROCLAST_MODEL_ID", "").strip()
    if not model_id:
        sys.exit("PYROCLAST_MODEL_ID is empty")
    try:
        command = child_command(PYROCLAST_BIN, sys.argv[1:], CHILD_PORT)
    except ValueError as exc:
        sys.exit(f"Cannot start Pyroclast: {exc}")
    child = Child(command, CHILD_PORT)

    async def factory() -> web.Application:
        session = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10))
        app = build_app(child, model_id, session)

        async def cleanup(_: web.Application) -> AsyncIterator[None]:
            yield
            child.inflight = 0
            await child.stop()
            await session.close()

        app.cleanup_ctx.append(cleanup)
        return app

    web.run_app(factory(), host="0.0.0.0", port=PUBLIC_PORT, access_log=None)  # noqa: S104


if __name__ == "__main__":
    main()
