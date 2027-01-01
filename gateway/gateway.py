"""Route OpenAI and Anthropic API requests to whichever engine serves the model.

loki runs llama-server, Radiance Omni, Pyroclast, Strata, sd-server, and Breeze
TTS 2 behind one HTTP gateway. The gateway merges the text engines' model lists,
routes each request to the engine serving the requested model, and arbitrates
GPU access using per-engine GPU assignments. Engines on disjoint GPUs run
concurrently without unloading each other; a request for an engine whose GPUs
overlap with another active engine drains in-flight requests and unloads the
conflicting engines before proceeding. An optional preload loads one text model
in the background at startup. ``/strata/`` serves the active Strata engine's
web dashboard read-only, and ``/breeze/`` relays Breeze Studio while claiming a
GPU only for generation and narration job starts.
"""

import asyncio
import contextlib
import email.policy
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from email.parser import BytesParser
from typing import Any, ClassVar

from aiohttp import ClientError, ClientSession, ClientTimeout, web

log = logging.getLogger("gateway")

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
OPENAI_TEXT_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
)
TEXT_PATHS = (
    *OPENAI_TEXT_PATHS,
    "/v1/messages",
    "/v1/messages/count_tokens",
)
IMAGE_PATHS = ("/v1/images/generations", "/v1/images/edits")
# The speech supervisor's generation path, which loads Breeze, and the model id it publishes
SPEECH_GENERATE_PATH = "/api/generate"
SPEECH_JOB_START = re.compile(r"/api/jobs/[0-9a-f]{32}/start")
SPEECH_MODEL = "breeze-tts-2"
# A page on another site can post a form to this address but cannot add a custom header
STUDIO_HEADER = "X-Loki-Studio"
# Opens the dashboard on its Monitor tab (it reads the tab from the URL fragment at
# load) and hides the Chat tab, whose requests the read-only route refuses
DASHBOARD_HEAD = (
    b"<head><script>location.hash || history.replaceState(null, '', '#monitor')</script>"
    b'<style>.st-tab[data-tab="chat"] { display: none; }</style>'
)
MODEL_LIST_TTL = 30.0
UNLOAD_TIMEOUT = 120.0
POLL_INTERVAL = 0.5
PRELOAD_RETRY = 5.0
PRELOAD_TIMEOUT = 600.0


class EngineError(RuntimeError):
    """An engine could not list, unload, or report its models."""


def api_error(status: int, message: str, kind: str = "invalid_request_error") -> web.Response:
    """Build an OpenAI-style JSON error response."""
    return web.json_response({"error": {"message": message, "type": kind}}, status=status)


@dataclass
class Engine:
    """One inference server behind the gateway.

    Parameters
    ----------
    name : str
        Engine name shown in logs and the model list; its prefix before the first
        hyphen is the engine type (``llama``, ``radiance``, ``pyroclast``,
        ``strata``, ``image``, or ``speech``).
    url : str
        Base URL of the engine's HTTP API, without a trailing slash.
    session : ClientSession
        Shared client session for engine requests.
    gpus : frozenset of str, optional
        Logical GPU ids claimed by this engine in the arbiter. Default is
        ``frozenset({"0"})``.
    auth_token : str, optional
        Internal bearer token sent to this engine when required. Empty by default.
    """

    # Request paths the engine serves, whether /v1/models lists its models, and
    # whether it serves Strata's web dashboard
    paths: ClassVar[tuple[str, ...]] = TEXT_PATHS
    listed: ClassVar[bool] = True
    dashboard: ClassVar[bool] = False

    name: str
    url: str
    session: ClientSession
    gpus: frozenset[str] = field(default_factory=lambda: frozenset({"0"}), kw_only=True)
    auth_token: str = field(default="", kw_only=True)

    def _auth_headers(self) -> dict[str, str]:
        """Return upstream authorization headers when this engine requires a bearer token."""
        if not self.auth_token:
            return {}
        return {"Authorization": f"Bearer {self.auth_token}"}

    async def _get_json(self, path: str) -> Any:
        """GET a path and decode its JSON body, raising EngineError on failure."""
        try:
            async with self.session.get(self.url + path, headers=self._auth_headers()) as response:
                if response.status != 200:
                    raise EngineError(f"{self.name} {path} returned HTTP {response.status}")
                return await response.json()
        except (ClientError, TimeoutError, ValueError) as exc:
            raise EngineError(f"{self.name} {path} failed: {exc}") from exc

    async def models(self) -> list[dict[str, Any]]:
        """Return the engine's OpenAI model objects."""
        body = await self._get_json("/v1/models")
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list):
            raise EngineError(f"{self.name} /v1/models has no data list")
        return [model for model in data if isinstance(model, dict) and "id" in model]

    async def loaded(self) -> bool:
        """Report whether any of the engine's models holds GPU memory."""
        raise NotImplementedError

    async def request_unload(self) -> None:
        """Ask the engine to release its models without waiting."""
        raise NotImplementedError

    async def unload(self, timeout: float | None = None) -> None:
        """Release the engine's models and wait until the GPU memory is free.

        An engine that cannot be reached holds no GPU memory (a stopped or
        crashed container frees it), so it counts as unloaded.

        Parameters
        ----------
        timeout : float or None
            Seconds to wait for the engine to unload; ``UNLOAD_TIMEOUT`` when None.

        Raises
        ------
        EngineError
            If the engine still reports a loaded model after ``timeout`` seconds.
        """
        timeout = UNLOAD_TIMEOUT if timeout is None else timeout
        try:
            holding = await self.loaded()
        except EngineError as exc:
            log.warning("treating %s as unloaded: %s", self.name, exc)
            return
        deadline = time.monotonic() + timeout
        while holding:
            if time.monotonic() > deadline:
                raise EngineError(f"{self.name} did not unload within {timeout:.0f} s")
            await self.request_unload()
            await asyncio.sleep(POLL_INTERVAL)
            holding = await self.loaded()


class LlamaEngine(Engine):
    """llama-server in router mode, which loads and unloads models by name."""

    async def _loaded_ids(self) -> list[str]:
        """Return ids of models the router is loading or has loaded."""
        loaded = []
        for model in await self.models():
            status = model.get("status")
            value = status.get("value") if isinstance(status, dict) else status
            if value not in (None, "unloaded"):
                loaded.append(model["id"])
        return loaded

    async def loaded(self) -> bool:
        """Report whether the router holds any model."""
        return bool(await self._loaded_ids())

    async def request_unload(self) -> None:
        """Ask the router to unload every model it holds."""
        for model_id in await self._loaded_ids():
            try:
                async with self.session.post(
                    self.url + "/models/unload", json={"model": model_id}
                ) as response:
                    await response.read()
            except (ClientError, TimeoutError) as exc:
                raise EngineError(f"llama unload of {model_id} failed: {exc}") from exc


class StrataEngine(Engine):
    """Strata's server, which serves one model and unloads it on request."""

    dashboard: ClassVar[bool] = True

    async def loaded(self) -> bool:
        """Report whether the engine process is running."""
        body = await self._get_json("/health")
        return bool(isinstance(body, dict) and body.get("loaded"))

    async def request_unload(self) -> None:
        """Ask Strata to unload; a busy engine answers 409 and is retried.

        Strata refuses control requests that are not JSON, so the request
        carries an empty JSON body.
        """
        try:
            async with self.session.post(self.url + "/unload", json={}) as response:
                await response.read()
        except (ClientError, TimeoutError) as exc:
            raise EngineError(f"{self.name} unload failed: {exc}") from exc


class PyroclastEngine(StrataEngine):
    """Pyroclast behind its supervisor, serving OpenAI text and vision endpoints."""

    paths: ClassVar[tuple[str, ...]] = OPENAI_TEXT_PATHS
    dashboard: ClassVar[bool] = False


class RadianceEngine(Engine):
    """Radiance Omni in fleet mode, loading models on demand and unloading via /admin."""

    async def _fleet_models(self) -> list[dict[str, Any]]:
        """Return model state rows from ``GET /admin/fleet``."""
        body = await self._get_json("/admin/fleet")
        models = body.get("models") if isinstance(body, dict) else None
        if not isinstance(models, list):
            raise EngineError(f"{self.name} /admin/fleet has no models list")
        return [model for model in models if isinstance(model, dict) and "id" in model]

    async def _loaded_ids(self) -> list[str]:
        """Return ids of fleet models that are resident, parked, or loading."""
        return [
            str(model["id"])
            for model in await self._fleet_models()
            if model.get("state") not in (None, "cold", "unloaded", "failed")
        ]

    async def models(self) -> list[dict[str, Any]]:
        """Return OpenAI model objects enriched with fleet load state when available."""
        listed = await super().models()
        try:
            states = {str(m["id"]): str(m.get("state", "cold")) for m in await self._fleet_models()}
        except EngineError:
            return listed
        enriched = []
        for model in listed:
            state = states.get(str(model["id"]))
            if state is not None and "status" not in model:
                if state == "resident":
                    mapped = "loaded"
                elif state == "cold":
                    mapped = "unloaded"
                else:
                    mapped = state
                enriched.append({**model, "status": {"value": mapped}})
            else:
                enriched.append(model)
        return enriched

    async def loaded(self) -> bool:
        """Report whether any fleet model occupies GPU memory."""
        return bool(await self._loaded_ids())

    async def request_unload(self) -> None:
        """Ask Radiance to unload every resident, parked, or loading model."""
        for model_id in await self._loaded_ids():
            try:
                async with self.session.post(
                    self.url + f"/admin/models/{model_id}/unload",
                    json={},
                    headers=self._auth_headers(),
                ) as response:
                    await response.read()
            except (ClientError, TimeoutError) as exc:
                raise EngineError(f"{self.name} unload of {model_id} failed: {exc}") from exc


@dataclass
class ImageEngine(StrataEngine):
    """stable-diffusion.cpp's sd-server, which generates images from one model.

    The image's supervisor runs sd-server on demand and offers Strata's
    ``/health`` and ``/unload``, so the engine unloads like Strata. sd-server
    lists a fixed model id and ignores the requested one, so the gateway
    publishes ``model_id`` in its place. Its models stay out of ``/v1/models``,
    which chat clients read as a list of chat models.
    """

    paths: ClassVar[tuple[str, ...]] = IMAGE_PATHS
    listed: ClassVar[bool] = False
    dashboard: ClassVar[bool] = False

    model_id: str

    async def models(self) -> list[dict[str, Any]]:
        """Return the configured model once sd-server answers its model listing."""
        await self._get_json("/v1/models")
        return [{"id": self.model_id, "object": "model"}]


class SpeechEngine(StrataEngine):
    """Breeze TTS 2 behind its supervisor, which starts it for generation and stops it on unload.

    The supervisor stays up while another engine holds the GPU, so its voice
    library and saved audio remain reachable; only its generation path needs
    the GPU. It lists a fixed model id, kept out of ``/v1/models`` like the image
    models, since chat clients read that list as chat models.
    """

    paths: ClassVar[tuple[str, ...]] = ()
    listed: ClassVar[bool] = False
    dashboard: ClassVar[bool] = False

    async def models(self) -> list[dict[str, Any]]:
        """Return the speech model once the supervisor answers its model listing."""
        await self._get_json("/v1/models")
        return [{"id": SPEECH_MODEL, "object": "model"}]


@dataclass
class Arbiter:
    """Coordinate GPU access across engines using per-engine GPU assignments.

    Engines whose GPU assignments are disjoint run concurrently without
    unloading each other. When a request targets an engine whose GPUs overlap
    with another engine, new requests to the conflicting engine wait until
    in-flight work drains, then conflicting engines are unloaded before the
    requested engine proceeds.

    Parameters
    ----------
    engines : list[Engine]
        Every engine managed by the gateway.
    """

    engines: list[Engine]
    active_engines: set[str] = field(default_factory=set)
    recent: list[str] = field(default_factory=list)
    inflight: dict[str, int] = field(default_factory=dict)
    waiting: dict[str, int] = field(default_factory=dict)
    _cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    @property
    def active(self) -> str | None:
        """Return the active engine name, comma-joined names when several run, or None."""
        if not self.active_engines:
            return None
        if len(self.active_engines) == 1:
            return next(iter(self.active_engines))
        return ",".join(sorted(self.active_engines))

    def _conflicting(self, engine: Engine) -> list[Engine]:
        """Return other engines whose GPU assignments overlap with ``engine``."""
        return [
            other
            for other in self.engines
            if other is not engine and bool(other.gpus & engine.gpus)
        ]

    def _may_enter(self, engine: Engine) -> bool:
        """Report whether a request for ``engine`` may start now."""
        conflicting = self._conflicting(engine)
        if any(self.inflight.get(other.name, 0) for other in conflicting):
            return False
        if self.inflight.get(engine.name, 0) and any(
            self.waiting.get(other.name, 0) for other in conflicting
        ):
            return False
        return True

    async def acquire(self, engine: Engine) -> None:
        """Wait for ``engine``'s GPUs and unload any conflicting engines.

        Raises
        ------
        EngineError
            If a conflicting engine fails to unload; its GPUs are left unassigned.
        """
        async with self._cond:
            self.waiting[engine.name] = self.waiting.get(engine.name, 0) + 1
            try:
                await self._cond.wait_for(lambda: self._may_enter(engine))
            finally:
                # Wake requests this one was holding back, including when it was cancelled
                self.waiting[engine.name] -= 1
                self._cond.notify_all()

            # Swap conflicting engines while holding the lock so no request starts mid-swap
            if engine.name not in self.active_engines:
                for other in self._conflicting(engine):
                    self.active_engines.discard(other.name)
                    log.info("unloading %s before %s", other.name, engine.name)
                    await other.unload()
                self.active_engines.add(engine.name)

                # Track the order engines used GPUs, most recent last
                if engine.name in self.recent:
                    self.recent.remove(engine.name)
                self.recent.append(engine.name)
            self.inflight[engine.name] = self.inflight.get(engine.name, 0) + 1

    async def release(self, engine: Engine | None = None) -> None:
        """Finish one request for ``engine`` and wake waiting requests."""
        async with self._cond:
            if engine is not None:
                self.inflight[engine.name] = max(0, self.inflight.get(engine.name, 0) - 1)
            else:
                for name, count in self.inflight.items():
                    if count > 0:
                        self.inflight[name] = count - 1
                        break
            self._cond.notify_all()


@dataclass
class Gateway:
    """Hold engines, the model-to-engine map, and the GPU arbiter.

    Parameters
    ----------
    engines : list[Engine]
        Engines in priority order for listing.
    """

    engines: list[Engine]
    arbiter: Arbiter = field(init=False)
    _owners: dict[str, Engine] = field(default_factory=dict)
    _listed: list[dict[str, Any]] = field(default_factory=list)
    _known: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _refreshed: float = float("-inf")

    def __post_init__(self) -> None:
        """Create the arbiter over this gateway's engines."""
        self.arbiter = Arbiter(self.engines)

    async def refresh(self) -> list[dict[str, Any]]:
        """Rebuild the merged model list from each engine's latest listing.

        An engine that lists no models or cannot be reached keeps its last
        non-empty listing, since Strata lists nothing while it loads a model
        and an engine restart briefly refuses connections. An engine that has
        never listed a model is left out.

        Raises
        ------
        EngineError
            If two engines publish the same model id.
        """
        owners: dict[str, Engine] = {}
        listed: list[dict[str, Any]] = []
        for engine in self.engines:
            try:
                models = await engine.models()
            except EngineError as exc:
                log.warning("%s did not list its models: %s", engine.name, exc)
                models = []

            # Fall back to the engine's last non-empty listing
            if models:
                self._known[engine.name] = models
            models = self._known.get(engine.name, [])
            for model in models:
                if model["id"] in owners:
                    raise EngineError(
                        f"model id {model['id']!r} is served by both "
                        f"{owners[model['id']].name} and {engine.name}"
                    )
                owners[model["id"]] = engine
                if engine.listed:
                    listed.append({**model, "owned_by": engine.name})
        self._owners, self._listed, self._refreshed = owners, listed, time.monotonic()
        return listed

    async def owner(self, model_id: str) -> Engine | None:
        """Return the engine serving ``model_id``, refreshing a stale or missing entry."""
        stale = time.monotonic() - self._refreshed > MODEL_LIST_TTL
        if stale or model_id not in self._owners:
            await self.refresh()
        return self._owners.get(model_id)


async def handle_health(request: web.Request) -> web.Response:
    """Report gateway liveness and each engine's reachability and load state."""
    gateway: Gateway = request.app["gateway"]
    engines: dict[str, str] = {}
    for engine in gateway.engines:
        try:
            engines[engine.name] = "loaded" if await engine.loaded() else "idle"
        except EngineError:
            engines[engine.name] = "offline"
    return web.json_response(
        {
            "status": "ok",
            "active": gateway.arbiter.active,
            "active_engines": sorted(gateway.arbiter.active_engines),
            "engines": engines,
        }
    )


async def handle_models(request: web.Request) -> web.Response:
    """Serve the merged list of text models."""
    gateway: Gateway = request.app["gateway"]
    try:
        listed = await gateway.refresh()
    except EngineError as exc:
        return api_error(500, str(exc), "server_error")
    return web.json_response({"object": "list", "data": listed})


async def _forward(
    request: web.Request, engine: Engine, body: bytes, path: str | None = None
) -> web.StreamResponse:
    """Stream one request to ``engine`` and its response back to the client.

    A failure before the engine answers becomes a 502; a failure mid-stream
    ends the response early, since its status line is already sent.

    Parameters
    ----------
    request : web.Request
        Client request whose method and headers are forwarded.
    engine : Engine
        Engine that receives the request.
    body : bytes
        Request body, forwarded unchanged.
    path : str or None, optional
        Engine path and query to request; the client's own path when None (the
        default).
    """
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP
        and not (engine.auth_token and k.lower() in ("authorization", "x-api-key"))
    }
    headers.update(engine._auth_headers())
    response: web.StreamResponse | None = None
    try:
        async with engine.session.request(
            request.method,
            engine.url + (path if path is not None else request.rel_url.path_qs),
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
            return api_error(502, f"{engine.name} request failed: {exc}", "server_error")
        log.warning("%s stream ended early: %s", engine.name, exc)
        return response
    await response.write_eof()
    return response


def _requested_model(body: bytes, content_type: str) -> object:
    """Return the ``model`` field of a JSON or multipart form request body.

    Image edits arrive as multipart form data with the reference images as file
    parts; every other request is JSON.

    Parameters
    ----------
    body : bytes
        Raw request body, forwarded to the engine unchanged.
    content_type : str
        The request's full Content-Type header, including any boundary.

    Returns
    -------
    object
        The model field's value, or None when the body has no model field.

    Raises
    ------
    ValueError
        If the body is neither JSON nor multipart form data.
    """
    if not content_type.lower().startswith("multipart/form-data"):
        payload = json.loads(body)
        return payload.get("model") if isinstance(payload, dict) else None

    # Parse the form as a MIME message whose header is the request's Content-Type
    message = BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
    )
    if not message.is_multipart():
        raise ValueError("multipart body has no parts")
    for part in message.iter_parts():
        if part.get_param("name", header="content-disposition") == "model":
            payload = part.get_payload(decode=True)
            return payload.decode() if isinstance(payload, bytes) else None
    return None


async def handle_inference(request: web.Request) -> web.StreamResponse:
    """Route a model request to its engine after claiming the GPU for it."""
    gateway: Gateway = request.app["gateway"]
    body = await request.read()
    try:
        model_id = _requested_model(body, request.headers.get("Content-Type", ""))
    except ValueError:
        return api_error(400, "request body must be JSON or multipart form data")
    if not isinstance(model_id, str):
        return api_error(400, "request body has no model")

    try:
        engine = await gateway.owner(model_id)
    except EngineError as exc:
        return api_error(500, str(exc), "server_error")
    if engine is None:
        return api_error(404, f"model {model_id!r} is not served by any engine")
    if request.path not in engine.paths:
        return api_error(400, f"model {model_id!r} does not serve {request.path}")

    try:
        await gateway.arbiter.acquire(engine)
    except EngineError as exc:
        return api_error(503, f"cannot free the GPU for {model_id}: {exc}", "server_error")
    try:
        return await _forward(request, engine, body)
    finally:
        await gateway.arbiter.release(engine)


async def preload(gateway: Gateway, model_id: str) -> None:
    """Load a text model onto the GPU so the first request skips the load.

    Waits up to ``PRELOAD_TIMEOUT`` seconds for an engine to list the model,
    then sends it a one-token chat request through the arbiter. A request that
    claims the GPU first wins, and the preload is skipped. Failures are logged,
    never raised, since the gateway serves requests either way.

    Parameters
    ----------
    gateway : Gateway
        Gateway whose engines and arbiter serve the model.
    model_id : str
        Id of the text model to load.
    """
    # Wait for the owning engine to start and list the model
    deadline = time.monotonic() + PRELOAD_TIMEOUT
    while True:
        try:
            engine = await gateway.owner(model_id)
        except EngineError as exc:
            log.warning("preload of %s cannot list models: %s", model_id, exc)
            engine = None
        if engine is not None:
            break
        if time.monotonic() > deadline:
            log.warning("preload skipped: no engine listed %s", model_id)
            return
        await asyncio.sleep(PRELOAD_RETRY)

    if "/v1/chat/completions" not in engine.paths:
        log.warning("preload skipped: %s is not a text model", model_id)
        return

    # Leave the GPU to any request that arrived while engines were starting
    arbiter = gateway.arbiter
    if arbiter.active_engines or any(arbiter.inflight.values()) or any(arbiter.waiting.values()):
        log.info("preload of %s skipped: a request claimed the GPU first", model_id)
        return
    try:
        await arbiter.acquire(engine)
    except EngineError as exc:
        log.warning("preload of %s cannot free the GPU: %s", model_id, exc)
        return

    # Generate one token, which loads the model's weights
    body = {"model": model_id, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}
    log.info("preloading %s on %s", model_id, engine.name)
    started = time.monotonic()
    try:
        async with engine.session.post(
            engine.url + "/v1/chat/completions", json=body, headers=engine._auth_headers()
        ) as response:
            await response.read()
        if response.status == 200:
            log.info("preloaded %s in %.0f s", model_id, time.monotonic() - started)
        else:
            log.warning("preload of %s returned HTTP %d", model_id, response.status)
    except (ClientError, TimeoutError) as exc:
        log.warning("preload of %s failed: %s", model_id, exc)
    finally:
        await arbiter.release(engine)


async def handle_dashboard(request: web.Request) -> web.StreamResponse:
    """Serve Strata's web dashboard, read-only, from the Strata engine that last held the GPU.

    Each Strata engine runs its own dashboard for its own model, so ``/strata/``
    follows the live one, or the most recently used one while an image or llama
    model holds the GPU. Only reads pass: the dashboard's chat would bypass the
    GPU arbiter and its settings form would change the engine. The start page
    opens on the Monitor tab and hides Chat.
    """
    gateway: Gateway = request.app["gateway"]
    engines = {engine.name: engine for engine in gateway.engines if engine.dashboard}
    if not engines:
        return api_error(404, "no Strata engine is configured")

    # Redirect to the trailing slash, which the dashboard's relative paths need
    if request.path == "/strata":
        raise web.HTTPPermanentRedirect("/strata/")
    if request.method not in ("GET", "HEAD"):
        return api_error(405, "the Strata dashboard is read-only through the gateway")

    recent = [name for name in reversed(gateway.arbiter.recent) if name in engines]
    engine = engines[recent[0] if recent else next(iter(engines))]
    path = "/" + request.match_info["tail"]
    if path == "/" and request.method == "GET":
        return await _dashboard_page(engine)
    if request.query_string:
        path += "?" + request.query_string
    return await _forward(request, engine, b"", path)


async def _dashboard_page(engine: Engine) -> web.Response:
    """Return the dashboard's start page, opening on Monitor with the blocked Chat tab hidden."""
    try:
        async with engine.session.get(engine.url + "/") as upstream:
            page = await upstream.read()
            status, content_type = upstream.status, upstream.content_type
    except (ClientError, TimeoutError) as exc:
        return api_error(502, f"{engine.name} dashboard request failed: {exc}", "server_error")
    if status == 200 and content_type == "text/html":
        page = page.replace(b"<head>", DASHBOARD_HEAD, 1)
    return web.Response(body=page, status=status, content_type=content_type, charset="utf-8")


async def handle_speech(request: web.Request) -> web.StreamResponse:
    """Serve the Breeze Studio, claiming the GPU only for a generation request.

    Everything under ``/breeze/`` is relayed to the speech supervisor with the
    prefix removed. The Studio page, the voice library, saved audio, and status
    read from the supervisor's own storage, so they pass through while another
    engine holds the GPU. ``POST /breeze/api/generate`` and starting a narration job
    load Breeze, so they wait for the GPU like a model request. A job keeps running
    after the start request ends, so the GPU lease covers only the start.
    """
    gateway: Gateway = request.app["gateway"]
    engine = next((e for e in gateway.engines if isinstance(e, SpeechEngine)), None)
    if engine is None:
        return api_error(404, "no speech engine is configured")

    # Redirect to the trailing slash, which the Studio's relative paths need
    if request.path == "/breeze":
        raise web.HTTPPermanentRedirect("/breeze/")
    # Reach only the Studio page and its API; the supervisor's health and unload stay internal
    tail = request.match_info.get("tail", "")
    if tail and not tail.startswith("api/"):
        return api_error(404, f"no Breeze Studio page at /breeze/{tail}")
    path = "/" + tail
    if request.query_string:
        path += "?" + request.query_string
    body = await request.read()
    route = path.partition("?")[0]
    loads_breeze = route == SPEECH_GENERATE_PATH or SPEECH_JOB_START.fullmatch(route)
    if request.method != "POST" or not loads_breeze:
        return await _forward(request, engine, body, path)

    # Refuse before claiming the GPU, so a cross-site form post cannot unload the loaded model
    if STUDIO_HEADER not in request.headers:
        return api_error(403, f"generation requests need the {STUDIO_HEADER} header")
    try:
        await gateway.arbiter.acquire(engine)
    except EngineError as exc:
        return api_error(503, f"cannot free the GPU for {SPEECH_MODEL}: {exc}", "server_error")
    try:
        return await _forward(request, engine, body, path)
    finally:
        await gateway.arbiter.release(engine)


def build_app(engines: list[Engine], preload_model: str = "") -> web.Application:
    """Create the gateway application around ``engines``.

    Parameters
    ----------
    engines : list[Engine]
        Engines in priority order for listing.
    preload_model : str, optional
        Text model to load in the background at startup; empty (the default)
        loads nothing until the first request.
    """
    app = web.Application(client_max_size=64 * 1024**2)
    app["gateway"] = Gateway(engines)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    for path in (*TEXT_PATHS, *IMAGE_PATHS):
        app.router.add_post(path, handle_inference)
    app.router.add_route("*", "/strata", handle_dashboard)
    app.router.add_route("*", "/strata/{tail:.*}", handle_dashboard)
    app.router.add_route("*", "/breeze", handle_speech)
    app.router.add_route("*", "/breeze/{tail:.*}", handle_speech)

    # Run the preload beside request handling and stop it on shutdown
    if preload_model:

        async def preload_context(app: web.Application) -> AsyncIterator[None]:
            task = asyncio.create_task(preload(app["gateway"], preload_model))
            yield
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        app.cleanup_ctx.append(preload_context)
    return app


ENGINE_TYPES: dict[str, type[Engine]] = {
    "llama": LlamaEngine,
    "radiance": RadianceEngine,
    "pyroclast": PyroclastEngine,
    "strata": StrataEngine,
    "image": ImageEngine,
    "speech": SpeechEngine,
}


def _pairs(spec: str) -> list[tuple[str, str]]:
    """Split comma-separated ``name=value`` entries, raising ValueError on a malformed one."""
    pairs = []
    for entry in filter(None, (part.strip() for part in spec.split(","))):
        name, sep, value = entry.partition("=")
        if not sep or not value:
            raise ValueError(f"engine entry {entry!r} is not name=value")
        pairs.append((name, value))
    return pairs


def parse_engines(
    spec: str,
    session: ClientSession,
    image_models: str = "",
    engine_gpus: str = "",
    engine_tokens: str = "",
) -> list[Engine]:
    """Build engines from ``name=url`` pairs separated by commas.

    The engine type is the name up to its first hyphen, so ``strata`` and
    ``strata-swift`` are Strata engines with distinct containers.

    Parameters
    ----------
    spec : str
        ``LOKI_ENGINES``: each engine's name and base URL.
    session : ClientSession
        Shared client session for engine requests.
    image_models : str, optional
        ``LOKI_IMAGE_MODELS``: each image engine's name and published model id.
        Empty by default.
    engine_gpus : str, optional
        ``LOKI_ENGINE_GPUS``: each engine's name and ``+``-separated GPU ids
        (for example ``radiance=0+1,pyroclast-nemochonk=0,image-qwen=1``).
        Engines omitted default to ``{"0"}``.
    engine_tokens : str, optional
        ``LOKI_ENGINE_TOKENS``: each engine's name and internal bearer token.
        Empty by default.

    Raises
    ------
    ValueError
        If an entry is malformed, repeats a name, names an unknown engine type,
        or auxiliary maps reference unknown engines.

    Examples
    --------
    >>> async def demo():
    ...     async with ClientSession() as session:
    ...         return [e.name for e in parse_engines("llama=http://llama:8080", session)]
    >>> asyncio.run(demo())
    ['llama']
    """
    models = dict(_pairs(image_models))
    gpu_map = dict(_pairs(engine_gpus))
    token_map = dict(_pairs(engine_tokens))
    engines: list[Engine] = []
    for name, url in _pairs(spec):
        kind = name.partition("-")[0]
        if kind not in ENGINE_TYPES:
            expected = ", ".join(ENGINE_TYPES)
            raise ValueError(
                f"unknown engine type {kind!r} in {name!r}; expected one of {expected}"
            )
        if any(engine.name == name for engine in engines):
            raise ValueError(f"engine {name!r} is listed twice")

        raw_gpus = gpu_map.pop(name, "0")
        gpus = frozenset(part.strip() for part in raw_gpus.split("+") if part.strip())
        if not gpus:
            raise ValueError(f"engine {name!r} has an empty GPU list in LOKI_ENGINE_GPUS")
        token = token_map.pop(name, "")

        # Pass the configured model id to image engines
        if kind == "image":
            if name not in models:
                raise ValueError(f"image engine {name!r} has no model id in LOKI_IMAGE_MODELS")
            engines.append(
                ImageEngine(
                    name, url.rstrip("/"), session, models.pop(name), gpus=gpus, auth_token=token
                )
            )
        else:
            engines.append(
                ENGINE_TYPES[kind](name, url.rstrip("/"), session, gpus=gpus, auth_token=token)
            )
    if not engines:
        raise ValueError("no engines configured")
    if models:
        raise ValueError(f"LOKI_IMAGE_MODELS names unknown engines: {', '.join(models)}")
    if gpu_map:
        raise ValueError(f"LOKI_ENGINE_GPUS names unknown engines: {', '.join(gpu_map)}")
    if token_map:
        raise ValueError(f"LOKI_ENGINE_TOKENS names unknown engines: {', '.join(token_map)}")
    return engines


def main() -> None:
    """Serve the gateway on port 8080 with engines from ``LOKI_ENGINES``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    spec = os.environ.get("LOKI_ENGINES", "")
    image_models = os.environ.get("LOKI_IMAGE_MODELS", "")
    engine_gpus = os.environ.get("LOKI_ENGINE_GPUS", "")
    engine_tokens = os.environ.get("LOKI_ENGINE_TOKENS", "")
    preload_model = os.environ.get("LOKI_PRELOAD", "")

    async def factory() -> web.Application:
        session = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10))
        app = build_app(
            parse_engines(spec, session, image_models, engine_gpus, engine_tokens),
            preload_model,
        )

        async def close_session(_: web.Application) -> None:
            await session.close()

        app.on_cleanup.append(close_session)
        return app

    web.run_app(factory(), host="0.0.0.0", port=8080)  # noqa: S104 (compose network only)


__all__ = ["Arbiter", "Engine", "Gateway", "build_app", "main", "parse_engines", "preload"]

if __name__ == "__main__":
    main()
