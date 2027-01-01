"""Tests for gateway/gateway.py: routing requests and swapping engines on one GPU."""

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest
from aiohttp import ClientSession, FormData, web

import gateway as gw


@dataclass
class FakeEngine:
    """In-memory stand-in for an engine's HTTP API, recording every call."""

    models: list[str]
    loaded: set[str] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)
    bodies: list[Any] = field(default_factory=list)
    stick: bool = False
    gate: asyncio.Event | None = None

    def app(self) -> web.Application:
        """Build the aiohttp app serving both engines' endpoints."""
        app = web.Application()
        app.router.add_get("/v1/models", self.list_models)
        app.router.add_get("/health", self.health)
        app.router.add_post("/models/unload", self.unload_llama)
        app.router.add_post("/unload", self.unload_strata)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/images/generations", self.generate)
        app.router.add_post("/v1/images/edits", self.edit)
        app.router.add_post("/api/generate", self.speak)
        app.router.add_get("/api/voices", self.voices)
        app.router.add_post("/api/jobs", self.create_job)
        app.router.add_post("/api/jobs/{job_id}/start", self.start_job)
        app.router.add_post("/api/jobs/{job_id}/stop", self.stop_job)
        app.router.add_get("/metrics", self.metrics)
        app.router.add_get("/", self.page)
        return app

    async def page(self, _: web.Request) -> web.Response:
        """Serve a dashboard start page naming this engine's first model."""
        body = f"<!doctype html><html><head><title>{self.models[0]}</title></head></html>"
        return web.Response(text=body, content_type="text/html")

    async def metrics(self, request: web.Request) -> web.Response:
        """Answer a dashboard read with this engine's models, recording the query."""
        self.calls.append(f"metrics:{request.query_string}")
        return web.json_response({"models": self.models})

    async def list_models(self, _: web.Request) -> web.Response:
        """List models with llama-server style status objects."""
        data = [
            {"id": m, "status": {"value": "loaded" if m in self.loaded else "unloaded"}}
            for m in self.models
        ]
        return web.json_response({"object": "list", "data": data})

    async def health(self, _: web.Request) -> web.Response:
        """Report Strata-style load state."""
        return web.json_response({"status": "ok", "loaded": bool(self.loaded)})

    async def unload_llama(self, request: web.Request) -> web.Response:
        """Unload one model by name."""
        model = (await request.json())["model"]
        self.calls.append(f"unload:{model}")
        if not self.stick:
            self.loaded.discard(model)
        return web.json_response({"success": True})

    async def unload_strata(self, request: web.Request) -> web.Response:
        """Unload the single model, refusing a request that is not JSON as Strata does."""
        if request.content_type != "application/json":
            return web.json_response({"error": {"message": "send application/json"}}, status=415)
        self.calls.append("unload")
        if not self.stick:
            self.loaded.clear()
        return web.json_response({"status": "unloaded"})

    async def chat(self, request: web.Request) -> web.StreamResponse:
        """Load the requested model and stream two chunks, optionally pausing on a gate."""
        body = await request.json()
        self.bodies.append(body)
        self.calls.append(f"chat:{body['model']}")
        self.loaded.add(body["model"])
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b"data: one\n\n")
        if self.gate is not None:
            await self.gate.wait()
        await response.write(b"data: two\n\n")
        await response.write_eof()
        return response

    async def generate(self, request: web.Request) -> web.Response:
        """Start the model like the image supervisor and return one sd-server style image."""
        body = await request.json()
        self.bodies.append(body)
        self.calls.append(f"generate:{body['model']}")
        self.loaded.add(body["model"])
        return web.json_response({"created": 0, "data": [{"b64_json": "aW1n"}]})

    async def speak(self, request: web.Request) -> web.Response:
        """Start the model like the speech supervisor and return a few bytes of PCM."""
        form = await request.post()
        self.bodies.append({"text": form["text"]})
        self.calls.append("speak")
        self.loaded.add(self.models[0])
        return web.Response(body=b"\x01\x00" * 8, content_type="audio/pcm")

    async def voices(self, _: web.Request) -> web.Response:
        """List saved voices from the supervisor's own storage, without loading the model."""
        self.calls.append("voices")
        return web.json_response({"voices": []})

    async def create_job(self, _: web.Request) -> web.Response:
        """Save a narration job from the supervisor's own storage, without loading the model."""
        self.calls.append("create_job")
        return web.json_response({"id": "0" * 32}, status=201)

    async def start_job(self, _: web.Request) -> web.Response:
        """Start a narration job, which loads the model like a generation."""
        self.calls.append("start_job")
        self.loaded.add(self.models[0])
        return web.json_response({"state": "running"}, status=202)

    async def stop_job(self, _: web.Request) -> web.Response:
        """Stop a narration job without loading the model."""
        self.calls.append("stop_job")
        return web.json_response({"state": "paused"})

    async def edit(self, request: web.Request) -> web.Response:
        """Read an sd-server style multipart edit and record its fields and uploaded images."""
        form = await request.post()
        images = [field.file.read() for field in form.getall("image[]", [])]
        self.bodies.append({"model": form["model"], "prompt": form["prompt"], "images": images})
        self.calls.append(f"edit:{form['model']}")
        self.loaded.add(str(form["model"]))
        return web.json_response({"created": 0, "data": [{"b64_json": "ZWRpdA=="}]})


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    """Poll unload progress quickly so swaps finish in milliseconds."""
    monkeypatch.setattr(gw, "POLL_INTERVAL", 0.01)


@pytest.fixture
def llama():
    """Fake llama-server router with two models."""
    return FakeEngine(["qwen", "gemma"])


@pytest.fixture
def strata():
    """Fake Strata server with one model."""
    return FakeEngine(["flash"])


@pytest.fixture
async def make_client(aiohttp_client, aiohttp_server):
    """Return a factory that starts a gateway over ``name=FakeEngine-or-url`` pairs.

    An image engine publishes its fake's first model as its model id.
    """
    session = ClientSession()

    async def make(**engines: FakeEngine | str):
        parts, image_models = [], []
        for name, engine in engines.items():
            if isinstance(engine, FakeEngine):
                if name.startswith("image"):
                    image_models.append(f"{name}={engine.models[0]}")
                engine = (await aiohttp_server(engine.app())).make_url("")
            parts.append(f"{name}={engine}")
        built = gw.parse_engines(",".join(parts), session, ",".join(image_models))
        return await aiohttp_client(gw.build_app(built))

    yield make
    await session.close()


@pytest.fixture
async def client(make_client, llama, strata):
    """Gateway client routed to the fake llama and Strata engines."""
    return await make_client(llama=llama, strata=strata)


def _chat(model: str) -> dict:
    """Build a minimal streaming chat request body."""
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": True}


def _generate(model: str) -> dict:
    """Build a minimal image generation request body."""
    return {"model": model, "prompt": "a fox", "size": "512x512"}


def _edit(model: str | None, images: list[bytes]) -> FormData:
    """Build an OpenAI-style multipart image edit request, as Open WebUI sends it."""
    form = FormData()
    if model is not None:
        form.add_field("model", model)
    form.add_field("prompt", "make it night")
    form.add_field("size", "1920x1280")
    for index, image in enumerate(images):
        form.add_field("image[]", image, filename=f"ref{index}.png", content_type="image/png")
    return form


async def _complete(client, model: str) -> bytes:
    """Send one chat request through the gateway and read the whole stream."""
    response = await client.post("/v1/chat/completions", json=_chat(model))
    return await response.read()


async def test_models_merges_engines_with_owner(client):
    """/v1/models lists every engine's models tagged with the engine name."""
    body = await (await client.get("/v1/models")).json()

    assert [(m["id"], m["owned_by"]) for m in body["data"]] == [
        ("qwen", "llama"),
        ("gemma", "llama"),
        ("flash", "strata"),
    ]


async def test_chat_streams_from_owning_engine(client, llama, strata):
    """A request reaches only its model's engine with an unchanged body, and streams back."""
    response = await client.post("/v1/chat/completions", json=_chat("qwen"))

    assert response.status == 200
    assert response.headers["Content-Type"] == "text/event-stream"
    assert await response.read() == b"data: one\n\ndata: two\n\n"
    assert llama.bodies == [_chat("qwen")]
    assert strata.bodies == []


async def test_switching_engines_unloads_the_other_first(client, llama, strata):
    """Moving between engines unloads the previous engine before the next one sees the request."""
    for model in ("qwen", "flash", "gemma"):
        await _complete(client, model)

    assert llama.calls == ["chat:qwen", "unload:qwen", "chat:gemma"]
    assert strata.calls == ["chat:flash", "unload"]


async def test_two_strata_engines_swap_like_any_other(make_client, strata):
    """A hyphenated name is a second engine of the prefix's type with its own GPU turn."""
    swift = FakeEngine(["swift"])
    client = await make_client(**{"strata": strata, "strata-swift": swift})

    await _complete(client, "flash")
    await _complete(client, "swift")

    assert strata.calls == ["chat:flash", "unload"]
    assert swift.calls == ["chat:swift"]
    assert (await (await client.get("/health")).json())["active"] == "strata-swift"


async def test_same_engine_requests_do_not_unload(client, llama):
    """Consecutive requests to one engine leave model swaps to that engine's router."""
    for model in ("qwen", "gemma", "qwen"):
        await _complete(client, model)

    assert llama.calls == ["chat:qwen", "chat:gemma", "chat:qwen"]


async def test_other_engine_waits_for_in_flight_stream(client, llama, strata):
    """A request for another engine waits until the current stream ends, then swaps."""
    llama.gate = asyncio.Event()
    first = await client.post("/v1/chat/completions", json=_chat("qwen"))
    assert await first.content.readuntil(b"\n\n") == b"data: one\n\n"

    second = asyncio.create_task(_complete(client, "flash"))
    await asyncio.sleep(0.1)
    assert strata.calls == []
    assert llama.calls == ["chat:qwen"]

    llama.gate.set()
    await first.read()
    await second
    assert llama.calls == ["chat:qwen", "unload:qwen"]
    assert strata.calls == ["chat:flash"]


async def test_image_engine_serves_generations_but_stays_unlisted(make_client, llama):
    """An image model routes generations and is absent from the chat model list."""
    image = FakeEngine(["qwen-image"])
    client = await make_client(llama=llama, **{"image-qwen": image})

    listing = await (await client.get("/v1/models")).json()
    response = await client.post("/v1/images/generations", json=_generate("qwen-image"))

    assert [m["id"] for m in listing["data"]] == ["qwen", "gemma"]
    assert response.status == 200
    assert (await response.json())["data"] == [{"b64_json": "aW1n"}]
    assert image.bodies == [_generate("qwen-image")]


async def test_image_engine_swaps_with_text_engines(make_client, llama):
    """Generating an image takes the GPU from llama, and the next chat takes it back."""
    image = FakeEngine(["qwen-image"])
    client = await make_client(llama=llama, **{"image-qwen": image})

    await _complete(client, "qwen")
    await client.post("/v1/images/generations", json=_generate("qwen-image"))
    await _complete(client, "gemma")

    assert llama.calls == ["chat:qwen", "unload:qwen", "chat:gemma"]
    assert image.calls == ["generate:qwen-image", "unload"]


@pytest.mark.parametrize(
    ("path", "body", "model"),
    [
        ("/v1/chat/completions", _chat("qwen-image"), "qwen-image"),
        ("/v1/images/generations", _generate("qwen"), "qwen"),
    ],
    ids=["chat-to-image", "image-to-chat"],
)
async def test_wrong_path_for_model_returns_400(make_client, llama, path, body, model):
    """A model requested on a path its engine does not serve fails before any swap."""
    image = FakeEngine(["qwen-image"])
    client = await make_client(llama=llama, **{"image-qwen": image})

    response = await client.post(path, json=body)

    assert response.status == 400
    assert f"model {model!r} does not serve {path}" in (await response.json())["error"]["message"]
    assert llama.calls == image.calls == []


async def test_image_edit_upload_reaches_image_engine(make_client, llama):
    """A multipart edit routes by its model field and arrives with every reference image."""
    image = FakeEngine(["qwen-image"])
    client = await make_client(llama=llama, **{"image-qwen": image})

    response = await client.post("/v1/images/edits", data=_edit("qwen-image", [b"one", b"two"]))

    assert response.status == 200
    assert (await response.json())["data"] == [{"b64_json": "ZWRpdA=="}]
    assert image.bodies == [
        {"model": "qwen-image", "prompt": "make it night", "images": [b"one", b"two"]}
    ]


@pytest.mark.parametrize(
    ("model", "status", "message"),
    [
        (None, 400, "has no model"),
        ("qwen", 400, "model 'qwen' does not serve /v1/images/edits"),
    ],
    ids=["no-model", "chat-model"],
)
async def test_image_edit_upload_without_image_model_is_rejected(
    make_client, llama, model, status, message
):
    """An edit upload with no model field, or naming a chat model, fails before any swap."""
    image = FakeEngine(["qwen-image"])
    client = await make_client(llama=llama, **{"image-qwen": image})

    response = await client.post("/v1/images/edits", data=_edit(model, [b"one"]))

    assert response.status == status
    assert message in (await response.json())["error"]["message"]
    assert llama.calls == image.calls == []


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        (b"not json", 400, "must be JSON"),
        (b'{"messages": []}', 400, "has no model"),
        (b'{"model": "missing"}', 404, "not served by any engine"),
    ],
    ids=["invalid-json", "no-model", "unknown-model"],
)
async def test_rejects_unroutable_requests(client, body, status, message):
    """Requests without a known model fail with an OpenAI-style error."""
    response = await client.post(
        "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )

    assert response.status == status
    assert message in (await response.json())["error"]["message"]


async def test_unload_timeout_returns_503(client, llama, strata, monkeypatch):
    """An engine that never releases the GPU fails the swap instead of overcommitting VRAM."""
    monkeypatch.setattr(gw, "UNLOAD_TIMEOUT", 0.1)
    llama.loaded.add("qwen")
    llama.stick = True

    response = await client.post("/v1/chat/completions", json=_chat("flash"))

    assert response.status == 503
    assert "did not unload" in (await response.json())["error"]["message"]
    assert strata.calls == []


async def test_offline_engine_is_skipped_and_counts_as_unloaded(make_client, llama):
    """With Strata unreachable, llama models still list and serve."""
    client = await make_client(llama=llama, strata="http://127.0.0.1:9")

    models = await (await client.get("/v1/models")).json()
    chat = await client.post("/v1/chat/completions", json=_chat("qwen"))
    health = await (await client.get("/health")).json()

    assert [m["id"] for m in models["data"]] == ["qwen", "gemma"]
    assert chat.status == 200
    assert health["engines"] == {"llama": "loaded", "strata": "offline"}


def _list_nothing(client, engine: FakeEngine) -> None:
    """Make the fake list no models, as Strata does while it loads one."""
    engine.models = []


def _go_offline(client, engine: FakeEngine) -> None:
    """Point the gateway's strata engine at a closed port, as during a container restart."""
    strata_engine = next(e for e in client.app["gateway"].engines if e.name == "strata")
    strata_engine.url = "http://127.0.0.1:9"


@pytest.mark.parametrize("silence", [_list_nothing, _go_offline], ids=["empty", "unreachable"])
async def test_engine_keeps_its_last_listing_while_silent(make_client, llama, strata, silence):
    """A listed engine that stops listing keeps its models listed and routed to it."""
    client = await make_client(llama=llama, strata=strata)
    await client.get("/v1/models")
    silence(client, strata)

    models = await (await client.get("/v1/models")).json()
    owner = await client.app["gateway"].owner("flash")

    assert [m["id"] for m in models["data"]] == ["qwen", "gemma", "flash"]
    assert owner is not None and owner.name == "strata"


async def test_duplicate_model_id_is_an_error(make_client):
    """Two engines publishing one id fail loudly for listing and routing."""
    client = await make_client(llama=FakeEngine(["same"]), strata=FakeEngine(["same"]))

    listing = await client.get("/v1/models")
    chat = await client.post("/v1/chat/completions", json=_chat("same"))

    for response in (listing, chat):
        assert response.status == 500
        assert "served by both" in (await response.json())["error"]["message"]


async def test_engine_dying_before_response_returns_502(make_client, llama):
    """A model listed by an engine that then goes away yields a 502 for the request."""
    client = await make_client(llama=llama, strata=FakeEngine(["flash"]))
    await client.get("/v1/models")
    strata_engine = next(e for e in client.app["gateway"].engines if e.name == "strata")
    strata_engine.url = "http://127.0.0.1:9"

    response = await client.post("/v1/chat/completions", json=_chat("flash"))

    assert response.status == 502


async def test_health_reports_engine_states(client):
    """/health shows which engines hold models and which engine is active."""
    await _complete(client, "qwen")

    body = await (await client.get("/health")).json()

    assert body == {
        "status": "ok",
        "active": "llama",
        "active_engines": ["llama"],
        "engines": {"llama": "loaded", "strata": "idle"},
    }


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("", "no engines configured"),
        ("llama", "is not name=value"),
        ("vllm=http://x", "unknown engine type 'vllm'"),
        ("vllm-strata=http://x", "unknown engine type 'vllm'"),
        ("strata=http://a,strata=http://b", "listed twice"),
    ],
    ids=["empty", "no-url", "unknown-kind", "unknown-prefix", "duplicate"],
)
async def test_parse_engines_rejects_bad_spec(spec, message):
    """Malformed LOKI_ENGINES values raise ValueError naming the problem."""
    async with ClientSession() as session:
        with pytest.raises(ValueError, match=message):
            gw.parse_engines(spec, session)


@pytest.mark.parametrize(
    ("spec", "image_models", "message"),
    [
        ("image-qwen=http://x", "", "has no model id"),
        ("llama=http://x", "image-qwen=q", "names unknown engines: image-qwen"),
        ("image-qwen=http://x", "image-qwen", "is not name=value"),
    ],
    ids=["missing-id", "extra-id", "malformed-id"],
)
async def test_parse_engines_pairs_image_engines_with_ids(spec, image_models, message):
    """Every image engine needs exactly one LOKI_IMAGE_MODELS entry, and vice versa."""
    async with ClientSession() as session:
        with pytest.raises(ValueError, match=message):
            gw.parse_engines(spec, session, image_models)


@pytest.fixture
async def make_gateway(aiohttp_server):
    """Return a factory that builds a Gateway over ``name=FakeEngine`` pairs."""
    session = ClientSession()

    async def make(**engines: FakeEngine) -> gw.Gateway:
        parts = [
            f"{name}={(await aiohttp_server(e.app())).make_url('')}" for name, e in engines.items()
        ]
        return gw.Gateway(gw.parse_engines(",".join(parts), session))

    yield make
    await session.close()


@pytest.fixture
def fast_preload(monkeypatch):
    """Retry the preload's model lookup quickly and give up after half a second."""
    monkeypatch.setattr(gw, "PRELOAD_RETRY", 0.01)
    monkeypatch.setattr(gw, "PRELOAD_TIMEOUT", 0.5)


async def test_preload_unloads_other_engines_and_generates_one_token(
    make_gateway, llama, strata, fast_preload
):
    """The preload takes the GPU like a request and asks the model for a single token."""
    llama.loaded.add("qwen")
    gateway = await make_gateway(llama=llama, strata=strata)

    await gw.preload(gateway, "flash")

    assert llama.calls == ["unload:qwen"]
    assert strata.calls == ["chat:flash"]
    assert strata.bodies[0]["max_tokens"] == 1
    assert gateway.arbiter.active == "strata"
    assert sum(gateway.arbiter.inflight.values()) == 0


async def test_preload_waits_for_the_engine_to_list_the_model(make_gateway, fast_preload):
    """An engine that is still starting lists nothing, and the preload retries until it does."""
    starting = FakeEngine([])
    gateway = await make_gateway(strata=starting)

    async def finish_starting() -> None:
        await asyncio.sleep(0.05)
        starting.models.append("flash")

    await asyncio.gather(gw.preload(gateway, "flash"), finish_starting())

    assert starting.calls == ["chat:flash"]


async def test_preload_gives_up_on_a_model_no_engine_serves(make_gateway, llama, fast_preload):
    """An unknown model id is logged and skipped once the wait times out."""
    gateway = await make_gateway(llama=llama)

    await gw.preload(gateway, "missing")

    assert llama.calls == []
    assert gateway.arbiter.active is None


async def test_preload_leaves_the_gpu_to_an_earlier_request(make_gateway, llama, strata):
    """A request that claimed the GPU before the preload keeps its model loaded."""
    gateway = await make_gateway(llama=llama, strata=strata)
    gateway.arbiter.active_engines.add("llama")

    await gw.preload(gateway, "flash")

    assert llama.calls == []
    assert strata.calls == []


async def test_preload_skips_image_models(make_gateway, aiohttp_server, fast_preload):
    """Only text models are preloaded, since an image engine needs a prompt to generate."""
    image = FakeEngine(["qwen-image"])
    session = ClientSession()
    url = (await aiohttp_server(image.app())).make_url("")
    gateway = gw.Gateway(gw.parse_engines(f"image-qwen={url}", session, "image-qwen=qwen-image"))

    await gw.preload(gateway, "qwen-image")
    await session.close()

    assert image.calls == []


async def test_app_preloads_its_model_at_startup(
    aiohttp_client, aiohttp_server, strata, fast_preload
):
    """A gateway built with a preload model loads it without any client request."""
    session = ClientSession()
    url = (await aiohttp_server(strata.app())).make_url("")
    app = gw.build_app(gw.parse_engines(f"strata={url}", session), "flash")

    await aiohttp_client(app)
    for _ in range(100):
        if strata.calls:
            break
        await asyncio.sleep(0.01)
    await session.close()

    assert strata.calls == ["chat:flash"]


async def _dashboard_models(client, path: str = "/strata/metrics") -> list[str]:
    """Read the dashboard's metrics through the gateway and return the answering engine's models."""
    response = await client.get(path)
    assert response.status == 200
    return (await response.json())["models"]


async def test_dashboard_follows_the_strata_engine_holding_the_gpu(make_client, llama, strata):
    """/strata/ reaches the live Strata engine, passing the path and query through."""
    swift = FakeEngine(["swift"])
    client = await make_client(llama=llama, strata=strata, **{"strata-swift": swift})

    await _complete(client, "swift")

    assert await _dashboard_models(client, "/strata/metrics?requests=all") == ["swift"]
    assert swift.calls[-1] == "metrics:requests=all"


async def test_dashboard_keeps_the_last_strata_engine_while_another_kind_holds_the_gpu(
    make_client, llama, strata
):
    """An image or llama model on the GPU leaves the dashboard on the last Strata engine used."""
    swift = FakeEngine(["swift"])
    image = FakeEngine(["qwen-image"])
    client = await make_client(
        llama=llama, strata=strata, **{"strata-swift": swift, "image-qwen": image}
    )

    await _complete(client, "swift")
    await _complete(client, "flash")
    await client.post("/v1/images/generations", json=_generate("qwen-image"))
    await _complete(client, "qwen")

    assert await _dashboard_models(client) == ["flash"]


async def test_dashboard_starts_on_the_first_strata_engine(make_client, llama, strata):
    """Before any Strata engine has held the GPU, the dashboard shows the first one."""
    client = await make_client(
        llama=llama, strata=strata, **{"strata-swift": FakeEngine(["swift"])}
    )

    assert await _dashboard_models(client) == ["flash"]


async def test_dashboard_rejects_writes(client, strata):
    """The dashboard's chat and settings writes never reach the engine."""
    response = await client.post("/strata/v1/chat/completions", json=_chat("flash"))

    assert response.status == 405
    assert strata.calls == []


async def test_dashboard_redirects_to_the_trailing_slash(client):
    """/strata redirects to /strata/, which the dashboard's relative paths need."""
    response = await client.get("/strata", allow_redirects=False)

    assert response.status == 308
    assert response.headers["Location"] == "/strata/"


async def test_dashboard_without_strata_engines_is_not_found(make_client, llama):
    """A stack without Strata has no dashboard to serve."""
    client = await make_client(llama=llama)

    response = await client.get("/strata/")

    assert response.status == 404


async def test_dashboard_page_opens_on_the_monitor_tab_without_chat(client):
    """The start page sets #monitor before the dashboard's script runs and hides the Chat tab."""
    response = await client.get("/strata/")
    page = await response.text()

    assert response.status == 200
    assert page.startswith("<!doctype html><html><head><script>")
    assert "'#monitor'" in page
    assert '.st-tab[data-tab="chat"] { display: none; }' in page
    assert "<title>flash</title>" in page


STUDIO = {"X-Loki-Studio": "1"}


def _speak(text: str = "Hello there.") -> FormData:
    """Build the Studio's multipart generation request."""
    form = FormData()
    form.add_field("text", text)
    return form


async def test_speech_generation_claims_the_gpu_from_the_loaded_engine(make_client, llama):
    """A generation request unloads the engine holding the GPU before Breeze starts."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})
    await _complete(client, "qwen")

    response = await client.post("/breeze/api/generate", data=_speak(), headers=STUDIO)

    assert response.status == 200
    assert await response.read() == b"\x01\x00" * 8
    assert llama.calls[-1] == "unload:qwen"
    assert speech.calls == ["speak"]


async def test_speech_library_reads_leave_the_gpu_alone(make_client, llama):
    """Listing saved voices reaches the supervisor without unloading the loaded engine."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})
    await _complete(client, "qwen")

    response = await client.get("/breeze/api/voices")

    assert await response.json() == {"voices": []}
    assert speech.calls == ["voices"]
    assert llama.loaded == {"qwen"}


async def test_chat_request_unloads_breeze(make_client, llama):
    """After a generation, a chat request for another engine unloads Breeze first."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})
    await client.post("/breeze/api/generate", data=_speak(), headers=STUDIO)

    await _complete(client, "qwen")

    assert speech.calls == ["speak", "unload"]
    assert speech.loaded == set()


async def test_speech_model_stays_out_of_the_model_list(make_client, llama):
    """Chat clients read /v1/models as chat models, so the speech model is not listed."""
    client = await make_client(llama=llama, **{"speech-breeze": FakeEngine(["breeze-tts-2"])})

    listing = await (await client.get("/v1/models")).json()

    assert [model["id"] for model in listing["data"]] == ["qwen", "gemma"]


async def test_breeze_studio_page_is_served_from_the_supervisor(make_client, llama):
    """The Studio page at /breeze/ comes from the speech engine, and /breeze redirects there."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})

    redirect = await client.get("/breeze", allow_redirects=False)
    page = await client.get("/breeze/")

    assert redirect.status == 308
    assert redirect.headers["Location"] == "/breeze/"
    assert "<title>breeze-tts-2</title>" in await page.text()


async def test_breeze_without_a_speech_engine_returns_404(client):
    """A stack without the speech engine answers /breeze/ with a clear error."""
    response = await client.get("/breeze/")

    assert response.status == 404
    assert "no speech engine" in (await response.json())["error"]["message"]


async def test_speech_generation_503_when_the_other_engine_will_not_unload(
    make_client, llama, monkeypatch
):
    """A generation request fails with 503 when the loaded engine cannot release the GPU."""
    monkeypatch.setattr(gw, "UNLOAD_TIMEOUT", 0.05)
    llama.stick = True
    client = await make_client(llama=llama, **{"speech-breeze": FakeEngine(["breeze-tts-2"])})
    await _complete(client, "qwen")

    response = await client.post("/breeze/api/generate", data=_speak(), headers=STUDIO)

    assert response.status == 503
    assert "breeze-tts-2" in (await response.json())["error"]["message"]


@pytest.mark.parametrize("tail", ["unload", "health", "v1/models"])
async def test_breeze_route_does_not_reach_the_supervisors_internal_paths(make_client, llama, tail):
    """/breeze/ forwards only the Studio page and /api/, so a browser cannot unload Breeze."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})

    response = await client.post(f"/breeze/{tail}", json={})

    assert response.status == 404
    assert speech.calls == []


async def test_generation_without_the_studio_header_cannot_unload_the_loaded_model(
    make_client, llama
):
    """A cross-site form post is refused before the GPU changes hands."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})
    await _complete(client, "qwen")

    response = await client.post("/breeze/api/generate", data=_speak())

    assert response.status == 403
    assert llama.loaded == {"qwen"}
    assert speech.calls == []


JOB_START = f"/breeze/api/jobs/{'0' * 32}/start"


async def test_starting_a_narration_job_claims_the_gpu_from_the_loaded_engine(make_client, llama):
    """Starting a job unloads the engine holding the GPU, like a generation request."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})
    await _complete(client, "qwen")

    response = await client.post(JOB_START, headers=STUDIO)

    assert response.status == 202
    assert llama.calls[-1] == "unload:qwen"
    assert speech.calls == ["start_job"]


async def test_starting_a_narration_job_without_the_studio_header_is_refused_first(
    make_client, llama
):
    """A cross-site form post cannot start a job and unload the loaded model."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})
    await _complete(client, "qwen")

    response = await client.post(JOB_START)

    assert response.status == 403
    assert llama.loaded == {"qwen"}
    assert speech.calls == []


@pytest.mark.parametrize(
    ("method", "path", "call"),
    [
        ("post", "/breeze/api/jobs", "create_job"),
        ("post", f"/breeze/api/jobs/{'0' * 32}/stop", "stop_job"),
    ],
    ids=["create", "stop"],
)
async def test_other_narration_requests_leave_the_gpu_alone(make_client, llama, method, path, call):
    """Saving or stopping a job reaches the supervisor without unloading the loaded engine."""
    speech = FakeEngine(["breeze-tts-2"])
    client = await make_client(llama=llama, **{"speech-breeze": speech})
    await _complete(client, "qwen")

    response = await getattr(client, method)(path, json={}, headers=STUDIO)

    assert response.status in (200, 201)
    assert speech.calls == [call]
    assert llama.loaded == {"qwen"}


@dataclass
class FakeRadianceEngine:
    """In-memory stand-in for Radiance Omni's fleet and auth-protected endpoints."""

    models: list[str]
    expected_bearer: str = ""
    loaded: set[str] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)
    seen_headers: list[dict[str, str]] = field(default_factory=list)
    stick: bool = False

    def app(self) -> web.Application:
        """Build the aiohttp app serving Radiance OpenAI, Anthropic, and admin routes."""
        app = web.Application()
        app.router.add_get("/v1/models", self.list_models)
        app.router.add_get("/admin/fleet", self.fleet)
        app.router.add_post("/admin/models/{model_id}/unload", self.unload_model)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/messages", self.messages)
        return app

    def _authorized(self, request: web.Request) -> bool:
        """Verify bearer token when configured, rejecting conflicting x-api-key headers."""
        if not self.expected_bearer:
            return True
        if "x-api-key" in request.headers:
            return False
        return request.headers.get("Authorization") == f"Bearer {self.expected_bearer}"

    async def list_models(self, request: web.Request) -> web.Response:
        """Return OpenAI model ids without status objects, matching Radiance."""
        if not self._authorized(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        data = [{"id": m, "object": "model"} for m in self.models]
        return web.json_response({"object": "list", "data": data})

    async def fleet(self, request: web.Request) -> web.Response:
        """Return Radiance fleet model state rows."""
        if not self._authorized(request):
            return web.json_response({"error": "forbidden"}, status=403)
        rows = [{"id": m, "state": "resident" if m in self.loaded else "cold"} for m in self.models]
        return web.json_response({"models": rows})

    async def unload_model(self, request: web.Request) -> web.Response:
        """Unload one Radiance fleet model by id."""
        if not self._authorized(request):
            return web.json_response({"error": "forbidden"}, status=403)
        model_id = request.match_info["model_id"]
        self.calls.append(f"unload:{model_id}")
        if not self.stick:
            self.loaded.discard(model_id)
        return web.json_response({"status": "unloaded", "id": model_id})

    async def chat(self, request: web.Request) -> web.Response:
        """Load the model and answer an OpenAI chat request."""
        if not self._authorized(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        body = await request.json()
        self.seen_headers.append(dict(request.headers))
        self.calls.append(f"chat:{body['model']}")
        self.loaded.add(body["model"])
        return web.json_response({"id": "rad-chat", "model": body["model"]})

    async def messages(self, request: web.Request) -> web.Response:
        """Load the model and answer an Anthropic messages request."""
        if not self._authorized(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        body = await request.json()
        self.seen_headers.append(dict(request.headers))
        self.calls.append(f"messages:{body['model']}")
        self.loaded.add(body["model"])
        return web.json_response({"id": "rad-msg", "model": body["model"]})


async def test_disjoint_gpu_engines_run_concurrently_without_unloading(
    aiohttp_client, aiohttp_server
):
    """Engines on disjoint GPUs stay loaded and active at the same time."""
    pyro = FakeEngine(["nemochonk"])
    image = FakeEngine(["qwen-image"])
    session = ClientSession()
    pyro_url = (await aiohttp_server(pyro.app())).make_url("")
    image_url = (await aiohttp_server(image.app())).make_url("")
    engines = gw.parse_engines(
        f"pyroclast-nemochonk={pyro_url},image-qwen={image_url}",
        session,
        image_models="image-qwen=qwen-image",
        engine_gpus="pyroclast-nemochonk=0,image-qwen=1",
    )
    client = await aiohttp_client(gw.build_app(engines))

    await _complete(client, "nemochonk")
    img_resp = await client.post("/v1/images/generations", json=_generate("qwen-image"))
    health = await (await client.get("/health")).json()
    await session.close()

    assert img_resp.status == 200
    assert pyro.calls == ["chat:nemochonk"]
    assert image.calls == ["generate:qwen-image"]
    assert pyro.loaded == {"nemochonk"}
    assert image.loaded == {"qwen-image"}
    assert health["active_engines"] == ["image-qwen", "pyroclast-nemochonk"]


async def test_dual_gpu_radiance_unloads_both_single_gpu_engines_and_reverses_cleanly(
    aiohttp_client, aiohttp_server
):
    """A 2-GPU engine unloads single-GPU engines on GPUs 0 and 1, and vice versa."""
    pyro = FakeEngine(["nemochonk"])
    image = FakeEngine(["qwen-image"])
    radiance = FakeRadianceEngine(["glimmer-sq", "glimmer-iq6"], expected_bearer="secret-key")
    session = ClientSession()
    pyro_url = (await aiohttp_server(pyro.app())).make_url("")
    image_url = (await aiohttp_server(image.app())).make_url("")
    rad_url = (await aiohttp_server(radiance.app())).make_url("")
    engines = gw.parse_engines(
        f"radiance={rad_url},pyroclast-nemochonk={pyro_url},image-qwen={image_url}",
        session,
        image_models="image-qwen=qwen-image",
        engine_gpus="radiance=0+1,pyroclast-nemochonk=0,image-qwen=1",
        engine_tokens="radiance=secret-key",
    )
    client = await aiohttp_client(gw.build_app(engines))

    await _complete(client, "nemochonk")
    await client.post("/v1/images/generations", json=_generate("qwen-image"))
    rad_resp = await client.post(
        "/v1/chat/completions",
        json=_chat("glimmer-sq"),
        headers={"Authorization": "Bearer client-dummy"},
    )
    assert rad_resp.status == 200
    assert pyro.loaded == set()
    assert image.loaded == set()
    assert radiance.loaded == {"glimmer-sq"}

    back = await client.post("/v1/chat/completions", json=_chat("nemochonk"))
    await session.close()

    assert back.status == 200
    assert radiance.calls == ["chat:glimmer-sq", "unload:glimmer-sq"]
    assert radiance.loaded == set()
    assert pyro.loaded == {"nemochonk"}


async def test_radiance_enriches_model_states_and_strips_client_auth_on_anthropic_messages(
    aiohttp_client, aiohttp_server
):
    """Radiance maps fleet states in /v1/models and replaces client auth headers on /v1/messages."""
    radiance = FakeRadianceEngine(["glimmer-sq", "glimmer-iq6"], expected_bearer="rad-token")
    session = ClientSession()
    rad_url = (await aiohttp_server(radiance.app())).make_url("")
    engines = gw.parse_engines(
        f"radiance={rad_url}",
        session,
        engine_gpus="radiance=0+1",
        engine_tokens="radiance=rad-token",
    )
    client = await aiohttp_client(gw.build_app(engines))

    msg_resp = await client.post(
        "/v1/messages",
        json={"model": "glimmer-iq6", "messages": [{"role": "user", "content": "hi"}]},
        headers={"x-api-key": "dummy-anthropic-key", "Authorization": "Bearer dummy"},
    )
    listing = await (await client.get("/v1/models")).json()
    await session.close()

    assert msg_resp.status == 200
    assert radiance.calls == ["messages:glimmer-iq6"]
    assert radiance.seen_headers[0]["Authorization"] == "Bearer rad-token"
    assert "x-api-key" not in radiance.seen_headers[0]
    statuses = {row["id"]: row["status"]["value"] for row in listing["data"]}
    assert statuses == {"glimmer-sq": "unloaded", "glimmer-iq6": "loaded"}


async def test_pyroclast_rejects_anthropic_messages_and_supports_preload(
    aiohttp_client, aiohttp_server, fast_preload
):
    """Pyroclast serves OpenAI paths and preload, rejecting Anthropic /v1/messages with HTTP 400."""
    pyro = FakeEngine(["nemochonk"])
    session = ClientSession()
    pyro_url = (await aiohttp_server(pyro.app())).make_url("")
    engines = gw.parse_engines(
        f"pyroclast-nemochonk={pyro_url}", session, engine_gpus="pyroclast-nemochonk=0"
    )
    gateway = gw.Gateway(engines)

    await gw.preload(gateway, "nemochonk")
    client = await aiohttp_client(gw.build_app(engines))
    anthropic_resp = await client.post(
        "/v1/messages",
        json={"model": "nemochonk", "messages": [{"role": "user", "content": "hi"}]},
    )
    await session.close()

    assert pyro.calls == ["chat:nemochonk"]
    assert anthropic_resp.status == 400
    assert "does not serve /v1/messages" in (await anthropic_resp.json())["error"]["message"]


@pytest.mark.parametrize(
    ("engine_gpus", "engine_tokens", "message"),
    [
        ("unknown=0", "", "LOKI_ENGINE_GPUS names unknown engines: unknown"),
        ("llama=+", "", "empty GPU list"),
        ("", "unknown=tok", "LOKI_ENGINE_TOKENS names unknown engines: unknown"),
    ],
    ids=["unknown-gpu-engine", "empty-gpu-list", "unknown-token-engine"],
)
async def test_parse_engines_validates_gpu_and_token_maps(engine_gpus, engine_tokens, message):
    """Invalid LOKI_ENGINE_GPUS or LOKI_ENGINE_TOKENS entries raise ValueError."""
    async with ClientSession() as session:
        with pytest.raises(ValueError, match=message):
            gw.parse_engines(
                "llama=http://llama:8080",
                session,
                engine_gpus=engine_gpus,
                engine_tokens=engine_tokens,
            )
