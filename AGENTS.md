# loki: Repository instructions

## Project overview

loki (Local Offline Knowledge Index) is a Python CLI tool that manages a self-hosted, fully offline AI stack for Linux hosts with AMD ROCm GPUs. It orchestrates local LLM engines (`llama-server`, Radiance Omni, Pyroclast, and optional Strata), image generation (`sd-server`), speech synthesis and voice cloning (Kokoro-FastAPI and Breeze TTS 2), Open WebUI, and Kiwix offline archives through Docker Compose. A single gateway exposes all model engines behind one API while arbitrating GPU access per engine GPU mask, so engines on disjoint GPUs run concurrently and overlapping engines drain and unload cleanly before swapping. `loki setup` installs prerequisites and configures the stack from `config.yaml`.

## Architecture

- `loki/cli.py`: Click CLI entry point (`setup`, `start`, `stop`, `status`, `kill`, `update`, `cleanup`).
- `loki/config.py`: Pydantic v2 config models (`LlamaConfig`, `RadianceConfig`, `PyroclastConfig`, `StrataConfig`, `ImageConfig`, `TtsConfig`, `SpeechConfig`, `LokiConfig`), path helpers, image tag builders, and generators for `Caddyfile`, `.env`, `llama.env`, `radiance.yaml`, and `compose.engines.yaml`.
- `loki/config.default.yaml`: Template copied by `loki setup` when `config.yaml` is absent.
- `loki/presets.py`: Assembles per-model `preset.ini` files under `llama.models_dir` into `models.ini`, resolving relative paths and verifying every referenced file exists.
- `loki/system.py`: Subprocess-backed system operations: package installation, Docker install, AMD GPU device check, shell profile updates, and mDNS announcement via `avahi-publish-address`.
- `gateway/gateway.py`: aiohttp service that merges text engines' `/v1/models` (retaining an engine's last non-empty listing while unreachable or loading), routes inference by model id (JSON body or multipart form fields for image edits), rejects paths an engine does not serve, arbitrates GPU access by per-engine GPU masks (`LOKI_ENGINE_GPUS`), injects internal engine bearer tokens (`LOKI_ENGINE_TOKENS`, stripping incoming `Authorization` and `x-api-key` headers), runs background `preload` (`LOKI_PRELOAD`) at startup, serves the active Strata dashboard read-only at `/strata/`, and relays Breeze Studio at `/breeze/` (requiring `X-Loki-Studio` and claiming the GPU only on generation and narration job starts). Built into `loki-gateway:<source hash>`.
- `llama/Dockerfile`: Two-stage build of `llama-server` with HIP support from pinned `llama.cpp` and optional `llama-cpp-rdna-boosts` commits; stages only the linked ROCm libraries and BLAS kernels for `gpu_targets`.
- `pyroclast/Dockerfile` and `pyroclast/pyroclast_supervisor.py`: Two-stage build of Pyroclast from a pinned commit for `gpu_targets` and selected kernel families. The async aiohttp supervisor listens on port 8080, starts `pyroclast serve` on loopback port 8081 on the first OpenAI request, streams responses, and terminates the child process group on `POST /unload` to release VRAM and pinned RAM.
- `strata/Dockerfile` and `strata/entrypoint.py`: Strata built from a pinned commit with AMD TheRock ROCm wheels; the entrypoint merges the configured JSON with container binary paths and starts unloaded.
- `image/Dockerfile` and `image/sd_supervisor.py`: `stable-diffusion.cpp`'s `sd-server` built against ROCm from a pinned commit; the supervisor starts `sd-server` on demand on a private loopback port and stops it on `POST /unload`.
- `speech/Dockerfile`, `speech/speech_supervisor.py`, `speech/narration.py`, `speech/textimport.py`, and `speech/studio/index.html`: Breeze TTS 2 on the ROCm PyTorch base image. The supervisor stays up across GPU swaps to serve the voice library and saved outputs, starts one or two Breeze workers on demand, splits text into chunks, streams 24 kHz PCM, runs resumable chapter-level narration jobs with quality retries and ACX mastering, and stops worker process groups on `POST /unload`. The Studio's `// <logic>` block is tested in Node.
- `compose.yaml`: Base Docker Compose stack (`gateway`, `llama`, `open-webui`, `kiwix`, `caddy`).
- `compose.engines.yaml`: Generated overlay defining `radiance`, `pyroclast-<name>`, `strata-<name>`, `image-<name>`, `speech-breeze` (run as the host user with numeric GPU device groups), and CPU-only `kokoro`.
- `tools/kiwix_tool.py`: Open WebUI tool for querying Kiwix over `http://kiwix-serve:8080`. Methods use reST `:param:` docstrings because Open WebUI parses parameter descriptions from those lines.
- `tools/image_studio.py`: Open WebUI pipe function exposing six Image Studio models (Draft, Production, Refine, and Turbo variants) targeting `/v1/images/generations` and `/v1/images/edits`. Open WebUI modules are imported dynamically at runtime inside the Open WebUI container.
- `docs/`: Detailed user guides linked from `README.md` (`llm-engines.md`, `multi-gpu-and-api.md`, `image-generation.md`, `speech-and-tts.md`, `operations.md`).
- `deploy/`: Reference dual-RX 7900 XTX workstation config (`config.yaml`, `open-webui/`, `README.md`).
- Generated files (`Caddyfile`, `.env`, `llama.env`, `radiance.yaml`, `models.ini`, `compose.engines.yaml`): written by `loki setup` and `loki start`; do not edit by hand.

## Code conventions

- Python 3.11+ with modern type syntax (`list[str]`, `Path | None`).
- Pydantic v2 (`model_validate`) with `ConfigDict(extra="forbid")` on config models.
- CLI output uses `click.echo`; errors use `click.echo(..., err=True)`.
- External commands use `subprocess.run(..., check=False)` with explicit non-zero handling.
- Invalid configuration or input raises or exits with a clear error rather than silently falling back.
- Local image tags encode every build input (GPU target, ROCm version, commit, and supervisor/source hash); commands build only missing tags and do not rebuild existing tags in place.
- Keep docs (`README.md`, `docs/*.md`, `loki/config.default.yaml`, `deploy/README.md`, and `AGENTS.md`) synchronized with behavior changes in the same branch.

## Build and test

```bash
pip install -e ".[dev]"
pytest
```

Tests live in `tests/` and use `pytest-mock` and `pytest-aiohttp`. `pyproject.toml` adds `gateway/`, `pyroclast/`, `strata/`, `image/`, `speech/`, and `tools/` to pytest and pyright paths because container supervisors and Open WebUI tools are standalone modules outside the `loki` package. Autouse fixtures in `tests/conftest.py` redirect generated paths into `tmp_path`, stub `subprocess.run` and `shutil.which`, and report local images as present unless overridden.

## Code quality

Formatter and linter (`ruff`, configured in `pyproject.toml`):

```bash
ruff format --check .
ruff check .
```

Enabled rule sets: `E/W`, `F`, `I`, `N`, `UP`, `B`, `S`, `D` (NumPy docstring convention). `S603` and `S607` are ignored globally because subprocess calls use hardcoded system commands; intentional `shell=True` or container-network `0.0.0.0` binds carry targeted `# noqa` annotations.

Type checker (`pyright` in standard mode over `loki`, `tools`, `gateway`, `pyroclast`, `strata`, `image`, `speech`):

```bash
pyright
```

Pre-commit hooks in `.pre-commit-config.yaml` run `ruff-format`, `ruff`, and `pyright`.
