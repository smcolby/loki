![banner](assets/banner.jpg)

# `loki`: local offline knowledge index

`loki` is a self-hosted, fully offline AI stack for Linux workstations with AMD ROCm GPUs. It combines local LLM inference ([llama.cpp](https://github.com/ggml-org/llama.cpp), [Radiance Omni](https://github.com/rkcth/radiance-omni), [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast), and optional [Strata](https://github.com/Niko1221/Strata)), image generation ([stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)), speech synthesis and voice cloning ([Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) and [Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2)), [Open WebUI](https://openwebui.com), and [Kiwix](https://kiwix.org) offline archives behind a single Docker Compose stack and CLI.

A multi-GPU gateway publishes all configured engines under one API (`http://loki.local:8090`), running engines on disjoint GPUs concurrently while draining and unloading overlapping engines automatically before swapping.

> **Linux and AMD GPUs only.** `loki` targets Linux systems with systemd and the `amdgpu` kernel driver (`/dev/kfd` and `/dev/dri`). Containers bundle the ROCm user-space libraries they require.

## Prerequisites

- Linux with systemd and at least one AMD GPU (`/dev/kfd` and `/dev/dri` present)
- [`pipx`](https://pipx.pypa.io/stable/installation/)
- `curl`

`loki setup` installs Docker, `aria2`, and `avahi-daemon`.

## Quick start

1. Clone the repository and install the CLI:

```bash
git clone https://github.com/smcolby/loki.git
cd loki
pipx install -e .
```

2. Review `config.yaml` (or copy [deploy/config.yaml](deploy/config.yaml) as a dual-GPU starting point) and point engine sections at your local model files under `~/.llms`. `loki` does not download LLM, image, or speech weights automatically.

3. Install prerequisites, generate stack files, build local images, and download Kiwix ZIM archives:

```bash
loki setup
```

4. Start the stack and open Open WebUI at `http://loki.local`:

```bash
loki start
```

`loki` generates `Caddyfile`, `.env`, `llama.env`, `radiance.yaml`, `models.ini`, and `compose.engines.yaml` from `config.yaml`; do not edit those generated files by hand.

## CLI commands

| Command | Action |
| --- | --- |
| `loki setup` | Confirm `config.yaml`, install system packages and Docker, check AMD GPU devices, export `LOKI_ROOT`, write generated files, build missing local images, and download Kiwix ZIM files. |
| `loki start` | Write generated files, build any missing local images, start Docker Compose services, and announce `.local` hostnames via mDNS. |
| `loki stop` | Stop the Docker Compose stack and stop the mDNS announcement. |
| `loki status` | Check gateway and Kiwix health, list active GPU engines and model states, and report Docker container status. |
| `loki kill` | Restart Open WebUI, the gateway, and every engine to cancel hung requests without losing chat history. |
| `loki update` | Upgrade system packages, pull remote images, and build local images whose configured tags are missing. |
| `loki cleanup` | Remove Kiwix ZIM files and local Docker images that no longer match `config.yaml`. |

## Documentation

| Guide | Topics |
| --- | --- |
| [LLM engines](docs/llm-engines.md) | `llama-server` presets (`preset.ini` and `rdna_boosts_ref`), Radiance Omni (`.omni`/`.rad`, `tp=2`, Anthropic + OpenAI), Pyroclast single-GPU MoE caching, optional Strata setup, and background `preload`. |
| [Multi-GPU routing and API](docs/multi-gpu-and-api.md) | Per-engine `gpus` masks, `ROCR_VISIBLE_DEVICES` pinning, disjoint zero-swap concurrency, gateway endpoints (`/v1`, `/v1/messages`, `/health`), and connecting Open WebUI, Claude Code, or `pi`. |
| [Image generation](docs/image-generation.md) | `sd-server` configuration, Qwen Image 2.1 Base and Turbo sigma schedules, multi-reference editing, Open WebUI image settings, and Image Studio ([tools/image_studio.py](tools/image_studio.py)). |
| [Speech and TTS](docs/speech-and-tts.md) | CPU read-aloud with Kokoro-FastAPI and voice cloning / long-form narration with Breeze TTS 2 Studio (`/breeze/`). |
| [Operations and configuration](docs/operations.md) | Full `config.yaml` reference, Kiwix ZIM archives and [tools/kiwix_tool.py](tools/kiwix_tool.py), `loki kill`, local image tagging and rebuilding for other AMD `gpu_targets`, mDNS hostnames, and `LOKI_ROOT`. |
| [Reference deployment](deploy/README.md) | Dual RX 7900 XTX workstation config, model manifest, and Open WebUI restore steps. |

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
pytest
```

Run the CI lint and type checks locally:

```bash
ruff format --check .
ruff check .
pyright
```
