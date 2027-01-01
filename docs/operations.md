# Operations and configuration

## Configuration overview

[loki/config.default.yaml](../loki/config.default.yaml) documents every supported top-level section in `config.yaml`:

- `url`: local hostname served by Caddy (default `loki.local`).
- `ports`: host ports for `caddy` (`80`), `kiwix` (`8080`), and `api` (`8090`).
- `llama`, `radiance`, `pyroclast`, `strata`: LLM engine sections ([LLM engines](llm-engines.md)).
- `image`: `sd-server` image engines ([Image generation](image-generation.md)).
- `tts`, `speech`: Kokoro-FastAPI and Breeze TTS 2 ([Speech and TTS](speech-and-tts.md)).
- `preload`: optional text model id loaded in the background when the gateway starts.
- `kiwix_files`: ZIM archives downloaded by `loki setup`.

`loki setup` and `loki start` generate `Caddyfile`, `.env`, `llama.env`, `radiance.yaml`, `models.ini`, and `compose.engines.yaml`. Edit `config.yaml` and re-run `loki start` rather than modifying generated files directly.

## What `loki setup` performs

1. Displays `config.yaml` and asks for confirmation.
2. Installs `aria2`, `avahi-daemon`, and `avahi-utils` via `apt-get` or `dnf`.
3. Installs Docker and adds your user to the `docker` group.
4. Verifies `/dev/kfd` and `/dev/dri` and warns if the `amdgpu` kernel driver is missing.
5. Offers to export `LOKI_ROOT` in your shell profile so `loki` commands work from any directory.
6. Writes generated configuration files (`Caddyfile`, `.env`, `llama.env`, `radiance.yaml`, `models.ini`, `compose.engines.yaml`).
7. Builds missing local Docker images (`gateway`, `llama`, and any enabled `pyroclast`, `strata`, `image`, or `speech` engine).
8. Downloads every ZIM archive listed in `kiwix_files` into `data/kiwix/` via `aria2c`.

System-modifying steps prompt `[Y/n]`. Any skipped image build runs automatically on `loki start`.

## Connecting Kiwix to Open WebUI

Browse available ZIM archives at [download.kiwix.org/zim](https://download.kiwix.org/zim/) and add entries to `kiwix_files` in `config.yaml`.

[tools/kiwix_tool.py](../tools/kiwix_tool.py) exposes `search_article_titles` and `read_articles` to Open WebUI models over the Docker network (`http://kiwix-serve:8080`), returning plain text with headings (without citation markers, reference lists, or navigation boxes, up to 30,000 characters per article).

To install:

1. Open `http://loki.local`, go to **Workspace > Tools**, click **+**, paste [tools/kiwix_tool.py](../tools/kiwix_tool.py), and save with ID `local_kiwix_search`.
2. Enable `local_kiwix_search` on each model under **Workspace > Models** (or import [deploy/open-webui/models.json](../deploy/open-webui/models.json)).

When web search is also active, mention "offline Wikipedia" or disable web search in that chat to steer the model toward Kiwix.

## Canceling stuck requests (`loki kill`)

Run `loki kill` if a request hangs (for example, an `sd-server` generation that continues running after pressing Stop in Open WebUI). `loki kill` restarts Open WebUI, the gateway, and every engine container while leaving Caddy, Kiwix, chats, and settings untouched. The configured `preload` model reloads automatically.

## Local image tags and other AMD GPUs

Local image tags encode every build input:

| Image | Tag format |
| --- | --- |
| `loki-gateway` | `loki-gateway:<source hash>` |
| `loki-llama` | `loki-llama:<gpu_targets>-rocm<rocm_version>-<ref>[-<rdna_boosts_ref>]` |
| `loki-pyroclast` | `loki-pyroclast:<gpu_targets>-rocm<rocm_version>-<ref[:12]>-<kernels hash>-<source hash>` |
| `loki-strata` | `loki-strata:<gpu_targets>-rocm<rocm_version>-<ref>` |
| `loki-image` | `loki-image:<gpu_targets>-rocm<rocm_version>-<ref>` |
| `loki-speech` | `loki-speech:rocm<rocm_version>-torch<torch_version>-<ref[:12]>-<source hash>` |

`loki update` builds only images whose tag is absent locally, so an unchanged config triggers no rebuilds. To upgrade a pinned engine commit or switch AMD GPU architectures (`rocminfo | grep gfx`, for example `gfx1201`), update `ref` or `gpu_targets` in `config.yaml`, run `loki update`, and run `loki cleanup` to prune superseded images.

## Hostname resolution and `LOKI_ROOT`

- **`.local` hostnames (default `loki.local`):** `loki start` spawns `avahi-publish-address` to broadcast the hostname over mDNS on your LAN; `loki stop` stops the broadcast.
- **Custom hostnames (for example `loki.home`):** `loki` skips mDNS broadcast; add static DNS or `/etc/hosts` entries on client devices.
- **`LOKI_ROOT`:** `loki` resolves `config.yaml`, generated files, and `data/kiwix/` relative to the current directory unless `LOKI_ROOT` is exported:

```bash
export LOKI_ROOT=/path/to/loki
loki status
```
