# Multi-GPU routing and API

The gateway listens on the LAN at `http://loki.local:8090` (configurable via `ports.api`) with no client API key required and exposes every configured engine behind one address.

## Per-engine GPU arbitration

Every GPU engine section in `config.yaml` (`llama`, `radiance`, `pyroclast`, `strata`, `image`, `speech`) accepts a `gpus` list of logical GPU identifiers (default `["0"]`) and an `env` map for pinning physical cards via `ROCR_VISIBLE_DEVICES`.

- **Disjoint GPU masks run concurrently:** If `pyroclast` uses `gpus: ["0"]` (pinned to card 0 via `ROCR_VISIBLE_DEVICES`) while `image` and `speech` use `gpus: ["1"]` (pinned to card 1), requests to NemoChonk and image or speech generation run simultaneously with zero model swapping.
- **Overlapping GPU masks drain and swap:** If `radiance` uses `gpus: ["0", "1"]` (dual-GPU `tp=2`), a request for a Radiance model waits for in-flight requests on overlapping engines (GPU 0 and GPU 1) to complete, unloads those engines, and loads the requested Radiance model. A subsequent request for a GPU 0 or GPU 1 engine drains and unloads Radiance first.
- **Fairness while draining:** Once a request is waiting for an overlapping engine swap, new requests targeting the currently active conflicting engine queue behind the swap so continuous traffic does not starve the swap.

Discover stable AMD GPU UUIDs on the host with:

```bash
rocm-smi --showuniqueid
```

Pass those UUIDs in `ROCR_VISIBLE_DEVICES` inside each engine's `env:` mapping (see [deploy/config.yaml](../deploy/config.yaml) for a complete dual-RX 7900 XTX layout).

## HTTP endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/models` | Merged list of text models across all text engines, with the serving engine in `owned_by` and load state in `status`. An engine's last non-empty listing is retained while it loads or restarts. Image and speech models are excluded because chat clients read `/v1/models` as chat models. |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses` | OpenAI text and vision inference routed by the JSON `model` field (`llama`, `radiance`, `pyroclast`, `strata`). |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages API routed by the JSON `model` field (`llama`, `radiance`, `strata`). Requests targeting a `pyroclast` or `image` model return HTTP `400`. |
| `POST /v1/images/generations`, `/v1/images/edits` | OpenAI image generation (JSON) and multipart image editing (`image[]`) routed by the `model` field (`image-*` engines). |
| `GET /health` | Reports gateway status, `active`, `active_engines` (list of currently active engine names), and each engine's reachability and load state (`loaded`, `idle`, or `offline`). |
| `/strata/` | Read-only proxy to the active Strata dashboard (when Strata engines are configured). |
| `/breeze/` | Proxy to Breeze Studio UI and API (when `speech.enabled` is true). |

## Connecting clients

- **Open WebUI:** Already connected over the Docker network at `http://gateway:8080/v1`.
- **OpenAI-compatible tools (`pi`, Python SDK, curl):** Point base URL at `http://loki.local:8090/v1` and supply any placeholder API key if the client requires one. Request reasoning depth with OpenAI's `reasoning_effort` field; an unsupported effort value returns an error rather than falling back silently.
- **Claude Code / Anthropic clients:** Configure `ANTHROPIC_BASE_URL=http://loki.local:8090` (with any placeholder `ANTHROPIC_API_KEY`) and select a model served by `radiance`, `llama`, or `strata`.
