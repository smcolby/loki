# LLM engines

`loki` supports four local LLM inference backends behind one gateway: `llama-server`, Radiance Omni, Pyroclast, and Strata. Configure only the backends you use; unconfigured optional engines are omitted from `compose.engines.yaml`, and `llama-server` idles at 0 B VRAM when no `preset.ini` exists under `llama.models_dir`.

## `llama-server` (`llama.cpp` + optional `rdna-boosts`)

Each subdirectory of `llama.models_dir` containing a `preset.ini` declares one or more models. Each INI section header defines the model id clients request, and options use `llama-server` long option names without leading dashes:

```ini
; ~/.llms/muse-glimmer-1.5-30b-int4/preset.ini
[muse-glimmer-1.5-30b-int4]
model = Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
model-draft = dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
mmproj = mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
spec-type = draft-dflash2
ctx-size = 262144
temp = 1.0
```

Relative `model`, `model-draft`, `mmproj`, and `chat-template-file` paths resolve against the preset's directory, and every referenced file must exist. A single `preset.ini` may define multiple sections, though every model id must be unique across all presets. Global defaults belong in `llama.defaults` inside `config.yaml`, so a `[*]` section in `preset.ini` is rejected.

`loki start` compiles all presets into `models.ini` and writes `llama.env` from `llama.env` entries in `config.yaml`. Restart the stack (`loki stop && loki start`) after adding or editing a preset.

- `llama.rdna_boosts_ref`: optional [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) commit applied on top of `llama.ref` during image build.
- `llama.env`: container environment variables written to `llama.env` (for example `ROCR_VISIBLE_DEVICES` and `MOE_*` host pool tuning).
- `llama.defaults`: quote `"on"` and `"off"` in YAML so they remain strings. With `fit: "off"`, a preset whose context exceeds VRAM fails cleanly instead of shrinking silently.
- `llama.max_loaded`: maximum resident models in `llama-server`; the least recently used model unloads when a new one is requested.

## Radiance Omni

[Radiance Omni](https://github.com/rkcth/radiance-omni) runs `.omni` and `.rad` model bundles on AMD ROCm GPUs (single card or multi-GPU tensor parallel) and exposes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints.

Enable it under `radiance:` in `config.yaml`:

```yaml
radiance:
  enabled: true
  image: ghcr.io/rkcth/radiance-omni:latest
  models_dir: ~/.llms/radiance
  gpu_headroom_mib: 1024
  gpus: ["0", "1"]
  env:
    ROCR_VISIBLE_DEVICES: "GPU-775e3b1e0ebc3176,GPU-9aaaf506236776a5"
  models:
    muse-glimmer-1.5-30b-superquant:
      model: /home/you/.llms/radiance/muse-glimmer-1.5-30b-superquant-16gb-v1.omni
      tp: 2
      tp-wire: exact
      kv-cache-dtype: i8
      max-model-len: 1048576
      max-num-seqs: 3
      control-vector: disabled
      reasoning-effort: low
```

`loki start` generates `radiance.yaml` (mounted read-only at `/etc/radiance.yaml`) and creates an internal bearer token stored in `.env` as `RADIANCE_API_KEY`. The gateway sends that token to Radiance's `/v1/*` and `/admin/*` endpoints and strips incoming client `Authorization` and `x-api-key` headers before forwarding.

By default, `loki` configures each model with `preload: false` and `park: unload` so gateway swaps release GPU VRAM and host memory completely via `POST /admin/models/<id>/unload`. On RDNA3 (`gfx1100`), configure `control-vector: disabled` on `.omni` bundles that ship HATS/CAST control vectors, because `libr3d` does not provide `hc_cast_*` device kernels.

## Pyroclast

[Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) runs large single-GPU mixture-of-experts (MoE) GGUF models by caching hot experts in VRAM and streaming cold experts from pinned host RAM. Because Pyroclast pins host RAM and fills its assigned GPU while running, `loki` wraps it in an async supervisor ([pyroclast/pyroclast_supervisor.py](../pyroclast/pyroclast_supervisor.py)) that starts `pyroclast serve` on loopback port `8081` on the first request and stops its process group on `POST /unload`.

Configure one or more engines under `pyroclast.engines`:

```yaml
pyroclast:
  engines:
    nemochonk:
      model: nemochonk-nano-95b-a7b-mxfp4_moe
      args:
        - --model
        - /home/you/.llms/nemochonk-nano-95b-a7b-mxfp4_moe/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-MXFP4_MOE-00001-of-00002.gguf
        - --draft
        - /home/you/.llms/nemochonk-nano-95b-a7b-mxfp4_moe/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
        - --eyes
        - /home/you/.llms/nemochonk-nano-95b-a7b-mxfp4_moe/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
        - --eyes-memory
        - file
        - --slots
        - "3"
        - --reserve
        - "1.5"
        - --park
        - "4"
        - --ram
        - "44"
        - --ctx
        - "1048576"
  models_dir: ~/.llms
  ref: 8ffb066a3353fbb77ce2dfbb7a7cafa1d4c233be
  gpu_targets: gfx1100
  rocm_version: 7.2.4
  kernels: nemochonk,nemochonka,nemochonki,nemochonkm,qwen4,qwen4f,qwen4g,qwen4i,probe
  gpus: ["0"]
  env:
    ROCR_VISIBLE_DEVICES: "GPU-775e3b1e0ebc3176"
```

Each entry runs as Compose service `pyroclast-<name>` (container `loki-pyroclast-<name>`). Engine arguments must not include `--bind`, `--port`, or `--hosts`, which the supervisor provides. `pyroclast.kernels` selects which HIP kernel families compile into the container image, and its hash forms part of the `loki-pyroclast` image tag so adding a kernel family builds a new image cleanly (for example, `qwen4,qwen4f,qwen4g,qwen4i` for Qwen3.8-Flash-Next with vision). Pyroclast serves OpenAI endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) with vision input (`--eyes`, using `Pillow` installed in the image); Anthropic `/v1/messages` requests targeting a Pyroclast model return HTTP `400`.

## Strata (optional)

Strata streams mixture-of-experts weights from host memory for models such as Qwen3.8-Flash-Next and Qwen4-35B-A3B. Each entry under `strata.engines` maps an engine name to a JSON config file relative to `strata.data_dir`:

```yaml
strata:
  engines:
    qwen: qwen.json
    swift: swift.json
```

Each entry runs as Compose service `strata-<name>`. Engine names allow lowercase letters, digits, `_`, and `-`. An engine JSON file looks like this:

```json
{
  "args": ["--pack", "/home/you/.llms/strata/packs/iq2_xs", "--native", "/home/you/.llms/strata/models/model-00001-of-00002.gguf", "--max-context", "131072"],
  "tokenizer": "/home/you/.llms/strata/packs/iq2_xs/tokenizer",
  "model_name": "qwen3.8-flash-next-iq2_xs",
  "env": {"STRATA_RESIDENT_PIN": "0"}
}
```

Supported JSON keys: `args` (Strata CLI flags), `model_name` (published model id), optional `geometry` (`"flash_next"` default or `"q4_lite"` for Qwen4-35B-A3B), optional `vision` (`mmproj`, `model`, `gpu`, `image_token_budget`), and optional `env`. Use absolute paths inside `strata.data_dir`, which mounts read-only at the same host path. Do not configure `exe`, `cwd`, `lib_dirs`, `backend`, `log`, or `vision.exe`, because the container image provides those paths and a hipBLASLt tuning table for `gpu_targets`. `loki start` exits with an error if a referenced engine JSON is missing.

Strata's web dashboard is served read-only at `http://loki.local/strata/`. The gateway routes `/strata/` to the most recently active Strata engine, opens on the Monitor tab, hides the Chat tab, and refuses non-`GET` methods.

### `gfx1100` Strata tuning notes

On RX 7900 XT and XTX (`gfx1100`), Strata 0.2.19+ enables fused int8 prompt experts, matrix-core prompt attention and GEMMs, the matrix-core block scorer, and exact decode fusions by default (`STRATA_GFX11_DEFAULTS=0` disables them; explicit `env` keys override defaults). Useful additional flags on RX 7900 XTX with Swift IQ3_XXS at 262K context include `--prefill auto:32768`, `STRATA_PF_SWITCH_MIN_T=4096`, `STRATA_PF_HCDOWN=1`, `STRATA_RESIDENT_PIN=1`, `GPU_MAX_HW_QUEUES=2`, `--vram-reserve-mib 832`, and `STRATA_HC_Q8=0` (8-bit hyper-connection weights increased copied-passage loss by 0.014 nats while adding only 1% to 5% decode speed). Across 20,000 teacher-forced tokens, 150 GSM8K problems, and 18 needle-in-a-haystack probes at 86K and 206K context, these settings matched Strata 0.1.43.1 quality while raising prompt speed to 3,350-3,700 tok/s and decode to 82-103 tok/s. Measured and omitted on `gfx1100`: `STRATA_SH_STREAM=1` (cost 5% to 8% decode), DFlash2 on Qwen3.8-Flash-Next (13% to 18% slower prefill), and `--spec 5` / `--lookup-chain 2` (within 3% of defaults).

## Background `preload`

Configure `preload` at the top level of `config.yaml` to warm one text model automatically when the gateway starts (`loki start`, `loki kill`, or host reboot):

```yaml
preload: nemochonk-nano-95b-a7b-mxfp4_moe
```

If a client request claims the GPU before `preload` runs, `preload` skips loading. Once ready, `loki status` reports the model as `loaded`. Only text models (engines serving `/v1/chat/completions`) are eligible for `preload`.
