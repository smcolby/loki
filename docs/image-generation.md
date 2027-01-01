# Image generation

`loki` runs [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server` behind an on-demand supervisor ([image/sd_supervisor.py](../image/sd_supervisor.py)). Because `sd-server` retains roughly 1.6 GiB of VRAM after a generation finishes, the supervisor starts `sd-server` on the first request and stops it on `POST /unload` when an overlapping engine claims the GPU.

## Configuring image engines

Each entry under `image.engines` in `config.yaml` defines one Compose service (`image-<name>`, container `loki-image-<name>`), its published model id, and its `sd-server` arguments:

```yaml
image:
  engines:
    qwen-image-base:
      model: qwen-image-2.1-q8_0
      args:
        - --diffusion-model
        - /home/you/.llms/qwen-image-2.1/qwen-image-2.1-Q8_0.gguf
        - --llm
        - /home/you/.llms/qwen-image-2.1/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf
        - --llm_vision
        - /home/you/.llms/qwen-image-2.1/Qwen3-VL-8B-Instruct-mmproj-F16.gguf
        - --vae
        - /home/you/.llms/qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors
        - --params-backend
        - disk
        - --diffusion-fa
        - --cfg-scale
        - "1.0"
        - --cache-mode
        - easycache
        - --sampling-method
        - euler
        - --steps
        - "40"
        - --strength
        - "1.0"
        - --seed
        - "-1"
        - --ref-image-args
        - vae_input_max_pixels=1048576
        - --width
        - "1920"
        - --height
        - "1280"
  models_dir: ~/.llms
  gpus: ["0"]
  env: {}
```

`image.models_dir` mounts read-only at the same absolute path inside every `image-*` container. Model ids allow letters, digits, `.`, `_`, `:`, `/`, and `-`. Do not pass `--listen-ip` or `--listen-port` in `args`, because the supervisor owns the loopback listener.

### Key `sd-server` options

- `--width` and `--height`: default output dimensions when a request omits `size`; every side must be a multiple of 32.
- `--seed -1`: picks a random seed per request. `sd-server` defaults to seed `42`, and Open WebUI omits `seed`, so without `-1` every image starts from identical noise and edits over-sharpen the input.
- `--params-backend disk`: streams weights and releases them after each image to fit large diffusion models alongside other workloads.
- **Qwen Image 2.1 Turbo (8-step schedule):** Pass the Turbo `--diffusion-model`, `--steps 8`, and the explicit sigma schedule `--sigmas 1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0`. Omit `--cache-mode easycache` on Turbo: EasyCache skips 2 of the 8 steps and introduces visible grain and smeared detail (on the 40-step base model, EasyCache skips 24 to 26 steps cleanly).

### Multi-reference image editing

`POST /v1/images/edits` accepts OpenAI multipart form data with `image[]` parts (up to 10 references on Qwen Image 2.1):

- `--llm_vision`: points at the matching `Qwen3-VL` `mmproj` file; `sd-server` rejects edit requests without it.
- `--strength 1.0`: starts edits from fresh noise (matching Qwen's native pipeline) instead of `sd-server`'s `0.75` default, which locks onto the input's colors and lighting. Plain generations ignore `--strength`.
- `--ref-image-args vae_input_max_pixels=1048576`: caps each encoded reference image at 1 megapixel instead of matching the output area, allowing up to four references on a 24 GiB GPU.

## Open WebUI setup

1. Open **Admin Panel > Settings > Images**.
2. Select the **OpenAI** engine, enter base URL `http://gateway:8080/v1`, any placeholder API key, your image model id (for example `qwen-image-2.1-turbo-q8_0`), and an explicit image size.
3. For chat-based editing, enable **Image Editing** on the same page with the same engine, base URL, key, model id, and an explicit edit size (without an edit size, phone photos inherit full camera dimensions and exceed untiled decode limits).

## Image Studio

[tools/image_studio.py](../tools/image_studio.py) is an Open WebUI pipe function that registers six direct image models without a chat LLM rewriting your prompt:

| Model | Size and steps | Reference images sent |
| --- | --- | --- |
| Image Studio: Draft | `1248x832`, 40 steps | Images attached to your current message, if any |
| Image Studio: Production | `1920x1280`, 40 steps | Images attached to your current message, if any |
| Image Studio: Refine | Edited image size (up to `1920x1280`), 40 steps | Most recent earlier image in the chat, plus any new attachments |
| Image Studio: Turbo Draft | `1248x832`, 8 steps | Images attached to your current message, if any |
| Image Studio: Turbo Production | `1920x1280`, 8 steps | Images attached to your current message, if any |
| Image Studio: Turbo Refine | Edited image size (up to `1920x1280`), 8 steps | Most recent earlier image in the chat, plus any new attachments |

Draft, Production, and Refine target `qwen-image-2.1-q8_0`; Turbo models target `qwen-image-2.1-turbo-q8_0`.

To install in Open WebUI:

1. Open **Admin Panel > Functions**, click **+**, paste [tools/image_studio.py](../tools/image_studio.py), assign ID `image_studio`, save, and enable it.
2. Enable **Vision** on all six Image Studio models under **Admin Panel > Settings > Models** (or import [deploy/open-webui/models.json](../deploy/open-webui/models.json)).
3. Use saved chats (temporary chats are unsupported because Refine reads stored message files).
