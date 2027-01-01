# Reference deployment

Configuration for a dual RX 7900 XTX (`48 GB` VRAM, `64 GB` RAM) loki workstation: `config.yaml`, model directories under `~/.llms`, and Open WebUI settings. Paths use `/home/you`; replace that path and the `ROCR_VISIBLE_DEVICES` GPU UUIDs (`rocm-smi --showuniqueid`) for your host.

## GPU layout

- **GPU 0 (PCIe x16):** Pyroclast serving `nemochonk-nano-95b-a7b-mxfp4_moe` (preloaded at startup, `1M` native `f16` KV, 3 slots, vision, MTP) and `swift-1.5-qwen3.8-flash-next-iq3_s_g8` (`262K` `int8` KV, 3 slots, vision, MTP).
- **GPU 1 (secondary card):** `image-qwen-image-base`, `image-qwen-image-turbo`, and `speech-breeze` (`workers: 2`). Disjoint GPU assignments in the gateway let Open WebUI agents running Pyroclast models invoke image or speech generation with zero model swapping.
- **GPUs 0 + 1 (`tp=2 exact`):** Radiance Omni serving `muse-glimmer-1.5-30b-superquant` (`3x 1M` `i8` KV) and `muse-glimmer-1.5-30b-iq6r` (`3x 1M` `i8` KV) with OpenAI and Anthropic `/v1/messages` endpoints. Switching to Muse Glimmer unloads Pyroclast and any active GPU 1 engine; switching back unloads Radiance.

See [LLM engines](../docs/llm-engines.md) and [Multi-GPU routing and API](../docs/multi-gpu-and-api.md) for configuration details.

## Contents

| Path | Copy to |
| --- | --- |
| `config.yaml` | `config.yaml` at the repository root |
| `open-webui/config.json` | Open WebUI, **Admin Panel > Settings > Database > Import Config** |
| `open-webui/models.json` | Open WebUI, **Workspace > Models > Import** |

`open-webui/config.json` configures image generation, image editing, read-aloud (Kokoro), and context compaction settings, enables web search by default in chats whose model supports it, and disables Arena models. `open-webui/models.json` configures model parameters (`reasoning_effort: "low"`, compaction threshold `262144`, native function calling), the `local_kiwix_search` tool, Image Studio vision settings, and built-in tool selections.

## Model files

Download each file into the directory shown under `~/.llms`.

| Directory | File | Source (Hugging Face) |
| --- | --- | --- |
| `nemochonk-nano-95b-a7b-mxfp4_moe` | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-MXFP4_MOE-00001-of-00002.gguf` and `00002-of-00002.gguf` | `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` (`MXFP4_MOE/`) |
| `nemochonk-nano-95b-a7b-mxfp4_moe` | `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` |
| `nemochonk-nano-95b-a7b-mxfp4_moe` | `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` |
| `swift-1.5-qwen3.8-flash-next-iq3_s_g8` | `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S_G8-00001-of-00002.gguf` and `00002-of-00002.gguf` | `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF` |
| `swift-1.5-qwen3.8-flash-next-iq3_s_g8` | `mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf` | `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF` |
| `swift-1.5-qwen3.8-flash-next-iq3_s_g8` | `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | `unsloth/Qwen3.8-Flash-Next-GGUF` (`MTP/`) |
| `radiance` | `muse-glimmer-1.5-30b-superquant-16gb-v1.omni` | `rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni` |
| `radiance` | `Muse-Glimmer-1.5-30B-IQ6R-V4-DFlash2.rad` | `polecat19/Muse-Glimmer-1.5-30B-IQ6R-V4-DFlash2-Radiance` |
| `qwen-image-2.1` | `qwen-image-2.1-Q8_0.gguf` | `unsloth/Qwen-Image-2.1-GGUF` |
| `qwen-image-2.1` | `qwen-image-2.1-turbo-Q8_0.gguf` | `unsloth/Qwen-Image-2.1-Turbo-GGUF` |
| `qwen-image-2.1` | `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` | `unsloth/Qwen3-VL-8B-Instruct-GGUF` |
| `qwen-image-2.1` | `Qwen3-VL-8B-Instruct-mmproj-F16.gguf` | `unsloth/Qwen3-VL-8B-Instruct-GGUF` (`mmproj-F16.gguf`) |
| `qwen-image-2.1` | `qwen_image_2.1_vae_bf16.safetensors` | `unsloth/Qwen-Image-2.1-FP8` (`vae/`) |
| `breeze/model` | every file except `assets/` (`model-0000N-of-00002.safetensors`, `audio_tokenizer/`, config, tokenizer, `LICENSE`) | `BreezeBlue/Breeze-TTS-2` |

## Restore

1. Clone loki and follow the README installation section.
2. Download the model files above into `~/.llms`.
3. Copy `deploy/config.yaml` to `config.yaml`, replace `/home/you` and GPU UUIDs, and run `loki setup` followed by `loki start`.
4. In Open WebUI, create the admin account, then:
   - add `tools/kiwix_tool.py` under **Workspace > Tools** with ID `local_kiwix_search`;
   - add `tools/image_studio.py` under **Admin Panel > Functions** with ID `image_studio` and enable it;
   - import `open-webui/config.json` and `open-webui/models.json`;
   - configure a web search provider under **Admin Panel > Settings > Web Search** if used;
   - paste your system prompt under **Settings > General > System Prompt**.
