# Reference deployment

The configuration of a working loki stack on one RX 7900 XTX (24 GB) with 32 GB of RAM: `config.yaml`, the per-model files that live in `~/.llms`, and the Open WebUI settings. Paths use `/home/you`; replace it with your home directory.

## Contents

| Path | Copy to |
| --- | --- |
| `config.yaml` | `config.yaml` at the repository root |
| `models/<model>/preset.ini` | `~/.llms/<model>/preset.ini` |
| `models/strata/swift.json` | `~/.llms/strata/` |
| `models/strata/swift-qwen4.json` | `~/.llms/strata/` |
| `open-webui/config.json` | Open WebUI, **Admin Panel > Settings > Database > Import Config** |
| `open-webui/models.json` | Open WebUI, **Workspace > Models > Import** |

`open-webui/config.json` holds only the image generation, image editing, read-aloud (Kokoro), and context compaction settings, turns web search on by default in every chat whose model allows it, and turns off Arena models, so importing it leaves every other setting alone. `open-webui/models.json` holds each model's parameters (reasoning effort, compaction threshold, native function calling), its Kiwix tool, the Image Studio models' vision setting, and which built-in tools each model is offered. Only the time, web search, URL fetch, and chat history tools stay on (image generation and code execution also join a chat when you turn them on in it); memory, notes, knowledge bases, channels, calendar, automations, tasks, and asking the user are off, since each tool's definition is resent in every request.

## Model files

Download each file into the directory shown, under `~/.llms`.

| Directory | File | Source (Hugging Face) |
| --- | --- | --- |
| `muse-glimmer-1.5-30b-int4` | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `muse-glimmer-1.5-30b-int4` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `muse-glimmer-1.5-30b-int4` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `qwen-image-2.1` | `qwen-image-2.1-Q8_0.gguf` | `unsloth/Qwen-Image-2.1-GGUF` |
| `qwen-image-2.1` | `qwen-image-2.1-turbo-Q8_0.gguf` | `unsloth/Qwen-Image-2.1-Turbo-GGUF` |
| `qwen-image-2.1` | `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` | `unsloth/Qwen3-VL-8B-Instruct-GGUF` |
| `qwen-image-2.1` | `Qwen3-VL-8B-Instruct-mmproj-F16.gguf` | `unsloth/Qwen3-VL-8B-Instruct-GGUF`, saved from `mmproj-F16.gguf` |
| `qwen-image-2.1` | `qwen_image_2.1_vae_bf16.safetensors` | `unsloth/Qwen-Image-2.1-FP8`, `vae/` |
| `strata/models/swift-IQ3_XXS` | both `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000N-of-00002.gguf` shards | `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF` |
| `strata/models/swift-qwen4-35b-q3_k_xl` | `Swift-Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf`, `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file`, and `mmproj-Qwen4-35B-A3B-BF16.gguf` | `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` |
| `breeze/model` | every file except `assets/` (two `model-0000N-of-00002.safetensors` shards, `audio_tokenizer/`, the config and tokenizer files, and `LICENSE`) | `BreezeBlue/Breeze-TTS-2` |

The Strata engines also read files that Strata's tools build from those shards. Run the tools from the `loki-strata` image after `loki setup` builds it, with `~/.llms/strata` mounted writable:

- `packs/swift-iq3_xxs`: `/opt/strata/tools/iq_pack.py --gguf <first shard> --out <pack directory>`. The engine reads the experts from the GGUF shards, so the pack needs no `experts.bin`.
- `mtp/rt`: the multi-token prediction drafter, built with `/opt/strata/tools/mtp_fetch.py` and `mtp_pack.py` as described in Strata's `docs/DETAILS.md`.
- `expert-profile.bin`: copy `data/expert-profile.bin` from the Strata image.
- `models/swift-qwen4-35b-q3_k_xl/trunk40.gguf` and `packs/swift-qwen4-35b-q3_k_xl`: split the Qwen4 shard with `/opt/strata/tools/qwen4_split_gguf.py`, then pack it with `/opt/strata/tools/iq_pack.py --compat-bf16`.
- `dflash2/qwen4-35b-a3b-dflash2.q4_0.pack`: pack `RadixArk/Qwen4-35B-A3B-Dflash2` with `/opt/strata/tools/dflash2_pack.py --q4_0`. Copy `data/draft_vocab.bin` to `mtp/qwen4-35b-blk40/draft_vocab.bin` and `data/qwen4_strp_ranks.bin` to `qwen4-35b-expert-profile.bin`.

## Restore

1. Clone loki and follow the README's installation section.
2. Download the model files above and copy the files from `models/` into `~/.llms`.
3. Build the Strata packs and drafter.
4. Copy `config.yaml` to the repository root, replace `/home/you`, and run `loki setup`.
5. In Open WebUI, create the admin account, then:
   - add `tools/kiwix_tool.py` under **Workspace > Tools** with the ID `local_kiwix_search`;
   - add `tools/image_studio.py` under **Admin Panel > Functions** with the ID `image_studio` and enable it;
   - import `open-webui/config.json` and `open-webui/models.json`;
   - enter a web search provider and its key under **Admin Panel > Settings > Web Search**, if you use one;
   - paste your system prompt under **Settings > General > System Prompt**.
