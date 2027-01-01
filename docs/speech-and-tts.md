# Speech and text-to-speech

`loki` provides two speech services: **Kokoro-FastAPI** for fast CPU-only read-aloud inside Open WebUI, and **Breeze TTS 2** for GPU-accelerated voice cloning, voice design, and long-form chapter narration.

## Reading replies aloud with Kokoro-FastAPI

[Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) serves the 82M-parameter Kokoro model at `/v1/audio/speech` on the CPU, so reading replies aloud causes zero GPU contention. Enable it in `config.yaml`:

```yaml
tts:
  enabled: true
  voice: af_heart    # Default voice when a request omits one
```

`loki start` runs `loki-kokoro` on the internal Docker network (`http://kokoro:8880/v1`). On a 16-core CPU, Kokoro generates audio at roughly 5x real time using ~1.2 GiB of RAM.

### Open WebUI configuration

1. Open **Admin Panel > Settings > Audio**.
2. Configure TTS engine **OpenAI**, base URL `http://kokoro:8880/v1`, any placeholder API key, model `kokoro`, and a Kokoro voice (`a` American or `b` British, followed by `f` or `m`; `/v1/audio/voices` lists all voices).
3. Change **Response splitting** to **Paragraphs** so headings and list items play as distinct clips rather than merging with the next sentence.
4. Optional speaking rate: enter `{"speed": 1.2}` in **Parameters** (Kokoro accepts `0.25` to `4.0`). Clear `data/open-webui/cache/audio/speech` after changing speed because Open WebUI's audio cache key excludes speed parameters.

## Voice cloning and narration with Breeze TTS 2

[Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) is a 3B-parameter English and Mandarin speech model supporting zero-shot voice cloning from short audio recordings, voice design from natural-language descriptions, and tone instructions.

> **License restriction:** Breeze TTS 2 weights and generated audio are licensed for research and non-commercial use only (code is Apache-2.0). Clone only voices you have permission to use.

### Setup

Download the checkpoint (~7.7 GB, every file in `BreezeBlue/Breeze-TTS-2` except `assets/`) into `~/.llms/breeze/model`, then enable `speech:` in `config.yaml`:

```yaml
speech:
  enabled: true
  data_dir: ~/.llms/breeze   # model/ (checkpoint), library/ (voices and audio), cache/
  workers: 1                 # 2 runs two Breeze processes concurrently during narration jobs
  gpus: ["0"]                # Pin to GPU 1 on a dual-GPU host for zero-swap co-execution
  env: {}
```

`loki start` builds `loki-speech` (~30 GB, mostly the ROCm PyTorch base image) and serves Breeze Studio at `http://loki.local/breeze/`. The supervisor stays up across GPU swaps so the Studio UI, voice library, and saved outputs remain accessible while other models occupy the GPU.

### Startup, speed, and concurrency

- **Cold start:** ~45 s with a warm TorchInductor cache (~95 s on the first run), using ~9.6 GiB VRAM per worker.
- **Single-worker pace on RX 7900 XTX:** ~0.75x real time (~1.3 s wall time per second of audio) with `--fast-depth-decoder`. Studio delays playback start until buffered generation can finish ahead of playback and displays a progress bar and countdown.
- **Two workers (`workers: 2`):** Runs two Breeze processes concurrently during narration jobs (~21 GiB total VRAM on a 24 GiB card), raising measured RX 7900 XTX throughput from `0.79x` to `1.19x` real time (10 hours of narration in ~8.4 hours vs ~12.7 hours). The second worker starts with the narration job and stops when it finishes; interactive **Generate** always uses the first worker. If the second worker fails to start, the job continues on one worker.

### Using Breeze Studio (`/breeze/`)

- **Generate:** Accepts up to 60,000 characters, splits at sentence boundaries into chunks of at most 500 characters, streams 24 kHz mono PCM, and saves the combined recording. Optional fields: saved voice, tone instruction, `cfg_scale` (`1` to `6`; values above `1` require an instruction), and `seed`. Select or save a voice before generating multi-chunk text, because unconditioned generation invents a new voice per chunk.
- **Voices:** Upload a clean 3 to 120 second clip (the browser converts any playable audio to 24 kHz mono) with its exact transcript, or generate a two-sentence sample from an instruction and click **Save voice** to reuse that designed voice across sessions.
- **Narrate:** Converts up to 2,000,000 characters and 500 chapters into one audio file per chapter.
  - Mark chapters with `# Chapter title` (or `# Part title` followed by `## Chapter title` for multi-part books).
  - Import `.epub`, `.txt`, or `.md` files directly into the editor (PDF import is not supported). EPUB import follows the table of contents, omits front/back matter (copyright, contents, praise, index, bibliography), strips footnote markers, tables, figures, and optionally citations/URLs, repairs broken line wraps and stray control characters, and summarizes every edit count.
  - Jobs run inside the supervisor, so closing the browser does not interrupt them. **Stop** pauses a job and **Resume** continues from the last completed part without regenerating finished chapters.
  - Neighboring paragraphs combine up to 1,200 characters per part (staying safely under Breeze's 120 s frame cap). Every part uses the job's seed and undergoes automated quality checks (duration bounds, silence, >4 s gaps, length cap); failed parts retry up to three times with seed steps of `7,919`, attaching a warning if all attempts fail.
  - While a narration job runs, Breeze occupies its assigned GPU; overlapping API requests wait up to 2 minutes before returning HTTP `503`.
- **Library:** Lists saved clips and chapters with their parameters and exports WAV (master), M4A (128 kbps AAC), MP3 (128 kbps), or chapter zips with album/track tags. M4A and MP3 exports are mastered at 44.1 kHz to ACX audiobook targets (`-20 dB` RMS, peaks under `-3 dB`).

Like the rest of the LAN stack, Breeze Studio has no login and guards mutating endpoints with the custom `X-Loki-Studio` header to block cross-site form posts.
