# Local Voice Agent — Setup Guide

## Prerequisites

- macOS (Apple Silicon)
- [uv](https://docs.astral.sh/uv/) — Python package manager
- [Cactus](https://cactuscompute.com/) — local LLM engine (installed via Homebrew)

```bash
brew install cactus-compute/cactus/cactus   # already done
```

---

## 1. Install Python dependencies

```bash
uv sync
```

---

## 2. Build Cactus Python bindings

The brew install gives you the CLI only. To use Cactus from Python you need to
compile the shared library (a `.dylib` — macOS's version of a compiled binary
that Python loads at runtime via `ctypes`):

```bash
cactus build --python
```

This produces `libcactus.dylib` inside the brew Cellar. Run it once; re-run
only after upgrading Cactus.

Then add the Cactus Python package to this uv project. The `--no-deps` flag
skips Cactus's own heavy ML deps (torch, transformers) — we only need the
`ctypes` FFI layer, which is stdlib:

```bash
uv add $(brew --prefix cactus-compute/cactus/cactus)/libexec/python --no-deps
```

After this, import with:

```python
from src.cactus import cactus_init, cactus_complete, cactus_destroy
```

> **Note:** if you run `brew upgrade cactus`, re-run both `cactus build --python`
> and the `uv add` command above so the path stays current.

---

## 3. Download Gemma 4

Two variants are available — pick one:

| Model | Size | Notes |
|-------|------|-------|
| `google/gemma-4-E2B-it` | ~2B effective | Faster, less RAM |
| `google/gemma-4-E4B-it` | ~4B effective | More capable |

```bash
cactus download google/gemma-4-E2B-it
```

Both support tool calling (`tools` capability), which is required for the agent
layer. Default precision is INT4; pass `--precision INT8` for higher quality.

---

## 4. Add a wake sound (optional)

Drop any `.wav` file at `assets/ding.wav`. If the file is absent the agent falls
back to a generated 880 Hz beep automatically.

---

## 5. Run the agent

```bash
uv run python main.py
```

Say **"Penguin"** or **"Hey Penguin"** to activate. You will hear the ding (or
beep), speak your command, and the transcription will print once silence is
detected or the 30 s timeout is reached.

Press `Ctrl+C` to stop.

---

## 6. Configuration

All tunable parameters live in `config.yaml`. Key values:

| Key | Default | What it controls |
|-----|---------|-----------------|
| `wake_word.model` | `whisper-small-mlx` | Model used for passive listening |
| `recording.model` | `whisper-large-v3-turbo` | Model used to transcribe your command |
| `recording.max_duration` | `30.0` | Hard recording timeout (seconds) |
| `recording.vad_aggressiveness` | `2` | VAD sensitivity 0–3 (higher = more aggressive) |
| `recording.silence_duration` | `1.5` | Seconds of silence that ends recording |
| `pipeline.cooldown` | `2.0` | Seconds before re-entering passive mode |

---

## 7. Gemma 4 integration (next step — not yet implemented)

Once wired in, the pipeline will pass the transcribed command to Gemma 4 via
the Cactus Python FFI. The real API signature (from `src/cactus.py`):

```python
import json
from src.cactus import cactus_init, cactus_complete, cactus_destroy

# Initialise once at startup (model_path, corpus_dir, cache_index)
WEIGHTS = str(Path.home() / ".cache/cactus/gemma-4-e4b-it")
model = cactus_init(WEIGHTS, None, False)

# Call after transcription
messages_json = json.dumps([{"role": "user", "content": command_text}])
options_json  = json.dumps({"temperature": 0.7, "max_tokens": 512})
tools_json    = json.dumps([...])   # or None for plain chat

response_str = cactus_complete(
    model,
    messages_json,
    options_json,
    tools_json,
    callback=None,   # pass a fn(token, id) for streaming
)
response = json.loads(response_str)

# Teardown on exit
cactus_destroy(model)
```

`cactus_complete` returns a JSON string. Tool calls are included in the
response object when `tools_json` is supplied.

The integration point in code is at the bottom of `_do_transcribe_and_cooldown`
in [agent/pipeline.py](agent/pipeline.py), after the `print(f"[command] ...")`
line.

---

## Project structure

```
Local_Voice_Agent/
├── main.py                  # entry point
├── config.yaml              # all tunable parameters
├── SETUP.md                 # this file
├── pyproject.toml
├── agent/
│   ├── pipeline.py          # state machine + main loop
│   ├── vad.py               # end-of-speech detection (webrtcvad)
│   └── audio.py             # ding.wav playback / beep fallback
├── assets/
│   └── ding.wav             # (optional) wake sound
└── docs/
    └── 2026-05-13-progress.md
```
