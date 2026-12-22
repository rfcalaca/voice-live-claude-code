# voice-live-claude-code

Hands-free voice conversation with [Claude Code](https://docs.claude.com/en/docs/claude-code). Talk, Claude works in your project folder, and the answer is read back to you, sentence by sentence, while it is still being written.

Speech recognition and speech synthesis both run **locally** (Whisper and Kokoro). Only the text of your request goes to Claude, through the regular Claude Code CLI.

```
microphone -> VAD (end of speech) -> Whisper (local) -> claude -p (continuous session)
          -> streamed reply -> sentence splitter -> Kokoro TTS (local) -> speakers
```

## Features

- **Continuous session** – follow-up questions keep context (`--resume` under the hood).
- **Speaks while Claude is still writing** – the reply is cut into sentences and synthesized in a pipeline, so the first words come out quickly.
- **Built for listening** – markdown is stripped, code blocks are replaced by a short "I left the code on screen" notice, long output is not read.
- **Safe by default** – Claude runs with an explicit allowlist (read files, search, `git status/diff/log`). Anything else is denied, and the assistant tells you which tool was blocked. Widen it with `--allow`.
- **Portuguese and English** (`--lang pt|en`); easy to add more in the `LANGS` table.
- **Clear failure messages** – permission denials, empty replies and CLI errors are reported out loud and in the console instead of failing silently.

## Requirements

- Windows 11 (developed and tested there; the code avoids Windows-only calls where possible, but Linux/macOS are untested)
- Python 3.10+
- [Claude Code CLI](https://docs.claude.com/en/docs/claude-code), already logged in
- `ffplay` from [FFmpeg](https://ffmpeg.org/) on your `PATH`
- An NVIDIA GPU is recommended for Whisper `large-v3-turbo`; use `--device cpu` and a smaller `--whisper-model` otherwise

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Download the Kokoro model

The TTS server needs two files from the [kokoro-onnx releases](https://github.com/thewh1teagle/kokoro-onnx/releases) (model-files-v1.0):

```
models/kokoro-v1.0.onnx
models/voices-v1.0.bin
```

Or point `KOKORO_DIR` to another folder that contains them.

## Usage

```bash
python live.py --cwd path\to\your\project --lang en
# or double-click start.bat (extra arguments are forwarded)
```

The TTS server starts automatically on `127.0.0.1:3901`. Say **"quit assistant"** (or press Ctrl+C) to stop.

Useful options:

| Option | Meaning |
|---|---|
| `--cwd` | Folder Claude works in (default: current folder) |
| `--lang pt\|en` | Spoken language (Whisper, voice, prompts) |
| `--voice` | Kokoro voice, e.g. `af_heart`, `pm_alex`, `pf_dora` |
| `--mode` | Claude permission mode (`default`, `acceptEdits`, `plan`) |
| `--allow ...` | Tools Claude may use without asking |
| `--silence` | Seconds of silence that end an utterance (default `0.9`) |
| `--mic`, `--gain`, `--list` | Choose the microphone, boost its volume, list devices |
| `--device cpu` | Run Whisper on CPU |
| `--debug-log FILE` | Save the raw last Claude turn for troubleshooting |

Environment variables: `CLAUDE_BIN` (path to the Claude executable, if it is not on `PATH`), `KOKORO_DIR`, `VOICE_LIVE_TTS_URL`, `VOICE_LIVE_TTS_PORT`.

## Security notes

- The TTS server binds to `127.0.0.1` only and has no authentication. Do not expose it.
- `--mode bypassPermissions` or a wide `--allow` lets a spoken request run commands in your project. A misheard sentence is a real command, so keep the allowlist tight.
- Claude is started with `--setting-sources project,local --strict-mcp-config`, so your personal plugins, hooks and MCP servers are not loaded (they added ~20 s per turn). Project-level settings still apply.

## Known limitations

- Half-duplex: it does not listen while it is thinking or speaking, so there is no barge-in yet.
- End-of-speech detection is a simple VAD with a silence timeout; noisy rooms need `--vad 3` or a headset.

## Tests

```bash
python tests/test_sentences.py
```

The sentence splitter is dependency-free and covered by tests. The audio pipeline needs real hardware.

## License

MIT – see [LICENSE](LICENSE).
