"""Hands-free voice conversation with Claude Code.

Microphone -> VAD (end of speech) -> Whisper (local, GPU) -> `claude -p` (continuous session)
-> streamed reply, sentence by sentence -> local Kokoro TTS server -> audio.

Usage:  python live.py [--cwd FOLDER] [--lang pt|en] [--mode acceptEdits] [--silence 0.9]
Quit:   say "quit assistant" (or "encerrar assistente" in Portuguese) or press Ctrl+C.
"""
import argparse
import collections
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent

# --- CUDA 12 DLLs (cuBLAS/cuDNN) installed via pip for ctranslate2 (Windows) ---
if hasattr(os, "add_dll_directory"):
    for _bin in (HERE / ".venv" / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
        os.add_dll_directory(str(_bin))
        os.environ["PATH"] = str(_bin) + os.pathsep + os.environ["PATH"]

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
import webrtcvad  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from sentences import SentenceSplitter  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SR = 16000
FRAME_MS = 30
FRAME = SR * FRAME_MS // 1000  # 480 samples
TTS_URL = os.environ.get("VOICE_LIVE_TTS_URL", "http://127.0.0.1:3901")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW

# Per-language settings: Whisper hint, Kokoro voice/lang, prompts, phrases.
LANGS = {
    "pt": {
        "whisper": "pt",
        "tts_lang": "pt-br",
        "voice": "pm_alex",
        "hint": "Conversa técnica em português sobre programação: Claude, Git, Docker, deploy, testes.",
        "reply_in": "Portuguese",
        "ready": "Pronto, estou ouvindo.",
        "bye": "Até logo!",
        "working": "Um instante, estou trabalhando nisso.",
        "err_claude": "O Claude devolveu um erro. Detalhes no console.",
        "denied": "Não tive permissão para usar {tools}.",
        "empty": "Não veio nenhuma resposta. Pode repetir?",
        "err_generic": "Tive um erro ao falar com o Claude.",
        "quit": ("encerrar assistente", "encerrar", "tchau", "até logo"),
    },
    "en": {
        "whisper": "en",
        "tts_lang": "en-us",
        "voice": "af_heart",
        "hint": "Technical conversation about programming: Claude, Git, Docker, deploy, tests.",
        "reply_in": "English",
        "ready": "Ready, I'm listening.",
        "bye": "Goodbye!",
        "working": "One moment, I'm working on it.",
        "err_claude": "Claude returned an error. Details are in the console.",
        "denied": "I wasn't allowed to use {tools}.",
        "empty": "No reply came back. Could you repeat that?",
        "err_generic": "I had an error talking to Claude.",
        "quit": ("quit assistant", "quit", "goodbye", "exit"),
    },
}

# Whisper hallucinates these on silence/noise; drop them.
WHISPER_JUNK = (
    "legendas pela comunidade", "amara.org", "obrigado por assistir", "inscreva-se",
    "thanks for watching", "subtitles by", "please subscribe", "...",
)

DEFAULT_ALLOW = [
    "Read", "Grep", "Glob",
    "Bash(git status:*)", "Bash(git diff:*)", "Bash(git log:*)",
    "PowerShell(git status:*)", "PowerShell(git diff:*)", "PowerShell(git log:*)",
]


def system_prompt(cfg):
    return (
        "You are in a VOICE conversation: everything you write will be read aloud. "
        f"Reply in {cfg['reply_in']}, short and direct (1 to 3 sentences), as natural speech. "
        "No markdown, lists, tables, emojis, long paths or code blocks. "
        "If you run a task, say only the result and what matters; details stay on screen. "
        "If a decision is missing from the user, ask ONE short question."
    )


def find_claude():
    env = os.environ.get("CLAUDE_BIN")
    if env:
        return env
    found = shutil.which("claude")
    if found:
        return found
    sys.exit("Claude Code CLI not found. Install it or set CLAUDE_BIN to its path.")


def log(icon, msg):
    print(f"{icon} {msg}", flush=True)


# --- TTS ---------------------------------------------------------------------
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # bypass system proxy


def tts_up():
    try:
        with _opener.open(f"{TTS_URL}/health", timeout=2) as r:
            return b'"ok"' in r.read()
    except Exception:
        return False


def ensure_tts():
    if tts_up():
        return
    log("🔊", "starting the voice server (Kokoro)...")
    subprocess.Popen([sys.executable, str(HERE / "tts_server.py")], cwd=HERE, creationflags=NO_WINDOW)
    for _ in range(80):
        time.sleep(0.75)
        if tts_up():
            return
    sys.exit("Voice server did not start. Run `python tts_server.py` to see the error.")


def synthesize(text, voice, tts_lang):
    body = json.dumps({"text": text, "voice": voice, "lang": tts_lang}).encode()
    req = urllib.request.Request(f"{TTS_URL}/speak", data=body, headers={"Content-Type": "application/json"})
    with _opener.open(req, timeout=60) as r:
        return r.read()


class Speaker:
    """Two threads: synthesize sentences in order and play them in order (the next
    sentence is synthesized while the current one is still playing)."""

    def __init__(self, voice, tts_lang):
        self.voice, self.tts_lang = voice, tts_lang
        self.q_text = queue.Queue()
        self.q_audio = queue.Queue()
        self.speaking = threading.Event()
        self._pending = 0
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        threading.Thread(target=self._synth, daemon=True).start()
        threading.Thread(target=self._play, daemon=True).start()

    def say(self, text):
        text = text.strip()
        if not text:
            return
        with self._lock:
            self._pending += 1
            self._idle.clear()
        self.speaking.set()
        self.q_text.put(text)

    def wait(self):
        self._idle.wait()

    def _done(self):
        with self._lock:
            self._pending = max(0, self._pending - 1)
            if self._pending == 0:
                self.speaking.clear()
                self._idle.set()

    def _synth(self):
        while True:
            t = self.q_text.get()
            try:
                self.q_audio.put(synthesize(t, self.voice, self.tts_lang))
            except Exception as e:
                log("⚠️", f"TTS failure: {e}")
                self.q_audio.put(None)

    def _play(self):
        while True:
            wav = self.q_audio.get()
            if wav:
                f = Path(tempfile.gettempdir()) / f"voice-live-{time.time_ns()}.wav"
                f.write_bytes(wav)
                subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(f)])
                f.unlink(missing_ok=True)
            self._done()


# --- Claude ------------------------------------------------------------------
class Claude:
    def __init__(self, cwd, mode, allow, model, prompt, lang="en", debug_log=None):
        self.cwd, self.mode, self.allow, self.model = cwd, mode, allow, model
        self.prompt, self.lang, self.debug_log = prompt, lang, debug_log
        self.exe = find_claude()
        self.session = None

    def ask(self, text, on_say, on_tool=None):
        cmd = [
            self.exe, "-p", "--output-format", "stream-json", "--verbose",
            "--include-partial-messages", "--permission-mode", self.mode,
            "--append-system-prompt", self.prompt,
            # No user plugins/hooks/MCP: on their own they added ~20s per call.
            "--setting-sources", "project,local", "--strict-mcp-config", "--model", self.model,
        ]
        if self.allow:
            cmd += ["--allowedTools", *self.allow]
        if self.session:
            cmd += ["--resume", self.session]
        env = dict(os.environ, CLAUDE_VOICE_LIVE="1")
        p = subprocess.Popen(
            cmd, cwd=self.cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
        )
        err_tail = []
        threading.Thread(target=lambda: err_tail.extend(p.stderr.readlines()[-5:]), daemon=True).start()
        p.stdin.write(text)
        p.stdin.close()
        splitter = SentenceSplitter(self.lang)
        spoke = False
        self.result, self.error, self.denied = "", None, []
        raw = open(self.debug_log, "w", encoding="utf-8") if self.debug_log else None
        for line in p.stdout:
            if raw:
                raw.write(line)
            try:
                ev = json.loads(line)
            except Exception:
                continue
            t = ev.get("type")
            if t == "system" and ev.get("session_id"):
                self.session = ev["session_id"]
            elif t == "stream_event":
                e = ev.get("event", {})
                block = e.get("content_block", {})
                if e.get("type") == "content_block_start" and block.get("type") == "tool_use" and on_tool:
                    on_tool(block.get("name", "tool"))
                d = e.get("delta", {})
                if e.get("type") == "content_block_delta" and d.get("type") == "text_delta":
                    for s in splitter.feed(d.get("text", "")):
                        spoke = True
                        on_say(s)
            elif t == "result":
                if ev.get("session_id"):
                    self.session = ev["session_id"]
                self.result = ev.get("result") or ""
                if ev.get("is_error") or ev.get("subtype") not in (None, "success"):
                    self.error = f'{ev.get("subtype")}: {self.result}'[:200]
                for d in ev.get("permission_denials", []) or []:
                    self.denied.append(d.get("tool_name", "?"))
        for s in splitter.finish():
            spoke = True
            on_say(s)
        p.wait()
        if raw:
            raw.close()
        if p.returncode not in (0, None) and not spoke and not self.error:
            time.sleep(0.2)  # let the stderr reader finish
            detail = " ".join(l.strip() for l in err_tail)[:200]
            self.error = f"claude exited with code {p.returncode}: {detail}"
        if not spoke and self.result and not self.error:
            # Fallback: streaming carried no text, but the final result has it.
            fb = SentenceSplitter(self.lang)
            for s in fb.feed(self.result + "\n") + fb.finish():
                spoke = True
                on_say(s)
        return spoke


# --- Microphone + VAD + Whisper ---------------------------------------------
def listen_utterance(q_audio, vad, silence_s, busy):
    """Block until one full utterance is captured; returns float32 16 kHz audio."""
    pre = collections.deque(maxlen=10)  # ~300 ms before speech starts
    voiced = []
    speaking = False
    quiet = 0
    n_voiced = 0
    max_quiet = int(silence_s * 1000 / FRAME_MS)
    window = collections.deque(maxlen=10)
    while True:
        frame = q_audio.get()
        if busy():
            pre.clear(); voiced = []; speaking = False; quiet = 0; n_voiced = 0; window.clear()
            continue
        is_speech = vad.is_speech(frame, SR)
        if not speaking:
            pre.append(frame)
            window.append(is_speech)
            if sum(window) >= 7:
                speaking = True
                voiced = list(pre)
                quiet = 0
                n_voiced = sum(window)
        else:
            voiced.append(frame)
            if is_speech:
                quiet = 0
                n_voiced += 1
            else:
                quiet += 1
            if quiet >= max_quiet:
                if n_voiced >= 8:  # ignore short clicks
                    return np.frombuffer(b"".join(voiced), dtype=np.int16).astype(np.float32) / 32768.0
                pre.clear(); voiced = []; speaking = False; quiet = 0; n_voiced = 0; window.clear()


def transcribe(model, pcm, cfg):
    segs, _ = model.transcribe(
        pcm, language=cfg["whisper"], beam_size=1, vad_filter=False,
        condition_on_previous_text=False, initial_prompt=cfg["hint"],
    )
    parts = [s.text.strip() for s in segs if s.no_speech_prob <= 0.6]
    text = " ".join(parts).strip()
    low = text.lower()
    if len(text) < 2 or any(j in low for j in WHISPER_JUNK):
        return ""
    return text


def main():
    ap = argparse.ArgumentParser(description="Hands-free voice conversation with Claude Code")
    ap.add_argument("--cwd", default=os.getcwd(), help="folder Claude works in (default: current folder)")
    ap.add_argument("--lang", default="pt", choices=sorted(LANGS), help="spoken language")
    ap.add_argument("--voice", default=None, help="Kokoro voice (default depends on --lang)")
    ap.add_argument("--mode", default="acceptEdits", help="Claude permission mode (default, acceptEdits, plan)")
    ap.add_argument("--silence", type=float, default=0.9, help="seconds of silence that end an utterance")
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--claude-model", default="sonnet", help="sonnet, opus, haiku")
    ap.add_argument("--mic", default=None, help="microphone index or part of its name (see --list)")
    ap.add_argument("--gain", type=float, default=1.0, help="microphone volume multiplier (e.g. 3)")
    ap.add_argument("--list", action="store_true", help="list microphones and exit")
    ap.add_argument("--vad", type=int, default=2, choices=[0, 1, 2, 3], help="VAD aggressiveness")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Whisper device")
    ap.add_argument("--debug-log", default=None, help="write the last raw Claude turn to this file")
    ap.add_argument("--allow", nargs="*", default=DEFAULT_ALLOW, help="tools Claude may use without asking")
    a = ap.parse_args()

    if a.list:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and d["hostapi"] == 0:
                print(i, d["name"])
        return

    cfg = LANGS[a.lang]
    voice = a.voice or cfg["voice"]
    ensure_tts()
    log("🧠", f"loading Whisper ({a.whisper_model}) on {a.device}...")
    model = WhisperModel(a.whisper_model, device=a.device, compute_type="float16" if a.device == "cuda" else "int8")
    model.transcribe(np.zeros(SR, dtype=np.float32), language=cfg["whisper"])  # warm up

    speaker = Speaker(voice, cfg["tts_lang"])
    claude = Claude(a.cwd, a.mode, a.allow, a.claude_model, system_prompt(cfg), a.lang, a.debug_log)
    vad = webrtcvad.Vad(a.vad)
    q_audio = queue.Queue()
    thinking = threading.Event()

    def callback(indata, frames, t, status):
        if a.gain != 1.0:
            x = np.frombuffer(bytes(indata), dtype=np.int16).astype(np.float32) * a.gain
            q_audio.put(np.clip(x, -32768, 32767).astype(np.int16).tobytes())
        else:
            q_audio.put(bytes(indata))

    dev = None
    if a.mic is not None:
        dev = int(a.mic) if a.mic.isdigit() else a.mic
    stream = sd.RawInputStream(samplerate=SR, blocksize=FRAME, channels=1, dtype="int16", callback=callback, device=dev)
    busy = lambda: thinking.is_set() or speaker.speaking.is_set()  # half-duplex: don't listen while speaking

    speaker.say(cfg["ready"])
    speaker.wait()
    log("🎤", f"Listening. Folder: {a.cwd} | mode: {a.mode} | say '{cfg['quit'][0]}' to quit.")
    with stream:
        while True:
            while not q_audio.empty():  # drop audio captured while it was speaking/thinking
                q_audio.get_nowait()
            pcm = listen_utterance(q_audio, vad, a.silence, busy)
            t0 = time.time()
            text = transcribe(model, pcm, cfg)
            if not text:
                continue
            log("📝", f"{text}  ({time.time() - t0:.1f}s to transcribe)")
            norm = re.sub(r"[^\w ]", "", text.lower()).strip()
            if norm in cfg["quit"]:
                speaker.say(cfg["bye"])
                speaker.wait()
                return
            thinking.set()
            try:
                warned = {"v": False}

                def on_say(s):
                    log("🤖", s)
                    speaker.say(s)

                def on_tool(name):
                    log("🔧", f"using {name}...")
                    if not warned["v"]:
                        warned["v"] = True
                        speaker.say(cfg["working"])

                spoke = claude.ask(text, on_say, on_tool)
                if claude.error:
                    log("⚠️", f"Claude returned an error: {claude.error}")
                    speaker.say(cfg["err_claude"])
                elif claude.denied and not spoke:
                    tools = ", ".join(sorted(set(claude.denied)))
                    log("🔒", f"permission denied for: {tools}")
                    speaker.say(cfg["denied"].format(tools=tools))
                elif not spoke:
                    log("⚠️", "No text in the reply (use --debug-log to inspect the raw turn)")
                    speaker.say(cfg["empty"])
            except Exception as e:
                log("⚠️", f"error: {e}")
                speaker.say(cfg["err_generic"])
            finally:
                speaker.wait()
                thinking.clear()
            log("🎤", "Listening...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
