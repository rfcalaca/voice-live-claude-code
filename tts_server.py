"""Local TTS server (Kokoro ONNX). POST /speak {text, voice?, speed?, lang?} -> audio/wav.

Model files are not in the repository; see README ("Download the Kokoro model").
Set KOKORO_DIR to the folder holding kokoro-v1.0.onnx and voices-v1.0.bin (default: ./models).
"""
import io
import os
from pathlib import Path

import onnxruntime as ort
import soundfile as sf
import uvicorn
from fastapi import FastAPI
from fastapi.responses import Response
from kokoro_onnx import Kokoro
from pydantic import BaseModel

MODELS = Path(os.environ.get("KOKORO_DIR", Path(__file__).parent / "models"))
PORT = int(os.environ.get("VOICE_LIVE_TTS_PORT", "3901"))

ort.preload_dlls()
session = ort.InferenceSession(
    str(MODELS / "kokoro-v1.0.onnx"),
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
kokoro = Kokoro.from_session(session, str(MODELS / "voices-v1.0.bin"))
kokoro.create("warming up", voice="af_heart", lang="en-us")  # warm up the GPU

app = FastAPI()


class Req(BaseModel):
    text: str
    voice: str = "af_heart"
    speed: float = 1.0
    lang: str = "en-us"


@app.get("/health")
def health():
    return {"ok": True, "providers": session.get_providers()}


@app.post("/speak")
def speak(r: Req):
    audio, sr = kokoro.create(r.text, voice=r.voice, speed=r.speed, lang=r.lang)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    # Bound to localhost only: the server has no authentication.
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
