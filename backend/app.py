"""Voice Studio backend.

Two engines:
  - mock:      generates placeholder audio (no model needed) so the editor works anywhere.
  - gpt-sovits: forwards to a running GPT-SoVITS api_v2.py (POST /tts).

Select with env VOICE_STUDIO_ENGINE=mock|gpt-sovits (default: auto-detect).
"""
import asyncio
import json
import os
import time
import uuid
import wave
import math
import io
import urllib.request
import urllib.parse
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AUDIO_DIR = DATA / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
VOICES_FILE = DATA / "voices.json"
PROJECTS_DIR = DATA / "projects"
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

GPT_SOVITS_URL = os.environ.get("GPT_SOVITS_URL", "http://127.0.0.1:9880").rstrip("/")
_loaded_weights: tuple[str, str] | None = None
ENGINE_ENV = os.environ.get("VOICE_STUDIO_ENGINE", "auto").lower()

app = FastAPI(title="Voice Studio API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# voices
# --------------------------------------------------------------------------- #
DEFAULT_VOICES = {
    "narrator": {
        "name": "旁白（示例）",
        "ref_audio_path": "",
        "prompt_text": "",
        "prompt_lang": "zh",
        "text_lang": "zh",
    }
}


def load_voices() -> dict:
    if VOICES_FILE.exists():
        try:
            return json.loads(VOICES_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    VOICES_FILE.write_text(json.dumps(DEFAULT_VOICES, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(DEFAULT_VOICES)


def current_engine() -> str:
    if ENGINE_ENV in ("mock", "gpt-sovits"):
        return ENGINE_ENV
    # auto: probe GPT-SoVITS api
    try:
        with urllib.request.urlopen(GPT_SOVITS_URL + "/docs", timeout=1.5) as r:
            if r.status == 200:
                return "gpt-sovits"
    except Exception:
        pass
    return "mock"


# --------------------------------------------------------------------------- #
# audio helpers
# --------------------------------------------------------------------------- #
def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    """samples: float32 mono/stereo in [-1, 1]."""
    if samples.ndim == 1:
        channels = 1
        data = samples
    else:
        channels = samples.shape[1]
        data = samples
    clipped = np.clip(data, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if ch > 1:
        data = data.reshape(-1, ch)
    return data, sr


def resample_linear(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or x.size == 0:
        return x
    n_out = int(round(len(x) * sr_to / sr_from))
    idx = np.linspace(0, len(x) - 1, n_out, dtype=np.float64)
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    frac = (idx - i0).astype(np.float32)
    if x.ndim == 1:
        return x[i0] * (1 - frac) + x[i1] * frac
    return x[i0] * (1 - frac)[:, None] + x[i1] * frac[:, None]


def mock_synthesize(text: str, mode: str, sr: int = 32000, seed: int | None = None) -> np.ndarray:
    """Voice-like placeholder: harmonic tone with syllable envelope.
    Whisper mode -> filtered noise. Deterministic per (text, seed).
    """
    if seed is None:
        seed = abs(hash(text)) % (2 ** 31)
    rng = np.random.default_rng(seed)
    dur = max(0.9, 0.18 * max(1, len(text)))
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    if mode in ("whisper", "breath"):
        noise = rng.standard_normal(n).astype(np.float32)
        # crude low-pass via moving average
        k = 24
        noise = np.convolve(noise, np.ones(k, dtype=np.float32) / k, mode="same")
        env = 0.55 + 0.45 * np.abs(np.sin(np.pi * 2.2 * t))
        sig = noise * env * 0.25
    else:
        # vary base pitch slightly by seed so "regenerate" gives a different take
        base = 160.0 + (seed % 90)
        f0 = base + 15.0 * np.sin(2 * np.pi * 0.8 * t)
        sig = np.zeros(n, dtype=np.float32)
        for h in range(1, 7):
            sig += np.sin(2 * np.pi * f0 * h * t) / (h * 1.4)
        env = np.clip(np.sin(np.pi * 2.4 * t), 0.05, 1.0) ** 0.6
        sig = sig * env * 0.16
    # fade in/out to avoid clicks
    fade = int(sr * 0.01)
    if n > 2 * fade:
        sig[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return sig.astype(np.float32)


def gpt_sovits_synthesize(text: str, voice: dict, mode: str, seed: int | None = None) -> bytes:
    global _loaded_weights
    gpt_path = voice.get("gpt_path", "")
    sovits_path = voice.get("sovits_path", "")
    if gpt_path and sovits_path and (gpt_path, sovits_path) != _loaded_weights:
        for endpoint, path in (("set_gpt_weights", gpt_path), ("set_sovits_weights", sovits_path)):
            query = urllib.parse.urlencode({"weights_path": path})
            with urllib.request.urlopen(f"{GPT_SOVITS_URL}/{endpoint}?{query}", timeout=120) as response:
                if response.status != 200:
                    raise RuntimeError(f"GPT-SoVITS 权重切换失败：{endpoint} {response.status}")
        _loaded_weights = (gpt_path, sovits_path)
    payload = {
        "text": text,
        "text_lang": voice.get("text_lang", "zh"),
        "ref_audio_path": voice.get("ref_audio_path", ""),
        "prompt_text": voice.get("prompt_text", ""),
        "prompt_lang": voice.get("prompt_lang", "zh"),
        "text_split_method": "cut5",
        "batch_size": 1,
        "media_type": "wav",
        "streaming_mode": False,
        "speed_factor": 1.0,
        "seed": seed if seed is not None else -1,
    }
    if mode in ("whisper", "breath"):
        # GPT-SoVITS has no whisper control token: rely on the reference audio
        # being a whisper sample (per-voice "whisper_ref" config in voices.json).
        if voice.get("whisper_ref_audio_path"):
            payload["ref_audio_path"] = voice["whisper_ref_audio_path"]
            payload["prompt_text"] = voice.get("whisper_prompt_text", payload["prompt_text"])
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        GPT_SOVITS_URL + "/tts",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        body = r.read()
    if not body.startswith(b"RIFF"):
        raise RuntimeError(f"GPT-SoVITS returned non-WAV response: {body[:200]!r}")
    return body


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class TTSReq(BaseModel):
    text: str
    voice: str = "narrator"
    mode: str = "normal"
    seed: int | None = None


class ParseReq(BaseModel):
    script: str
    default_role: str = "旁白"
    single_role: bool = False


class ExportClip(BaseModel):
    id: str
    audio_id: str | None = None
    start: float = 0.0
    trim_start: float = 0.0
    trim_end: float | None = None
    speed: float = 1.0
    pan: float = 0.0       # -1..1
    gain: float = 1.0
    distance: float = 0.0  # 0..5, 0 = at listener


class ExportReq(BaseModel):
    clips: list[ExportClip]
    duration: float | None = None


class ProjectSaveReq(BaseModel):
    name: str
    data: dict


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    return {
        "ok": True,
        "engine": current_engine(),
        "gpt_sovits_url": GPT_SOVITS_URL,
        "voices": len(load_voices()),
    }


@app.get("/api/voices")
def voices():
    return load_voices()


@app.post("/api/tts")
async def tts(req: TTSReq):
    voices_cfg = load_voices()
    voice = voices_cfg.get(req.voice)
    if voice is None:
        raise HTTPException(400, f"unknown voice: {req.voice}")
    if not req.text.strip():
        raise HTTPException(400, "text is required")

    engine = current_engine()
    aid = uuid.uuid4().hex[:12]
    out = AUDIO_DIR / f"{aid}.wav"
    seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "big")
    t0 = time.time()

    try:
        if engine == "gpt-sovits":
            raw = await asyncio.to_thread(gpt_sovits_synthesize, req.text, voice, req.mode, seed)
            out.write_bytes(raw)
            data, sr = read_wav(out)
        else:
            sr = 32000
            data = mock_synthesize(req.text, req.mode, sr, seed)
            write_wav(out, data, sr)
        dur = len(data) / sr
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"synthesis failed ({engine}): {e}")

    return {
        "id": aid,
        "url": f"/api/audio/{aid}",
        "duration": round(dur, 3),
        "sample_rate": sr,
        "engine": engine,
        "latency": round(time.time() - t0, 2),
        "seed": seed,
    }


@app.get("/api/audio/{aid}")
def audio(aid: str):
    if not all(ch.isalnum() or ch in "-_" for ch in aid):
        raise HTTPException(400, "bad id")
    p = AUDIO_DIR / f"{aid}.wav"
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(str(p), media_type="audio/wav")


@app.post("/api/parse")
def parse_script(req: ParseReq):
    """Rule-based script parser.

    Line formats:
      "角色：台词"
      "角色（whisper）：台词"
      "[breath] 台词" / "（叹气）台词"
    Returns clips with role/text/mode and zero durations (frontend fills them).
    """
    clips = []
    default_role = (req.default_role or "旁白").strip() or "旁白"
    for raw in req.script.splitlines():
        line = raw.strip()
        if not line:
            continue
        role = default_role
        mode = "normal"
        text = line
        if not req.single_role:
            # role prefix
            for sep in ("：", ":"):
                if sep in line:
                    head, tail = line.split(sep, 1)
                    if len(head) <= 16 and tail.strip():
                        role = head.strip()
                        text = tail.strip()
                    break
            # mode in role parens: (keyword to find, mode value)
            for kw, m in (
                ("whisper", "whisper"),
                ("耳语", "whisper"),
                ("悄悄话", "whisper"),
                ("breath", "breath"),
                ("气声", "breath"),
                ("呢喃", "breath"),
                ("sigh", "sigh"),
                ("叹气", "sigh"),
                ("laugh", "laugh"),
                ("笑", "laugh"),
            ):
                if kw in role.lower():
                    mode = m
                    role = role.replace(kw, "").strip("（）() ")
                    break
        # leading bracket tags
        if text.startswith("[") or text.startswith("（") or text.startswith("("):
            end = max(text.find("]"), text.find("）"), text.find(")"))
            if 0 < end < 12:
                tag = text[1:end].lower()
                if "whisper" in tag or "耳语" in tag or "悄悄" in tag:
                    mode = "whisper"
                elif "叹" in tag or "sigh" in tag:
                    mode = "sigh"
                elif "笑" in tag or "laugh" in tag:
                    mode = "laugh"
                elif "breath" in tag or "气" in tag or "呢喃" in tag:
                    mode = "breath"
                text = text[end + 1:].strip()
        if not text:
            continue
        clips.append({"role": role or default_role, "text": text, "mode": mode})
    return {"clips": clips}


def apply_speed(x: np.ndarray, speed: float) -> np.ndarray:
    """Naive resample-based speed change (pitch shifts, like a tape)."""
    if abs(speed - 1.0) < 1e-3 or len(x) < 2:
        return x
    n_out = max(1, int(len(x) / speed))
    idx = np.clip(np.arange(n_out) * speed, 0, len(x) - 1)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


@app.post("/api/export")
async def export_mix(req: ExportReq):
    """Mix clips into a stereo WAV with trim, speed, equal-power pan and distance."""
    SR = 48000
    clips = [c for c in req.clips if c.audio_id]
    if not clips:
        raise HTTPException(400, "no audio clips to export")

    placed = []
    max_end = 0.0
    for c in clips:
        p = AUDIO_DIR / f"{c.audio_id}.wav"
        if not p.exists():
            continue
        data, sr = read_wav(p)
        if data.ndim == 2:
            data = data.mean(axis=1)

        # trim in source seconds
        t0 = max(0.0, float(c.trim_start or 0.0))
        t1 = float(c.trim_end) if c.trim_end else len(data) / sr
        i0 = int(t0 * sr)
        i1 = min(len(data), int(t1 * sr))
        if i1 - i0 < 2:
            continue
        data = data[i0:i1]

        data = resample_linear(data, sr, SR)
        data = apply_speed(data, float(c.speed or 1.0))

        placed.append((c, data))
        max_end = max(max_end, c.start + len(data) / SR)

    total = req.duration or max_end
    total_n = max(1, int(math.ceil(total * SR)) + int(0.05 * SR))
    buf = np.zeros((total_n, 2), dtype=np.float32)

    for c, data in placed:
        start_n = int(max(0.0, c.start) * SR)
        end_n = min(total_n, start_n + len(data))
        if end_n <= start_n:
            continue
        seg = data[: end_n - start_n] * float(c.gain)
        pan = max(-1.0, min(1.0, c.pan))
        # equal-power pan
        angle = (pan + 1.0) * math.pi / 4.0
        lg = math.cos(angle)
        rg = math.sin(angle)
        atten = 1.0 / (1.0 + max(0.0, c.distance))
        buf[start_n:end_n, 0] += seg * lg * atten
        buf[start_n:end_n, 1] += seg * rg * atten

    out_id = uuid.uuid4().hex[:12]
    out = AUDIO_DIR / f"mix_{out_id}.wav"
    write_wav(out, buf, SR)
    return {"id": out_id, "url": f"/api/audio/mix_{out_id}", "duration": round(total_n / SR, 3)}


# --------------------------------------------------------------------------- #
# projects
# --------------------------------------------------------------------------- #
def safe_project_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise HTTPException(400, "project name is required")
    if len(name) > 64:
        raise HTTPException(400, "project name too long")
    if any(ch in name for ch in '\\/:*?"<>|'):
        raise HTTPException(400, "project name contains invalid characters")
    if name in (".", ".."):
        raise HTTPException(400, "invalid project name")
    return name


@app.get("/api/projects")
def list_projects():
    items = []
    for p in sorted(PROJECTS_DIR.glob("*.json")):
        try:
            stat = p.stat()
            saved_at = ""
            try:
                saved_at = json.loads(p.read_text(encoding="utf-8")).get("savedAt", "")
            except Exception:
                pass
            items.append({"name": p.stem, "savedAt": saved_at, "size": stat.st_size})
        except Exception:
            continue
    items.sort(key=lambda x: x.get("savedAt") or "", reverse=True)
    return items


@app.post("/api/projects")
def save_project(req: ProjectSaveReq):
    name = safe_project_name(req.name)
    payload = dict(req.data)
    payload["name"] = name
    payload["savedAt"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    path = PROJECTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"name": name, "savedAt": payload["savedAt"], "size": path.stat().st_size}


@app.get("/api/projects/{name}")
def load_project(name: str):
    name = safe_project_name(name)
    path = PROJECTS_DIR / f"{name}.json"
    if not path.exists():
        raise HTTPException(404, "project not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.delete("/api/projects/{name}")
def delete_project(name: str):
    name = safe_project_name(name)
    path = PROJECTS_DIR / f"{name}.json"
    if path.exists():
        path.unlink()
    return {"ok": True}


# GPT-SoVITS glue (dataset prep / training) — imported after `app` is fully defined
# because gsv_api imports shared helpers from this module.
from gsv_api import router as gsv_router  # noqa: E402

app.include_router(gsv_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
