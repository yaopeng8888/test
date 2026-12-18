"""GPT-SoVITS glue layer.

This module does NOT reimplement GPT-SoVITS. It calls the official scripts in a
configured GPT-SoVITS checkout:

  slicing : python -s tools/slice_audio.py <inp> <opt> <threshold> <min_length>
            <min_interval> <hop_size> <max_sil_kept> <max> <alpha> <ipart> <nparts>
  ASR     : python -s tools/asr/funasr_asr.py -i <inp> -o <opt> -s <size> -l <lang> -p <precision>
  train s1: python -s GPT_SoVITS/s1_train.py --config_file <yaml>
  train s2: python -s GPT_SoVITS/s2_train.py --config <json>

Reference: RVC-Boss/GPT-SoVITS webui.py (commands above copied from it).
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app import DATA, VOICES_FILE, load_voices

router = APIRouter(prefix="/api/gsv")

CONFIG_FILE = DATA / "gsv_config.json"
DATASETS_DIR = DATA / "datasets"
TRAIN_LOG = DATA / "train.log"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CONFIG = {
    "root": "",
    "python_exe": "",
    "version": "v2",
}

# official script relative paths
SCRIPTS = {
    # thin soundfile-backed entry around the official tools/slicer2.py
    "slice": "tools/run_slice.py",
    "asr": "tools/asr/funasr_asr.py",
    "s1": "GPT_SoVITS/s1_train.py",
    "s2": "GPT_SoVITS/s2_train.py",
    "s2_v3": "GPT_SoVITS/s2_train_v3_lora.py",
    "uvr5": "uvr5_pipeline.py",
    "denoise": "tools/cmd-denoise.py",
}

train_state = {"running": False, "pid": None, "start": None, "cmd": "", "returncode": None}

# --------------------------------------------------------------------------- #
# streaming jobs (data prep)
# --------------------------------------------------------------------------- #
JOBS: dict[str, dict] = {}
LOGS_DIR = DATA / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
WORKSPACE = DATA.parents[3] if len(DATA.parents) > 3 else DATA.parent


def rel_path(p: Path) -> str:
    """Display path relative to the dsh_work workspace when possible."""
    try:
        return p.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except Exception:
        return str(p)


def append_job_log(job: dict, line: str):
    try:
        with open(job["log"], "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    # also echo to the backend console (bat window) without failing on encoding
    try:
        print(line, flush=True)
    except Exception:
        try:
            sys.stdout.buffer.write(line.encode("utf-8", "replace") + b"\n")
            sys.stdout.buffer.flush()
        except Exception:
            pass


def start_job(kind: str, dataset: str, worker) -> dict:
    """Run `worker(log)` in a background thread; return a job handle."""
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id, "kind": kind, "dataset": dataset,
        "status": "running", "started": time.time(), "ended": None,
        "result": None, "error": None,
        "log": str(LOGS_DIR / f"{job_id}.log"),
    }
    JOBS[job_id] = job

    def log(line: str):
        append_job_log(job, line)

    def runner():
        try:
            job["result"] = worker(log)
            job["status"] = "done"
        except Exception as e:
            job["error"] = str(e)
            job["status"] = "error"
            log(f"ERROR: {e}")
        finally:
            job["ended"] = time.time()

    threading.Thread(target=runner, daemon=True).start()
    return {"job_id": job_id}


def run_stream(cmd, cwd: str, env: dict, log, shell: bool = False):
    """Run a child process and forward its output line by line.

    Returns (returncode, output_tail). stderr is merged into stdout so the UI
    and the console see the same stream (tqdm progress bars included).
    """
    env = dict(env)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    shown = cmd if isinstance(cmd, str) else " ".join(f'"{c}"' for c in cmd)
    log(f"$ {shown}")
    p = subprocess.Popen(
        cmd, cwd=cwd, env=env, shell=shell,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    lines = []
    try:
        # readline() instead of iterating the TextIOWrapper: iteration buffers
        # ahead, which would delay tqdm/progress lines until the process ends.
        while True:
            raw = p.stdout.readline()
            if not raw:
                break
            line = raw.rstrip("\r\n")
            if line:
                lines.append(line)
                log(line)
        p.wait()
    finally:
        if p.stdout:
            try:
                p.stdout.close()
            except Exception:
                pass
    return p.returncode, "\n".join(lines)


def job_summary(job: dict) -> dict:
    return {k: v for k, v in job.items() if k != "log"}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    log_file = Path(job["log"])
    lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines() if log_file.exists() else []
    return {**job_summary(job), "lines": lines[-500:]}


@router.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")

    async def gen():
        path = Path(job["log"])
        pos = 0
        buf = ""
        while True:
            if path.exists():
                with path.open("r", encoding="utf-8", errors="ignore") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
                text = buf + chunk
                parts = text.split("\n")
                buf = parts.pop()
                for line in parts:
                    if line.strip():
                        yield f"data: {json.dumps({'line': line}, ensure_ascii=False)}\n\n"
            if job["status"] in ("done", "error"):
                if buf.strip():
                    yield f"data: {json.dumps({'line': buf}, ensure_ascii=False)}\n\n"
                payload = {"status": job["status"], "result": job["result"], "error": job["error"]}
                yield f"event: done\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                break
            await asyncio.sleep(0.2)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            return {**DEFAULT_CONFIG, **cfg}
        except Exception:
            pass
    return dict(DEFAULT_CONFIG)


def save_config(cfg: dict):
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def py_exe(cfg: dict) -> str:
    p = cfg.get("python_exe") or sys.executable
    return p


def script_path(cfg: dict, key: str) -> Path:
    root = Path(cfg.get("root") or "")
    rel = SCRIPTS[key]
    return root / rel


def sub_env(cfg: dict) -> dict:
    """Environment for GSV subprocesses: keep model caches inside the repo.

    The default `~/.cache/modelscope` can be non-writable on Windows; ASR and
    denoise download models through modelscope, so point the cache at the GSV
    checkout instead.
    """
    env = os.environ.copy()
    root = Path(cfg.get("root") or ".")
    cache = root / ".cache" / "modelscope"
    home = root / ".modelscope"
    cache.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    env["MODELSCOPE_CACHE"] = str(cache)
    env["MODELSCOPE_HOME"] = str(home)
    env.setdefault("HF_HOME", str(root / ".cache" / "huggingface"))
    return env


def require_gsv(cfg: dict, *keys: str):
    root = cfg.get("root", "")
    if not root or not Path(root).is_dir():
        raise HTTPException(400, "未配置 GPT-SoVITS 根目录，请先在「设置」里填写")
    for k in keys:
        p = script_path(cfg, k)
        if not p.exists():
            raise HTTPException(400, f"缺少官方脚本：{p}")


class GsvConfig(BaseModel):
    root: str
    python_exe: str = ""
    version: str = "v2"


@router.get("/config")
def get_config():
    cfg = load_config()
    root = cfg.get("root", "")
    present = {}
    for k, rel in SCRIPTS.items():
        present[k] = bool(root and (Path(root) / rel).exists())
    return {**cfg, "scripts": present, "configured": bool(root and Path(root).is_dir())}


@router.post("/config")
def set_config(req: GsvConfig):
    cfg = {"root": req.root.strip(), "python_exe": req.python_exe.strip(), "version": req.version}
    save_config(cfg)
    return get_config()


# --------------------------------------------------------------------------- #
# datasets
# --------------------------------------------------------------------------- #
def safe_name(name: str) -> str:
    name = (name or "").strip()
    if not name or len(name) > 64 or any(c in name for c in '\\/:*?"<>|') or name in (".", ".."):
        raise HTTPException(400, "非法数据集名称")
    return name


def dset(name: str) -> Path:
    return DATASETS_DIR / safe_name(name)


def wavs_in(p: Path):
    return sorted([x for x in p.iterdir() if x.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a")]) if p.exists() else []


def clear_downstream(base: Path):
    """Drop artifacts derived from an old clean/clip set."""
    for sub in ("sliced", "denoised", "asr"):
        d = base / sub
        if d.exists():
            shutil.rmtree(d)
    for f in ("label.list", "nonlang.list", "excluded.list"):
        p = base / f
        if p.exists():
            p.unlink()


def clear_clean(base: Path):
    d = base / "clean"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def adopt_final(base: Path, final_dir: Path) -> list[str]:
    finals = wavs_in(final_dir)
    if not finals:
        raise HTTPException(500, "UVR5 未产出 clean 人声文件")
    clean_dir = clear_clean(base)
    cleaned = []
    for f in finals:
        shutil.copy2(f, clean_dir / f.name)
        cleaned.append(f.name)
    clear_downstream(base)
    return cleaned


@router.get("/datasets")
def list_datasets():
    out = []
    for d in sorted(DATASETS_DIR.iterdir()) if DATASETS_DIR.exists() else []:
        if not d.is_dir():
            continue
        raw = wavs_in(d / "raw")
        clean = wavs_in(d / "clean")
        denoised = wavs_in(d / "denoised")
        sliced = wavs_in(d / "sliced")
        label = d / "label.list"
        nonlang = d / "nonlang.list"
        nonlang_n = len([x for x in nonlang.read_text(encoding="utf-8").splitlines() if x.strip()]) if nonlang.exists() else 0
        out.append({
            "name": d.name,
            "raw": len(raw),
            "clean": len(clean),
            "denoised": len(denoised),
            "sliced": len(sliced),
            "labeled": label.exists(),
            "nonlang": nonlang_n,
            "duration_hint": round(len(sliced) * 3.0 / 60, 2),  # rough
        })
    return out


@router.get("/datasets/{name}/paths")
def dataset_paths(name: str):
    """Default input/output locations for the prep UI (relative + absolute)."""
    name = safe_name(name)
    base = dset(name)
    cfg = load_config()
    gsv = Path(cfg.get("root") or "")
    uvr_root = (gsv / "output" / "uvr5_opt" / name) if cfg.get("root") else None

    def entry(p: Path) -> dict:
        return {"rel": rel_path(p), "abs": str(p)}

    out = {
        "dataset": {
            "root": entry(base),
            "raw": entry(base / "raw"),
            "clean": entry(base / "clean"),
            "sliced": entry(base / "sliced"),
            "denoised": entry(base / "denoised"),
            "asr": entry(base / "asr"),
            "label": entry(base / "label.list"),
            "nonlang": entry(base / "nonlang.list"),
            "excluded": entry(base / "excluded.list"),
        },
        "uvr5": {
            "root": entry(uvr_root) if uvr_root else None,
            "final": entry(uvr_root / "final") if uvr_root else None,
            "models": entry(uvr_root / "models") if uvr_root else None,
            "chain": {
                "vocal": entry(uvr_root / "1_vocal") if uvr_root else None,
                "dereverb": entry(uvr_root / "2_dereverb") if uvr_root else None,
                "deecho": entry(uvr_root / "3_deecho") if uvr_root else None,
            },
        },
    }
    return out


@router.post("/datasets/{name}/upload")
async def upload_raw(name: str, files: list[UploadFile] = File(...)):
    name = safe_name(name)
    raw = dset(name) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        suffix = Path(f.filename or "").suffix.lower()
        if suffix not in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
            continue
        # keep the original stem so the UVR5 chain can use it as the stable key
        stem = Path(f.filename or "audio").stem
        safe_stem = "".join(ch for ch in stem if ch.isalnum() or ch in "-_")[:48] or uuid.uuid4().hex[:8]
        dest = raw / f"{safe_stem}{suffix}"
        n = 1
        while dest.exists():
            dest = raw / f"{safe_stem}_{n}{suffix}"
            n += 1
        with dest.open("wb") as w:
            shutil.copyfileobj(f.file, w)
        saved.append(dest.name)
    return {"name": name, "saved": saved, "count": len(saved)}


class ImportReq(BaseModel):
    path: str


@router.post("/datasets/{name}/import")
def import_folder(name: str, req: ImportReq):
    """Import audio files from a local folder (mirrors the official folder path input)."""
    name = safe_name(name)
    src = Path(req.path.strip().strip('"').strip("'"))
    if not src.is_dir():
        raise HTTPException(400, f"文件夹不存在：{src}")
    raw = dset(name) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in sorted(src.iterdir()):
        if not f.is_file() or f.suffix.lower() not in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
            continue
        stem = "".join(ch for ch in f.stem if ch.isalnum() or ch in "-_")[:48] or uuid.uuid4().hex[:8]
        dest = raw / f"{stem}{f.suffix.lower()}"
        n = 1
        while dest.exists():
            dest = raw / f"{stem}_{n}{f.suffix.lower()}"
            n += 1
        shutil.copy2(f, dest)
        saved.append(dest.name)
    if not saved:
        raise HTTPException(400, "该文件夹里没有可用音频（wav/mp3/flac/ogg/m4a）")
    return {"name": name, "saved": saved, "count": len(saved)}


class Uvr5Req(BaseModel):
    model: str = ""
    source: str = "raw"


@router.get("/uvr5/models")
def uvr5_models():
    """List UVR5 models installed in the GSV checkout (same rule as official WebUI)."""
    cfg = load_config()
    root = Path(cfg.get("root") or "")
    weights = root / "tools" / "uvr5" / "uvr5_weights"
    models = []
    if weights.is_dir():
        for p in sorted(weights.iterdir()):
            if p.is_file() and (p.suffix in (".pth", ".ckpt")):
                name = p.stem
            elif p.is_dir() and "onnx" in p.name:
                name = p.name
            else:
                continue
            low = name.lower()
            if "deecho" in low:
                kind = "deecho"
            elif "dereverb" in low or "onnx" in low:
                kind = "dereverb"
            else:
                kind = "vocal"
            models.append({"name": name, "kind": kind, "path": str(p)})
    return {"models": models, "root": str(weights)}


@router.post("/datasets/{name}/uvr5")
def uvr5_dataset(name: str, req: Uvr5Req):
    """Run UVR5 on the dataset.

    - req.model empty  -> one-click recommended chain (vocal -> dereverb -> de-echo)
    - req.model set    -> run only that model (official single-model flow), input
                          is req.source (raw/ or current clean/)
    """
    name = safe_name(name)
    cfg = load_config()
    require_gsv(cfg, "uvr5")
    base = dset(name)
    root = Path(cfg["root"])
    out_root = root / "output" / "uvr5_opt"

    if req.model:
        if req.source not in ("raw", "clean"):
            raise HTTPException(400, "source 只能是 raw 或 clean")
        src = base / req.source
        if not wavs_in(src):
            raise HTTPException(400, f"{req.source}/ 没有音频")
        cmd = [
            py_exe(cfg), str(script_path(cfg, "uvr5")), str(src),
            "--name", name, "--out", str(out_root),
            "--py", py_exe(cfg),
            "--single", "--model", req.model,
        ]
    else:
        raw = base / "raw"
        if not wavs_in(raw):
            raise HTTPException(400, "没有原始素材，请先上传")
        cmd = [
            py_exe(cfg), str(script_path(cfg, "uvr5")), str(raw),
            "--name", name, "--out", str(out_root),
            "--py", py_exe(cfg),
        ]

    def worker(log):
        code, out = run_stream(cmd, str(root), sub_env(cfg), log)
        if code != 0:
            raise RuntimeError(f"UVR5 失败：{out[-1200:]}")
        cleaned = adopt_final(base, out_root / name / "final")
        log(f"UVR5 完成：{len(cleaned)} 个 clean 人声 -> {rel_path(base / 'clean')}")
        return {
            "name": name,
            "model": req.model or "chain",
            "clean": len(cleaned),
            "files": cleaned[:20],
            "clean_dir": str(base / "clean"),
            "chain_dir": str(out_root / name),
            "cleared": ["sliced", "denoised", "asr", "label.list", "nonlang.list", "excluded.list"],
        }

    return start_job("uvr5", name, worker)


# Official webui slice defaults (threshold/min_length/min_interval/hop_size/
# max_sil_kept/max_amp/alpha). The nonlang preset keeps soft breaths, sighs and
# whispers: lower silence threshold, much shorter minimum clip, shorter pause
# needed for a cut, and less silence padding.
SLICE_PRESETS = {
    "speech": {
        "threshold": -34, "min_length": 4000, "min_interval": 300,
        "hop_size": 10, "max_sil_kept": 500, "max_amp": 0.9, "alpha": 0.25,
    },
    "nonlang": {
        "threshold": -50, "min_length": 600, "min_interval": 150,
        "hop_size": 10, "max_sil_kept": 150, "max_amp": 0.9, "alpha": 0.25,
    },
}


class SliceReq(BaseModel):
    preset: str = "speech"
    threshold: int | None = None
    min_length: int | None = None
    min_interval: int | None = None
    hop_size: int | None = None
    max_sil_kept: int | None = None
    max_amp: float | None = None
    alpha: float | None = None


def resolve_slice_params(req: SliceReq) -> dict:
    if req.preset not in SLICE_PRESETS:
        raise HTTPException(400, f"未知切分预设：{req.preset}")
    p = dict(SLICE_PRESETS[req.preset])
    for k in p:
        v = getattr(req, k)
        if v is not None:
            p[k] = v
    if not (p["min_length"] >= p["min_interval"] >= p["hop_size"]):
        raise HTTPException(400, "参数需满足 min_length ≥ min_interval ≥ hop_size")
    if p["max_sil_kept"] < p["hop_size"]:
        raise HTTPException(400, "参数需满足 max_sil_kept ≥ hop_size")
    if not (0 < p["max_amp"] <= 1) or not (0 <= p["alpha"] <= 1):
        raise HTTPException(400, "max_amp 需在 (0,1]，alpha 需在 [0,1]")
    return p


@router.post("/datasets/{name}/slice")
def slice_dataset(name: str, req: SliceReq):
    name = safe_name(name)
    cfg = load_config()
    require_gsv(cfg, "slice")
    base = dset(name)
    # prefer clean/ (output of UVR5 chain) if it exists, else raw/
    src = base / "clean" if wavs_in(base / "clean") else base / "raw"
    sliced = base / "sliced"
    inp_files = wavs_in(src)
    if not inp_files:
        raise HTTPException(400, "没有可用素材（先上传，或先跑 UVR5 得到 clean 人声）")

    p = resolve_slice_params(req)

    def worker(log):
        # a fresh slice pass invalidates everything derived from the old clips
        clear_downstream(base)
        sliced.mkdir(parents=True, exist_ok=True)
        log(f"输入：{rel_path(src)} -> 输出：{rel_path(sliced)}")

        for i, f in enumerate(inp_files):
            # official positional args:
            # inp opt threshold min_length min_interval hop_size max_sil_kept
            # _max alpha i_part all_part
            cmd = [
                py_exe(cfg), "-s", str(script_path(cfg, "slice")),
                str(f), str(sliced),
                str(p["threshold"]), str(p["min_length"]), str(p["min_interval"]),
                str(p["hop_size"]), str(p["max_sil_kept"]), str(p["max_amp"]),
                str(p["alpha"]), str(i), "1",
            ]
            code, out_text = run_stream(cmd, cfg["root"], sub_env(cfg), log)
            if code != 0:
                raise RuntimeError(f"切分失败：{out_text[-500:]}")

        out = wavs_in(sliced)
        meta = {"preset": req.preset, "params": p, "input": str(src), "count": len(out),
                "files": [x.name for x in out[:50]]}
        (base / "slice_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"切分完成：{len(out)} 段")
        return {"name": name, "preset": req.preset, "params": p, "sliced": len(out),
                "files": [x.name for x in out[:20]]}

    return start_job("slice", name, worker)


@router.post("/datasets/{name}/denoise")
def denoise_dataset(name: str):
    """Optional speech denoise via the official tools/cmd-denoise.py.

    Expects sliced/; writes denoised/. NOTE: the model is a 16 kHz speech
    enhancer, so breaths / sighs / whispers can be attenuated. Do not use it
    blindly for non-language material.
    """
    name = safe_name(name)
    cfg = load_config()
    require_gsv(cfg, "denoise")
    base = dset(name)
    sliced = base / "sliced"
    denoised = base / "denoised"
    if not wavs_in(sliced):
        raise HTTPException(400, "没有切分后的音频，请先切分")

    cmd = [
        py_exe(cfg), "-s", str(script_path(cfg, "denoise")),
        "-i", str(sliced), "-o", str(denoised), "-p", "float32",
    ]

    def worker(log):
        if denoised.exists():
            shutil.rmtree(denoised)
        denoised.mkdir(parents=True, exist_ok=True)
        log(f"输入：{rel_path(sliced)} -> 输出：{rel_path(denoised)}")
        code, out_text = run_stream(cmd, cfg["root"], sub_env(cfg), log)
        if code != 0:
            raise RuntimeError(f"降噪失败：{out_text[-600:]}")
        out = wavs_in(denoised)
        if not out:
            raise RuntimeError(f"降噪未产出文件：{out_text[-600:]}")

        # labels derived from the old denoised set are no longer trustworthy
        for sub in ("asr",):
            d = base / sub
            if d.exists():
                shutil.rmtree(d)
        for f in ("label.list", "nonlang.list", "excluded.list"):
            pth = base / f
            if pth.exists():
                pth.unlink()

        log(f"降噪完成：{len(out)}/{len(wavs_in(sliced))} 个片段")
        return {"name": name, "denoised": len(out), "sliced": len(wavs_in(sliced))}

    return start_job("denoise", name, worker)


class AsrReq(BaseModel):
    source: str = "sliced"
    size: str = "large-v3"
    lang: str = "zh"
    precision: str = "float16"


@router.post("/datasets/{name}/asr")
def asr_dataset(name: str, req: AsrReq):
    name = safe_name(name)
    cfg = load_config()
    require_gsv(cfg, "asr")
    base = dset(name)
    if req.source not in ("sliced", "denoised"):
        raise HTTPException(400, "source 只能是 sliced 或 denoised")
    inp_dir = base / req.source
    asr_dir = base / "asr"
    if not wavs_in(inp_dir):
        raise HTTPException(400, f"{req.source}/ 没有音频，请先切分或降噪")

    cmd = [
        py_exe(cfg), "-s", str(script_path(cfg, "asr")),
        "-i", str(inp_dir), "-o", str(asr_dir),
        "-s", req.size, "-l", req.lang, "-p", req.precision,
    ]

    def worker(log):
        if asr_dir.exists():
            shutil.rmtree(asr_dir)
        asr_dir.mkdir(parents=True, exist_ok=True)
        log(f"输入：{rel_path(inp_dir)} -> 输出：{rel_path(asr_dir)}")
        code, out_text = run_stream(cmd, cfg["root"], sub_env(cfg), log)
        if code != 0:
            raise RuntimeError(f"ASR 失败：{out_text[-600:]}")

        # official ASR writes <basename>.list into asr_dir
        lists = sorted(asr_dir.glob("*.list"))
        if not lists:
            raise RuntimeError(f"ASR 未生成 .list 标注文件：{out_text[-600:]}")
        lines = []
        for lp in lists:
            lines += [x for x in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]

        # empty transcript = non-language candidate; keep it out of label.list
        labeled, nonlang = [], []
        for line in lines:
            parts = line.split("|", 3)
            text = parts[3].strip() if len(parts) == 4 else ""
            if text:
                labeled.append("|".join(parts))
            else:
                nonlang.append(parts[0])

        merged = base / "label.list"
        merged.write_text("\n".join(labeled) + ("\n" if labeled else ""), encoding="utf-8")
        nonlang_file = base / "nonlang.list"
        nonlang_file.write_text("\n".join(nonlang) + ("\n" if nonlang else ""), encoding="utf-8")
        excluded_file = base / "excluded.list"
        if excluded_file.exists():
            excluded_file.unlink()
        (base / "asr_meta.json").write_text(json.dumps({
            "source": req.source, "backend": "official funasr_asr.py",
            "lang": req.lang, "label_lines": len(labeled), "nonlang_lines": len(nonlang),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        log(f"ASR 完成：{len(labeled)} 行文字标注，{len(nonlang)} 条空文本记入 nonlang.list")
        return {"name": name, "source": req.source, "label": str(merged),
                "lines": len(labeled), "nonlang": len(nonlang)}

    return start_job("asr", name, worker)


@router.get("/datasets/{name}/label")
def get_label(name: str):
    name = safe_name(name)
    p = dset(name) / "label.list"
    # a dataset that has not been labeled yet is not an error; the editor just opens empty
    return {"name": name, "content": p.read_text(encoding="utf-8") if p.exists() else ""}


class LabelReq(BaseModel):
    content: str


@router.post("/datasets/{name}/label")
def set_label(name: str, req: LabelReq):
    p = dset(name) / "label.list"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(req.content, encoding="utf-8")
    return {"name": name, "lines": len([x for x in req.content.splitlines() if x.strip()])}


def _lines(p: Path):
    return [x for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()] if p.exists() else []


def _label_maps(base: Path):
    labels = {}
    for line in _lines(base / "label.list"):
        parts = line.split("|", 3)
        if len(parts) == 4:
            labels[Path(parts[0]).name] = {
                "path": parts[0], "speaker": parts[1], "lang": parts[2], "text": parts[3],
            }
    nonlang = {Path(x).name for x in _lines(base / "nonlang.list")}
    excluded = {Path(x).name for x in _lines(base / "excluded.list")}
    return labels, nonlang, excluded


@router.get("/datasets/{name}/items")
def list_items(name: str):
    """Per-clip view of a dataset for the sentence-by-sentence labeling UI."""
    name = safe_name(name)
    base = dset(name)
    labels, nonlang, excluded = _label_maps(base)

    source = None
    if labels:
        p = Path(next(iter(labels.values()))["path"])
        if p.parent.exists():
            source = p.parent
    if source is None:
        for cand in ("sliced", "denoised"):
            if wavs_in(base / cand):
                source = base / cand
                break
    if source is None:
        source = base / "sliced"

    items = []
    for f in wavs_in(source):
        entry = labels.get(f.name)
        if entry:
            status, text = "label", entry["text"]
        elif f.name in nonlang:
            status, text = "nonlang", ""
        elif f.name in excluded:
            status, text = "excluded", ""
        else:
            status, text = "unlabeled", ""
        items.append({
            "file": f.name,
            "path": str(f),
            "rel": f"{source.name}/{f.name}",
            "text": text,
            "status": status,
            "speaker": entry["speaker"] if entry else source.name,
            "lang": entry["lang"] if entry else "ZH",
        })
    return {"name": name, "source": source.name, "items": items, "count": len(items)}


class Item(BaseModel):
    file: str = ""
    path: str
    text: str = ""
    status: str = "label"
    speaker: str = ""
    lang: str = "ZH"


class ItemsReq(BaseModel):
    items: list[Item]


@router.post("/datasets/{name}/items")
def set_items(name: str, req: ItemsReq):
    name = safe_name(name)
    base = dset(name)
    label_lines, nonlang, excluded = [], [], []
    for it in req.items:
        status = it.status if it.status in ("label", "nonlang", "excluded", "unlabeled") else "label"
        if status == "unlabeled":
            continue
        text = it.text.strip()
        if status == "label" and not text:
            status = "nonlang"
        if status == "label":
            spk = it.speaker or "sliced"
            lang = it.lang or "ZH"
            label_lines.append(f"{it.path}|{spk}|{lang}|{text}")
        elif status == "nonlang":
            nonlang.append(it.path)
        else:
            excluded.append(it.path)

    (base / "label.list").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
    (base / "nonlang.list").write_text("\n".join(nonlang) + ("\n" if nonlang else ""), encoding="utf-8")
    (base / "excluded.list").write_text("\n".join(excluded) + ("\n" if excluded else ""), encoding="utf-8")
    return {"name": name, "label": len(label_lines), "nonlang": len(nonlang), "excluded": len(excluded)}


@router.get("/datasets/{name}/clip")
def get_clip(name: str, path: str):
    name = safe_name(name)
    base = dset(name).resolve()
    p = Path(path)
    if not p.is_absolute():
        p = base / p
    try:
        p = p.resolve()
    except Exception:
        raise HTTPException(400, "非法路径")
    if not p.is_relative_to(base) or not p.is_file() or p.suffix.lower() not in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
        raise HTTPException(404, "音频不存在")
    media = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}.get(p.suffix.lower(), "application/octet-stream")
    return FileResponse(str(p), media_type=media)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
class TrainReq(BaseModel):
    dataset: str
    version: str = "v2"
    s1_epochs: int = 20
    s2_epochs: int = 8
    batch_size: int = 1


def append_log(line: str):
    with TRAIN_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_train_commands(cfg: dict, req: TrainReq, base: Path):
    """Produce the official commands. Config files must be prepared in GPT-SoVITS
    by its own WebUI; here we only wire paths and emit the runnable scripts."""
    py = py_exe(cfg)
    root = Path(cfg["root"])
    s1_cfg = base / "s1.yaml"
    s2_cfg = base / "s2.json"
    s1 = f'"{py}" -s "{script_path(cfg, "s1")}" --config_file "{s1_cfg}"'
    s2_key = "s2_v3" if req.version.startswith("v3") or req.version.startswith("v4") else "s2"
    s2 = f'"{py}" -s "{script_path(cfg, s2_key)}" --config "{s2_cfg}"'
    return s1, s2


@router.post("/train/start")
def train_start(req: TrainReq):
    cfg = load_config()
    require_gsv(cfg, "s1", "s2")
    name = safe_name(req.dataset)
    base = dset(name)
    if not (base / "label.list").exists():
        raise HTTPException(400, "数据集还没有标注，请先完成打标")

    s1, s2 = build_train_commands(cfg, req, base)

    def runner():
        train_state.update({"running": True, "start": time.time(), "returncode": None, "cmd": s1})
        append_log(f"=== train start {time.strftime('%H:%M:%S')} ===")
        for idx, cmd in enumerate([s1, s2], 1):
            append_log(f"--- step {idx}: {cmd}")
            train_state["cmd"] = cmd
            try:
                p = subprocess.Popen(cmd, shell=True, cwd=cfg["root"], env=sub_env(cfg), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                train_state["pid"] = p.pid
                for line in p.stdout:
                    append_log(line.rstrip())
                p.wait()
                train_state["returncode"] = p.returncode
                if p.returncode != 0:
                    append_log(f"!!! step {idx} failed, code={p.returncode}")
                    break
            except Exception as e:
                append_log(f"!!! exception: {e}")
                break
        train_state.update({"running": False, "pid": None})

    if train_state["running"]:
        raise HTTPException(409, "已有训练任务在运行")
    threading.Thread(target=runner, daemon=True).start()
    return {"started": True, "steps": [s1, s2]}


@router.get("/train/status")
def train_status():
    return {
        **train_state,
        "log_size": TRAIN_LOG.stat().st_size if TRAIN_LOG.exists() else 0,
    }


@router.get("/train/log")
def train_log(tail: int = 200):
    if not TRAIN_LOG.exists():
        return {"lines": []}
    lines = TRAIN_LOG.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {"lines": lines[-tail:]}


@router.get("/train/models")
def list_models():
    """List candidate .pth/.ckpt under the configured GPT-SoVITS weights dirs."""
    cfg = load_config()
    root = Path(cfg.get("root") or "")
    found = []
    if root.exists():
        for pattern in ("SoVITS_weights_v2/*.pth", "GPT_weights_v2/*.ckpt",
                        "SoVITS_weights_v2Pro/*.pth", "GPT_weights_v2Pro/*.ckpt",
                        "logs_s1/**/*.ckpt"):
            for p in root.glob(pattern):
                found.append({"path": str(p), "name": p.name, "size": p.stat().st_size})
    return found


class RegisterReq(BaseModel):
    voice: str
    sovits: str
    gpt: str
    ref_audio: str = ""
    prompt_text: str = ""
    whisper_ref: str = ""
    whisper_prompt: str = ""


@router.post("/train/register")
def register_model(req: RegisterReq):
    voices = load_voices()
    name = safe_name(req.voice)
    if not Path(req.sovits).exists() or not Path(req.gpt).exists():
        raise HTTPException(400, "模型文件不存在")
    voices[name] = {
        "name": name,
        "sovits_path": req.sovits,
        "gpt_path": req.gpt,
        "ref_audio_path": req.ref_audio,
        "prompt_text": req.prompt_text,
        "prompt_lang": "zh",
        "text_lang": "zh",
        "whisper_ref_audio_path": req.whisper_ref,
        "whisper_prompt_text": req.whisper_prompt,
    }
    VOICES_FILE.write_text(json.dumps(voices, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "voice": name, "voices": list(voices.keys())}
