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
from collections import deque
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import yaml
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app import DATA, VOICES_FILE, load_voices

router = APIRouter(prefix="/api/gsv")

CONFIG_FILE = DATA / "gsv_config.json"
DATASETS_DIR = DATA / "datasets"
TRAIN_LOG = DATA / "train.log"
REF_DIR = DATA / "refs"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
AUDIO_MEDIA = {
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
    ".ogg": "audio/ogg", ".m4a": "audio/mp4",
}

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
    "prep_text": "GPT_SoVITS/prepare_datasets/1-get-text.py",
    "prep_ssl": "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py",
    "prep_semantic": "GPT_SoVITS/prepare_datasets/3-get-semantic.py",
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
    mpl = root / ".cache" / "matplotlib"
    mpl.mkdir(parents=True, exist_ok=True)
    env["MODELSCOPE_CACHE"] = str(cache)
    env["MODELSCOPE_HOME"] = str(home)
    env.setdefault("HF_HOME", str(root / ".cache" / "huggingface"))
    env["MPLCONFIGDIR"] = str(mpl)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    # Official prepare_datasets scripts import packages from GPT_SoVITS/
    # (for example text.cleaner and feature_extractor) while being launched
    # by absolute path. Preserve any caller path and prepend both roots.
    shim_dir = Path(__file__).resolve().parent / "runtime_shims"
    module_paths = [str(shim_dir), str(root / "GPT_SoVITS"), str(root)]
    if env.get("PYTHONPATH"):
        module_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(module_paths)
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
# reference audio (voice registration / audition)
# --------------------------------------------------------------------------- #
@router.post("/refs/upload")
async def upload_ref(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in AUDIO_EXTS:
        raise HTTPException(400, "参考音频只支持 wav/mp3/flac/ogg/m4a")
    dest = REF_DIR / f"{uuid.uuid4().hex[:12]}{suffix}"
    with dest.open("wb") as w:
        shutil.copyfileobj(file.file, w)
    return {"name": Path(file.filename or dest.name).name, "path": str(dest)}


@router.get("/refs/preview")
def preview_ref(path: str):
    """Serve an existing reference audio file for <audio> auditioning."""
    p = Path(path)
    if not p.is_absolute():
        p = DATA / p
    try:
        p = p.resolve()
    except Exception:
        raise HTTPException(400, "非法参考音频路径")
    if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
        raise HTTPException(404, "参考音频不存在或格式不支持")
    allowed = [DATA.resolve(), WORKSPACE.resolve()]
    cfg_root = Path(load_config().get("root") or "")
    if cfg_root.is_dir():
        allowed.append(cfg_root.resolve())
    if not any(p.is_relative_to(r) for r in allowed):
        raise HTTPException(403, "参考音频不在允许的目录内，请用「选择文件」上传")
    return FileResponse(str(p), media_type=AUDIO_MEDIA.get(p.suffix.lower(), "application/octet-stream"))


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
    for f in ("label.list", "nonlang.list", "excluded.list", ANNOTATIONS_FILE):
        p = base / f
        if p.exists():
            p.unlink()


def clear_clean(base: Path):
    d = base / "clean"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def adopt_final(base: Path, final_dir: Path, replace_all: bool = True) -> list[str]:
    finals = wavs_in(final_dir)
    if not finals:
        raise HTTPException(500, "UVR5 未产出 clean 人声文件")
    clean_dir = clear_clean(base) if replace_all else (base / "clean")
    clean_dir.mkdir(parents=True, exist_ok=True)
    cleaned = []
    for f in finals:
        shutil.copy2(f, clean_dir / f.name)
        cleaned.append(f.name)
    if replace_all:
        clear_downstream(base)
    return cleaned


@router.get("/voices")
def gsv_voices():
    """Voice catalog for the training/registration page."""
    return load_voices()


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

@router.delete("/datasets/{name}")
def delete_dataset(name: str):
    name = safe_name(name)
    base = dset(name)
    if not base.exists():
        raise HTTPException(404, "数据集不存在")
    if base.resolve().parent != (DATA / "datasets").resolve():
        raise HTTPException(400, "非法数据集路径")
    shutil.rmtree(base)
    return {"name": name, "deleted": True}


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
    files: list[str] = []

@router.get("/datasets/{name}/uvr5/files")
def uvr5_files(name: str, source: str = "raw"):
    name = safe_name(name)
    if source not in ("raw", "clean"):
        raise HTTPException(400, "source 只能是 raw 或 clean")
    return {"source": source, "files": [p.name for p in wavs_in(dset(name) / source)]}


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

    if req.source not in ("raw", "clean"):
        raise HTTPException(400, "source 只能是 raw 或 clean")
    src = base / req.source
    if not wavs_in(src):
        raise HTTPException(400, f"{req.source}/ 没有音频")
    if req.model and not req.files:
        raise HTTPException(400, "单模型处理必须先勾选至少一个素材文件")

    selected = req.files
    temp_src = None
    if selected:
        allowed = {p.name: p for p in wavs_in(src)}
        if any(Path(x).name != x or x not in allowed for x in selected):
            raise HTTPException(400, "files 含有不属于输入目录的文件")
        temp_src = Path(tempfile.mkdtemp(prefix="uvr5_selected_", dir=str(out_root)))
        for filename in selected:
            shutil.copy2(allowed[filename], temp_src / filename)
        run_src = temp_src
    else:
        run_src = src

    cmd = [
        py_exe(cfg), str(script_path(cfg, "uvr5")), str(run_src),
        "--name", name, "--out", str(out_root),
        "--py", py_exe(cfg),
    ]
    if req.model:
        cmd += ["--single", "--model", req.model]

    def worker(log):
        mode_label = "单模型" if req.model else "一键三步"
        if req.files:
            log(f"{mode_label}选中文件（{len(req.files)}）：{', '.join(req.files)}")
        else:
            log(f"{mode_label}处理全部输入：{req.source}/")
        code, out = run_stream(cmd, str(root), sub_env(cfg), log)
        if code != 0:
            raise RuntimeError(f"UVR5 失败：{out[-1200:]}")
        cleaned = adopt_final(base, out_root / name / "final", replace_all=not bool(req.files))
        if temp_src and temp_src.exists():
            shutil.rmtree(temp_src, ignore_errors=True)
        mode_text = "增量素材" if req.files else "全量数据集"
        log(f"UVR5 完成（{mode_text}）：{len(cleaned)} 个 clean 人声 -> {rel_path(base / 'clean')}")
        return {
            "name": name,
            "model": req.model or "chain",
            "clean": len(cleaned),
            "files": cleaned[:20],
            "clean_dir": str(base / "clean"),
            "chain_dir": str(out_root / name),
            "cleared": [] if req.files else ["sliced", "denoised", "asr", "label.list", "nonlang.list", "excluded.list", ANNOTATIONS_FILE],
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
    source: str = "raw"
    files: list[str] = []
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
    if req.source not in ("raw", "clean"):
        raise HTTPException(400, "切分输入只能是 raw 或 clean")
    src = base / req.source
    sliced = base / "sliced"
    inp_files = wavs_in(src)
    if req.files:
        allowed = {p.name: p for p in inp_files}
        if any(Path(x).name != x or x not in allowed for x in req.files):
            raise HTTPException(400, "files 含有不属于输入目录的文件")
        inp_files = [allowed[x] for x in req.files]
    if not inp_files:
        raise HTTPException(400, "没有可用素材（先上传，或先跑 UVR5 得到 clean 人声）")

    p = resolve_slice_params(req)

    def worker(log):
        # A selected-file slice pass must preserve all other materials. Remove
        # only the old slices derived from the selected source files.
        if req.files:
            prefixes = tuple(f"{Path(x).name}_" for x in req.files)
            old_slices = {p.name for p in wavs_in(sliced) if p.name.startswith(prefixes)}
            for slice_name in old_slices:
                (sliced / slice_name).unlink(missing_ok=True)
            if old_slices:
                _remove_clip_refs(base, old_slices)
                _remove_annotations(base, old_slices)
            sliced.mkdir(parents=True, exist_ok=True)
            log(f"只切分已勾选的 {len(req.files)} 个素材，保留其他切片、ASR 与标注")
        else:
            # a fresh full slice pass invalidates everything derived from old clips
            clear_downstream(base)
            sliced.mkdir(parents=True, exist_ok=True)
        log(f"输入：{rel_path(src)} -> 输出：{rel_path(sliced)}")

        for f in inp_files:
            # official positional args:
            # inp opt threshold min_length min_interval hop_size max_sil_kept
            # _max alpha i_part all_part
            # Each file is passed alone, so this invocation must always use
            # part index 0. Passing the enumerate index here made run_slice.py
            # slice only the first file (inputs[1::1] is empty).
            cmd = [
                py_exe(cfg), "-s", str(script_path(cfg, "slice")),
                str(f), str(sliced),
                str(p["threshold"]), str(p["min_length"]), str(p["min_interval"]),
                str(p["hop_size"]), str(p["max_sil_kept"]), str(p["max_amp"]),
                str(p["alpha"]), "0", "1",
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
        for f in ("label.list", "nonlang.list", "excluded.list", ANNOTATIONS_FILE):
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
    only_unlabeled: bool = False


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
    inp_files = wavs_in(inp_dir)
    if not inp_files:
        raise HTTPException(400, f"{req.source}/ 没有音频，请先切分或降噪")

    if req.only_unlabeled:
        labels, nonlang, excluded = _label_maps(base)
        existing = set(labels) | nonlang | excluded
        new_inputs = [p for p in inp_files if p.name not in existing]
        if not new_inputs:
            raise HTTPException(400, "没有未标注片段")
    else:
        new_inputs = inp_files

    def worker(log):
        temp_dir = None
        run_inp = inp_dir
        path_map = {}
        try:
            if req.only_unlabeled:
                temp_dir = Path(tempfile.mkdtemp(prefix="asr_selected_", dir=str(base)))
                for p in new_inputs:
                    shutil.copy2(p, temp_dir / p.name)
                    path_map[p.name] = p
                run_inp = temp_dir
            if asr_dir.exists():
                shutil.rmtree(asr_dir)
            asr_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                py_exe(cfg), "-s", str(script_path(cfg, "asr")),
                "-i", str(run_inp), "-o", str(asr_dir),
                "-s", req.size, "-l", req.lang, "-p", req.precision,
            ]
            log(f"输入：{rel_path(run_inp)} -> 输出：{rel_path(asr_dir)}")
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

            if req.only_unlabeled:
                mapped = []
                for line in lines:
                    parts = line.split("|", 3)
                    if len(parts) == 4:
                        original = path_map.get(Path(parts[0]).name)
                        if original:
                            parts[0] = str(original)
                            line = "|".join(parts)
                    mapped.append(line)
                lines = mapped

            # empty transcript = non-language candidate; keep it out of label.list
            labeled, nonlang = [], []
            for line in lines:
                parts = line.split("|", 3)
                text = parts[3].strip() if len(parts) == 4 else ""
                if text:
                    labeled.append("|".join(parts))
                else:
                    nonlang.append(parts[0])

            if req.only_unlabeled:
                old_label_lines = _lines(base / "label.list")
                old_nonlang_lines = _lines(base / "nonlang.list")
                old_excluded_lines = _lines(base / "excluded.list")
                existing = {Path(x.split("|", 1)[0]).name for x in old_label_lines}
                existing |= {Path(x).name for x in old_nonlang_lines}
                existing |= {Path(x).name for x in old_excluded_lines}
                labeled = old_label_lines + [x for x in labeled if Path(x.split("|", 1)[0]).name not in existing]
                nonlang = old_nonlang_lines + [x for x in nonlang if Path(x).name not in existing]
            else:
                excluded_file = base / "excluded.list"
                if excluded_file.exists():
                    excluded_file.unlink()

            merged = base / "label.list"
            merged.write_text("\n".join(labeled) + ("\n" if labeled else ""), encoding="utf-8")
            nonlang_file = base / "nonlang.list"
            nonlang_file.write_text("\n".join(nonlang) + ("\n" if nonlang else ""), encoding="utf-8")
            (base / "asr_meta.json").write_text(json.dumps({
                "source": req.source, "backend": "official funasr_asr.py",
                "lang": req.lang, "label_lines": len(labeled), "nonlang_lines": len(nonlang),
                "only_unlabeled": req.only_unlabeled,
            }, ensure_ascii=False, indent=2), encoding="utf-8")

            log(f"ASR 完成：{len(labeled)} 行文字标注，{len(nonlang)} 条空文本记入 nonlang.list")
            return {"name": name, "source": req.source, "label": str(merged),
                    "lines": len(labeled), "nonlang": len(nonlang)}
        finally:
            if temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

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


class TypeReq(BaseModel):
    top: str
    name: str


@router.get("/datasets/{name}/types")
def get_types(name: str):
    name = safe_name(name)
    return {"name": name, "types": _load_types(dset(name))}


@router.post("/datasets/{name}/types")
def add_type(name: str, req: TypeReq):
    name = safe_name(name)
    top = req.top.strip()
    label = req.name.strip()
    if top not in ("speech", "nonlang"):
        raise HTTPException(400, "top 只能是 speech 或 nonlang")
    if not label:
        raise HTTPException(400, "类型名称不能为空")
    types = _load_types(dset(name))
    if label not in types[top]:
        types[top].append(label)
        _save_types(dset(name), types)
    return {"name": name, "types": types}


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


DEFAULT_TYPES = {
    "speech": ["常态", "欣喜", "平淡", "沮丧"],
    "nonlang": ["笑", "呼气", "啵啵", "叹气"],
}
TYPES_FILE = "types.json"
ANNOTATIONS_FILE = "annotations.json"


def _load_annotations(base: Path) -> dict:
    p = base / ANNOTATIONS_FILE
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_annotations(base: Path, data: dict):
    p = base / ANNOTATIONS_FILE
    # only keep entries that actually carry a type
    clean = {k: v for k, v in data.items() if isinstance(v, dict) and (v.get("type") or "").strip()}
    if clean:
        p.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif p.exists():
        p.unlink()


def _load_types(base: Path) -> dict:
    types = {k: list(v) for k, v in DEFAULT_TYPES.items()}
    p = base / TYPES_FILE
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for top in types:
                for name in data.get(top, []):
                    if isinstance(name, str) and name.strip() and name.strip() not in types[top]:
                        types[top].append(name.strip())
        except Exception:
            pass
    return types


def _save_types(base: Path, types: dict):
    (base / TYPES_FILE).write_text(json.dumps(types, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _remove_annotations(base: Path, names: set[str]):
    data = _load_annotations(base)
    for n in names:
        data.pop(n, None)
    _save_annotations(base, data)


def _append_ref(base: Path, status: str, line: str):
    file_name = {"label": "label.list", "nonlang": "nonlang.list", "excluded": "excluded.list"}.get(status)
    if not file_name:
        return
    p = base / file_name
    old = p.read_text(encoding="utf-8") if p.exists() else ""
    p.write_text((old if old.endswith("\n") or not old else old + "\n") + line + "\n", encoding="utf-8")


def _next_split_path(p: Path) -> Path:
    for i in range(100):
        cand = p.with_name(f"{p.stem}_{i:02d}.wav")
        if not cand.exists():
            return cand
    return p.with_name(f"{p.stem}_{uuid.uuid4().hex[:8]}.wav")


def _audio_duration(path: Path) -> float:
    try:
        import soundfile as sf

        return round(float(sf.info(str(path)).duration), 3)
    except Exception:
        return 0.0


def _guard_nonlang_overlap(base: Path) -> dict:
    """Refuse to train if the same clip is both labeled and non-language."""
    labels, nonlang, excluded = _label_maps(base)
    overlap = sorted(set(labels) & (nonlang | excluded))
    if overlap:
        raise HTTPException(
            400,
            "label.list 与非语言/排除清单重叠：" + ", ".join(overlap[:12])
            + "；请先在标注页修正分类，避免非语言素材进入训练",
        )
    return labels


def _guard_feature_leak(base: Path, exp_dir: Path):
    """Ensure 1A artifacts were generated only from current label.list.

    A clip can be classified as non-language after 1A was already generated;
    in that case the stale 2-name2text/6-name2semantic/5-wav32k would still
    contain it. Refuse training until 1Aabc is rerun.
    """
    labels = _guard_nonlang_overlap(base)
    allowed = set(labels)
    bad = []
    p2 = exp_dir / "2-name2text.txt"
    if p2.exists():
        for line in _lines(p2):
            name = Path(line.split("\t", 1)[0]).name
            if name not in allowed:
                bad.append(("2-name2text", name))
    p6 = exp_dir / "6-name2semantic.tsv"
    if p6.exists():
        lines = _lines(p6)
        if lines and lines[0].startswith("item_name"):
            lines = lines[1:]
        for line in lines:
            name = Path(line.split("\t", 1)[0]).name
            if name not in allowed:
                bad.append(("6-name2semantic", name))
    wav_dir = exp_dir / "5-wav32k"
    if wav_dir.is_dir():
        for f in wav_dir.iterdir():
            if f.is_file() and f.name not in allowed:
                bad.append(("5-wav32k", f.name))
    for dirname in ("3-bert", "4-cnhubert"):
        d = exp_dir / dirname
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if not f.is_file():
                continue
            base = f.name[:-3] if f.name.endswith(".pt") else f.name
            if base not in allowed:
                bad.append((dirname, base))
    if bad:
        shown = ", ".join(f"{kind}:{name}" for kind, name in bad[:12])
        raise HTTPException(
            400,
            "1A 特征包含不在当前 label.list 中的素材（可能已标记为非语言或排除）："
            + shown + "；请重新运行 1Aabc 后再训练",
        )
    return labels


@router.get("/datasets/{name}/items")
def list_items(name: str):
    """Per-clip view of a dataset for the sentence-by-sentence labeling UI."""
    name = safe_name(name)
    base = dset(name)
    labels, nonlang, excluded = _label_maps(base)
    annotations = _load_annotations(base)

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
            "type": (annotations.get(f.name) or {}).get("type", ""),
            "speaker": entry["speaker"] if entry else source.name,
            "lang": entry["lang"] if entry else "ZH",
            "duration": _audio_duration(f),
        })
    return {"name": name, "source": source.name, "types": _load_types(base),
            "items": items, "count": len(items)}


class Item(BaseModel):
    file: str = ""
    path: str
    text: str = ""
    status: str = "label"
    speaker: str = ""
    lang: str = "ZH"
    type: str | None = None


class ItemsReq(BaseModel):
    items: list[Item]


class ItemEditReq(BaseModel):
    operation: str
    files: list[str] = []
    start_ms: int = 0
    end_ms: int | None = None
    split_ms: int = 0
    interval_ms: int = 0
    output_name: str = ""


def _clip_path(base: Path, filename: str) -> Path:
    if Path(filename).name != filename:
        raise HTTPException(400, "文件名非法")
    for folder in (base / "sliced", base / "denoised"):
        p = folder / filename
        if p.is_file():
            return p
    raise HTTPException(404, f"找不到切片：{filename}")


def _remove_clip_refs(base: Path, names: set[str]):
    for list_name in ("label.list", "nonlang.list", "excluded.list"):
        p = base / list_name
        if not p.exists():
            continue
        kept = [line for line in _lines(p) if Path(line.split("|", 1)[0]).name not in names]
        p.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")


@router.post("/datasets/{name}/items/edit")
def edit_items(name: str, req: ItemEditReq):
    """Edit derived clips without touching raw/clean source audio."""
    name = safe_name(name)
    base = dset(name)
    if req.operation not in ("trim", "merge", "split", "delete"):
        raise HTTPException(400, "operation 只能是 trim、merge、split 或 delete")
    if not req.files:
        raise HTTPException(400, "请至少选择一个切片")
    paths = [_clip_path(base, x) for x in req.files]
    if req.operation == "delete":
        for p in paths:
            p.unlink()
        _remove_clip_refs(base, set(req.files))
        _remove_annotations(base, set(req.files))
        return {"operation": "delete", "files": req.files}

    if req.operation == "split":
        if len(paths) != 1:
            raise HTTPException(400, "拆分只能选择一个切片")
        import soundfile as sf

        p = paths[0]
        data, rate = sf.read(str(p), always_2d=True, dtype="float32")
        cut = int(req.split_ms * rate / 1000)
        if cut <= 0 or cut >= data.shape[0]:
            raise HTTPException(400, "刀口必须在音频内部")
        new = _next_split_path(p)
        sf.write(str(p), data[:cut], rate)
        sf.write(str(new), data[cut:], rate)

        labels, nonlang, excluded = _label_maps(base)
        annotations = _load_annotations(base)
        name0 = Path(req.files[0]).name
        entry = labels.get(name0)
        status = "label" if entry else ("nonlang" if name0 in nonlang else ("excluded" if name0 in excluded else "unlabeled"))
        _remove_clip_refs(base, {name0})
        _remove_annotations(base, {name0})
        if entry:
            line = f"{p}|{entry['speaker']}|{entry['lang']}|{entry['text']}"
            line2 = f"{new}|{entry['speaker']}|{entry['lang']}|{entry['text']}"
            _append_ref(base, "label", line)
            _append_ref(base, "label", line2)
        elif status in ("nonlang", "excluded"):
            _append_ref(base, status, str(p))
            _append_ref(base, status, str(new))
        old_type = ((annotations.get(name0) or {}).get("type") or "").strip()
        if old_type:
            meta = _load_annotations(base)
            meta[p.name] = {"type": old_type}
            meta[new.name] = {"type": old_type}
            _save_annotations(base, meta)
        return {"operation": "split", "files": [p.name, new.name], "file": new.name,
                "status": status, "text": entry["text"] if entry else ""}

    import soundfile as sf
    import numpy as np

    if req.operation == "trim":
        p = paths[0]
        data, rate = sf.read(str(p), always_2d=True, dtype="float32")
        start = max(0, int(req.start_ms * rate / 1000))
        end = data.shape[0] if req.end_ms is None else min(data.shape[0], int(req.end_ms * rate / 1000))
        if end <= start:
            raise HTTPException(400, "裁剪范围无效")
        sf.write(str(p), data[start:end], rate)
        return {"operation": "trim", "file": p.name, "removed": []}

    # merge: preserve the audio and concatenate the texts of the selected
    # labels (same behaviour as official tools/subfix_webui.py).
    if len(paths) < 2:
        raise HTTPException(400, "合并至少需要两个切片")
    arrays, sr, channels = [], None, None
    for p in paths:
        data, rate = sf.read(str(p), always_2d=True, dtype="float32")
        if sr is None:
            sr, channels = rate, data.shape[1]
        elif rate != sr or data.shape[1] != channels:
            raise HTTPException(400, "选中的切片采样率或声道数不一致")
        arrays.append(data)
    interval = max(0, int(req.interval_ms))
    gap = np.zeros((int(sr * interval / 1000), channels), dtype=np.float32) if interval else None
    pieces = []
    for i, arr in enumerate(arrays):
        if i and gap is not None:
            pieces.append(gap)
        pieces.append(arr)
    out = paths[0].with_name(req.output_name or f"merged_{uuid.uuid4().hex[:8]}.wav")
    if out.suffix.lower() != ".wav":
        out = out.with_suffix(".wav")
    sf.write(str(out), np.concatenate(pieces, axis=0), sr)

    labels, nonlang, excluded = _label_maps(base)
    annotations = _load_annotations(base)
    ordered = [Path(x).name for x in req.files]
    label_entries = [labels[n] for n in ordered if n in labels]
    has_excl = any(n in excluded for n in ordered)
    has_nonlang = any(n in nonlang for n in ordered)
    if has_excl:
        status, text = "excluded", ""
    elif label_entries:
        status, text = "label", "".join(e["text"].strip() for e in label_entries)
    elif has_nonlang:
        status, text = "nonlang", ""
    else:
        status, text = "unlabeled", ""
    speaker = label_entries[0]["speaker"] if label_entries else base.name
    lang = label_entries[0]["lang"] if label_entries else "ZH"
    old_types = [((annotations.get(n) or {}).get("type") or "").strip() for n in ordered]
    merged_type = old_types[0] if old_types and all(t == old_types[0] for t in old_types) else ""

    old = set(ordered)
    for p in paths:
        if p != out and p.exists():
            p.unlink()
    _remove_clip_refs(base, old)
    _remove_annotations(base, old)
    if status == "label":
        _append_ref(base, "label", f"{out}|{speaker}|{lang}|{text}")
    elif status in ("nonlang", "excluded"):
        _append_ref(base, status, str(out))
    if merged_type:
        meta = _load_annotations(base)
        meta[out.name] = {"type": merged_type}
        _save_annotations(base, meta)
    return {"operation": "merge", "file": out.name, "text": text, "status": status,
            "type": merged_type, "removed": sorted(old - {out.name})}


@router.post("/datasets/{name}/items")
def set_items(name: str, req: ItemsReq):
    name = safe_name(name)
    base = dset(name)
    old_annotations = _load_annotations(base)
    new_annotations = {}
    label_lines, nonlang, excluded = [], [], []
    for it in req.items:
        status = it.status if it.status in ("label", "nonlang", "excluded", "unlabeled") else "label"
        if status == "unlabeled":
            continue
        text = it.text.strip()
        if status == "label" and not text:
            status = "nonlang"
        fname = Path(it.path).name
        type_value = (old_annotations.get(fname) or {}).get("type", "") if it.type is None else it.type.strip()
        if type_value:
            new_annotations[fname] = {"type": type_value}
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
    _save_annotations(base, new_annotations)
    return {"name": name, "label": len(label_lines), "nonlang": len(nonlang), "excluded": len(excluded),
            "types": _load_types(base)}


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
# official GPT-SoVITS dataset formatting (1A/1B/1C)
# --------------------------------------------------------------------------- #
class PrepareReq(BaseModel):
    dataset: str
    version: str = "v2"
    stage: str = "all"
    gpu: str = "0"
    bert_path: str = ""
    hubert_path: str = ""
    pretrained_sovits: str = ""


def _model_path(root: Path, rel: str) -> str:
    p = Path(rel)
    return str(p if p.is_absolute() else root / p)


def _default_pretrained(root: Path, version: str) -> tuple[str, str]:
    sovits = {
        "v1": "GPT_SoVITS/pretrained_models/s2G488k.pth",
        "v2": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
        "v2Pro": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
        "v2ProPlus": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
        "v3": "GPT_SoVITS/pretrained_models/s2Gv3.pth",
        "v4": "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth",
    }.get(version, "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth")
    return _model_path(root, sovits), _model_path(root, "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large")


def _default_pretrained_gpt(root: Path, version: str) -> str:
    """Official pretrained GPT/Text2Semantic checkpoint for fine-tuning.

    The official WebUI always writes this as ``pretrained_s1`` into s1.yaml.
    Without it, s1_train.py initializes the 77M GPT decoder from random weights
    and 20 epochs on a small dataset cannot produce usable speech.
    """
    rel = {
        "v1": "GPT_SoVITS/pretrained_models/s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt",
        "v2": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
        "v3": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "v4": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "v5dev": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "v5turbo": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "v2Pro": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "v2ProPlus": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    }.get(version, "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt")
    path = _model_path(root, rel)
    if not Path(path).is_file():
        path = _model_path(root, "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt")
    return path


def _merge_parts(out_dir: Path, stem: str, suffix: str, parts: int) -> Path:
    merged = out_dir / f"{stem}{suffix}"
    rows: list[str] = []
    for idx in range(parts):
        part = out_dir / f"{stem}-{idx}{suffix}"
        if not part.exists():
            raise RuntimeError(f"官方脚本没有生成分片文件：{part}")
        rows.extend(part.read_text(encoding="utf-8").strip("\n").splitlines())
        part.unlink()
    merged.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return merged


def _write_train_configs(root: Path, base: Path, exp_dir: Path, version: str, epochs_s1: int = 20, epochs_s2: int = 8):
    """Create the two configs produced by the official 1B controls."""
    s1_template = root / "GPT_SoVITS" / "configs" / ("s1longer.yaml" if version == "v1" else "s1longer-v2.yaml")
    s2_template = root / "GPT_SoVITS" / "configs" / ("s2.json" if version not in {"v2Pro", "v2ProPlus"} else f"s2{version}.json")
    if not s1_template.exists() or not s2_template.exists():
        raise RuntimeError("GPT-SoVITS 官方训练模板缺失")
    s1 = yaml.safe_load(s1_template.read_text(encoding="utf-8"))
    s1["pretrained_s1"] = _default_pretrained_gpt(root, version)
    s1["train"].update({"epochs": epochs_s1, "batch_size": 1, "if_save_latest": True,
                         "if_save_every_weights": True, "save_every_n_epoch": 4,
                         "half_weights_save_dir": str(root / ("GPT_weights_v2" if version != "v1" else "GPT_weights")),
                         "exp_name": base.name})
    # Windows DataLoader workers can terminate the CUDA process with an access
    # violation. Keep the official data path while using the safe single worker.
    s1["data"]["num_workers"] = 0
    s1["train_semantic_path"] = str(exp_dir / "6-name2semantic.tsv")
    s1["train_phoneme_path"] = str(exp_dir / "2-name2text.txt")
    s1["output_dir"] = str(exp_dir / f"logs_s1_{version}")
    Path(s1["train"]["half_weights_save_dir"]).mkdir(parents=True, exist_ok=True)
    (base / "s1.yaml").write_text(yaml.safe_dump(s1, allow_unicode=True, sort_keys=False), encoding="utf-8")

    s2 = json.loads(s2_template.read_text(encoding="utf-8"))
    pretrained_g = _default_pretrained(root, version)[0]
    s2["train"].update({"epochs": epochs_s2, "batch_size": 1, "pretrained_s2G": pretrained_g,
                         "pretrained_s2D": pretrained_g.replace("s2G", "s2D"),
                         "if_save_latest": True, "if_save_every_weights": True,
                         "save_every_epoch": 4, "gpu_numbers": "0", "grad_ckpt": False})
    s2["model"]["version"] = version
    s2["data"]["exp_dir"] = str(exp_dir)
    s2["s2_ckpt_dir"] = str(exp_dir)
    s2["save_weight_dir"] = str(root / ("SoVITS_weights_v2" if version != "v1" else "SoVITS_weights"))
    s2["name"] = base.name
    s2["version"] = version
    Path(s2["save_weight_dir"]).mkdir(parents=True, exist_ok=True)
    (exp_dir / f"logs_s2_{version}").mkdir(parents=True, exist_ok=True)
    (base / "s2.json").write_text(json.dumps(s2, ensure_ascii=False, indent=2), encoding="utf-8")


@router.post("/train/prepare")
def train_prepare(req: PrepareReq):
    cfg = load_config()
    require_gsv(cfg, "prep_text", "prep_ssl", "prep_semantic")
    name = safe_name(req.dataset)
    base = dset(name)
    label = base / "label.list"
    wav_dir = base / "sliced"
    if not label.exists() or not wavs_in(wav_dir):
        raise HTTPException(400, "数据集缺少 label.list 或 sliced 音频，请先完成切分和标注")
    _guard_nonlang_overlap(base)
    stage = req.stage.lower().strip()
    if stage not in {"text", "ssl", "semantic", "all"}:
        raise HTTPException(400, "stage 只能是 text、ssl、semantic 或 all")
    root = Path(cfg["root"])
    exp_dir = root / "logs" / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    sovits_default, bert_default = _default_pretrained(root, req.version)
    bert = req.bert_path.strip() or bert_default
    hubert = req.hubert_path.strip() or _model_path(root, "GPT_SoVITS/pretrained_models/chinese-hubert-base")
    sovits = req.pretrained_sovits.strip() or sovits_default
    gpu = req.gpu.strip() or "0"
    parts = [x for x in gpu.split("-") if x.strip()] or ["0"]

    def worker(log):
        env_base = sub_env(cfg)
        common = {"inp_text": str(label), "inp_wav_dir": str(wav_dir), "exp_name": name,
                  "opt_dir": str(exp_dir), "version": req.version, "is_half": "True"}

        def run_script(key: str, extra: dict):
            for idx, gpu_id in enumerate(parts):
                env = {**env_base, **common, **extra, "i_part": str(idx), "all_parts": str(len(parts)),
                       "_CUDA_VISIBLE_DEVICES": gpu_id}
                rc, _ = run_stream([py_exe(cfg), "-s", str(script_path(cfg, key))], str(root), env, log)
                if rc != 0:
                    raise RuntimeError(f"官方步骤 {key} 失败，退出码 {rc}")

        if stage in {"text", "all"}:
            run_script("prep_text", {"bert_pretrained_dir": bert})
            _merge_parts(exp_dir, "2-name2text", ".txt", len(parts))
            log("1Aa 文本与 BERT 特征完成")
        if stage in {"ssl", "all"}:
            run_script("prep_ssl", {"cnhubert_base_dir": hubert, "sv_path": str(root / "GPT_SoVITS" / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt")})
            log("1Ab HuBERT/SSL 特征完成")
        if stage in {"semantic", "all"}:
            run_script("prep_semantic", {"pretrained_s2G": sovits, "s2config_path": str(root / "GPT_SoVITS" / "configs" / "s2.json")})
            _merge_parts(exp_dir, "6-name2semantic", ".tsv", len(parts))
            semantic = exp_dir / "6-name2semantic.tsv"
            if not semantic.read_text(encoding="utf-8").startswith("item_name\tsemantic_audio"):
                semantic.write_text("item_name\tsemantic_audio\n" + semantic.read_text(encoding="utf-8"), encoding="utf-8")
            log("1Ac 语义 Token 完成")
        if stage == "all":
            _write_train_configs(root, base, exp_dir, req.version)
            log("1Aabc 完成，已生成 s1.yaml 和 s2.json，可直接进入 1B 训练")
        return {"dataset": name, "stage": stage, "exp_dir": str(exp_dir), "prepared": True,
                "text": (exp_dir / "2-name2text.txt").exists(), "ssl": (exp_dir / "4-cnhubert").exists(),
                "semantic": (exp_dir / "6-name2semantic.tsv").exists(),
                "configs": [(base / "s1.yaml").exists(), (base / "s2.json").exists()]}

    return start_job("train_prepare", name, worker)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
class TrainReq(BaseModel):
    dataset: str
    version: str = "v2"
    s1_epochs: int = 20
    s2_epochs: int = 8
    batch_size: int = 1
    save_every_epoch: int = 4
    gpu: str = "0"
    from_stage: str = "all"  # all, s1 (GPT) or s2 (SoVITS)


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
    if req.from_stage not in ("all", "s1", "s2"):
        raise HTTPException(400, "from_stage 只能是 all、s1 或 s2")
    if not (base / "label.list").exists():
        raise HTTPException(400, "数据集还没有标注，请先完成打标")
    cfg_missing = [p.name for p in (base / "s1.yaml", base / "s2.json") if not p.exists()]
    exp_dir = Path(cfg["root"]) / "logs" / name
    artifact_missing = [p.name for p in (exp_dir / "2-name2text.txt", exp_dir / "6-name2semantic.tsv") if not p.exists()]
    if not (exp_dir / "4-cnhubert").is_dir():
        artifact_missing.append("4-cnhubert")
    missing = cfg_missing + artifact_missing
    if missing:
        raise HTTPException(400, f"缺少训练准备产物：{', '.join(missing)}。请先在本页运行官方 1A 格式化")
    _guard_feature_leak(base, exp_dir)

    # Apply the 1B controls to the official configs before launching either
    # script. The files remain inspectable and can be rerun outside this UI.
    s1_data = yaml.safe_load((base / "s1.yaml").read_text(encoding="utf-8"))
    gpt_pretrained = s1_data.get("pretrained_s1") or ""
    if not gpt_pretrained or not Path(gpt_pretrained).is_file():
        s1_data["pretrained_s1"] = _default_pretrained_gpt(Path(cfg["root"]), req.version)
        # Old checkpoints may come from a run that initialized GPT from scratch
        # (a missing pretrained_s1 bug). Do not resume that broken run.
        stale_ckpt = exp_dir / f"logs_s1_{req.version}" / "ckpt"
        if stale_ckpt.is_dir():
            shutil.rmtree(stale_ckpt, ignore_errors=True)
        append_log("s1.yaml 缺少有效 pretrained_s1，已补全官方 GPT 底模并清除旧 s1 断点")
    if not Path(s1_data["pretrained_s1"]).is_file():
        raise HTTPException(400, f"GPT 预训练权重不存在：{s1_data['pretrained_s1']}")
    s1_data.setdefault("train", {}).update({
        "epochs": max(1, req.s1_epochs), "batch_size": max(1, req.batch_size),
        "save_every_n_epoch": max(1, req.save_every_epoch),
    })
    (base / "s1.yaml").write_text(yaml.safe_dump(s1_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    s2_data = json.loads((base / "s2.json").read_text(encoding="utf-8"))
    s2_data.setdefault("train", {}).update({
        "epochs": max(1, req.s2_epochs), "batch_size": max(1, req.batch_size),
        "save_every_epoch": max(1, req.save_every_epoch), "gpu_numbers": req.gpu or "0",
    })
    (base / "s2.json").write_text(json.dumps(s2_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # The official s2 trainer saves intermediate G/D checkpoints under
    # data.exp_dir/logs_s2_<version>, then exports the final voice weight to
    # save_weight_dir. savee() catches its own exception, so a missing
    # directory silently loses the final SoVITS weight. Make sure all output
    # directories exist before either trainer starts.
    for d in (
        Path(s1_data.get("output_dir") or ""),
        Path(s2_data.get("data", {}).get("exp_dir") or ""),
        Path(s2_data.get("save_weight_dir") or ""),
        Path(s2_data.get("s2_ckpt_dir") or ""),
        Path(s2_data.get("data", {}).get("exp_dir") or "") / f"logs_s2_{req.version}",
    ):
        if str(d) not in ("", "."):
            d.mkdir(parents=True, exist_ok=True)

    s1, s2 = build_train_commands(cfg, req, base)
    commands = [s1] if req.from_stage == "s1" else ([s2] if req.from_stage == "s2" else [s1, s2])

    def runner():
        train_state.update({"running": True, "start": time.time(), "returncode": None, "cmd": commands[0]})
        append_log(f"=== train start {time.strftime('%H:%M:%S')} ===")
        for idx, cmd in enumerate(commands, 1):
            append_log(f"--- step {idx}: {cmd}")
            train_state["cmd"] = cmd
            try:
                train_env = sub_env(cfg)
                train_env["CUDA_VISIBLE_DEVICES"] = (req.gpu or "0").replace("-", ",")
                p = subprocess.Popen(cmd, shell=True, cwd=cfg["root"], env=train_env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace")
                train_state["pid"] = p.pid
                tail = deque(maxlen=30)
                for line in p.stdout:
                    line = line.rstrip()
                    tail.append(line)
                    # Keep the web UI log compact during long training runs.
                    if ("ERROR" in line or "Traceback" in line or "failed" in line.lower()
                            or "Saving model" in line or "start training" in line
                            or "Epoch" in line or "100%" in line):
                        append_log(line)
                        print(f"[train] {line}", flush=True)
                p.wait()
                train_state["returncode"] = p.returncode
                if p.returncode != 0:
                    append_log(f"!!! step {idx} failed, code={p.returncode}")
                    append_log("--- last output ---")
                    for line in tail:
                        append_log(line)
                    break
            except Exception as e:
                append_log(f"!!! exception: {e}")
                break
        train_state.update({"running": False, "pid": None})

    if train_state["running"]:
        raise HTTPException(409, "已有训练任务在运行")
    threading.Thread(target=runner, daemon=True).start()
    return {"started": True, "steps": commands}


@router.get("/train/status")
def train_status():
    return {
        **train_state,
        "prep_running": any(
            job.get("kind") == "train_prepare" and job.get("status") == "running"
            for job in JOBS.values()
        ),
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
    """List trained weights, tagged by kind.

    SoVITS -> root/SoVITS_weights*/*.pth
    GPT    -> root/GPT_weights*/*.ckpt
    The two kinds are deliberately kept separate so the registration form can
    pair them correctly.
    """
    cfg = load_config()
    root = Path(cfg.get("root") or "")
    found = []
    if root.exists():
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            name = folder.name
            if name.startswith("SoVITS_weights"):
                kind, pattern = "sovits", "*.pth"
            elif name.startswith("GPT_weights"):
                kind, pattern = "gpt", "*.ckpt"
            else:
                continue
            for p in folder.glob(pattern):
                st = p.stat()
                found.append({
                    "path": str(p), "name": p.name, "size": st.st_size,
                    "kind": kind, "folder": name, "mtime": st.st_mtime,
                })
    found.sort(key=lambda x: x.get("mtime", 0), reverse=True)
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
    if not req.ref_audio.strip():
        raise HTTPException(400, "参考音频必填：GPT-SoVITS 推理需要参考音频")
    if not Path(req.ref_audio).is_file():
        raise HTTPException(400, f"参考音频不存在：{req.ref_audio}")
    # prompt_text may be empty: GPT-SoVITS v2 supports "no reference text" mode.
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
