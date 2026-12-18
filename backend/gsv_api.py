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


@router.post("/datasets/{name}/upload")
async def upload_raw(name: str, files: list[UploadFile] = File(...)):
    name = safe_name(name)
    raw = dset(name) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (dset(name) / "sliced").mkdir(parents=True, exist_ok=True)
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


class Uvr5Req(BaseModel):
    pass


@router.post("/datasets/{name}/uvr5")
def uvr5_dataset(name: str):
    """Run the UVR5 chain (vocal extract -> dereverb -> de-echo) on dataset raw/.

    The chain processes ALL files in raw/ every time it runs. Because the clean
    vocals replace the previous ones, all downstream artifacts derived from the
    old clean vocals (clean/, sliced/, asr/, label.list) are cleared after a
    successful run — otherwise labels would point at stale audio.

    Outputs go to <GSV>/output/uvr5_opt/<name>/, and the clean vocals in
    final/ are copied back to <dataset>/clean/ for the next stage (slicing).
    """
    name = safe_name(name)
    cfg = load_config()
    require_gsv(cfg, "uvr5")
    base = dset(name)
    raw = base / "raw"
    if not wavs_in(raw):
        raise HTTPException(400, "没有原始素材，请先上传")

    root = Path(cfg["root"])
    out_root = root / "output" / "uvr5_opt"
    cmd = [
        py_exe(cfg), str(script_path(cfg, "uvr5")), str(raw),
        "--name", name, "--out", str(out_root),
        "--py", py_exe(cfg),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=str(root), env=sub_env(cfg))
    if run.returncode != 0:
        raise HTTPException(500, f"UVR5 失败：{(run.stderr or run.stdout)[-800:]}")

    final_dir = out_root / name / "final"
    finals = wavs_in(final_dir)
    if not finals:
        raise HTTPException(500, "UVR5 未产出 clean 人声文件")

    # successful run -> invalidate everything derived from the previous clean set
    for sub in ("sliced", "asr"):
        d = base / sub
        if d.exists():
            shutil.rmtree(d)
    label = base / "label.list"
    if label.exists():
        label.unlink()
    clean_dir = base / "clean"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)

    cleaned = []
    for f in finals:
        shutil.copy2(f, clean_dir / f.name)
        cleaned.append(f.name)

    return {
        "name": name,
        "clean": len(cleaned),
        "files": cleaned[:20],
        "clean_dir": str(clean_dir),
        "chain_dir": str(out_root / name),
        "cleared": ["sliced", "asr", "label.list"],
    }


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

    # a fresh slice pass invalidates everything derived from the old clips
    for sub in ("sliced", "denoised", "asr"):
        d = base / sub
        if d.exists():
            shutil.rmtree(d)
    for f in ("label.list", "nonlang.list"):
        pth = base / f
        if pth.exists():
            pth.unlink()
    sliced.mkdir(parents=True, exist_ok=True)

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
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=cfg["root"], env=sub_env(cfg))
        if r.returncode != 0:
            raise HTTPException(500, f"切分失败：{(r.stderr or r.stdout)[-500:]}")

    out = wavs_in(sliced)
    meta = {"preset": req.preset, "params": p, "input": str(src), "count": len(out),
            "files": [x.name for x in out[:50]]}
    (base / "slice_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"name": name, "preset": req.preset, "params": p, "sliced": len(out),
            "files": [x.name for x in out[:20]]}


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
    if denoised.exists():
        shutil.rmtree(denoised)
    denoised.mkdir(parents=True, exist_ok=True)

    cmd = [
        py_exe(cfg), "-s", str(script_path(cfg, "denoise")),
        "-i", str(sliced), "-o", str(denoised), "-p", "float32",
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=cfg["root"], env=sub_env(cfg))
    if run.returncode != 0:
        raise HTTPException(500, f"降噪失败：{(run.stderr or run.stdout)[-600:]}")
    out = wavs_in(denoised)
    if not out:
        raise HTTPException(500, f"降噪未产出文件：{(run.stdout or run.stderr)[-600:]}")

    # labels derived from the old denoised set are no longer trustworthy
    for sub in ("asr",):
        d = base / sub
        if d.exists():
            shutil.rmtree(d)
    for f in ("label.list", "nonlang.list"):
        pth = base / f
        if pth.exists():
            pth.unlink()

    return {"name": name, "denoised": len(out), "sliced": len(wavs_in(sliced))}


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
    if asr_dir.exists():
        shutil.rmtree(asr_dir)
    asr_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        py_exe(cfg), "-s", str(script_path(cfg, "asr")),
        "-i", str(inp_dir), "-o", str(asr_dir),
        "-s", req.size, "-l", req.lang, "-p", req.precision,
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=cfg["root"], env=sub_env(cfg))
    if run.returncode != 0:
        raise HTTPException(500, f"ASR 失败：{(run.stderr or run.stdout)[-600:]}")

    # official ASR writes <basename>.list into asr_dir
    lists = sorted(asr_dir.glob("*.list"))
    if not lists:
        raise HTTPException(500, f"ASR 未生成 .list 标注文件：{(run.stderr or run.stdout)[-600:]}")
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
    (base / "asr_meta.json").write_text(json.dumps({
        "source": req.source, "backend": "official funasr_asr.py",
        "lang": req.lang, "label_lines": len(labeled), "nonlang_lines": len(nonlang),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"name": name, "source": req.source, "label": str(merged),
            "lines": len(labeled), "nonlang": len(nonlang)}


@router.get("/datasets/{name}/label")
def get_label(name: str):
    p = dset(name) / "label.list"
    if not p.exists():
        raise HTTPException(404, "还没有标注文件")
    return {"name": name, "content": p.read_text(encoding="utf-8")}


class LabelReq(BaseModel):
    content: str


@router.post("/datasets/{name}/label")
def set_label(name: str, req: LabelReq):
    p = dset(name) / "label.list"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(req.content, encoding="utf-8")
    return {"name": name, "lines": len([x for x in req.content.splitlines() if x.strip()])}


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
