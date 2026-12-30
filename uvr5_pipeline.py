"""UVR5 batch pipeline for GPT-SoVITS dataset prep.

Storage / naming layout per dataset (default root: output/uvr5_opt/):

  <dataset>/
    raw/                    original inputs, untouched copy
    1_vocal/vocals/         bs_roformer: <name>_vocals.wav      <- kept
    1_vocal/other/          bs_roformer: <name>_other.wav       <- kept for reference
    2_dereverb/vocals/      onnx_dereverb: <name>_main_vocal.wav <- kept
    2_dereverb/other/       onnx_dereverb: <name>_others.wav
    3_deecho/vocals/        DeEchoAggressive: vocal_<name>_10.wav <- kept
    3_deecho/other/         DeEchoAggressive: instrument_<name>_10.wav
    final/                  clean vocal, canonical name: <original basename>.wav
    meta.json               dataset, params, per-file chain

Rules:
  - Every step reads/writes only its own folder; outputs are split into
    vocals/ (kept) and other/ (reference, not used downstream).
  - Inputs to steps 2 and 3 are staged under _stage/ with the CANONICAL name
    (<original basename>.wav), so model-added suffixes never accumulate.
  - final/<name>.wav uses the original input basename — this is the stable key
    that downstream slicing / labeling joins on.
  - raw/ keeps a copy of the inputs so the chain can be re-run or audited.

Run: python uvr5_pipeline.py <input_dir> [--name <dataset>] [--out <dir>]
"""
import os, sys, subprocess, shutil, argparse, glob, json, time

HERE = os.path.dirname(os.path.abspath(__file__))
GSV = HERE

MODEL_1 = "model_bs_roformer_ep_317_sdr_12.9755"
MODEL_2 = "onnx_dereverb_By_FoxJoy"
MODEL_3 = "VR-DeEchoAggressive"

DEFAULT_OUT = os.path.join(GSV, "output", "uvr5_opt")
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

# The step runner is generated once; it loads one official UVR5 model and runs
# it over a folder in a separate process (frees VRAM between steps).
RUNNER = r'''
import os, sys, argparse
GSV = r"{gsv}"
sys.path.insert(0, GSV)
sys.path.insert(0, os.path.join(GSV, "tools", "uvr5"))
os.chdir(GSV)
import torch

def clean_path(path_str):
    return (path_str or "").strip().strip('"').strip("'")

from bsroformer import Roformer_Loader
from mdxnet import MDXNetDereverb
from vr import AudioPre, AudioPreDeEcho

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--inp", required=True)
ap.add_argument("--vocal-out", required=True)
ap.add_argument("--other-out", required=True)
a = ap.parse_args()

model_name = a.model
inp = clean_path(a.inp)
vocal_out = clean_path(a.vocal_out)
other_out = clean_path(a.other_out)
os.makedirs(vocal_out, exist_ok=True)
os.makedirs(other_out, exist_ok=True)
weight_root = os.path.join(GSV, "tools", "uvr5", "uvr5_weights")
device = "cuda"
is_half = True
agg = 10
fmt = "wav"

print("loading model:", model_name, flush=True)
if model_name == "onnx_dereverb_By_FoxJoy":
    pre = MDXNetDereverb(15)
elif "roformer" in model_name.lower():
    pre = Roformer_Loader(
        model_path=os.path.join(weight_root, model_name + ".ckpt"),
        config_path=os.path.join(weight_root, model_name + ".yaml"),
        device=device, is_half=is_half)
else:
    cls = AudioPre if "DeEcho" not in model_name else AudioPreDeEcho
    pre = cls(agg=agg, model_path=os.path.join(weight_root, model_name + ".pth"),
              device=device, is_half=is_half)
print("model loaded:", model_name, flush=True)

paths = [os.path.join(inp, n) for n in os.listdir(inp)]
for p in paths:
    if not os.path.isfile(p):
        continue
    print("processing:", os.path.basename(p), flush=True)
    work = p
    try:
        # official flow: reformat to 44100Hz stereo before processing
        import ffmpeg as _ff
        info = _ff.probe(p, cmd="ffprobe")
        st = info["streams"][0]
        if not (st.get("channels") == 2 and st.get("sample_rate") == "44100"):
            work = os.path.join(os.environ.get("TEMP", vocal_out), os.path.basename(p) + ".reformat.wav")
            import subprocess as _sp
            _sp.run(['ffmpeg', '-i', p, '-vn', '-acodec', 'pcm_s16le', '-ac', '2', '-ar', '44100', work, '-y'],
                    stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, check=True)
    except Exception:
        work = p
    try:
        # AudioPre's signature is (ins_root, vocal_root). AudioPreDeEcho is
        # (vocal_root, ins_root) and its 3 VR DeEcho models intentionally swap
        # vocal/instrument outputs (see the source comment "3个VR模型vocal和ins
        # 是反的"). Passing (other_out, vocal_out) for DeEcho lands the
        # residual in vocals/ and the real de-echoed voice in other/.
        if "DeEcho" in model_name:
            pre._path_audio_(work, vocal_out, other_out, fmt, False)
        else:
            pre._path_audio_(work, other_out, vocal_out, fmt, False)
        print("OK", os.path.basename(p), flush=True)
    except Exception as e:
        print("FAIL", os.path.basename(p), repr(e), flush=True)

del pre
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("STEP DONE", model_name, flush=True)
'''


def run_step(model, inp, vocal_out, other_out, py):
    script = os.path.join(HERE, ".uvr_step.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(RUNNER.format(gsv=GSV.replace("\\", "\\\\")))
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLCONFIGDIR"] = os.path.join(GSV, ".mpl")
    cmd = [py, "-u", script, "--model", model, "--inp", inp,
           "--vocal-out", vocal_out, "--other-out", other_out]
    print(f"\n=== STEP: {model} ===", flush=True)
    r = subprocess.run(cmd, env=env, cwd=GSV)
    if r.returncode != 0:
        raise RuntimeError(f"step {model} failed with code {r.returncode}")


def base_of(name):
    """Recover the original input basename from any UVR5 output name.

    Handles chains like:
      nv_test.wav -> nv_test_vocals.wav
                  -> nv_test.wav_main_vocal.wav
                  -> vocal_nv_test.wav_main_vocal.wav_10.wav
    """
    b = os.path.basename(name)
    changed = True
    while changed:
        changed = False
        for ext in AUDIO_EXTS:
            if b.lower().endswith(ext):
                b = b[: -len(ext)]
                changed = True
        for suf in ("_vocals", "_other", "_main_vocal", "_others", "_10"):
            if b.lower().endswith(suf):
                b = b[: -len(suf)]
                changed = True
        for pre in ("vocal_", "instrument_"):
            if b.lower().startswith(pre):
                b = b[len(pre):]
                changed = True
    return b or "unnamed"


def list_audio(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(
        f for f in glob.glob(os.path.join(folder, "*"))
        if os.path.isfile(f) and f.lower().endswith(AUDIO_EXTS)
    )


def split_outputs(folder, is_vocal, vocals_dir, other_dir):
    """Move step outputs into vocals/ and other/ subfolders; return vocal files."""
    os.makedirs(vocals_dir, exist_ok=True)
    os.makedirs(other_dir, exist_ok=True)
    kept = []
    for f in list_audio(folder):
        dst_dir = vocals_dir if is_vocal(os.path.basename(f)) else other_dir
        dst = os.path.join(dst_dir, os.path.basename(f))
        if os.path.abspath(f) != os.path.abspath(dst):
            shutil.move(f, dst)
        if dst_dir == vocals_dir:
            kept.append(dst)
    return kept


def stage(src_files, dst_dir):
    """Copy files into dst_dir under the canonical name <original basename>.wav."""
    if os.path.isdir(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    out = []
    for f in src_files:
        dst = os.path.join(dst_dir, base_of(f) + ".wav")
        shutil.copy2(f, dst)
        out.append(dst)
    return out


def slugify(name):
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name) or "model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--name", default="", help="dataset name; default = input folder name")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--py", default=os.path.join(GSV, ".venv", "Scripts", "python.exe"))
    ap.add_argument("--single", action="store_true", help="run one model instead of the 3-step chain")
    ap.add_argument("--model", default="", help="model name for --single")
    args = ap.parse_args()

    inp = os.path.abspath(args.inp)
    if not os.path.isdir(inp):
        print("input dir not found:", inp)
        sys.exit(1)
    inputs = list_audio(inp)
    if not inputs:
        print("no audio files in", inp)
        sys.exit(1)
    ds = (args.name or os.path.basename(inp.rstrip("\\/"))).strip() or "dataset"
    root = os.path.abspath(args.out)
    dset = os.path.join(root, ds)

    d_raw = os.path.join(dset, "raw")
    d1 = os.path.join(dset, "1_vocal")
    d2 = os.path.join(dset, "2_dereverb")
    d3 = os.path.join(dset, "3_deecho")
    d_stage = os.path.join(dset, "_stage")
    d_final = os.path.join(dset, "final")
    for d in (d_raw, d1, d2, d3, d_stage, d_final):
        os.makedirs(d, exist_ok=True)

    def publish_final(vocal_files):
        if os.path.isdir(d_final):
            shutil.rmtree(d_final)
        os.makedirs(d_final)
        finals = []
        for f in vocal_files:
            dst = os.path.join(d_final, base_of(f) + ".wav")
            shutil.copy2(f, dst)
            finals.append(dst)
        return finals

    # ------------------------------------------------------------------ #
    # single-model mode (official WebUI style: pick one model, pick input)
    # ------------------------------------------------------------------ #
    if args.single:
        if not args.model:
            print("--single requires --model")
            sys.exit(1)
        slug = slugify(args.model)
        mdir = os.path.join(dset, "models", slug)
        if os.path.isdir(mdir):
            shutil.rmtree(mdir)
        vocal_dir = os.path.join(mdir, "vocals")
        other_dir = os.path.join(mdir, "other")
        os.makedirs(vocal_dir)
        os.makedirs(other_dir)
        print(f"\n=== SINGLE MODEL: {args.model} (input: {inp}) ===", flush=True)
        run_step(args.model, inp, vocal_dir, other_dir, args.py)
        vocals = list_audio(vocal_dir)
        if not vocals:
            print("model produced no vocal output in", vocal_dir)
            sys.exit(2)
        finals = publish_final(vocals)
        meta = {
            "dataset": ds,
            "mode": "single",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": args.model,
            "input": inp,
            "inputs": [os.path.basename(f) for f in inputs],
            "final": [os.path.basename(f) for f in finals],
            "layout": {
                "models/<model>/vocals": "model vocal output (kept)",
                "models/<model>/other": "model residual",
                "final": "clean vocal, canonical name = original basename",
            },
        }
        with open(os.path.join(mdir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"\nDONE: {len(finals)} clean vocal files -> {d_final}")
        for f in finals:
            print("  ", os.path.basename(f))
        return

    # ------------------------------------------------------------------ #
    # recommended 3-step chain
    # ------------------------------------------------------------------ #
    # fresh run: drop previous intermediate outputs and re-copy inputs
    for d in (d1, d2, d3):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
    if os.path.isdir(d_raw):
        shutil.rmtree(d_raw)
    os.makedirs(d_raw)
    for f in inputs:
        shutil.copy2(f, os.path.join(d_raw, os.path.basename(f)))

    # step 1: vocal extraction (raw -> 1_vocal)
    run_step(MODEL_1, d_raw, os.path.join(d1, "vocals"), os.path.join(d1, "other"), args.py)
    v1 = list_audio(os.path.join(d1, "vocals"))
    if not v1:
        print("step1 produced no vocal files in", d1)
        sys.exit(2)

    # step 2: dereverb (canonical-named 1_vocal -> 2_dereverb)
    in2_dir = os.path.join(d_stage, "step2_in")
    stage(v1, in2_dir)
    run_step(MODEL_2, in2_dir, os.path.join(d2, "vocals"), os.path.join(d2, "other"), args.py)
    v2 = list_audio(os.path.join(d2, "vocals"))
    if not v2:
        print("step2 produced no vocal files in", d2)
        sys.exit(3)

    # step 3: de-echo aggressive (canonical-named 2_dereverb -> 3_deecho)
    in3_dir = os.path.join(d_stage, "step3_in")
    stage(v2, in3_dir)
    run_step(MODEL_3, in3_dir, os.path.join(d3, "vocals"), os.path.join(d3, "other"), args.py)
    v3 = list_audio(os.path.join(d3, "vocals"))
    if not v3:
        print("step3 produced no vocal files in", d3)
        sys.exit(4)

    finals = publish_final(v3)

    meta = {
        "dataset": ds,
        "mode": "chain",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": {"1_vocal": MODEL_1, "2_dereverb": MODEL_2, "3_deecho": MODEL_3},
        "agg": 10,
        "format": "wav",
        "inputs": [os.path.basename(f) for f in inputs],
        "final": [os.path.basename(f) for f in finals],
        "layout": {
            "raw": "original inputs",
            "1_vocal/vocals": "bs_roformer vocals (kept)",
            "1_vocal/other": "bs_roformer non-vocal residual",
            "2_dereverb/vocals": "dereverb main_vocal (kept)",
            "2_dereverb/other": "dereverb others",
            "3_deecho/vocals": "de-echo vocal (kept)",
            "3_deecho/other": "de-echo instrument",
            "final": "clean vocal, canonical name = original basename",
        },
    }
    with open(os.path.join(dset, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDONE: {len(finals)} clean vocal files -> {d_final}")
    for f in finals:
        print("  ", os.path.basename(f))


if __name__ == "__main__":
    main()
