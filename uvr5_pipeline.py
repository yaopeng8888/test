"""UVR5 batch pipeline for GPT-SoVITS dataset prep.

Pipeline (per the user's established workflow):
  1) model_bs_roformer_ep_317_sdr_12.9755  -> extract vocals
  2) onnx_dereverb_By_FoxJoy               -> remove reverb
  3) VR-DeEchoAggressive                   -> remove echo aggressively
  4) keep only the final vocal files, move to output/uvr5_opt/final

Each step runs in a SEPARATE process so the GPU model is fully unloaded between
steps (official uvr() already calls torch.cuda.empty_cache() in finally).

Usage:
  python uvr5_pipeline.py <input_dir>
  python uvr5_pipeline.py <input_dir> --out <output_dir>
"""
import os, sys, subprocess, shutil, argparse, glob

HERE = os.path.dirname(os.path.abspath(__file__))
GSV = HERE  # this script lives at GPT-SoVITS root

MODEL_1 = "model_bs_roformer_ep_317_sdr_12.9755"
MODEL_2 = "onnx_dereverb_By_FoxJoy"
MODEL_3 = "VR-DeEchoAggressive"

DEFAULT_OUT = os.path.join(GSV, "output", "uvr5_opt")

STEP_TMPL = r'''
import os, sys
sys.argv = ["webui", "cuda", "True", "0", "False"]
sys.path.insert(0, r"{gsv}")
sys.path.insert(0, r"{gsv}\tools\uvr5")
os.chdir(r"{gsv}")
from webui import uvr  # tools/uvr5/webui.py binds app on import; harmless
# patch: importing tools/uvr5/webui launches gradio; we instead load uvr function lazily below
'''

# We do NOT import tools/uvr5/webui.py directly (it launches gradio on import).
# Instead we re-implement the tiny dispatch that calls the official classes.

RUNNER = r'''
import os, sys, glob, argparse, traceback
GSV = r"{gsv}"
sys.path.insert(0, GSV)
sys.path.insert(0, os.path.join(GSV, "tools", "uvr5"))
os.chdir(GSV)
import torch

def clean_path(path_str):
    # strip quotes/whitespace that Gradio sometimes wraps paths in
    return (path_str or "").strip().strip('"').strip("'")

from bsroformer import Roformer_Loader
from mdxnet import MDXNetDereverb
from vr import AudioPre, AudioPreDeEcho

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

model_name = a.model
inp = clean_path(a.inp)
out = clean_path(a.out)
os.makedirs(out, exist_ok=True)
weight_root = os.path.join(GSV, "tools", "uvr5", "uvr5_weights")
device = "cuda"
is_half = True
agg = 10
fmt = "wav"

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

import subprocess as _sp
paths = [os.path.join(inp, n) for n in os.listdir(inp)]
for p in paths:
    if not os.path.isfile(p):
        continue
    work = p
    try:
        # official flow: reformat to 44100Hz stereo before processing
        import ffmpeg as _ff
        info = _ff.probe(p, cmd="ffprobe")
        st = info["streams"][0]
        if not (st.get("channels") == 2 and st.get("sample_rate") == "44100"):
            work = os.path.join(os.environ.get("TEMP", out), os.path.basename(p) + ".reformat.wav")
            _sp.run(['ffmpeg', '-i', p, '-vn', '-acodec', 'pcm_s16le', '-ac', '2', '-ar', '44100', work, '-y'],
                    stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, check=True)
    except Exception:
        work = p
    try:
        pre._path_audio_(work, out, out, fmt, False)
        print("OK", os.path.basename(p), flush=True)
    except Exception as e:
        print("FAIL", os.path.basename(p), repr(e), flush=True)

del pre
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("STEP DONE", model_name, flush=True)
'''


def run_step(model, inp, out, py):
    script = os.path.join(HERE, ".uvr_step.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(RUNNER.format(gsv=GSV.replace("\\", "\\\\")))
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLCONFIGDIR"] = os.path.join(GSV, ".mpl")
    cmd = [py, script, "--model", model, "--inp", inp, "--out", out]
    print(f"\n=== STEP: {model} ===", flush=True)
    r = subprocess.run(cmd, env=env, cwd=GSV)
    if r.returncode != 0:
        raise RuntimeError(f"step {model} failed with code {r.returncode}")


def pick_vocals(folder):
    """Keep only vocal files; drop instrument/other/reverb duplicates."""
    keep = []
    for f in sorted(glob.glob(os.path.join(folder, "*.wav"))):
        b = os.path.basename(f).lower()
        # bsroformer writes <name>_vocals.wav; dereverb writes vocal_<name>... ;
        # DeEcho writes vocal_<name>... as vocal and instrument_... as ins.
        if "vocal" in b and "instrument" not in b and "other" not in b:
            keep.append(f)
        elif b.endswith("_vocals.wav"):
            keep.append(f)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--py", default=os.path.join(GSV, ".venv", "Scripts", "python.exe"))
    args = ap.parse_args()

    inp = os.path.abspath(args.inp)
    out = os.path.abspath(args.out)
    final = os.path.join(out, "final")
    os.makedirs(final, exist_ok=True)

    if not os.path.isdir(inp):
        print("input dir not found:", inp)
        sys.exit(1)

    # three steps, each into its own temp folder, chained
    t1 = os.path.join(out, "_step1_vocal")
    t2 = os.path.join(out, "_step2_dereverb")
    t3 = os.path.join(out, "_step3_deecho")

    # step 1: extract vocals from raw
    run_step(MODEL_1, inp, t1, args.py)
    s1 = [f for f in glob.glob(os.path.join(t1, "*.wav")) if "vocal" in os.path.basename(f).lower()
          and "other" not in os.path.basename(f).lower()]
    if not s1:
        # bsroformer may write to a subfolder that matches instrument name
        s1 = [f for f in glob.glob(os.path.join(t1, "**", "*vocals*.wav"), recursive=True)]
    if not s1:
        print("step1 produced no vocal wav; files:", os.listdir(t1) if os.path.isdir(t1) else "none")
        sys.exit(2)

    # stage step1 vocals into a clean folder for step2
    s1in = os.path.join(out, "_s1in")
    os.makedirs(s1in, exist_ok=True)
    for f in s1:
        shutil.copy2(f, os.path.join(s1in, os.path.basename(f)))

    # step 2: dereverb (only vocals; output is <name>_main_vocal.wav)
    run_step(MODEL_2, s1in, t2, args.py)
    s2 = [f for f in glob.glob(os.path.join(t2, "*.wav")) if "main_vocal" in os.path.basename(f).lower()]
    if not s2:
        print("step2 produced no main_vocal wav; files:", os.listdir(t2) if os.path.isdir(t2) else "none")
        sys.exit(3)
    s2in = os.path.join(out, "_s2in")
    os.makedirs(s2in, exist_ok=True)
    for f in s2:
        shutil.copy2(f, os.path.join(s2in, os.path.basename(f)))

    # step 3: de-echo aggressive (only vocals)
    run_step(MODEL_3, s2in, t3, args.py)

    # collect final vocal files from last successful step
    finals = pick_vocals(t3)
    for f in finals:
        shutil.copy2(f, os.path.join(final, os.path.basename(f)))
    print(f"\nDONE: {len(finals)} vocal files -> {final}")
    for f in finals:
        print("  ", os.path.basename(f))


if __name__ == "__main__":
    main()
