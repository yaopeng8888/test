"""Minimal test: run only UVR5 step 1 (bs_roformer vocal extraction)."""
import os, sys, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
GSV = HERE
PY = os.path.join(GSV, ".venv", "Scripts", "python.exe")

# prepare a 1-input folder
test_in = os.path.join(GSV, "output", "uvr5_test_in")
out = os.path.join(GSV, "output", "uvr5_opt")
os.makedirs(test_in, exist_ok=True)
src = os.path.join(GSV, "sample_output.wav")
shutil.copy2(src, os.path.join(test_in, "test_vocal.wav"))

# write step runner inline (only step 1)
runner = os.path.join(GSV, ".uvr_step.py")
from uvr5_pipeline import RUNNER
with open(runner, "w", encoding="utf-8") as f:
    f.write(RUNNER.format(gsv=GSV.replace("\\", "\\\\")))

env = os.environ.copy()
env["PYTHONIOENCODING"] = "utf-8"
env["MPLCONFIGDIR"] = os.path.join(GSV, ".mpl")
cmd = [PY, runner, "--model", "model_bs_roformer_ep_317_sdr_12.9755", "--inp", test_in, "--out", out]
print("running:", " ".join(cmd))
r = subprocess.run(cmd, env=env, cwd=GSV)
print("exit:", r.returncode)
print("--- output files ---")
for root, dirs, files in os.walk(out):
    for f in files:
        p = os.path.join(root, f)
        print(" ", os.path.relpath(p, GSV), f"{os.path.getsize(p)/1024:.0f} KB")
