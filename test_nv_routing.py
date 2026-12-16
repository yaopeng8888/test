"""Where do non-verbal sounds (breath/sigh) go in the UVR5 pipeline?

Builds a mix of TTS speech + synthetic breath + synthetic voiced sigh, runs the
3-step UVR5 pipeline keeping ALL outputs, and measures RMS in each known time
window for every output. This empirically shows whether non-verbal content ends
up in the "garbage" residual (other/others/instrument) or stays in the vocal.
"""
import os, sys, shutil, glob
import numpy as np, soundfile as sf
import librosa
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uvr5_pipeline import run_step, MODEL_1, MODEL_2, MODEL_3

PY = os.path.join(HERE, ".venv", "Scripts", "python.exe")
work = os.path.join(HERE, "output", "nv_test")
shutil.rmtree(work, ignore_errors=True)
inp = os.path.join(work, "in")
os.makedirs(inp)

SR = 44100
speech, sr = sf.read(os.path.join(HERE, "sample_output.wav"))
if speech.ndim > 1:
    speech = speech.mean(axis=1)
speech = librosa.resample(speech, orig_sr=sr, target_sr=SR)

rng = np.random.default_rng(0)

def bandnoise(n, lo, hi):
    x = rng.standard_normal(n)
    b, a = signal.butter(2, [lo / (SR / 2), hi / (SR / 2)], btype="band")
    return signal.lfilter(b, a, x)

nb = SR
breath = bandnoise(nb, 300, 3000) * (np.sin(np.pi * np.linspace(0, 1, nb)) ** 1.5)

ns = SR
t = np.linspace(0, 1, ns)
f0 = 110 + 10 * np.sin(2 * np.pi * 0.7 * t)
voiced = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 6)) * 0.5
voiced = voiced + bandnoise(ns, 300, 3000) * 0.8
sigh = voiced * (np.sin(np.pi * np.linspace(0, 1, ns)) ** 1.2)

rms_speech = np.sqrt(np.mean(speech ** 2))
for x in (breath, sigh):
    x *= rms_speech * 10 ** (-18 / 20) / np.sqrt(np.mean(x ** 2))

mix = speech.copy()
mix[3 * SR:4 * SR] += breath
mix[5 * SR:6 * SR] += sigh
sf.write(os.path.join(inp, "nv_test.wav"), mix, SR)

def rms_win(x, a, b):
    seg = x[int(a * SR):int(b * SR)]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0

def report(label, path):
    x, s = sf.read(path, always_2d=True)
    x = x.mean(axis=1)
    if s != SR:
        x = librosa.resample(x, orig_sr=s, target_sr=SR)
    print(f"{label:18} speech={rms_win(x,0.5,2.5):.4f} breath={rms_win(x,3,4):.4f} sigh={rms_win(x,5,6):.4f}", flush=True)

print("windows: speech 0.5-2.5s | breath 3-4s | sigh 5-6s", flush=True)
report("MIX", os.path.join(inp, "nv_test.wav"))

o1 = os.path.join(work, "s1")
run_step(MODEL_1, inp, o1, PY)
v1 = glob.glob(os.path.join(o1, "*vocals*.wav"))
for f in v1:
    report("1 vocals", f)
for f in glob.glob(os.path.join(o1, "*other*.wav")):
    report("1 other", f)

in2 = os.path.join(work, "in2"); os.makedirs(in2)
for f in v1:
    shutil.copy2(f, in2)
o2 = os.path.join(work, "s2")
run_step(MODEL_2, in2, o2, PY)
for f in glob.glob(os.path.join(o2, "*.wav")):
    report("2 main_vocal" if "main_vocal" in os.path.basename(f).lower() else "2 others", f)

in3 = os.path.join(work, "in3"); os.makedirs(in3)
for f in glob.glob(os.path.join(o2, "*main_vocal*.wav")):
    shutil.copy2(f, in3)
o3 = os.path.join(work, "s3")
run_step(MODEL_3, in3, o3, PY)
for f in glob.glob(os.path.join(o3, "*.wav")):
    b = os.path.basename(f).lower()
    report("3 vocal" if b.startswith("vocal") else "3 instrument", f)
