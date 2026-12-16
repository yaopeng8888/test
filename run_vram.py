"""Save synthesized audio + sample real VRAM via nvidia-smi during inference."""
import os, sys, time, subprocess, wave, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "GPT_SoVITS"))

import torch, torchaudio, soundfile as sf

def _sf_load(path, *a, **kw):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T).contiguous(), sr
torchaudio.load = _sf_load

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

cfg = {
    "device": "cuda", "is_half": True, "version": "v2",
    "t2s_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
    "vits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
    "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
}
tts = TTS(TTS_Config(cfg))
torch.cuda.synchronize()

def vram_nvidia():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=5, text=True)
        return float(out.strip().splitlines()[0]) / 1024
    except Exception:
        return float("nan")

base_vram = vram_nvidia()
print(f"VRAM after load (nvidia-smi): {base_vram:.2f} GB", flush=True)

peak = [base_vram]
stop = False
def sampler():
    while not stop:
        peak[0] = max(peak[0], vram_nvidia())
        time.sleep(0.1)
import threading
th = threading.Thread(target=sampler, daemon=True); th.start()

inputs = {
    "text": "今天天气很好，我想去公园里散散步，顺便看看那边的花开了没有。你还没睡啊，我小声跟你说件事。",
    "text_lang": "zh",
    "ref_audio_path": os.path.join(HERE, "ref_synth.wav"),
    "prompt_text": "今天天气很好，我想去公园里散散步。", "prompt_lang": "zh",
    "top_k": 15, "top_p": 1, "temperature": 1,
    "text_split_method": "cut5", "batch_size": 1, "speed_factor": 1.0,
    "seed": 42, "parallel_infer": True, "repetition_penalty": 1.35,
}
t0 = time.time()
sr, audio = None, None
for item in tts.run(inputs):
    if isinstance(item, tuple) and len(item) == 2:
        sr, audio = item
dt = time.time() - t0
stop = True; th.join(timeout=1)

if audio is not None:
    a = np.asarray(audio).squeeze()
    sf.write(os.path.join(HERE, "sample_output.wav"), a, sr)
    print(f"SAMPLE: {len(a)/sr:.2f}s @ {sr}Hz -> sample_output.wav", flush=True)

print(f"Long sentence: {dt:.2f}s | peak VRAM (nvidia-smi): {peak[0]:.2f} GB", flush=True)
open(os.path.join(HERE, "result2.json"), "w").write(
    '{"base_vram_gb": %.2f, "peak_vram_gb": %.2f, "latency_s": %.2f, "audio_s": %.2f}' %
    (base_vram, peak[0], dt, len(a)/sr if audio is not None else 0))
