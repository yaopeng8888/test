"""GPT-SoVITS v2 inference smoke test: VRAM/RAM/latency."""
import os, sys, time, json, wave, math, struct

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
import sys
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "GPT_SoVITS"))

import torch

# torchaudio 2.11 requires torchcodec for load(); patch with soundfile instead
import torchaudio
import soundfile as sf

def _sf_load(path, *a, **kw):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T).contiguous(), sr

torchaudio.load = _sf_load

def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024**2
    except Exception:
        return float("nan")

def vram():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1024**3, total / 1024**3

print("=" * 60)
print(f"GPT-SoVITS v2 | torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
print("=" * 60)

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

cfg = {
    "device": "cuda",
    "is_half": True,
    "version": "v2",
    "t2s_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
    "vits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
    "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
}
# generate ref audio if missing
ref = os.path.join(HERE, "ref_synth.wav")
if not os.path.exists(ref):
    SR = 32000
    with wave.open(ref, "w") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        frames = bytearray()
        for i in range(int(SR * 4)):
            t = i / SR
            f0 = 180 + 20 * math.sin(2 * math.pi * 1.5 * t)
            v = sum(math.sin(2 * math.pi * f0 * h * t) / h for h in range(1, 8))
            env = max(0.0, math.sin(2 * math.pi * 4 * t)) ** 0.5
            frames += struct.pack("<h", int(max(-1, min(1, v * env * 0.25)) * 32767))
        w.writeframes(bytes(frames))

t0 = time.time()
tts = TTS(TTS_Config(cfg))
torch.cuda.synchronize()
load_s = time.time() - t0
u, tot = vram()
print(f"[LOAD] {load_s:.1f}s | VRAM {u:.2f}/{tot:.2f} GB | RSS {rss_mb():.0f} MB")

TEXTS = ["你好。", "今天天气很好，我想去公园里散散步。"]
results = []
for i, text in enumerate(TEXTS):
    torch.cuda.reset_peak_memory_stats()
    inputs = {
        "text": text, "text_lang": "zh",
        "ref_audio_path": ref, "prompt_text": "今天天气很好，我想去公园里散散步。", "prompt_lang": "zh",
        "top_k": 15, "top_p": 1, "temperature": 1,
        "text_split_method": "cut5", "batch_size": 1, "speed_factor": 1.0,
        "seed": 42, "parallel_infer": True, "repetition_penalty": 1.35,
    }
    t0 = time.time()
    # run() returns a generator in this GSV version; collect the final (sr, audio)
    gen = tts.run(inputs)
    sr, audio = None, None
    for item in gen:
        if isinstance(item, tuple) and len(item) == 2:
            sr, audio = item
    dt = time.time() - t0
    dur = len(audio) / sr if audio is not None else 0
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"[RUN{i}] {dt:.2f}s | audio {dur:.2f}s | RTF {dt/dur:.2f} | peak {peak:.2f} GB | RSS {rss_mb():.0f} MB")
    results.append({"latency": round(dt, 2), "audio_s": round(dur, 2), "rtf": round(dt/dur, 2), "peak_gb": round(peak, 2)})

summary = {
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "load_s": round(load_s, 1),
    "vram_after_load_gb": round(u, 2),
    "rss_mb": round(rss_mb()),
    "runs": results,
}
open(os.path.join(HERE, "result.json"), "w", encoding="utf-8").write(json.dumps(summary, ensure_ascii=False, indent=2))
print("wrote result.json")
