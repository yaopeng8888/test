"""Launch GPT-SoVITS api_v2.py with compatibility patches.

Usage:
  python serve.py            # http://127.0.0.1:9880
  python serve.py -p 9881    # custom port
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "GPT_SoVITS"))

# torchaudio 2.11 requires torchcodec; patch load() with soundfile
import torchaudio, soundfile as sf, torch

def _sf_load(path, *a, **kw):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T).contiguous(), sr

torchaudio.load = _sf_load

_mpl = os.path.join(HERE, ".mpl")
os.makedirs(_mpl, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl)

port = "9880"
if "-p" in sys.argv:
    port = sys.argv[sys.argv.index("-p") + 1]

sys.argv = ["api_v2.py", "-p", port]
import runpy
runpy.run_path(os.path.join(HERE, "api_v2.py"), run_name="__main__")
