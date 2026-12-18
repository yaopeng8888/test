"""Soundfile-backed entry for the official slicer.

This is a drop-in replacement for `tools/slice_audio.py` for machines where the
ffmpeg CLI / gradio stack is not installed. It keeps the slicing algorithm in
`tools/slicer2.py` (the official one) and only swaps audio decoding for
librosa/soundfile. CLI arguments are identical to `tools/slice_audio.py`:

    python tools/run_slice.py <inp> <opt_root> <threshold> <min_length>
        <min_interval> <hop_size> <max_sil_kept> <_max> <alpha> <i_part> <all_part>
"""
import os
import sys
import traceback

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slicer2 import Slicer  # noqa: E402


def load_audio(path, sr=32000):
    import librosa

    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio


def slice_audio(
    inp, opt_root, threshold, min_length, min_interval, hop_size, max_sil_kept,
    _max, alpha, i_part, all_part,
):
    os.makedirs(opt_root, exist_ok=True)
    if os.path.isfile(inp):
        inputs = [inp]
    elif os.path.isdir(inp):
        inputs = [os.path.join(inp, name) for name in sorted(os.listdir(inp))]
    else:
        return "输入路径存在但既不是文件也不是文件夹"
    slicer = Slicer(
        sr=32000,
        threshold=int(threshold),
        min_length=int(min_length),
        min_interval=int(min_interval),
        hop_size=int(hop_size),
        max_sil_kept=int(max_sil_kept),
    )
    _max = float(_max)
    alpha = float(alpha)
    for inp_path in inputs[int(i_part) :: int(all_part)]:
        try:
            name = os.path.basename(inp_path)
            audio = load_audio(inp_path, 32000)
            for chunk, start, end in slicer.slice(audio):
                tmp_max = np.abs(chunk).max()
                if tmp_max < 1e-6:
                    continue  # skip digital silence; unusable as training data
                if tmp_max > 1:
                    chunk = chunk / tmp_max
                chunk = (chunk / tmp_max * (_max * alpha)) + (1 - alpha) * chunk
                wavfile.write(
                    "%s/%s_%010d_%010d.wav" % (opt_root, name, start, end),
                    32000,
                    (chunk * 32767).astype(np.int16),
                )
        except Exception:
            print(inp_path, "->fail->", traceback.format_exc())
    return "执行完毕，请检查输出文件"


if __name__ == "__main__":
    print(slice_audio(*sys.argv[1:]))
