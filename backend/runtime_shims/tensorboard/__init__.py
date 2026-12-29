"""Minimal TensorBoard writer shim for a training smoke run.

GPT-SoVITS uses SummaryWriter only for optional scalar, image, and audio
logging. Training can proceed without the external TensorBoard package.
"""

__version__ = "2.0.0"


class SummaryWriter:
    def __init__(self, log_dir=None, *args, **kwargs):
        self.log_dir = log_dir

    def add_scalar(self, *args, **kwargs):
        return None

    def add_image(self, *args, **kwargs):
        return None

    def add_audio(self, *args, **kwargs):
        return None

    def flush(self):
        return None

    def close(self):
        return None
