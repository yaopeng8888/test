"""Small runtime shim for GPT-SoVITS data-prep scripts.

The official prepare scripts import tools.my_utils, whose only Gradio use in
this path is gr.Warning on validation errors. The full WebUI package is not
needed to format a dataset.
"""


def Warning(message=""):
    print(f"[gradio warning] {message}")
