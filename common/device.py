"""
One function that picks the device (GPU or CPU) the models run on, so every notebook
and module chooses it the same way. Not tied to a dataset.
"""

import torch


def get_device(allow_mps: bool = True) -> str:
    """
    Returns "cuda" if there is an NVIDIA GPU, otherwise "mps" if there is an Apple GPU
    and allow_mps is True, otherwise "cpu".

    Pass allow_mps=False for Mantis. On the Apple GPU (mps), Mantis-8M gives noticeably
    different features than on the CPU: up to 30% of the largest feature, with a
    correlation of only 0.96 to 0.98 per window (torch 2.11). MOMENT gives the same
    features on mps and on the CPU, so it can use mps.

    Args:
        allow_mps (bool): Whether the Apple GPU may be used.

    Returns:
        str: "cuda", "mps" or "cpu".
    """
    if torch.cuda.is_available():
        return "cuda"
    if allow_mps and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
