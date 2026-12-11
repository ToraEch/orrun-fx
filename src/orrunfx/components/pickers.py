# SPDX-License-Identifier: GPL-3.0-or-later
"""Choose the right file from a GitHub release for this machine (``asset = "module:function"`` in components.toml)."""

from __future__ import annotations


def comfyui_windows(names: list[str]) -> str:
    """ComfyUI's portable Windows build for NVIDIA GPUs (it carries its own Python and PyTorch).

    Releases have named it ``ComfyUI_windows_portable_nvidia.7z`` and, later, with the CUDA or PyTorch
    flavour in the name (``..._nvidia_cu128.7z``). Prefer the plain name, then the newest CUDA flavour;
    never the AMD, Intel or source builds.
    """
    hits = [n for n in names if n.lower().startswith("comfyui_windows_portable_nvidia") and n.lower().endswith(".7z")]
    if not hits:
        raise RuntimeError(f"no portable NVIDIA build of ComfyUI among {names}")
    plain = [n for n in hits if n.lower() == "comfyui_windows_portable_nvidia.7z"]
    if plain:
        return plain[0]
    cuda = sorted((n for n in hits if "_cu" in n.lower()), key=str.lower, reverse=True)  # cu130 before cu128
    return (cuda or sorted(hits, key=str.lower))[0]


__all__ = ["comfyui_windows"]
