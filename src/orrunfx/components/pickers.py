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


__all__ = ["comfyui_windows", "uv_for_platform"]


def uv_for_platform(names: list[str]) -> str:
    """Astral's uv release archive for this machine (Windows zip, Linux gnu tarball)."""
    import platform
    import sys

    arch = "aarch64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"
    if sys.platform.startswith("win"):
        want = f"uv-{arch}-pc-windows-msvc.zip"
    elif sys.platform == "darwin":
        want = f"uv-{arch}-apple-darwin.tar.gz"
    else:
        want = f"uv-{arch}-unknown-linux-gnu.tar.gz"
    if want not in names:
        raise RuntimeError(f"no {want} among {names}")
    return want
