# Components: the outside tools and models

Orrun FX and InsideOut lean on free tools other people make: a cloth solver, an acoustics library, image
models. Nobody should have to hunt for them. They are listed once, in
[`src/orrunfx/components/components.toml`](../src/orrunfx/components/components.toml), and everything
else reads that list:

- **The installer** ships the small ones whose licences allow it (`bundle = true`) inside `setup.exe`.
- **The setup window** fetches the rest. It opens by itself the first time orrun-fx starts with a
  required tool missing, from **Help > Components…** at any time, and from the installer's last page
  ("Download the cloth solver and other tools now"). Each tool gets its own progress bar with percent,
  speed and time left, and the footer shows the total. Up to three download at once.
- **`orrunfx-components`** does the same from a terminal (`list`, `install`, `uninstall`, `check-links`).
- **The app** points its solvers at whatever is installed when it starts (it sets `ORRUNFX_ZOZO_ROOT`,
  `ORRUNFX_STEAMAUDIO_HOME` and so on, unless you set them yourself).

## What is in the list

| id | What it is | Used by | Licence | How it arrives | Size |
| --- | --- | --- | --- | --- | --- |
| `steam-audio` | Steam Audio 4.8.1 (Valve): set acoustics | Orrun FX sound | Apache-2.0 | inside the installer (this platform's library only, about 53 MB) | 181 MB download |
| `zozo` | ZOZO contact solver (st-tech), Orrun FX's own build: the hero cloth solver, plus buckling (`packaging/zozo/*.patch`) | Orrun FX cloth | Apache-2.0 | setup downloads it (newest `zozo-...` release of this repo for this PC, built by `zozo-release.yml`; upstream's release until one exists) | large; it carries its own Python and CUDA runtime |
| `comfyui` | ComfyUI portable for NVIDIA (newest release), with its own Python and PyTorch | InsideOut AI texture painting | GPL-3.0 | optional download (Windows); models then go into it, and updates keep your models | about 2 GB |
| `comfyui-ipadapter-plus` | IPAdapter Plus nodes for ComfyUI (pinned commit) | InsideOut AI texture painting | GPL-3.0 | optional download into ComfyUI's custom_nodes | small |
| `blender` | Blender 5.3.1 (official build from blender.org) | `orrunfx-blender` renders, the InsideOut add-on | GPL-3.0-or-later | a Blender you already have is found and used (shown as "found on this PC"); otherwise an optional download (Windows, Linux) | about 400 MB |
| `uv` | uv (Astral): makes the audio tools' private Python environments | Orrun FX film audio | MIT or Apache-2.0 | inside the installer | about 25 MB |
| `qwen3-tts` | Qwen3-TTS 1.7B VoiceDesign + Base, in its own environment | Orrun FX film audio (background voices) | Apache-2.0 | optional download | about 12 GB with PyTorch |
| `humaneness-vc` | LAION Humaneness Voice Converter (0.3B), in its own Python 3.13 environment | Orrun FX film audio (the default voice converter) | CC-BY-4.0 (credit LAION), Chatterbox parts MIT | optional download | about 5 GB with PyTorch |
| `meanvc` | MeanVC voice conversion (pinned commit) with its checkpoints | Orrun FX film audio (optional, for non-English lines) | Apache-2.0 | optional download; one file (`wavlm_large_finetune.pth`) you fetch from Google Drive and add with "Add file…" | about 6 GB with PyTorch |
| `stable-audio-3-sfx` | Stable Audio 3 Small SFX, in its own environment | Orrun FX film audio (foley) | Stability AI Community License (free under US$1M revenue; you tick "I accept") | optional download; gated, so it needs a Hugging Face token from an account that accepted the licence | about 8 GB with PyTorch |
| `realvisxl-v5` | RealVisXL V5.0 SDXL image model | InsideOut AI texture painting | CreativeML Open RAIL++-M (you tick "I accept") | optional download into your ComfyUI folder | 6.9 GB |
| `controlnet-union-sdxl` | xinsir ControlNet Union SDXL ProMax | InsideOut AI texture painting | Apache-2.0 | optional download into ComfyUI | 2.5 GB |
| `ip-adapter-plus-sdxl` | IP-Adapter Plus SDXL (ViT-H) | InsideOut AI texture painting | Apache-2.0 | optional download into ComfyUI | 0.8 GB |
| `clip-vision-vit-h` | CLIP ViT-H/14 image encoder | InsideOut AI texture painting | MIT | optional download into ComfyUI | 2.5 GB |

Already inside the app or the add-on, so not in the list: Python, NVIDIA Warp, Newton, Qt, numpy, scipy,
manifold3d (Apache-2.0, exact mesh cuts for fracture) and
fTetWild (`pytetwild`, MPL-2.0, fills modeled cloth hardware with tetrahedra; frozen into `orrunfx.exe`), and InsideOut's Anny body data (Apache-2.0 code, CC0 data; it is baked
into the InsideOut extension zip).

Only for training, so not in the list: PyTorch (BSD-3-Clause), which `orrunfx-drape train` uses to train
Orrun Drape, our own drape network (`pip install -e .[train]`, see [NEURAL_CLOTH.md](NEURAL_CLOTH.md)). The app
runs the trained network with numpy, so users never download PyTorch for it. The weights are ours; they get
an entry here (shipped inside the installer) in the change that first ships them.

Not yet in the list, because no code uses them yet: Audio2Face-3D and the other models in the film audio
plan. Each gets an entry in the same change that starts using it.

**Python tools** (`source = "python-tool"`): the audio tools pin clashing PyTorch versions, so each gets
its own environment made by `uv` under the components folder, and Orrun FX runs it as a subprocess
through the variable in `env` (`ORRUNFX_TTS_PYTHON`, `ORRUNFX_MEANVC_PYTHON`, `ORRUNFX_SA3_PYTHON`).
Their Hugging Face models are fetched ahead of time, file by file with sha256 checks, into the shared
cache (`HF_HOME`, default `components/huggingface`), so the first use needs no network. Files nobody may
fetch for you (behind a click-through page) are listed under `manual`: the window links to them and has
an "Add file…" button. For gated models, give the window a Hugging Face read token (or set `HF_TOKEN`).

ComfyUI is started by hand for now (`run_nvidia_gpu.bat` in the components folder's `comfyui`); InsideOut
talks to it on 127.0.0.1:8188. When setup installed ComfyUI and no other folder was picked, the painting
models go straight into it.

## Where things go

| What | Where |
| --- | --- |
| Downloads | `%LOCALAPPDATA%\orrun-fx\components` on Windows, `~/.local/share/orrun-fx/components` on Linux (`ORRUNFX_COMPONENTS_HOME` overrides) |
| Shipped by the installer | `components` beside `orrunfx.exe` (read only) |
| ComfyUI models | the ComfyUI folder picked in the setup window (default `~/ComfyUI`; `ORRUNFX_COMFYUI` overrides), under `models/<kind>` |
| Starting ComfyUI | the "Start ComfyUI" button beside the ComfyUI folder runs it with its own Python (portable `python_embeded`, or a `.venv`/`venv` in the folder) in its own window |
| Settings | `settings.json` in the downloads folder |

Every install writes a marker (`.markers/<id>.json`) only after the files are checked and unpacked, so
a half-finished install never counts. Removing a component (`orrunfx-components uninstall ID`) only
deletes the files setup put there; your own ComfyUI models are never touched.

## How downloads stay safe and resumable

- Each file has a pinned size and sha256 in the list. A file that does not match is deleted, never used.
  GitHub releases (ZOZO, ComfyUI) are checked against the sha256 GitHub publishes for the asset. Source
  from a GitHub repo (ComfyUI nodes) is pinned to a full commit id instead.
  Blender is checked against the sha256 list blender.org publishes beside each release (`checksums`
  instead of `sha256`); a file the list does not name is refused.
- A component with `locate` (Blender) first looks for a copy the user installed; when one is found the
  window shows it as found, `ORRUNFX_BLENDER` points at it, and setup never downloads or removes it.
- Files arrive as `name.part` and are renamed only when complete. Stopping (the Stop button, closing the
  window, a dropped connection) keeps the `.part`; the next try asks the server for the rest.
- Network errors are retried four times with a growing wait. A missing file (404) fails at once with a
  clear message on its row.
- Archives are unpacked beside the old version and swapped in at the end, so a failed update leaves the
  old one working. Paths that would land outside the folder are refused.

## Updates

"Check for updates" in the setup window (and `orrunfx-components updates [--install]`) compares each tool
setup downloaded with what it would fetch now: the newest release for tools that follow releases (ZOZO,
ComfyUI, uv), or the version the list pins (it changes when Orrun FX itself updates). Tools with a newer
version get ticked with "update: old → new"; downloading them swaps the new version in and keeps what
`preserve` names (ComfyUI's models). Tools inside the installer update with the installer, and a copy you
installed yourself (Blender) is never touched. With no network the check just finds nothing.

## Adding a tool (keep this list up to date)

When code starts to download anything, the same change adds it here. `tests/components/test_drift.py`
enforces it:

1. Add a `[[component]]` to `components.toml`: id, name, a one-line purpose, group, product, licence and
   its link, `redistribute` (does the licence let us ship it?), `bundle`, size and sha256 of each file,
   where it goes (`dest`) and the environment variable the code reads (`env`).
2. List the module that uses it under `modules`, and any version constants under `pins`.
3. Add a row to the table above.
4. Run `pytest tests/components`. It fails if a module downloads something no entry lists, if a pinned
   constant disagrees with the code, or if this page misses a component.

Licence rules: free tools only. Ship a tool inside the installer only when its licence allows
redistribution; models whose licences set use rules get `accept_licence = true`, so the user ticks
"I accept" (with the licence one click away) before the download starts. Models we may not redistribute
are still fine as downloads: the user fetches them from the maker's server through the setup window.

## CI

- `tests.yml` runs the component tests (a local server that drops connections, ignores ranges and sends
  bad bytes on cue) on every PR.
- `windows-app.yml` bundles the `bundle = true` components into the installer, installs it, and the
  installed app's self-test fails if a bundled component is missing. It also downloads ZOZO through the
  installed app (`orrunfx.exe --install-components zozo`) and checks the frozen app can load it.
- `components.yml` runs `orrunfx-components check-links` every Monday and whenever `components.toml`
  changes: every file must still be on its server with the same size and sha256.
- `components-clean-install.yml` (Mondays, by hand, and when it changes) is a clean-machine run on
  Windows and Linux: it downloads Blender (checked against blender.org's sha256 list) and a pinned ComfyUI
  node into an empty folder, checks `ORRUNFX_BLENDER` points at it and Blender starts, that the update
  check finds nothing, and that uninstalling leaves nothing behind.
