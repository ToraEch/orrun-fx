# Film audio tools

`orrunfx.audio` holds the film's audio tools: **set acoustics** (how a set sounds, baked from the same Blender scene the shot is rendered from) and **foley from sim events** (below). The creature voice kit comes next (see the roadmap); the physical sound engine lives in `orrunfx.audio.modal`. Everything here is free software or free-to-use models; the editor hand-off targets DaVinci Resolve's free edition.

## Set acoustics in one minute

```
orrunfx-audio fetch-steam-audio                       # once: Steam Audio 4.8.1, about 180 MB
orrunfx-audio export-blend sh010.blend sh010.npz      # meshes, cameras, speakers, material tags
orrunfx-audio estimate sh010.npz                      # instant reverb times, no ray tracing
orrunfx-audio bake sh010.npz sh010_irs/               # impulse responses + report.json
orrunfx-audio place line_042_dry.wav sh010_irs/Speaker__Camera.stereo.wav line_042_in_room.wav
```

The same steps are MCP tools in the `acoustics` group (`acoustics_export_blend`, `acoustics_estimate`, `acoustics_bake`, `acoustics_convolve`, ...), so an agent can do it: `python -m orrunfx.mcp --groups acoustics`.

## What goes in

**From Blender** (`src/orrunfx/audio/blender/export_acoustics.py`, runs inside Blender, also by hand: `blender -b set.blend --python export_acoustics.py -- --out set.npz --frame 101`):

| In Blender | Becomes |
| --- | --- |
| Every visible, renderable mesh, modifiers applied | Triangles, world space, metres (the scene's unit scale is applied) |
| What a surface is made of | A label per triangle: object `orrun_acoustic`, material `orrun_acoustic`, object `orrun_preset`, material `orrun_preset` (the sim-ready tags), the material's name, the object's name, first one set wins |
| Cameras, and objects with `orrun_listener` | Listeners (they hear along local -Z, up is local +Y) |
| Speaker objects, and objects with `orrun_sound_source` | Sources |
| `orrun_acoustics = "ignore"`, or a collection named `..._noacoustics` | Left out (skyboxes, cards, volumetrics) |

**From USD**: the sim-ready export (docs/SIM_READY_MODELING.md) already binds a physics material carrying `orrun:preset`, and that is used directly; `orrun:acoustic` on a mesh overrides it. Cameras are listeners, prims with `orrun:soundSource` are sources. Y-up stages and `metersPerUnit` are converted.

**Labels to materials.** `orrunfx/audio/acoustics/materials.py` holds about 30 acoustic materials (Steam Audio's 11 defaults plus film-set surfaces: carpet, heavy curtain, upholstery, snow, grass, foliage, water, people, open air ...), and every physical preset name resolves to one (`sheet_steel` sounds like thin metal, `denim` like a heavy curtain), so tagging a part once sets how it moves, looks and sounds. Free-form names are matched by word (`Concrete_Wall.001` is concrete, `OakTable` is wood). Anything unmatched falls back to `generic` and is listed in the report with `"how": "fallback"`; fix it with `--material Label=carpet` or `acoustics_set_material`.

## What comes out

For every source x listener, in the output folder:

* `<source>__<listener>.mono.wav`: omni pressure response, what a measurement mic records;
* `.stereo.wav`: a stereo decode facing the camera;
* `.binaural.wav`: headphone decode with Steam Audio's built-in HRTF;
* `.ambix.wav`: first-order Ambisonics (ACN/SN3D, ambiX), relative to the camera, for an Ambisonics bus;
* `report.json`: materials used, the Sabine/Eyring estimate, and per IR the direct path (distance, delay, occlusion, transmission, air absorption) and ISO 3382 numbers (T20, T30, EDT per octave, C50, C80, D50, DRR).

All are 48 kHz float32 at physical level (not normalised), so a source twice as far is quieter in the mix as it should be. `place` / `acoustics_convolve` convolves a dry recording with one of them (`--normalise` brings the peak to -1 dBFS).

## How it works

* **Reflections** are ray traced by Steam Audio (Valve, Apache 2.0) through a ctypes binding (`steam.py`), with Embree when available. Steam Audio returns the reflections as an Ambisonics impulse response in world space; the baker adds the **direct sound** itself (delay from distance, 1/r, air absorption, and occlusion and transmission through tagged walls, as a 3-band linear-phase impulse) and decodes.
* **Estimates** (`estimate.py`) use Sabine and Eyring. Real sets are not one closed shell (walls have thickness, props stand inside), so the room is found by voxelising the surfaces and flood-filling the air around the listener; only surfaces that face that air count. An air pocket that reaches the scene's edge means an open or exterior set, where statistical reverb does not apply.
* **Coordinates**: Orrun FX is Z up; Steam Audio is Y up. The conversion happens in `steam.py` and nowhere else.

## Accuracy and limits (measured by the tests)

* The direct sound arrives on the exact sample (distance / 343 m/s) at 1/r.
* With flat absorption (alpha 0.1 to 0.5), T30 agrees with Eyring within 25 %. Very live rooms (alpha about 0.05) come out about 25 % shorter.
* Steam Audio works in three bands (crossovers at 800 Hz and 8 kHz) and its filters overlap, so with strongly frequency-dependent materials the slowest band's tail shows up in neighbouring octaves (a carpeted room rings a little longer at 2 kHz than Eyring says). This is how the result sounds, not a measurement error.
* Reflections are built from an energy histogram with about 10 ms resolution, so single early echoes are not sample accurate; the baker removes any energy ahead of the direct sound. Distinct slapback echoes outdoors are a possible follow-up (exact first-order image sources).
* Ray tracing is stochastic: tails differ slightly run to run, the direct sound does not.
* Walls thinner than the estimate's voxel (about 3 cm in a room, coarser in a cavern) count both faces in the estimate; the Steam Audio bake is unaffected.
* Reflections IR length: Steam Audio stops tracing about 55 to 60 dB down, which is enough for T30.

## Speed

An 8 x 6 x 3 m room bakes in about 0.2 s per listener on 4 CPU cores (16k rays, up to 1024 bounces). A million-triangle set bakes in well under a minute. Steam Audio runs on the CPU; no GPU is needed.

## Licences

Steam Audio is Apache 2.0 (its Intel IPP part is under the Intel Simplified Software License, use and redistribution allowed). It is downloaded at setup, not stored in this repository, with its SHA-256 pinned in `steam.py`.

# Foley from sim events

Every hit, scrape, roll, splash and tear the simulation makes is a sound event (`orrunfx.audio.events`). Foley turns those into sound that lands on the exact sample of the contact.

```
orrunfx-audio foley-spot sh010_events.json                          # the cue sheet: what will sound, when, how loud
orrunfx-audio foley-render sh010_events.json sh010_foley/           # Stable Audio 3 Small SFX makes each sound
orrunfx-audio foley-render sh010_events.json sh010_foley/ --room-ir sh010_irs/Speaker__Camera.stereo.wav
```

MCP group `foley`: `foley_spot`, `foley_render`, `foley_build_dataset`, `foley_train_plan`.

**Spotting** (`foley/spotting.py`) reads events as JSON, JSON lines or CSV (`time`, `kind`, `materials`, `objects`, `impulse`, speeds, `duration`). Inaudible contacts (impulse under 0.005 N*s) are dropped, bounces of the same pair within 30 ms merge into one cue, continuous contacts (scrape, slide, roll, cloth) become one cue of their real length, and at most 40 cues sound per second (loudest win). Each cue gets a prompt in a fixed vocabulary built from the physical presets (`hard, metal impact on stone, close perspective, dry studio foley, single sound`), a level from the impulse (20 dB per decade, a 2 N*s hit is 0 dB), and a seed from its time and prompt, so a re-render gives the same sounds.

**Placement does not trust the model.** Each generated clip's onset is detected and put on `round(time x 48000)`, so a hit is on its frame whatever the generator does (tests check within 3 samples). Continuous cues are cut or looped with crossfades to their exact length.

**Generators**: `sa3` is Stable Audio 3 Small SFX (Stability AI Community Licence: free for commercial use under US$1M annual revenue; its training data is licensed), optionally with a foley LoRA (`--lora`). `library` picks the best-matching recording from a folder of one-shots by caption words: no AI, for temp tracks and tests.

**Output** in the folder: `stem_<group>.wav` per sound group (metal+stone, glass+stone, fabric, water ...), `foley_mix.wav`, `cues.json` (cue sheet with timecode), `clips/`, and `foley.otio`, an OpenTimelineIO timeline for **DaVinci Resolve (free)**: File > Import > Timeline. Every cue is its own clip on its group's track (overlapping cues spill onto `... 2` tracks), every cue is a marker, and the stems come along on disabled tracks. Editors snap clips to frames, so each clip file starts on the frame at or before its hit with silence up to the hit: snapped, it is still sample exact. Any other editor or DAW (Ardour, Audacity) can simply take the stems, which all start at 0.

## Training the foley LoRA

`foley-dataset` slices recordings into one-shots at their onsets, captions them in the same vocabulary (from a sidecar `.txt` or the file name; UCS names work), resamples to 44.1 kHz and writes Stable Audio 3's `clip.wav` + `clip.txt` pairs with a `manifest.json` of where every clip came from. **Every source folder needs a `licence.json`** with `commercial` and `ai_training` both true, or it is refused: most commercial sound libraries forbid AI training. Good sources: your own foley sessions, CC0 recordings, and sounds made by the physical sound engine.

`foley-train-plan` prints the `scripts/train_lora.py` command (Small SFX base, DoRA rank 16, 2000 steps, 3 s clips, `seconds_total` excluded so a small dataset does not hijack the length conditioner) with a time and cost estimate. Small SFX trains in about 2.5 GB of VRAM, so the local 4090 does it in minutes; a 4090 pod costs well under US$1.
