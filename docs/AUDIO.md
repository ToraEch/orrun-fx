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

**Generators**: `sa3` is Stable Audio 3 Small SFX (Stability AI Community Licence: free for commercial use under US$1M annual revenue; its training data is licensed), optionally with a foley LoRA (`--lora`). The model makes whole seconds and very short requests come out as noise, so each sound is asked for as at least 3 whole seconds and trimmed to its cue. Measured on the 4090: four sounds in about 20 s, 3 GB VRAM. Accepting the model's licence on Hugging Face (and `hf auth login`) is needed once before the first download. With `ORRUNFX_SA3_PYTHON` set to another environment's python (the installed app sets it), the model runs there instead, loaded once per render and fed one sound at a time, so Orrun FX itself never imports torch. `library` picks the best-matching recording from a folder of one-shots by caption words: no AI, for temp tracks and tests.

**Output** in the folder: `stem_<group>.wav` per sound group (metal+stone, glass+stone, fabric, water ...), `foley_mix.wav`, `cues.json` (cue sheet with timecode), `clips/`, and `foley.otio`, an OpenTimelineIO timeline for **DaVinci Resolve (free)**: File > Import > Timeline. Every cue is its own clip on its group's track (overlapping cues spill onto `... 2` tracks), every cue is a marker, and the stems come along on disabled tracks. Editors snap clips to frames, so each clip file starts on the frame at or before its hit with silence up to the hit: snapped, it is still sample exact. Any other editor or DAW (Ardour, Audacity) can simply take the stems, which all start at 0.

## Training the foley LoRA

`foley-dataset` slices recordings into one-shots at their onsets, captions them in the same vocabulary (from a sidecar `.txt` or the file name; UCS names work), resamples to 44.1 kHz and writes Stable Audio 3's `clip.wav` + `clip.txt` pairs with a `manifest.json` of where every clip came from. **Every source folder needs a `licence.json`** with `commercial` and `ai_training` both true, or it is refused: most commercial sound libraries forbid AI training. Good sources: your own foley sessions, CC0 recordings, and sounds made by the physical sound engine.

`foley-train-plan` prints the `scripts/train_lora.py` command (Small SFX base, DoRA rank 16, 2000 steps, 3 s clips, `seconds_total` excluded so a small dataset does not hijack the length conditioner) with a time and cost estimate. Small SFX trains in about 2.5 GB of VRAM, so the local 4090 does it in minutes; a 4090 pod costs well under US$1.

# Voice kit: dialogue, creatures, lip-sync

The cast records most roles themselves; the kit keeps their performance and changes only what has to change. Text to speech is for background characters. Everything is free and runs on the local GPU.

```
orrunfx-audio voice-profiles voices/                          # check every character's voice profile
orrunfx-audio voice-lines sc12_lines.csv voices/ sc12_dialogue/  # takes -> levelled lines, stems, dialogue.otio
orrunfx-audio voice-fx take.wav creature_take.wav --chain large_creature
orrunfx-audio voice-design "We should not be here." "a huge creature, slow, deep, gravelly, calm" voices/beast_ref.wav
orrunfx-audio voice-a2f                                       # where the Blender lip-sync importer is
```

MCP group `voice`: `voice_fx`, `voice_profiles`, `voice_lines`, `voice_design_reference`, `voice_a2f_importer`.

**Voice profiles** (one JSON per character, kept with the film's files, not in this repository) say what happens to that character's lines. `kind` is `actor` (the take as recorded, levelled), `creature` (the take converted to the profile's `reference` voice, by Humaneness unless `converter` says `meanvc`, then the `fx` chain) or `background` (Qwen3-TTS speaks the line's `text`: `tts.instruct` designs a voice from a description, `tts.ref_audio` + `tts.ref_text` clone one so the character keeps one voice all film). `loudness` sets the target (default -27 LUFS, a usual dialogue stem level).

**Line sheet**: CSV or JSON with `id`, `character`, `start` (seconds), and `take` (a WAV, relative to the sheet) or `text`. Out come `lines/<id>.wav`, `dialogue_<character>.wav` stems, `dialogue_mix.wav` and `dialogue.otio` (one track per character, frame-aligned and sample exact as with foley) for DaVinci Resolve.

**Creature chain** (`voice/fx.py`): pitch and formants (vocal-tract size) move separately, which is what makes a voice sound big or small: `pitch_semitones`, `formant_ratio` (under 1 = bigger), `growl`, `breath`, `sub_octave`, `body` (a resonating shell or chest: `{"ir": "shell.wav", "mix": 0.4}` with the path relative to the chain file, or `{"modes": [[hz, decay_s, gain], ...], "mix": 0.35}`), `rasp` (0 to 1, gritty crackle that follows the voice's level), then any Spotify pedalboard effects (filters, distortion, chorus, compressor ...) and `gain_db`. Presets: `neutral`, `large_creature`, `small_creature`, `growl`, `hollow`, `radio`, `stone_creature` (low and big, with a stony body and rasp); a character's own chain is a JSON file next to its profile. The engine is WORLD (`pyworld`) when installed, else Praat's Change Gender (`praat-parselmouth`, installed by default, wheels for every platform), else a numpy-only fallback whose formant shifts come out weaker. Tests measure the pitch interval within 3 % on every engine and the formant direction.

**Voice conversion** keeps the actor's performance and changes who it sounds like. The default engine is LAION's **Humaneness Voice Converter** (0.3B, built on Chatterbox, made to keep the emotion of a take; CC BY 4.0, so the film's credits need a line crediting LAION; its bundled Chatterbox parts are MIT). Picked by ear on the film's creature line on 2026-12-12 against Seed-VC V1/V2, MeanVC2 and MeanVC: it kept the take's timing, loudness and every word. About a minute per 4 s line on the 4090. Set up: `hf download laion/Humaneness-Voice-Converter --local-dir <folder>`, install its `requirements.txt` plus `chatterbox-tts==0.1.7 --no-deps` in its own Python (CUDA PyTorch), then set `ORRUNFX_HUMANENESS_DIR` to the folder and `ORRUNFX_HUMANENESS_PYTHON` to that python. Takes must be 1 to 30 s (split longer ones); the reference is cut to its first 10 s (5 to 10 s of one voice is best); output is 24 kHz; seed and flow steps are fixed (20261011, 10) so a line converts the same every time. **MeanVC** (Apache 2.0) is still there as `"converter": "meanvc"` or `ORRUNFX_VC_ENGINE=meanvc`, but its content encoder only knows Chinese, so English lines come out with an accent: don't use it for English. It runs from a checkout (`ORRUNFX_MEANVC_ROOT`, `ORRUNFX_MEANVC_PYTHON`). Get each cast member's written consent before converting to, or making a model of, their voice.

**Creatures spoken in their own voice**: a creature profile can give `tts` (`ref_audio` + `ref_text`, a designed voice clip you like) instead of `reference`. Qwen3-TTS then speaks each line's text straight in that voice, then the `fx` chain. On the 4090 this matched a designed creature voice far better than converting a take with MeanVC (speaker similarity 0.77 against 0.39; MeanVC also gave a foreign accent and distortion), at about 40 s per line. The trade-off: the model performs the line, not the actor. Keep the one designed clip you like and use it for every line, because voice design makes a different voice each time.

**Cleaning home recordings** (`voice/cleanup.py`, `orrunfx-audio voice-clean take.wav clean.wav`): a high-pass for rumble (70 Hz), steady noise such as fans, hiss and whine lowered by up to `--denoise-db` (12 dB by default), and harsh esses turned down (`--deess` 0 to 1). The noise is measured from the quiet gaps in the take, or from a separate room tone recording (`--room-tone`, record 2 s of the room with nobody speaking). Timing never changes, so a cleaned take still lines up with picture, and the command reports the noise floor and signal-to-noise before and after. Put `"cleanup": true` (or the same settings as an object) in a voice profile to clean every take of that character, before conversion for creatures. numpy and scipy only: nothing to download.

**Background TTS**: `pip install qwen-tts` (Apache 2.0, CUDA GPU; the 1.7B models fit the 4090). qwen-tts and Stable Audio 3 pin different versions of the same libraries, so install qwen-tts in its own environment and set `ORRUNFX_TTS_PYTHON` to that environment's python; the models then run there as a subprocess. Measured on the 4090: a 4 s designed line in about 27 s, 4.6 GB VRAM.

**Lip-sync**: `src/orrunfx/audio/voice/blender/a2f_import.py` is a plain Blender module (bpy only). It reads Audio2Face's blendshape JSON (`facsNames`, `weightMat`, `exportFps`) or CSV (`timeCode`, `blendShapes.*`) and keys a mesh's shape keys by ARKit name (case-insensitive, any `blendShapes.` prefix), resampled to the scene's frame rate, with an optional `name_map` and `strength`. Channels the mesh lacks are reported, never guessed.

```python
import a2f_import
a2f_import.apply(bpy.data.objects["Head"], a2f_import.load("line_042_a2f.json"), start_frame=101)
```

Licences: Humaneness Voice Converter: CC BY 4.0 (credit LAION), Chatterbox parts MIT. MeanVC, Qwen3-TTS: Apache 2.0. Praat/parselmouth, pedalboard: GPL-3. WORLD: modified BSD. Audio2Face-3D: MIT SDK, NVIDIA Open Model licence (commercial use allowed).

# Film sound assembly: a first mix for DaVinci Resolve

Not a DAW: it puts every sound of a scene on its frame, mixes a first pass by rule, and hands Resolve (free) the dialogue, music and effects stems on one timeline. Changes in plain language are saved in the assembly file, so a re-run always gives the same mix.

```
orrunfx-audio assembly-new sh010/                            # an assembly from what is in the shot folder
orrunfx-audio assembly-render sc12.json                       # -> sc12_mix/: stems, mix, report.json, sc12.otio
orrunfx-audio assembly-change sc12.json "make the crash louder"   # saved as an edit, then re-rendered
orrunfx-audio assembly-change sc12.json "duck the music more"
orrunfx-audio assembly-undo sc12.json
orrunfx-audio assembly-elements sc12.json                     # everything it gathered, with ids and times
```

MCP group `assembly`: `assembly_elements`, `assembly_render`, `assembly_change`, `assembly_edit` (structured), `assembly_undo`.

**Starting from a shot folder**: `assembly-new` looks through it for sim `events.json` (foley), sound engine `report.json` files (their stems), a `lines.csv` with a `voices/` folder (dialogue), other `.otio` timelines, music (`music/*.wav` or `music_cues.csv`) and a baked room IR (`*.stereo.wav`), and writes `<shot>/<shot>.json` listing what it found. It never overwrites an existing assembly (which may hold mix changes) unless told to.

**The assembly file** lists inputs, each on a bus (D dialogue, M music, E effects): `otio` (a timeline from foley or the voice kit, or any OTIO with audio clips), `lines` + `voices` (a line sheet: the voice kit runs it), `events` (sim sound events: foley runs them), `file` (a WAV at `start`, for example a physical sound engine stem), `music` (a WAV, or a CSV cue sheet: `file,start,name,fade_in,fade_out,gain_db`), `sound` (a physical sound engine `report.json`: its stems, all from 0, without its own mixes; `stems` picks some by name). Rendered inputs are cached in `<name>_work/` and redone only when their files change. `rooms` gives a bus a baked IR from `acoustics_bake` and a wet amount; an input can carry its own `room`.

**The first mix**, in order: each element at its gain and fades; room sends convolved once per IR (normalised to unit energy, so reverb is about as loud as the dry sound); each bus gained to its loudness target (dialogue -27 LUFS, music bed -30, effects -28; `null` keeps a bus as it comes), one gain per bus so its own dynamics stay; music ducked under the dialogue (-10 dB, 80 ms look-ahead attack, 0.6 s release, 0.25 s hold over gaps between words); an optional whole-mix target (`integrated_lufs`, for example -24 for streaming); then one linked look-ahead limiter at -2 dBTP measured on 4x oversampled peaks, applied to every stem so D + M + E sums exactly to the mix. `report.json` has every bus's loudness, the true peak, how long the music was ducked, and warnings where music comes within 3 dB of the dialogue (or effects go over it) in any 3 s stretch.

**Plain-language changes**: louder / quieter (3 dB, "a bit" 2, "a lot" 6, or "N dB"), mute / unmute, more or less reverb, fade in / out over N seconds, duck the music more or less, the whole mix up or down. Targets: dialogue / music / effects, a character, or any word in a sound's name, track or prompt ("crash" also finds impacts and smashes), narrowed by a time ("the sound at 0:14"). If nothing matches it says so with close names and saves nothing. An agent can send exact edits with `assembly_edit` (`{"ids": [...]}`, `{"bus": "E"}`, `{"match": ["glass"], "near": 41}`, `{"mix": "duck.depth_db"}`).

**Into Resolve**: File > Import > Timeline > `<name>.otio`. Media are referenced by absolute file:// URLs (Resolve does not reliably resolve relative ones); if the folder moves, use Resolve's Relink Media. The three stem tracks play the first mix; below them, disabled tracks hold every element on its own for hand changes, and every element is a marker. Ardour (free) or any other DAW can take the three stems directly: they all start at 0.
