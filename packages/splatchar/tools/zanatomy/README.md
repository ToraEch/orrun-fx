# Building the full human body data

These scripts make the two data files that `splatchar.full_body` reads. They are not needed at run time.

1. **Z-Anatomy meshes.** Get `Startup.blend` from the [Z-Anatomy models repository](https://github.com/Z-Anatomy/Models-of-human-anatomy). Then, in a Python 3.11 environment with Blender's Python module:

   ```sh
   pip install bpy==5.0.1
   python -I tools/zanatomy/dump_blend.py Startup.blend zdump.npz
   ```

   The dump skips the non-commercial parts (internal ear, kidney, renal pelvis, suprarenal glands), hair and the genitalia.

2. **MHR neutral body.** This uses `splatchar.mhr`, the MHR loader:

   ```sh
   pip install mhr && mhr-download-assets --lod 4 --dest /tmp/mhr
   python tools/zanatomy/export_mhr.py /tmp/mhr/assets src/splatchar/data/mhr_neutral.json
   ```

3. **Retarget and reduce** (about 15 seconds; needs scipy):

   ```sh
   python -I tools/zanatomy/build_body.py zdump.npz src/splatchar/data/mhr_neutral.json src/splatchar/data/zanatomy_mhr.json
   ```

`zanatomy_mhr.json` is CC BY-SA 4.0, derived from Z-Anatomy and BodyParts3D. `mhr_neutral.json` is Apache-2.0, from Meta MHR. See [docs/anatomy/README.md](../../docs/anatomy/README.md#the-full-human-body-z-anatomy-on-mhr) for how the retarget works and what the validator still reports.
