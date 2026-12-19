# Scan-to-skin importer in the app

Thread "Characters: scan-to-skin importer in the app" (2026-12-18). Builds on the skin-detail branch
(claude/project-thread-jvzqb3, docs/plans/skin-detail-scan.md), whose fit lives in the head check script
(experimental/orrun-render/tools/slang/head_check.py). Owner ask (22:05 UTC): start this in parallel and pull in any
fixes the last face renders find.

## Goal

Any scanned head or body part with a colour map comes into the app as a Field model whose skin is **biophysical**:
melanin, blood, epidermis thickness, hair cover and roughness maps fitted from the scan's colour, not a painted
texture. Because the maps are physical values, the skin can then be tanned, flushed or aged (and painted) and still
renders as skin in film mode.

## Scope

1. **Library** `src/orrunfx/character/scan_skin.py`: the head check's fit, moved out of the script and made
   generic (no head-only assumptions where a scan may be a hand or a torso):
   - skin grid (the layered skin model's Lab per value set), cached on disk by the model's source hash (72 s once);
   - `skin_fit`: per texel, skin + dark hair unmixing in linear light, full lightness weight, epidermis kept near
     its default by a cost, thin epidermis only in lip-sized connected patches, hair only in connected hairy
     patches, blood and thickness pulled toward their 2 mm local means (all as on jvzqb3 8404c25);
   - roughness per texel: base value, pore relief from the normal map rougher, lips smoother, hair rougher. The
     head-only T-zone term runs only when the caller says the scan is a face (`face=True`);
   - mesh prep: one Loop step for coarse scans (mean edge > 2.5 mm) and welded smooth vertex normals;
   - readers: glTF/GLB (existing `materials.load_maps`) and **OBJ + MTL** (most scans ship as OBJ + JPG: `map_Kd`
     colour, `norm`/`map_Bump`/`bump` normal map, V flipped to glTF's top-down convention);
   - **UV orientation check**: at every seam (one 3D point, two UVs) the colour map must agree with itself; the
     check compares that agreement for V and 1 - V and reports the better one. `flip_v="auto"` uses it, and the
     import log says what it found. (Past bug: Lee's three.js copy has V flipped against the glTF convention.)
2. **Store**: one Field model store a scan with tiles `normal`, `skin_epi` + `skin_derm` (f16, the renderer's FR6
   skin tiles), `roughmetal`, `hair` (cover 0..1) and `colour` (the scan's own colour, for the real-time
   view and exports, so it shows edits too). Hair roots (store points) saved beside the store.
3. **Nodes** (new node types, nothing shipped changes):
   - `scan_skin_import` "Scan Skin Import": file, scale, texture detail, flip V (auto / off / on), face (T-zone
     roughness), cached by file content + settings + fit code hash like Field Import;
   - `skin_adjust` "Skin Adjust" on a Field model with skin tiles: **tan** (melanin up, more eumelanin),
     **flush** (blood up, oxygenation up), **age** (thinner epidermis, less dermal blood, low-frequency melanin
     mottling, rougher), **gloss** (roughness down / up) and **hair** (cover scale: 0 shaves). It rewrites the tiles
     of a copy of the store; the input store is untouched. The `colour` tile stays as scanned (turning skin values into
     colour for millions of texels takes the skin model's spectra: an hour on a head, found in the first GPU run).
4. **Commands and UI**: engine command `field_import_scan` (one undo step, agent/MCP too), File > Import >
   Scanned Skin..., the UI monkey test gets the action.
5. **Render**: the final render (render/orrun.py) and the Rendered view (app/vk/rendered.py) give a store with skin
   tiles the skin material (biophysical skin walk + coat, as the head check) instead of Principled, and the final
   render grows the hair cover as strands (stubble; brows when the scan has no brow mesh), density read from the
   `hair` tiles at the roots, so Skin Adjust's hair scale and paint change it.
6. **Shots**: `tests/app/scan_skin_shots.py` builds the graph through engine commands in the real app and renders
   Lee (CC BY 3.0, fetched), Marcus and 3D Scan Store's free head (owner's downloads on Obelisk) as imported, then
   tanned, flushed and aged, in film mode; one review sheet per head. Lavapipe first (small), then Obelisk 4090.

## Out of scope

- Moving head_check.py onto the library: done once the skin-detail PR has merged (its fixes land first), in this PR
  if it is still open then.
- Eyes, lenses, brow/lash meshes from a scan: the importer takes textured skin meshes; other parts come in with
  Field Import.
- Fitting from photos (no scan), relit/delit colour maps (scans with baked light are fitted as they are), posing.
- The skin model's constants (DERMIS_SCATTER etc.) and fitting them on the data-fitted board (D-phases).
- Renaming "bricks" in UI text beyond the new nodes (separate thread).

## Acceptance

1. Round trip (CPU test): a synthetic scan whose colour map is made from known skin values (melanin, blood, a
   thin-epidermis lip patch, a hair patch) comes back within dE 2 mean of its colours, with melanin and blood
   within 20% (median), the lip patch thin, the hair patch hairy, and no hair elsewhere.
2. UV check (CPU test): the same seamed mesh written with V flipped is detected as flipped, and the correct one as
   correct, for glTF and OBJ; OBJ's convention is applied without the check.
3. Skin Adjust (CPU test): tan lowers the colour's L* and raises melanin; flush raises a*; age thins the
   epidermis and raises roughness; hair 0 clears the hair tiles; the upstream store is unchanged; settings at
   their neutral values give back the same tiles.
4. Node contract, layering, ty on new files, the UI monkey test and the tests touched pass.
5. Real app (Obelisk 4090, film mode): the three heads render as skin (not flat albedo) with hair where the scan
   has it, and the tanned / flushed / aged versions read as the same person changed that way. Owner reviews the
   sheets before the PR merges.
6. A fresh subagent checks the work against this plan; its verdict goes in the PR.
