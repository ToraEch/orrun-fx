# Scene format and node versions

Two promises from [UPGRADE_PATH.md](UPGRADE_PATH.md): **old scenes always open**, and **nodes are versioned,
not changed**.

## Scene files

Every `.orrun` file starts with its format:

```json
{"format": {"name": "orrun-scene", "version": 1, "app": "0.4.0"}, "settings": {...}, "graph": {...}}
```

- Loading runs every migration step from the file's version up to the current one (`scene/fileformat.py`,
  `MIGRATIONS`). Files saved before versions existed are format 0. `load_scene` reports the steps it ran
  under `upgraded`; the file on disk is only rewritten when you save.
- A file from a newer build is refused with "update Orrun FX", never half read.
- **Changing the format:** bump `FORMAT_VERSION`, add `MIGRATIONS[old] = (what, step)` where `step` turns a
  version `old` dict into version `old + 1` (plain data; do not call app code that may change later), and save
  a file of the old version into `tests/data/scenes/`. `tests/core/test_versions.py` opens and builds every
  file there on every PR, forever.

| Format | Change |
| --- | --- |
| 0 | Files before versions (up to Dec 2026) |
| 1 | `format` header; every node stores its type `version` |
| 2 | `settings.sleep` (still parts sleep, [SPARSE_SOLVERS.md](SPARSE_SOLVERS.md)); older files load with it off |
| 3 | `characters[].blend`: in-betweens blend the joints' degrees of freedom and stay inside the body's limits (`"limits"`); older files load with `"euler"` (each Euler angle on its own, as they played) |
| 4 | `characters[].blend` may be `"channels"`: each joint goes between the keys that name it (a limb retimed on its own; a character turns into it on its first limb edit, every key naming every joint); `characters[].muscles` (hand-keyed muscle activations, `[[time s, 0..1, interpolation]]` per muscle) and `characters[].activation` (`"keys"` or `"motion"`: effort worked out from the motion). Older files keep their blend, no muscle keys and `"keys"`, so they play as they were saved |
| 5 | `characters[].keys[].root` may be `[x, y, z, yaw degrees]`: where the key puts the whole skeleton on top of `position` (an imported motion capture walks and turns; straight lines between keys that have one, held outside them). Older keys have none, so the body stays at `position` as it was saved |
| 6 | `gas_domains[].advection`: `"conservative"` (smoke, heat and fuel keep their mass) or `"maccormack"`; older files load with `"maccormack"`, so their gas bakes as it was saved. Gas Domain and Pyro Preset nodes are version 2 (version 1 keeps MacCormack) |
| 7 | `graph.boxes` (network boxes: `id`, `title`, `nodes`, `rect` [x, y, w, h], `colour`, `folded`), `graph.notes` (sticky notes: `id`, `text`, `rect`, `colour`) and `graph.links[].via` (reroute dots, [[x, y], ...]); drawing aids that never cook, so older files load unchanged ([NODE_GRAPH.md](NODE_GRAPH.md), "Editing") |
| 8 | Subnets (node networks N3, [NODE_GRAPH.md](NODE_GRAPH.md#networks-subnets-and-help)): `graph.nets` (`{id: {label, pos, net?, params?, asset?}}`) and a node's optional `net`, the subnet it lives in. Cooking ignores both. Older files have none: every node stays at the top level |
| 9 | `bricks`: brick objects (`[{"name", "store": "sha256:<hex>"}]`, [BRICK_EDITS.md](BRICK_EDITS.md)); their stores are saved beside the file in `<file>.bricks/` by content hash, never inline. Older files have none |
| 10 | `mpm_domains` and `mpm_bodies`: sand, snow, mud and jelly for the MPM solver ([MPM.md](MPM.md)). Older files have none |
| 11 | `gas_domains[].engine`: `simkit` (Slang on Vulkan, the default) or `warp`. Older files get `warp`, the engine they were made with, until their Gas Domain node is upgraded to version 3 ([PYRO.md](PYRO.md)) |
| 12 | `render`: final render settings (`width`, `height`, `spp`, `denoise`, `spectral`, `max_bounces`, `seed`, `output`, `camera`; [RENDERING.md](RENDERING.md)). Never part of the simulation. Older files get the defaults |
| 13 | `compose` (layers, references, payloads; the file then holds only its own opinions) and `bricks[].frames` (a store per frame); [COMPOSITION.md](COMPOSITION.md). Older files have neither: each is one flat layer |

## Node versions

Every node stores the version of its type it was made with (`"version": 1`). A node keeps cooking with that
version's code even after a newer one ships, so an old shot looks the same when it is reopened.

- **Changing how a node behaves:** never edit the shipped cook function. Register the same name again with
  `version=N + 1` and `upgrade=lambda params: new_params` (`@node(..., version=2, upgrade=...)`), and keep the
  old one registered. New nodes get the newest version.
- An older node shows an amber `v1` badge in the node editor and an **Upgrade** button in Properties. Upgrading
  runs each version's `upgrade` in turn, keeps keyframes and expressions on parameters that still exist, and is
  one undo step. Agents use `upgrade_node(node)`; `get_node` and `describe_graph` give `version` and
  `latest_version`, and `load_scene` lists `outdated_nodes`.
- A node whose version is newer than this build knows is refused with "update Orrun FX".
- Small additions that keep behaviour (a new parameter whose default changes nothing) do not need a new
  version: list the parameter in `ADDED_PARAMS` in `core/nodegraph.py` so old files fill in the default.
- `tests/core/test_node_contract.py` holds every shipped node type and version to its record in
  `tests/data/node_contract.json` (parameters with defaults, sockets): a changed default, a removed parameter or
  socket, or a new parameter missing from `ADDED_PARAMS` fails. After adding a type, a version or an
  `ADDED_PARAMS` entry, record it with `ORRUNFX_UPDATE_NODE_CONTRACT=1 pytest tests/core/test_node_contract.py`
  (it writes new entries only; a changed shipped entry still fails).
- Node version changes that are not format steps: **MPM Body 2** (Dec 2026) offers `powder_snow` and
  `packed_snow` (cohesive Cam-Clay, docs/MPM.md "Snow") in place of `snow`. Version 1 keeps cooking Stomakhin's
  snow; upgrading turns `snow` into `packed_snow` and resets Hardening to the preset (its meaning changed).
