# Snow reality gate

**Goal.** Snow close-ups pass numeric gates measured against real snow photos, so a person no longer has to
judge by eye round after round (9 rounds went smooth, wax, pits, glints, beads: each fixed the last complaint
and overshot).

**Reference.** Poly Haven `snow_01` and `snow_02` (CC0 photo-scan albedo, flat lit) in
`sims/snow/reference/`. They fix texture statistics (speckle contrast, dark specks, glint rate, colour), not
lighting. Optical targets (surface area per mass, albedo) come from Gus's report
(`judges/2026-12-19/snow-vs-real/gus.md`; Warren 1982, Kokhanovsky & Zege 2004, Letcher 2022).

**Scope.** `tests/look/snow_reality.py` measures fixed crops of the near lit shots and the photos with the same
metrics; `tests/look/test_snow_reality.py` checks the metrics on synthetic images. Then one batched change to
materials/shaders to pass the gates, max 3 shot rounds.

**Out of scope.** Clumps/breaking of packed snow, multi-sim coupling.

**Acceptance.** Every gate (speckle, glints, dark specks, pockets, colour, brightness) passes on powder and packed near shots; blind side-by-side judged once at the end.
Gate numbers are calibrated once on the photos, then frozen (change them only with the owner).
