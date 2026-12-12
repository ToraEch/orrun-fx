# SPDX-License-Identifier: GPL-3.0-or-later
"""Film sound assembly: every sound of a scene on its frame, a first mix, D/M/E stems, plain-language changes.

Not a DAW. It gathers what the other tools made (dialogue lines, foley, sim sounds, music cues), mixes a first
pass by rule (room reverb from the baked set acoustics, music ducked under dialogue, loudness targets, a true-peak
limit), and hands DaVinci Resolve (free) an OpenTimelineIO timeline with the dialogue, music and effects stems.
Changes ("make the crash louder") are saved as edits in the assembly file, so every re-run gives the same mix.
"""
