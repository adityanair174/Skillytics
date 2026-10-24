# Candidate provenance (global-tile survey hand-over through the confirm guard)

Tracked here with `--seed-static-spots ../../pb_v2_seeds_global/<clip>.json --warm-up-confirm-frames 120`
(run_candidate.sh, code at 3169866): anchor_jan19_cam0, anchor_jan19_cam1, qf1_cam0, qf1_cam1, night_cam1 (the five
clips with a spot to hand over; the confirm guard needs no calibration, so night_cam1 is handed its spot).
- anchor_jan19_cam0 / cam1: the kick-off ball, confirmed at frame 120 (70 / 69 sightings spanning 5.27 / 2.6 px).
- qf1_cam0 / cam1 and night_cam1: annotations byte-identical to ../../pb_v2_ab_global/candidate (unguarded hand-over).

Not tracked again: jan19_g2_cam0, jan19_g2_cam1, prokick_game1_cam0, prokick_game1_cam1, night_cam0, copied from
../../pb_v2_ab_global/candidate (nothing to hand over; see its PROVENANCE.md). ab_summary.json labels every clip
"provisional for 120 frames" because each has a (possibly empty) hand-over file; those five got nothing.
The baseline is the run of record, copied from ../pb_v2_ab_guard/baseline (its PROVENANCE.md; SHA-256 checked).
