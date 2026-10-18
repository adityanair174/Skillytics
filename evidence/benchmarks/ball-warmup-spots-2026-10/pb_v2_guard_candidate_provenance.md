# Candidate provenance (global-tile survey hand-over through the 0.5-m pitch guard)

Tracked here with `--seed-static-spots ../../pb_v2_seeds_global/<clip>.json --warm-up-pitch-guard-mask
../../pb_v2_pitch_guard_masks/<clip>.npz` (run_candidate.sh, code at 9b4e2d4): anchor_jan19_cam0, anchor_jan19_cam1,
qf1_cam0, qf1_cam1.
- anchor_jan19_cam0 / cam1: the one spot (the kick-off ball on the halfway line) lies inside the guard, nothing was
  handed over; the annotations are byte-identical to the baseline's (the run of record).
- qf1_cam0 / cam1: the spare ball lies outside the guard (0.59 / 0.80 m beyond the far touchline by its centre) and was
  handed over; the annotations are byte-identical to ../../pb_v2_ab_global/candidate (unguarded hand-over).

Not tracked again:
- night_cam1: no calibration, so no guard mask: with the guard nothing is handed over and the candidate tracker is the
  baseline's; the baseline files are copied as the candidate's.
- jan19_g2_cam0, jan19_g2_cam1, prokick_game1_cam0, prokick_game1_cam1, night_cam0: copied from
  ../../pb_v2_ab_global/candidate (nothing to hand over there; see its PROVENANCE.md).
