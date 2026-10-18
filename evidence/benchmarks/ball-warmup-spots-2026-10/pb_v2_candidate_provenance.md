# Candidate provenance (survey with the global tiles as well, handed over at each clip's frame 0)

Tracked with `--seed-static-spots ../../pb_v2_seeds_global/<clip>.json` (run_candidate.sh): qf1_cam0, qf1_cam1, night_cam1.

Not tracked again here:
- anchor_jan19_cam0, anchor_jan19_cam1: copied from ../../pb_v2_ab/candidate (the full-frame survey's hand-over).
  Both surveys learned one spot per clip, within 0.4 px of each other: cam0 (1220.8, 563.1) / (1220.9, 563.4),
  cam1 (717.9, 560.5) / (717.7, 560.6); the static-spot radius is 10 px.
- jan19_g2_cam1: copied from ../../pb_v2_ab/candidate, a re-run with an empty hand-over file: its annotations are
  byte-identical to the baseline's (the run of record of 2026-10-11).
- jan19_g2_cam0, prokick_game1_cam0, prokick_game1_cam1, night_cam0: the survey learned no spot, so nothing is handed
  over and the candidate tracker is the baseline's; the baseline files are copied as the candidate's (as the
  jan19_g2_cam1 re-run shows, re-running gives the same annotations).
