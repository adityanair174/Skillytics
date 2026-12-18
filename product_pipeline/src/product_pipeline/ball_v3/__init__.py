"""Ball tracker V3: an offline, whole-slice ball tracker per camera.

Stage 1 (`candidates`) lists up to a few ball candidates per frame and keeps no tracking state. Stage 2/3
(`solver`) link them into tracklets and choose one path through the whole slice. The protocol and the
gates V3 must pass before it can replace V2 are in
evidence/benchmarks/ball-v3-2026-12/PREREGISTRATION.md.
"""
