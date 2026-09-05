"""Research and evaluation tooling. Not part of the shipped product path.

Nothing in this subpackage is imported by ``run_game``, ``launch_local``, the
cloud API, or the job worker. These modules exist to *judge* the product:
ground-truth pack construction, benchmark evaluation, parameter sweeps, hard
negative mining, labelling servers, and review/export helpers.

They are kept deliberately. Ball-tracker and player-identity changes are only
meaningful when measured against GT packs, so deleting this tooling would leave
the promoted checkpoints with no way to prove a successor is better.

Invoke them as ``python -m product_pipeline.research.<module>``.
"""
