"""Code only GPU production uses: a match split into time chunks on several GPU machines.

- `match_chunks`: track one chunk of a match (`chunk`), stitch the chunks into a bundle (`merge`).
- `identity_features`: the identity stage's appearance features, computed inside the chunks.
- `ball_tensorrt`: the ball model as TensorRT engines (compute profile `gpu-tensorrt`, on trial).

Everything else in `product_pipeline` is shared by the MacBook and the GPU machines; the compute
profile (`compute_profile.py`) picks how the shared code runs. What to run where: deploy/README.md.
"""
