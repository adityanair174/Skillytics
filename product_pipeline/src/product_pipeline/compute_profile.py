"""How the pipeline uses the machine it runs on.

`standard` is the validated default and runs anywhere (Apple GPU, NVIDIA GPU or CPU): one image
per model call, at full precision, with the identity model on the CPU. `gpu` is for an NVIDIA GPU:
the player detector takes 8 frames per call, a ball sweep sends its search tiles in one call, both
RF-DETR detectors run as half-precision TorchScript traces of fixed batch sizes (a ball sweep uses
the trace of 8, 16, 24 or 32 tiles that holds it; short batches are padded), and the identity
model runs on the GPU. Tracing matters more than the GPU itself: an untraced model is driven layer
by layer from Python, and on a cloud machine's few slow CPU cores that launch overhead, not the
GPU, sets the speed (2026-10-13: 0% GPU use on a T4). `gpu` also runs
the two cameras' player detection, identity split and ball tracking at the same time
(`parallel_cameras.py`): the cameras share each model, one call at a time, so GPU memory stays that
of one camera.

A profile changes how the models run, never what the pipeline decides: the same tiles, frames,
thresholds and tracking steps. The numbers can still differ in the last digits, since each GPU
kernel rounds in its own way (the ball traces' batch sizes, for one), so ball changes are checked
on the ball benchmark of record. Half precision is not what separates a GPU run from a Mac run: on the
paired ball benchmark (2026-10-13) full precision scored 63 position-checked hits and half 64,
against the Mac's 71, while running 30% slower and not fitting a T4's 16 GB.

`gpu-tensorrt` is `gpu` with the ball model as TensorRT half-precision engines of the same batch
sizes instead of the TorchScript traces (`gpu/ball_tensorrt.py`), built on first use for the GPU at
hand. Its scores move about twice as far from a full-precision run as the traces' do, so it is on
trial, opt-in: on the ball benchmark of record on T4s (2026-10-15) it scored 396 found / 66
position-checked / 106 false sightings against the traces' 396 / 64 / 105.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

STANDARD = "standard"
GPU = "gpu"
GPU_TENSORRT = "gpu-tensorrt"
COMPUTE_PROFILES = (STANDARD, GPU, GPU_TENSORRT)
TORCHSCRIPT = "torchscript"
TENSORRT = "tensorrt"


@dataclass(frozen=True)
class ComputeProfile:
    name: str = STANDARD
    player_batch_frames: int = 1
    batch_ball_tiles: bool = False
    ball_tile_batch: int = 1
    gpu_inference: bool = False
    half_precision: bool = False
    featurizer_device: str = "cpu"
    parallel_cameras: bool = False
    ball_engine: str = TORCHSCRIPT  # how the GPU runs the ball model: traces, or TensorRT engines

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_compute_profile(name: str | None) -> ComputeProfile:
    key = str(name or STANDARD).strip().lower()
    if key == STANDARD:
        return ComputeProfile()
    if key in (GPU, GPU_TENSORRT):
        import torch

        if not torch.cuda.is_available():
            raise ValueError(
                f"--compute-profile {key} needs an NVIDIA GPU with CUDA, and none is visible here. "
                "Use --compute-profile standard (the default) on this machine."
            )
        return ComputeProfile(
            name=key,
            player_batch_frames=8,
            batch_ball_tiles=True,
            ball_tile_batch=32,
            gpu_inference=True,
            half_precision=True,
            featurizer_device="cuda",
            parallel_cameras=True,
            ball_engine=TENSORRT if key == GPU_TENSORRT else TORCHSCRIPT,
        )
    raise ValueError(f"--compute-profile must be one of {', '.join(COMPUTE_PROFILES)}; got {name!r}")
