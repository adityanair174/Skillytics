"""Both cameras at once: the per-camera stages of a game under the GPU compute profile.

Player detection, the identity split (ReID) and ball tracking run per camera. Under the gpu profile
the two cameras run on two threads and share each model, which serves one call at a time (each
detector and featurizer holds a lock), so GPU memory stays that of one camera while one camera's
video decoding and tracking overlap the other's model calls. The results are those of one camera
after the other: the same model calls on the same inputs, with the player track ids renumbered
(`detect_track.renumber_tracks_in_camera_order`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Sequence, TypeVar

T = TypeVar("T")


def run_cameras(jobs: Sequence[Callable[[], T]], parallel: bool) -> List[T]:
    """Run one job per camera and return their results in camera order.

    With `parallel` the jobs run at the same time, else one after the other. A failure is raised
    once every job has finished.
    """
    if not parallel or len(jobs) < 2:
        return [job() for job in jobs]
    with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="camera") as pool:
        futures = [pool.submit(job) for job in jobs]
        return [future.result() for future in futures]
