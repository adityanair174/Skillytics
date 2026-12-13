"""A small motion heatmap that tells the ball tracker's broad searches where to look.

The RF-DETR ball model's broad searches (32-tile global sweeps, 16-tile full-frame searches) are
nearly all of the ball tracker's GPU time (BALL_SWEEP_BUDGET_2026_10.md). The proposer looks at the
last three frames at a fixed working width (960 px whatever the recording resolution), marks where a
small moving ball is likely to be, and the broad search then runs the ball model only on crops around
its top-k peaks. Motion is the main cue, so a spare ball or a bag that never moves scores low.

Opt-in (BALL_PROPOSER_2026_11.md): off by default, the tracker builds a proposer only when its config
enables one and a weights file is given.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

WORKING_WIDTH = 960  # pixels across the frame the proposer sees, at any recording resolution
STRIDE = 4  # heatmap cell size in working pixels
FRAMES = 3  # frames per input: t - 2*step, t - step, t
SIZE_MULTIPLE = 16  # the network halves the size four times


def working_size(width: int, height: int, working_width: int = WORKING_WIDTH) -> Tuple[int, int, float]:
    """The working frame size (padded up to a multiple of 16 each way) and the scale from source pixels
    to it, the same both ways."""
    scale = float(working_width) / float(width)
    w = -(-int(working_width) // SIZE_MULTIPLE) * SIZE_MULTIPLE
    h = -(-int(round(height * scale)) // SIZE_MULTIPLE) * SIZE_MULTIPLE
    return w, h, scale


def to_working(frame_bgr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """A source frame as the proposer sees it: RGB, scaled to the working width (aspect kept), its
    bottom and right edges repeated out to the working size."""
    return to_working_bgr(frame_bgr, size)[:, :, ::-1]


def to_working_bgr(frame_bgr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """`to_working` before the swap to RGB: BGR and contiguous, so it goes to the GPU in one copy.

    The resize runs in two steps, an area average by the whole factor (fast) and a linear resize for
    the rest: one area resize by a fractional factor took 36-160 ms of a CPU thread per frame at
    2304x1296-12 MP, the two steps 1-9 ms (M5, 2026-10-30).
    """
    height, width = frame_bgr.shape[:2]
    scale = size[0] / float(width)
    target = (int(round(width * scale)), int(round(height * scale)))
    factor = int(width // target[0])
    image = frame_bgr
    if factor >= 2:
        image = cv2.resize(image, (width // factor, height // factor), interpolation=cv2.INTER_AREA)
    if (image.shape[1], image.shape[0]) != target:
        image = cv2.resize(image, target, interpolation=cv2.INTER_LINEAR)
    pad_bottom, pad_right = size[1] - target[1], size[0] - target[0]
    if pad_bottom or pad_right:
        image = cv2.copyMakeBorder(image, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(image)


def build_network(width: int = 16):
    """The proposer network: a four-level U-Net on 3 stacked RGB frames, heatmap logits at stride 4.

    About 0.34 M parameters and 7.2 GFLOP on a 960x544 frame. Imported lazily: torch is only needed
    when the proposer is used.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    def block(cin: int, cout: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    c1, c2, c3, c4 = width, width * 2, width * 4, width * 6

    class BallProposerNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc1 = nn.Sequential(block(3 * FRAMES, c1, stride=2), block(c1, c1))  # 1/2
            self.enc2 = nn.Sequential(block(c1, c2, stride=2), block(c2, c2))  # 1/4
            self.enc3 = nn.Sequential(block(c2, c3, stride=2), block(c3, c3))  # 1/8
            self.enc4 = nn.Sequential(block(c3, c4, stride=2), block(c4, c4, dilation=2))  # 1/16
            self.dec3 = block(c4 + c3, c3)
            self.dec2 = nn.Sequential(block(c3 + c2, c2), block(c2, c2))
            self.head = nn.Conv2d(c2, 1, 1)
            nn.init.constant_(self.head.bias, -4.0)  # start near "no ball anywhere" (focal-loss prior)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            e4 = self.enc4(e3)
            d3 = self.dec3(torch.cat([F.interpolate(e4, scale_factor=2.0, mode="nearest"), e3], 1))
            d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2.0, mode="nearest"), e2], 1))
            return self.head(d2)

    return BallProposerNet()


def stack_input(frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
    """Three working frames (oldest first) as the network's CHW float input, roughly in [-0.5, 0.5]."""
    return (np.concatenate(list(frames_rgb), axis=2).transpose(2, 0, 1).astype(np.float32) / 255.0) - 0.5


def stack_input_tensor(frames_rgb: Sequence[Any], dtype: Any) -> Any:
    """`stack_input` on the frames' own device (uint8 HWC tensors), batched and cast to the network's dtype.
    The arithmetic is the same float32 steps in the same order, so the input is the same bit for bit; only
    the uint8 frames cross to the GPU (once each), not three float copies every frame."""
    import torch

    x = torch.cat(list(frames_rgb), dim=2).permute(2, 0, 1).to(torch.float32)
    return ((x / 255.0) - 0.5).to(dtype)[None]


def peaks(
    heatmap: np.ndarray, top_k: int, min_score: float, min_separation_cells: float
) -> List[Tuple[float, float, float]]:
    """The heatmap's top-k local maxima as (x_cell, y_cell, score), at least min_separation_cells apart."""
    hm = np.asarray(heatmap, dtype=np.float32)
    local_max = hm >= cv2.dilate(hm, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(local_max & (hm >= float(min_score)))
    if len(xs) == 0:
        return []
    order = np.argsort(-hm[ys, xs])
    out: List[Tuple[float, float, float]] = []
    for i in order:
        x, y = float(xs[i]), float(ys[i])
        if any((x - px) ** 2 + (y - py) ** 2 < min_separation_cells**2 for px, py, _ in out):
            continue
        out.append((x, y, float(hm[ys[i], xs[i]])))
        if len(out) >= int(top_k):
            break
    return out


@dataclass
class Proposal:
    x_px: float  # source-frame pixels
    y_px: float
    score: float


class BallProposer:
    """Runs the proposer network beside the ball tracker.

    `push` takes every frame the tracker sees (a resize, then one uint8 copy to the device); `propose` runs
    the network on the last three frames, at most once per frame, and only when a broad search asks for
    proposals. The network's input is built on the device (`stack_input_tensor`): on a T4 the CPU-built
    input took most of the proposer's 39 ms a frame (Colab window test, 2026-12-13).
    """

    def __init__(
        self,
        weights: Path | str,
        frame_width: int,
        frame_height: int,
        device: Optional[str] = None,
        half_precision: bool = False,
        frame_step: int = 1,
        min_separation_px: float = 120.0,
        border_cells: int = 2,
    ) -> None:
        import torch

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        width, height, scale = working_size(frame_width, frame_height)
        self.size = (width, height)
        self.scale = scale
        self.frame_width, self.frame_height = int(frame_width), int(frame_height)
        self.frame_step = max(1, int(frame_step))
        self.min_separation_px = float(min_separation_px)
        # The network's zero padding raises false peaks along the frame's edges (seen on the benchmark
        # clips, 2026-10-30): peaks within this many cells (4 working px each) of an edge are not proposed.
        self.border_cells = max(0, int(border_cells))
        self.net = load_proposer_network(weights, self.device, half_precision)
        self.dtype = torch.float16 if half_precision else torch.float32
        self._frames: List[Any] = []
        self._frame_index: Optional[int] = None
        self._cached: Optional[Tuple[int, np.ndarray]] = None
        self.calls = 0

    def push(self, frame_bgr: np.ndarray, frame_index: int) -> None:
        if self._frame_index is not None and int(frame_index) != self._frame_index + 1:
            self._frames = []  # a jump in the frames: the motion history no longer applies
        self._frames.append(self._working(frame_bgr))
        keep = 2 * self.frame_step + 1
        if len(self._frames) > keep:
            del self._frames[:-keep]
        self._frame_index = int(frame_index)

    def _working(self, frame_bgr: np.ndarray) -> Any:
        """The working frame as a uint8 RGB tensor on the device."""
        return self._torch.from_numpy(to_working_bgr(frame_bgr, self.size)).to(self.device).flip(-1)

    def _input(self, frames: Sequence[Any]) -> Any:
        return stack_input_tensor(frames, self.dtype)

    def current_input(self) -> Any:
        """The network's input for this frame (1x9xHxW on the device), from the last three working frames."""
        frames = [self._frames[-1 - 2 * self.frame_step], self._frames[-1 - self.frame_step], self._frames[-1]]
        return self._input(frames)

    def heatmap(self) -> Optional[np.ndarray]:
        """This frame's heatmap (sigmoid scores at stride 4), or None before three frames are in."""
        if self._frame_index is None or len(self._frames) < 2 * self.frame_step + 1:
            return None
        if self._cached is not None and self._cached[0] == self._frame_index:
            return self._cached[1]
        torch = self._torch
        x = self.current_input()
        with torch.no_grad():
            hm = torch.sigmoid(self.net(x).float())[0, 0].cpu().numpy()
        self.calls += 1
        self._cached = (self._frame_index, hm)
        return hm

    def propose(self, top_k: int, min_score: float) -> Optional[List[Proposal]]:
        """Up to top_k proposals in source pixels, best first; None while the history is too short."""
        hm = self.heatmap()
        if hm is None:
            return None
        separation_cells = self.min_separation_px * self.scale / STRIDE
        b = self.border_cells
        if b:
            hm = hm.copy()
            hm[:b], hm[-b:], hm[:, :b], hm[:, -b:] = 0.0, 0.0, 0.0, 0.0
        out = []
        for x, y, score in peaks(hm, top_k, min_score, separation_cells):
            out.append(
                Proposal(
                    x_px=min((x + 0.5) * STRIDE / self.scale, self.frame_width - 1.0),
                    y_px=min((y + 0.5) * STRIDE / self.scale, self.frame_height - 1.0),
                    score=score,
                )
            )
        return out


class BallProposerReference(BallProposer):
    """The proposer as it was before 2026-12-13: working frames kept on the CPU and the network's input
    built there every frame. Kept to check that `BallProposer` gives the same heatmaps, and to time both."""

    def _working(self, frame_bgr: np.ndarray) -> Any:
        return to_working(frame_bgr, self.size)

    def _input(self, frames: Sequence[Any]) -> Any:
        return self._torch.from_numpy(stack_input(frames))[None].to(self.device, dtype=self.dtype)


def load_proposer_network(weights: Path | str, device: str, half_precision: bool = False):
    """A TorchScript export (``.pt``) or a training checkpoint (``.pth`` with ``state_dict``), in eval mode."""
    import torch

    path = Path(weights)
    if not path.exists():
        raise FileNotFoundError(f"Ball proposer weights not found: {path}")
    try:
        net = torch.jit.load(str(path), map_location=device)
    except RuntimeError:
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
        net = build_network(int(checkpoint.get("width", 16)))
        net.load_state_dict(checkpoint["state_dict"])
        net.to(device)
    net.eval()
    if half_precision:
        net.half()
    return net


def export_torchscript(checkpoint: Path | str, out: Path | str, height: int = 544, width: int = 960) -> Path:
    """Trace a training checkpoint to TorchScript (float32; the GPU profile casts it to half on load)."""
    import torch

    net = load_proposer_network(checkpoint, "cpu")
    example = torch.zeros(1, 3 * FRAMES, height, width)
    traced = torch.jit.trace(net, example)
    out = Path(out)
    traced.save(str(out))
    return out
