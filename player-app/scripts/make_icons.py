"""Render the home-screen icons from the favicon's design (public/favicon.svg).

The favicon is a dusk square with a floodlight glow and a bright dot. Phones want PNGs: a
192 and a 512 for Android (plus a full-bleed "maskable" 512 the launcher can crop to its own
shape) and a 180 for iOS, which masks the corners itself and fills any transparency with black.

    .vision/bin/python player-app/scripts/make_icons.py

Supersampled 4x and downsampled, so edges are smooth. Re-run after changing the favicon.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PUBLIC = Path(__file__).resolve().parent.parent / "public"

DUSK = np.array([0x0E, 0x14, 0x18], dtype=np.float64) / 255
# favicon.svg: <circle cx=32 cy=30 r=22 fill=url(#l)>, gradient centre at 50%/45% of the circle's box
GLOW_CENTRE = (32.0, 30.0)
GLOW_R = 22.0
GRAD_CENTRE = (32.0, 8.0 + 0.45 * 44.0)
GRAD_R = 22.0
STOPS = [  # offset, rgb, opacity
    (0.0, (0xFF, 0xE9, 0xB8), 1.0),
    (0.45, (0xFF, 0x9E, 0x3D), 0.55),
    (1.0, (0xFF, 0x9E, 0x3D), 0.0),
]
DOT_R = 5.0
DOT = np.array([0xFF, 0xF4, 0xDE], dtype=np.float64) / 255
CORNER = 16.0  # rx of the favicon's square


def _gradient(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Colour and opacity of the glow at gradient offset t (0..1), interpolated like SVG does."""
    rgb = np.zeros(t.shape + (3,))
    alpha = np.zeros(t.shape)
    for (o0, c0, a0), (o1, c1, a1) in zip(STOPS, STOPS[1:]):
        inside = (t >= o0) & (t <= o1)
        k = np.where(inside, (t - o0) / (o1 - o0), 0.0)
        for ch in range(3):
            rgb[..., ch] = np.where(inside, (c0[ch] + (c1[ch] - c0[ch]) * k) / 255, rgb[..., ch])
        alpha = np.where(inside, a0 + (a1 - a0) * k, alpha)
    return rgb, alpha


def render(size: int, *, rounded: bool, scale_art: float = 1.0) -> Image.Image:
    """The icon at `size` px. `rounded` keeps the favicon's corners (transparent outside them);
    `scale_art` shrinks the light toward the centre (maskable icons keep it in the safe zone)."""
    ss = 4
    n = size * ss
    # icon units (0..64) at each supersampled pixel centre
    u = (np.arange(n) + 0.5) / n * 64.0
    x, y = np.meshgrid(u, u)
    # the art is drawn about the centre, optionally scaled down
    ax = 32.0 + (x - 32.0) / scale_art
    ay = 32.0 + (y - 32.0) / scale_art

    rgb = np.broadcast_to(DUSK, (n, n, 3)).copy()

    in_glow = np.hypot(ax - GLOW_CENTRE[0], ay - GLOW_CENTRE[1]) <= GLOW_R
    t = np.clip(np.hypot(ax - GRAD_CENTRE[0], ay - GRAD_CENTRE[1]) / GRAD_R, 0.0, 1.0)
    g_rgb, g_alpha = _gradient(t)
    g_alpha = np.where(in_glow, g_alpha, 0.0)[..., None]
    rgb = rgb * (1 - g_alpha) + g_rgb * g_alpha

    in_dot = (np.hypot(ax - GLOW_CENTRE[0], ay - GLOW_CENTRE[1]) <= DOT_R)[..., None]
    rgb = np.where(in_dot, DOT, rgb)

    alpha = np.ones((n, n))
    if rounded:
        # outside the rounded square: transparent
        r = CORNER
        cx = np.clip(x, r, 64 - r)
        cy = np.clip(y, r, 64 - r)
        alpha = (np.hypot(x - cx, y - cy) <= r).astype(np.float64)

    img = np.dstack([rgb, alpha])
    big = Image.fromarray((img * 255).round().astype(np.uint8), "RGBA")
    return big.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    out = PUBLIC / "icons"
    out.mkdir(parents=True, exist_ok=True)
    render(192, rounded=True).save(out / "icon-192.png", optimize=True)
    render(512, rounded=True).save(out / "icon-512.png", optimize=True)
    # maskable: full bleed, the light inside the central 80% safe circle
    render(512, rounded=False, scale_art=0.86).save(out / "icon-maskable-512.png", optimize=True)
    # iOS rounds the corners itself and turns transparency black: full bleed, no alpha
    render(180, rounded=False).convert("RGB").save(PUBLIC / "apple-touch-icon.png", optimize=True)
    for p in sorted([*out.glob("*.png"), PUBLIC / "apple-touch-icon.png"]):
        print(p.relative_to(PUBLIC.parent), Image.open(p).size, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
