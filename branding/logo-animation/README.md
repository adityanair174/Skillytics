# Skillytics logo reveal

The S is a run across the pitch. A ball leaves the far goal, dribbles an S-shaped route, and finishes in the near goal. The route itself thickens into the solid Skillytics S, with no shape swap. Then the wordmark wipes in.

| Step | Story cut (s) | What happens |
|---|---|---|
| 01 | 0.0 | Pitch lines and both goals fade in; the ball appears at the far goal |
| 02 | 2.0 | The run leaves a lime trail; a dashed line previews the route ahead |
| 03 | 3.0 | The trail reads as an S |
| 04 | 3.85 | The ball reaches the near goal: goal flash and ripple |
| 05 | 4.35 | The pitch dissolves; the trail thickens into the S |
| 06 | 5.75 | The S slides left and the `skillytics` wordmark wipes in |

## Files

- `skillytics-logo-reveal.html`: the live animation (SVG + vanilla JS, no build step). Open it in a browser. It has play/pause, replay, a scrubber, and two cuts: **Story** (8 s) and **Brand** (3 s, the same script sped up).
- `exports/skillytics-logo-reveal-story.mp4`: 1920×1120, 30 fps, story cut plus a 1 s hold.
- `exports/skillytics-logo-reveal-brand.mp4`: 1920×1120, 30 fps, brand cut plus a 1 s hold.
- `exports/skillytics-lockup-poster.png`: final lockup frame.

## Design notes

- Colours come from the website (`#c9ff38` lime on `#07100c`). The wordmark is set in Manrope ExtraBold.
- The S is the run path itself: two smooth Béziers drawn as a variable-width ribbon (28 units through the diagonal, 17 at the ends). The glow lights only the run and fades, so the final mark is flat and crisp.
- The pitch is a 40 × 60 m small-sided pitch in a simple perspective projection.
- With `prefers-reduced-motion`, the page shows the final lockup without animating.

## Re-exporting

The page exposes `window.__skillyticsRender(seconds)`, which renders one frame deterministically. Exports were made with Playwright (Chromium) at 30 fps, screenshotting `.stage` at each frame time, then encoding with `ffmpeg -c:v libx264 -crf 18 -pix_fmt yuv420p`.
