# Skillytics logo animation

## Current direction: the goal wordmark (`skillytics-goal-wordmark.html`)

The double-l of "skillytics" is a goal: two posts, a lime crossbar and a net. The dot of the first "i" is a football. The S-shaped letter mark was dropped.

Animation (6.8 s): the dash that becomes the bar of the t starts as the leg of the second i (the player; dot = head, stem = body). The t begins as a bare stem. A football drops into the V between the i's stem and its lime leg, tilted 45 degrees. The i hops and tilts 60 degrees anti-clockwise, the leg snaps in and squeezes the ball out. A blaze trails the ball as it blasts through the goal (the net punches outward, sparks fly), hits the stem of the k, rebounds off the k's arm and lands as the dot of the first i. Meanwhile the dash tumbles over to the t, turns from lime to cream, and docks as its crossbar. Contact points on the k and t are measured from the real glyphs.

Exports: `exports/skillytics-goal-wordmark.mp4` (1920 x 1080, 30 fps, rendered at 2x and downscaled so edges are crisp) and `skillytics-goal-wordmark-4k.mp4` (3840 x 2160), `skillytics-goal-wordmark-poster.png`, `skillytics-goal-wordmark-statics.png` (lockup and goal icon variants). Re-export with `window.__render(seconds)` as described below.

## Earlier explorations (not approved)

The mark is the S from the original brand reference: three slanted slabs joined by two 34° diagonals, rebuilt as exact geometry (742 × 660 units, point-symmetric). Every concept ends on the same lockup: the S on the left, `skillytics®` on the right.

## Concepts (`skillytics-logo-concepts.html`)

Open the file in a browser. It has tabs for the four concepts, play/pause, replay and a scrubber.

| # | Concept | Story |
|---|---|---|
| 1 | Pass Move | Six players pass the ball. The top box line, halfway line and bottom box line become the three slabs of the S, and each pass fills in the next stretch of it. |
| 2 | Heatmap | Touches build a heatmap in the shape of the S; the contour lines tighten and snap into the crisp mark. |
| 3 | Tracking | Hundreds of tracked dots drift across the pitch, then stream into formation and lock together as the S. |
| 4 | Floodlights | Stadium lights flicker on; the S turns into place in 3D, catches a flare, then flattens into the lockup. |

Timeline (all concepts, 7.6 s): S complete about 4.5-5.2 s, S slides into the lockup 5.3-6.1 s, wordmark 5.95-6.9 s, then a hold.

## Exports

`exports/skillytics-concept-*.mp4` are 1920 × 1080, 30 fps, 7.6 s. `skillytics-lockup-poster.png` is the final frame. `skillytics-mark-variants.png` shows the S as an app icon, on night, on chalk and at favicon sizes.

The earlier smooth-ribbon S (`skillytics-logo-reveal.html` and its `skillytics-logo-reveal-*.mp4` exports) is kept for reference only. It was not approved.

## Re-exporting

The page exposes `window.__render(conceptIndex, seconds)`, which draws one frame deterministically (all randomness is seeded). Export with Playwright (Chromium): call it for each frame time, save `canvas.toDataURL()`, then encode with `ffmpeg -c:v libx264 -crf 17 -pix_fmt yuv420p`.

Colours come from the website (`#c9ff38` lime, `#07100c` night, `#f4f0e8` chalk). The wordmark is Manrope ExtraBold.
