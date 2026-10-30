# Touchline Cam v2

The two-camera recording head for Skillytics pilot matches, and the clamp that holds it on a
rectangular pitch-side pole. Everything printable comes from one spec and one build script, and the
build refuses to finish if any part clashes, any lens is vignetted, any screw can't be driven or
any part won't print.

![Touchline Cam v2](renders/hero.png)

| | |
|---|---|
| Electronics | Raspberry Pi 5 + Active Cooler, M.2 HAT+ with a 256 GB NVMe (2230), 2 × Arducam IMX708 102° (12 MP), Pichondria USB-PD → 5 V 5 A |
| Field of view | 2 × 102° × 67°, toed out ±30°: **162° together, 42° overlap**, entrance pupils 47 mm apart |
| Head | 113 × 123 × 53 mm with its sun cap, ≈ 105 g printed |
| Clamp | rectangular poles **30–102 mm wide, 30–140 mm deep**, ≈ 222 g printed, two M8 rods |
| Recording | 2 × 10 Mb/s = 9 GB an hour: 28 h on the SSD; ≈ 10.7 W, 5.6 h on a 74 Wh power bank |

## What's in this folder

| Path | What it is |
|---|---|
| `spec/touchline_cam.json` | The single source of truth: every dimension, with where it came from (`datasheet`, `photo`, `design`, `approx`). |
| `cad/build_enclosure.py` | Builds every part from the spec, runs every check, writes `cad/out/`. |
| `cad/out/parts/*.stl`, `*.step` | **The files you print**, already in print orientation. |
| `cad/out/print_guide.md` | Orientation, colour, walls, infill and mass per part (generated). |
| `cad/out/fit_report.md` | Every check and its result (generated). |
| `cad/out/assembly_head.step`, `assembly_mount.step` | Printed parts in place, with the electronics, pole, rods and ball head as reference bodies. |
| `cad/out/rig_geometry.yaml` | Design extrinsics of the two cameras, for calibration (below). |
| `render/` | Shaded renders and per-part overhang maps (three.js in headless Chromium). |
| `renders/*.png` | The current renders. |
| `figure/` | The interactive isometric figure (Anatomy skill); take it apart by hovering. |

## The design

![On a 60 × 40 mm pole](renders/pole.png)

- **One black optical bench holds both cameras.** Their ±30° toe-out and 47 mm baseline are fixed in
  one part, so the extrinsics can't drift between matches. Each module drops into an open-top tunnel,
  its lens holder slides down a U-slot, and its board sits on four standoffs behind the plate; the
  cover's roof closes the tunnels.
- **A black visor band** wraps the front between a white skirt and a white brow. It meets both on
  45° scarf joints with a 0.25 mm shadow gap, so the band prints from the bed without supports and
  every joint reads as the same fine reveal that runs round the sides at 11 mm.
- **A halo light line** shows when the head is recording: a clear PETG strip in a channel at the brow
  line, round the sides and back, lit from behind by two 3 mm LEDs on GPIO 17.
- **A floating sun cap** 6 mm above the roof shades the lenses and the roof vents, carries the
  wordmark and a 12 mm bubble level for setting the head level on the pole.
- **Air** comes in through 8 slots in the floor and leaves through 9 roof slots into the shaded gap.
- **An Arca-Swiss foot** (38 mm dovetail, captured 1/4-20 nut) drops into any Arca clamp or screws onto
  a tripod.
- **The pole clamp** is a saddle on the pole's front face and a bar behind it, pulled together by two
  M8 rods. The star knobs sit on the saddle, on the pitch side, so you mount and tighten it from where
  you stand. The saddle's paddle arm puts the ball head 80 mm out from the pole, which leaves at least
  4.6 mm between head and pole anywhere in ±30° of pan and 0–35° of nose-down tilt.

![Inside](renders/section.png)

## Checks the build runs

`python3 hardware/touchline-cam/cad/build_enclosure.py` exits non-zero unless all of these pass
(the current result is in `cad/out/fit_report.md`: **all pass**):

- every printed part against every electronics envelope, and against every other printed part;
- both cameras' full field (102° × 67°, corners opened to the 120° diagonal, +2° margin) against
  every printed part: no vignetting;
- the camera modules lift 45 mm straight out of the bench; the cover (with its halo strip) drops
  60 mm straight onto a built chassis past the bench and every component;
- every screw's holes line up along its full length, and every screw driven from below has room
  for the driver past the foot and the mount;
- the clamp fits a 30 × 30, a 60 × 40 and a 102 × 140 mm pole, and the head clears the pole over the
  whole pan and tilt range;
- every part is one valid solid that fits a 220 mm bed. Downward-facing area is reported per part in
  print orientation; `render/` draws where it is.

## Print

Print `coupon.stl` first (under an hour) and check the fits listed in `cad/out/print_guide.md`: a camera
module in its U-slot, the Arca dovetail in your clamp, the heat-set inserts, the countersink, the 1/4-20
and M8 nut pockets. If one is off, change its number in the spec and rebuild; every part follows.

- **PETG** for everything (ASA if it lives outdoors for months). **Not PLA**: it softens near 55 °C
  in direct sun and the cameras would move.
- 0.4 mm nozzle, 0.2 mm layers, seam aligned to the rear. **No supports** on any part.
- Colours: chassis, cover, cap, saddle and bar in warm white; bench, foot and knobs in black; the halo
  strip in clear or natural PETG.

| Part | Qty | Lay it | Walls / infill |
|---|---|---|---|
| chassis | 1 | bottom down | 3 / 25 % |
| cover | 1 | roof down | 3 / 20 % |
| bench | 1 | foot down | 3 / 30 % |
| cap | 1 | top down | 3 / 20 % |
| foot | 1 | wide face down | 5 / 60 % |
| halo | 1 | flat | 2 / 100 % |
| saddle | 1 | pole face down (arm up) | 5 / 45 % |
| bar | 1 | back face down | 5 / 45 % |
| knob | 2 | flat | 4 / 40 % |

## Measure before you print

These come from photos or are approximate in the spec. Check them on your parts; each is one number.

1. **Lens height on the camera board**: `cameras.pcb.lens_from_bottom` (12 mm from the board's bottom
   edge to the lens centre). The tunnels and windows leave about 3 mm either way.
2. **Pichondria board**: `pichondria.pcb` (22 × 56 × 1.6 mm) and its USB-C ports.
3. **Your pole**: anything 30–102 mm wide and 30–140 mm deep fits; cut each M8 rod to the pole's depth
   + 60 mm.
4. **Your ball head's base thread**: 3/8-16 (the default bolt) or 1/4-20.
5. **Your heat-set inserts**: holes are 3.6 mm (M2.5) and 4.0 mm (M3); the coupon tells you.

## Bill of materials (besides the electronics above)

| Qty | Item | Where |
|---|---|---|
| 2 | Pi 5 camera cable, 22-pin 0.5 mm to 15-pin 1 mm, as short as you can get (50–150 mm) | cameras to CAM/DISP 0 and 1 |
| 1 | USB-C to USB-C 5 A lead, 10 cm, right-angle both ends | Pichondria out to Pi |
| 1 | USB-C PD cable, 2 m, 5 A e-marked, and a 65 W 20 000 mAh (74 Wh) PD power bank | power |
| 4 | M2.5 brass standoff, male-female, 16 mm + 6 mm thread | under the HAT (male end into the Pi bosses) |
| 4 | M2.5 heat-set insert, 3.6 mm hole | Pi bosses |
| 12 | M3 × 5 heat-set insert, 4.0 mm hole | 3 cover ribs, 3 bench bosses, 2 chassis bosses, 4 cap posts |
| 8 | M2 × 4 pan-head self-tapping screw | camera boards (1.8 mm pilots) |
| 4 | M3 × 16 socket-head screw | Arca foot (the front two also hold the bench) |
| 4 | M3 × 8 countersunk screw | 3 cover screws, 1 bench screw, all from below |
| 4 | M3 × 8 button-head screw | sun cap, from inside the cover |
| 1 | 1/4-20 UNC hex nut | captured in the foot |
| 1 | Mini ball head, Arca-Swiss clamp, 3/8-16 base, about 50 mm tall | clamp to head |
| 1 | 3/8-16 × 5/8 in (16 mm) hex bolt (1/4-20 × 16 mm for a 1/4-20 base) | head of it captured under the platform |
| 2 | M8 threaded rod, pole depth + 60 mm (220 mm covers every pole up to 140 mm deep) | clamp |
| 4 | M8 nut (2 pressed into the bar, 2 into the knobs) | clamp |
| 1 | 2 mm self-adhesive EPDM: 96 × 40 mm and 96 × 28 mm (keep them inside the rods) | saddle face, bar recess |
| 1 | 12 × 6 mm bubble level | sun cap |
| 2 | 3 mm LED, plus resistors (below) | halo |
| 1 | Safety lanyard (steel or paracord) through the 6 mm tether hole and round the pole | always |

Filament: about 260 g white PETG, 70 g black, 1 g clear.

**Halo LEDs.** Amber or red LEDs (Vf ≈ 2 V) can run straight from GPIO 17 with 220 Ω each (≈ 6 mA
each). For white or blue, switch them from 5 V with a small NPN (2N3904: 1 kΩ from GPIO 17 to the
base) and 150 Ω per LED. Push each LED into its hole in the rear wall from inside, behind the strip.

## Assembly

1. Heat-set the inserts: 4 × M2.5 into the Pi bosses (from above), 2 × M3 into the chassis bosses and
   3 × M3 into the bench bosses (both from below), 3 × M3 into the cover ribs and 4 × M3 into the cap
   posts.
2. Drop the Pichondria into its cradle, input facing the rear notch. Screw the four standoffs through
   the Pi into the bosses, fit the M.2 HAT+ with its SSD, stacking header and PCIe flex, and screw it
   to the standoffs. Plug the short USB-C lead from the Pichondria's output to the Pi.
3. Fit the camera cables to the modules, drop each module into its tunnel and fix it with 4 × M2 × 4
   from behind the board.
4. Stand the bench on the chassis and fix it with the countersunk screw at the front, from below.
   Plug the cables into CAM/DISP 0 (the left camera, cam0) and CAM/DISP 1 (the right, cam1).
5. Put the 1/4-20 nut in the foot, then fix the foot with 4 × M3 × 16 from below: the front two also
   hold the bench, the rear two go into the chassis bosses.
6. Glue the halo strip into its channel (it slides on from the front), push the LEDs in behind it and
   screw the cap to the cover from inside.
7. Lead the LED wires to GPIO 17 and GND on the HAT's header, lower the cover straight down and fix it
   with 3 countersunk screws from below.

To service a camera: take out the cover's three screws, then the bench's front screw and the foot's two
front screws, and lift the bench out. The camera's four screws are behind its board.

## In the field

- Stick the EPDM pads on, put the bar behind the pole and the saddle on its pitch side, run the rods
  through, press the nuts into the bar and tighten the knobs from the front.
- Screw the ball head onto the platform (the bolt's head sits in the hex pocket underneath), clamp the
  foot in it, level the head with the bubble and aim the overlap at the centre circle. Keep pan within
  ±30° of straight out from the pole.
- Loop the lanyard through the arm's tether hole and round the pole.
- Strap the power bank to the pole and run the 2 m PD cable into the rear port.
- The cap keeps sun and light rain off the lenses and vents; the head is not waterproof.
- Pull footage over Wi-Fi, or take the cover off for Ethernet or USB.

## Calibration prior

`cad/out/rig_geometry.yaml` holds the design extrinsics: each camera's position and rotation in a rig
frame centred between the two entrance pupils (x right, y toward the pitch, z up; camera axes in the
OpenCV convention), the 60° relative yaw and the 47 mm baseline. Use it as a prior or a sanity check
for the per-camera calibration in `product_pipeline/calibration/`: a solved relative yaw more than
about 1° from 60° means a camera has moved or a homography is wrong.

## Rebuild

```bash
python3 -m pip install cadquery==2.8.0
python3 hardware/touchline-cam/cad/build_enclosure.py           # parts, reports, rig geometry, checks

cd hardware/touchline-cam/render && npm install                  # three.js and Playwright
npx playwright install chromium                                  # once, if you have no Chromium
python3 export_scene.py && node shoot.mjs ../renders hero rear front section exploded pole
node shoot.mjs /tmp "print:bench@el=-40&az=250"                 # where a part's ceilings are

cd ../figure && node build.mjs --light && node build.mjs        # needs the Anatomy skill (ANATOMY_HOME)
```

`render/shoot.mjs` reads `PLAYWRIGHT_MODULE` and `CHROME_PATH` if Playwright and Chromium aren't in
the usual places.
