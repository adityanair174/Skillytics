# Print guide (generated)

Every STL in `parts/` is already in its print orientation: load it and slice, no rotation needed.

Material: PETG for everything (ASA if the camera lives outdoors for months). **Not PLA**: it softens near 55 °C in direct sun and the cameras would move.
Common settings: 0.4 mm nozzle, 0.2 mm layers, 0.16 mm for the cap and cover top surfaces if your slicer has variable layers, seam aligned to the rear.

| part | qty | colour | lay it | supports | walls | infill % | mass g | print bbox mm |
|---|---|---|---|---|---|---|---|---|
| chassis | 1 | white | bottom face down | no | 3 | 25 | 18.4 | 104.2 × 110.0 × 13.5 |
| cover | 1 | white | roof down (flip it) | no | 3 | 20 | 24.3 | 108.0 × 110.0 × 44.0 |
| bench | 1 | black | foot down | no (13 mm bridge over each lens window) | 3 | 30 | 21.8 | 104.2 × 45.0 × 33.9 |
| cap | 1 | white | top down (flip it) | no | 3 | 20 | 20.6 | 113.0 × 122.5 × 9.2 |
| foot | 1 | black | wide face down | no | 5 | 60 | 20.6 | 38.0 × 64.0 × 12.0 |
| halo | 1 | clear / natural PETG | flat, as exported | no | 2 | 100 | 0.6 | 107.8 × 69.3 × 1.8 |
| saddle | 1 | white | pole face down | no | 5 | 45 | 147.9 | 140.0 × 50.0 × 111.0 |
| bar | 1 | white | back face down | no | 5 | 45 | 53.6 | 140.0 × 40.0 × 14.0 |
| knob | 2 | black | flat, print 2 | no | 4 | 40 | 10.7 | 37.5 × 38.7 × 22.0 |
| coupon | 1 | any | flat - print this first | no | 3 | 20 | 9.8 | 80.0 × 49.0 × 33.4 |

Print `coupon` first (under an hour). Check, before the long prints:
1. A camera module drops into the U-slot, sits flat on its four bosses, and an M2 x 4 self-tapping screw bites in each 1.8 mm pilot.
2. The dovetail locks in your ball head's Arca clamp with no rock.
3. Heat-set inserts go in flush: M2.5 in the Pi-boss copy (3.6 mm hole), M3 in the 4.0 mm boss.
4. An M3 countersunk screw sits flush in the countersink, a 1/4-20 nut drops into its pocket, an M8 nut presses into the hex pocket and an M8 rod passes its hole.
If a fit is off, change the number in `spec/touchline_cam.json` and run the build again; every part follows.
