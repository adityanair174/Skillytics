import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")

def crop(src, x0, y0, x1, y1, name, scale=2.0, marks=None):
    img = cv2.imread(str(FR / src))
    img = cv2.convertScaleAbs(img, alpha=1.3, beta=0)
    c = img[y0:y1, x0:x1].copy()
    if marks:
        for (u, v, col) in marks:
            cv2.drawMarker(c, (u - x0, v - y0), col, cv2.MARKER_CROSS, 30, 2)
    c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(OUT / name), c)
    print("wrote", name, c.shape)

# cam0 full-width far touchline band (where W=0 was traced), with the two far corners marked
crop("left_frame_0236_raw.png", 600, 320, 1800, 480, "cam0_farline_zoom.png", scale=1.3,
     marks=[(702,434,(0,0,255)), (1736,365,(0,0,255))])
# cam0 center region to look for the center line
crop("left_frame_0236_raw.png", 950, 330, 1450, 1080, "cam0_center_zoom.png", scale=1.0)
