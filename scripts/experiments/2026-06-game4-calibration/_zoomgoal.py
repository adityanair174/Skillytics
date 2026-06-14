import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
for name, src in [("cam1", "right_frame_0236_raw.png"), ("cam0", "left_frame_0236_raw.png")]:
    img = cv2.imread(str(FR / src))
    img = cv2.convertScaleAbs(img, alpha=1.5, beta=0)
    # top band, full width, where goals/background sit
    cv2.imwrite(str(OUT / f"{name}_topband.png"), cv2.resize(img[60:260, 0:1920], None, fx=0.85, fy=1.6))
print("done")
