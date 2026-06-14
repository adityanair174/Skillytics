import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
img = cv2.imread(str(FR / "right_frame_0236_raw.png"))
img = cv2.convertScaleAbs(img, alpha=1.45, beta=0)
# bottom-left quadrant: is the near-left corner / left part of near touchline visible?
cv2.imwrite(str(OUT / "cam1_bottomleft.png"), cv2.resize(img[450:1080, 0:700], None, fx=1.4, fy=1.4))
# left-end region full height (L=0 sideline) to see how far down the field's left side goes
cv2.imwrite(str(OUT / "cam1_leftend.png"), cv2.resize(img[300:1080, 0:400], None, fx=1.6, fy=1.6))
print("done")
