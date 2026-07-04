import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
img1 = cv2.convertScaleAbs(cv2.imread(str(FR / "right_frame_0236_raw.png")), alpha=1.45)
img0 = cv2.convertScaleAbs(cv2.imread(str(FR / "left_frame_0236_raw.png")), alpha=1.45)
# cam1 bottom-right: near-right corner / goal area
cv2.imwrite(str(OUT / "cam1_BR.png"), cv2.resize(img1[600:1080, 1350:1920], None, fx=1.7, fy=1.7))
# cam1 full right column (right goal line L=37.25 runs top->bottom on the right)
cv2.imwrite(str(OUT / "cam1_rightcol.png"), cv2.resize(img1[300:1080, 1100:1920], None, fx=1.1, fy=1.1))
# cam0 right end (far, top-right) where L=37.25 sits
cv2.imwrite(str(OUT / "cam0_rightend.png"), cv2.resize(img0[280:560, 1450:1920], None, fx=1.8, fy=1.8))
print("done")
