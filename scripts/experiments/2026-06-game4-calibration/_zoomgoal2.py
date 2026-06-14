import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
# cam0 goal region (top, center-right)
img0 = cv2.convertScaleAbs(cv2.imread(str(FR / "left_frame_0236_raw.png")), alpha=1.5)
cv2.imwrite(str(OUT / "cam0_goal.png"), cv2.resize(img0[80:240, 900:1500], None, fx=2.2, fy=2.2))
# cam1 goal region (top, center-left)
img1 = cv2.convertScaleAbs(cv2.imread(str(FR / "right_frame_0236_raw.png")), alpha=1.5)
cv2.imwrite(str(OUT / "cam1_goal.png"), cv2.resize(img1[80:240, 650:1150], None, fx=2.2, fy=2.2))
print("done")
