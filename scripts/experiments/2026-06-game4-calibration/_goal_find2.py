import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
img1 = cv2.convertScaleAbs(cv2.imread(str(FR/"right_frame_0236_raw.png")), alpha=1.5)
# cam1 LEFT end (L=0 goal line region) mid-height
cv2.imwrite(str(OUT/"cam1_leftgoal.png"), cv2.resize(img1[330:760, 0:520], None, fx=1.7, fy=1.7))
# cam1 whole far-side band to spot any goal structures against the netting
cv2.imwrite(str(OUT/"cam1_farband.png"), cv2.resize(img1[330:520, 0:1920], None, fx=0.8, fy=1.8))
print("done")
