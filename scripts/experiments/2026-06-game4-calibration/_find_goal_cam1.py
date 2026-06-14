import cv2, json, numpy as np
from pathlib import Path
ROOT = Path("/Users/adityanair/Dev/skillytics"); CAL = ROOT/"product_pipeline/calibration"
FR = ROOT/"output/game4_manual_calibration_frames"; OUT = ROOT/"scripts/_game4_overlay"
img = cv2.convertScaleAbs(cv2.imread(str(FR/"right_frame_0236_raw.png")), alpha=1.6, beta=10)
# wide right/lower region of cam1 where a near-right goal would be
cv2.imwrite(str(OUT/"cam1_findgoal_right.png"), cv2.resize(img[350:1000, 950:1920], None, fx=1.25, fy=1.25))
# also project cam1's far-line/midline-based homography is unreliable; instead show full frame brightened small
cv2.imwrite(str(OUT/"cam1_full_bright.png"), cv2.resize(img, None, fx=0.5, fy=0.5))
print("done")
