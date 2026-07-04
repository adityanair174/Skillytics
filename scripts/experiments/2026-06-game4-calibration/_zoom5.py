import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
img = cv2.imread(str(FR / "right_frame_0236_raw.png"))
img = cv2.convertScaleAbs(img, alpha=1.4, beta=0)
# near-right corner region and leftward along where the near touchline should run
c = img[640:1080, 1300:1920]
cv2.drawMarker(c, (1919-1300, 767-640), (0,0,255), cv2.MARKER_CROSS, 40, 3)  # clicked near-right corner
cv2.imwrite(str(OUT / "cam1_nearright.png"), cv2.resize(c, None, fx=1.5, fy=1.5))
print("wrote", c.shape)
