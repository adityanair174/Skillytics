import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")
img = cv2.imread(str(FR / "right_frame_0236_raw.png"))
img = cv2.convertScaleAbs(img, alpha=1.45, beta=0)
# bottom strip full width to find the near touchline (turf->edge) across the bottom
c = img[800:1080, 0:1920]
cv2.imwrite(str(OUT / "cam1_bottom_strip.png"), c)
print("wrote", c.shape)
