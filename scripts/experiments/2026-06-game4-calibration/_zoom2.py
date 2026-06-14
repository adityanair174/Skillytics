import cv2
from pathlib import Path
FR = Path("/Users/adityanair/Dev/skillytics/output/game4_manual_calibration_frames")
OUT = Path("/Users/adityanair/Dev/skillytics/scripts/_game4_overlay")

def crop(src, x0, y0, x1, y1, name, scale, alpha=1.4):
    img = cv2.imread(str(FR / src))
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
    c = img[y0:y1, x0:x1]
    c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(OUT / name), c)
    print("wrote", name, c.shape)

# cam0 bottom-center: look for center line meeting near touchline + any center circle
crop("left_frame_0236_raw.png", 700, 600, 1400, 1080, "cam0_bottomcenter.png", 1.4)
# cam1 bottom-center
crop("right_frame_0236_raw.png", 600, 550, 1350, 1080, "cam1_bottomcenter.png", 1.4)
