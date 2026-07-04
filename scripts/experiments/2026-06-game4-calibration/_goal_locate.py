import cv2, json, numpy as np
from pathlib import Path
ROOT = Path("/Users/adityanair/Dev/skillytics"); CAL = ROOT/"product_pipeline/calibration"
FR = ROOT/"output/game4_manual_calibration_frames"; OUT = ROOT/"scripts/_game4_overlay"

# tight zoom on cam0 right-end goal to read post bases
img0 = cv2.convertScaleAbs(cv2.imread(str(FR/"left_frame_0236_raw.png")), alpha=1.5)
crop = img0[300:430, 1430:1700]
# draw a fine pixel grid (every 20px in orig) for read-off
for gx in range(1430,1700,20):
    cv2.line(crop,(gx-1430,0),(gx-1430,crop.shape[0]),(0,0,90),1)
    cv2.putText(crop,str(gx),(gx-1430+1,10),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,0,200),1)
for gy in range(300,430,20):
    cv2.line(crop,(0,gy-300),(crop.shape[1],gy-300),(0,0,90),1)
    cv2.putText(crop,str(gy),(1,gy-300+10),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,0,200),1)
cv2.imwrite(str(OUT/"cam0_goal_grid.png"), cv2.resize(crop,None,fx=3.0,fy=3.0,interpolation=cv2.INTER_NEAREST))
print("wrote cam0_goal_grid.png")
