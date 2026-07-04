"""Render (A) cam1 combo (right footage+detections | right minimap) and
(B) fused dual-camera minimap (left=green, right=cyan) on one field."""
import json, numpy as np, cv2
from pathlib import Path

ROOT = Path("/Users/adityanair/Dev/skillytics"); CAL = ROOT/"product_pipeline/calibration"
OUTD = ROOT/"output/game4_manual_calibration_frames"
FL, FW = 37.25, 27.75
intr = json.loads((CAL/"camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())["cameras"]

def cam_setup(side, calfile, tracksfile, video):
    c = intr[side]
    return {
        "K": np.array(c["fisheye_K"]), "D": np.array(c["fisheye_D"]).reshape(-1,1), "P": np.array(c["newK_P"]),
        "Hi": np.array(json.loads((CAL/calfile).read_text())["homography_image_to_field"]),
        "frames": {f["frame_index"]: f for f in json.loads((ROOT/tracksfile).read_text())["frames"]},
        "video": ROOT/video,
    }

L = cam_setup("left_camera", "calibration_game4_cam0.json", "output/game4_prokick_90s/detections_left_tracks.json", "data/test_clips/game4_cam0_53s_to_223s.mp4")
R = cam_setup("right_camera", "calibration_game4_cam1.json", "output/game4_prokick_90s/detections_right_tracks.json", "data/test_clips/game4_cam1_53s_to_223s.mp4")

def project(cam, pts):
    if not pts: return np.empty((0,2))
    und = cv2.fisheye.undistortPoints(np.array(pts,float).reshape(-1,1,2), cam["K"], cam["D"], P=cam["P"]).reshape(-1,2)
    hp = (cam["Hi"] @ np.c_[und, np.ones(len(und))].T).T
    return hp[:,:2]/hp[:,2:3]

def feet(cam, i):
    fr = cam["frames"].get(i)
    return [t["bottom_center_px"] for t in fr["tracks"] if t.get("class_name")=="person"] if fr else []

H_OUT = 600; pad = 28; s = (H_OUT-2*pad)/FW; MW = int(FL*s+2*pad)
def minimap_base(title):
    img = np.full((H_OUT, MW, 3), 35, np.uint8)
    cv2.rectangle(img,(pad,pad),(int(FL*s)+pad,int(FW*s)+pad),(70,170,70),2)
    cv2.line(img,(int(18.625*s)+pad,pad),(int(18.625*s)+pad,int(FW*s)+pad),(70,170,70),1)
    cv2.circle(img,(int(18.625*s)+pad,int(13.875*s)+pad),int(3*s),(70,170,70),1)
    cv2.putText(img,title,(pad,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(230,230,230),1)
    cv2.putText(img,"far W=0",(pad,pad-8),cv2.FONT_HERSHEY_SIMPLEX,0.4,(150,150,220),1)
    cv2.putText(img,"near W=27.75",(pad,H_OUT-8),cv2.FONT_HERSHEY_SIMPLEX,0.4,(150,150,220),1)
    return img
def plot(img, xy, col):
    for x,y in xy:
        px,py=int(x*s)+pad,int(y*s)+pad
        if 0<=px<MW and 0<=py<H_OUT:
            cv2.circle(img,(px,py),6,col,-1); cv2.circle(img,(px,py),6,(20,20,20),1)

# ---------- (A) cam1 combo ----------
cap = cv2.VideoCapture(str(R["video"]))
vw = cv2.VideoWriter(str(OUTD/"game4_right_footage_plus_minimap_NEWcalib_90s.mp4"),
                     cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (int(1920*H_OUT/1080)+MW, H_OUT))
i=0
while True:
    ok, frame = cap.read()
    if not ok: break
    fr = R["frames"].get(i); pts=[]
    if fr:
        for t in fr["tracks"]:
            if t.get("class_name")!="person": continue
            x1,y1,x2,y2=[int(v) for v in t["bbox_xyxy"]]
            cv2.rectangle(frame,(x1,y1),(x2,y2),(230,230,90),2)
            fx,fy=[int(v) for v in t["bottom_center_px"]]; cv2.circle(frame,(fx,fy),4,(40,220,255),-1)
            pts.append(t["bottom_center_px"])
    raw=cv2.resize(frame,(int(1920*H_OUT/1080),H_OUT))
    cv2.putText(raw,f"game4 RIGHT raw + detections  f{i}",(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    mm=minimap_base(f"RIGHT cam NEW calib  f{i}"); plot(mm, project(R,pts),(255,200,80))
    vw.write(np.hstack([raw,mm])); i+=1
cap.release(); vw.release()
print("wrote cam1 combo:", i, "frames")

# ---------- (B) fused minimap ----------
n = max(max(L["frames"]), max(R["frames"]))+1
vw2 = cv2.VideoWriter(str(OUTD/"game4_FUSED_minimap_NEWcalib_90s.mp4"),
                      cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (MW, H_OUT))
for i in range(n):
    mm = minimap_base(f"FUSED  left=green  right=cyan   f{i}")
    plot(mm, project(L, feet(L,i)), (90,255,90))
    plot(mm, project(R, feet(R,i)), (255,255,90))
    vw2.write(mm)
vw2.release()
print("wrote fused minimap:", n, "frames")
