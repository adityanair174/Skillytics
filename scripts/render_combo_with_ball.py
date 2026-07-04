"""Regenerate the combo (footage+detections | minimap) WITH the ball on the minimap,
using the new calibration. Ball re-projected from old field coords via a per-camera
correction map fit from player pairs (raw ball pixels weren't cached; re-detect = 31 min)."""
import json, numpy as np, cv2
from collections import deque
from pathlib import Path

ROOT = Path("/Users/adityanair/Dev/skillytics"); CAL = ROOT/"product_pipeline/calibration"
OUTD = ROOT/"output/game4_manual_calibration_frames"
FL, FW = 37.25, 27.75
intr = json.loads((CAL/"camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())["cameras"]
HOMO = {"left": np.array(json.loads((CAL/"calibration_game4_cam0.json").read_text())["homography_image_to_field"]),
        "right": np.array(json.loads((CAL/"calibration_game4_cam1.json").read_text())["homography_image_to_field"])}
IK = {"left": "left_camera", "right": "right_camera"}
TR = {"left": json.loads((ROOT/"output/game4_prokick_90s/detections_left_tracks.json").read_text())["frames"],
      "right": json.loads((ROOT/"output/game4_prokick_90s/detections_right_tracks.json").read_text())["frames"]}
BALL = json.loads((ROOT/"output/game4_prokick_90s/ball_timeline.json").read_text())

def newproj(side, pts):
    if not len(pts): return np.empty((0,2))
    c=intr[IK[side]];K=np.array(c["fisheye_K"]);D=np.array(c["fisheye_D"]).reshape(-1,1);P=np.array(c["newK_P"])
    u=cv2.fisheye.undistortPoints(np.array(pts,float).reshape(-1,1,2),K,D,P=P).reshape(-1,2)
    hp=(HOMO[side]@np.c_[u,np.ones(len(u))].T).T; return hp[:,:2]/hp[:,2:3]

# --- per-camera correction map old_field -> new_field (from players) ---
CORR={}
for side in ("left","right"):
    oldf,raw=[],[]
    for fr in TR[side]:
        for t in fr["tracks"]:
            if t.get("class_name")=="person" and t.get("field_xy_m"):
                oldf.append(t["field_xy_m"]); raw.append(t["bottom_center_px"])
    Hc,_=cv2.findHomography(np.array(oldf,float), newproj(side,raw), cv2.RANSAC, 0.5)
    CORR[side]=Hc

# --- ball new-field per aligned frame ---
ball_new={}
for b in BALL:
    if b.get("ball_detected") and b.get("ball_xy_m"):
        side=b.get("camera_id","right")
        p=cv2.perspectiveTransform(np.array(b["ball_xy_m"],float).reshape(1,1,2), CORR[side]).reshape(2)
        ball_new[int(b["aligned_frame_index"])]=p

# --- minimap helpers ---
H_OUT=600; pad=28; s=(H_OUT-2*pad)/FW; MW=int(FL*s+2*pad)
def mm_base(title):
    img=np.full((H_OUT,MW,3),35,np.uint8)
    cv2.rectangle(img,(pad,pad),(int(FL*s)+pad,int(FW*s)+pad),(70,170,70),2)
    cv2.line(img,(int(18.625*s)+pad,pad),(int(18.625*s)+pad,int(FW*s)+pad),(70,170,70),1)
    cv2.circle(img,(int(18.625*s)+pad,int(13.875*s)+pad),int(3*s),(70,170,70),1)
    cv2.putText(img,title,(pad,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(230,230,230),1)
    return img
def pt(x,y): return int(x*s)+pad,int(y*s)+pad
def plot(img,xy,col):
    for x,y in xy:
        px,py=pt(x,y)
        if 0<=px<MW and 0<=py<H_OUT: cv2.circle(img,(px,py),6,col,-1); cv2.circle(img,(px,py),6,(20,20,20),1)
def draw_ball(img, trail, i):
    if len(trail)>=2: cv2.polylines(img,[np.array([pt(x,y) for x,y in trail],np.int32)],False,(255,255,255),2)
    if i in ball_new:
        bx,by=pt(*ball_new[i]); cv2.circle(img,(bx,by),5,(255,255,255),-1); cv2.circle(img,(bx,by),7,(30,180,255),2)

# ---------- left combo with ball ----------
cap=cv2.VideoCapture(str(ROOT/"data/test_clips/game4_cam0_53s_to_223s.mp4"))
byidx={f["frame_index"]:f for f in TR["left"]}
vw=cv2.VideoWriter(str(OUTD/"game4_left_footage_plus_minimap_BALL_90s.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),30.0,(int(1920*H_OUT/1080)+MW,H_OUT))
btrail=deque(maxlen=15); i=0
while True:
    ok,frame=cap.read()
    if not ok: break
    fr=byidx.get(i); pts=[]
    if fr:
        for t in fr["tracks"]:
            if t.get("class_name")!="person": continue
            x1,y1,x2,y2=[int(v) for v in t["bbox_xyxy"]]; cv2.rectangle(frame,(x1,y1),(x2,y2),(90,230,90),2)
            cv2.circle(frame,tuple(int(v) for v in t["bottom_center_px"]),4,(40,220,255),-1); pts.append(t["bottom_center_px"])
    raw=cv2.resize(frame,(int(1920*H_OUT/1080),H_OUT))
    cv2.putText(raw,f"game4 LEFT raw + detections  f{i}",(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    mm=mm_base(f"LEFT minimap + BALL  f{i}"); plot(mm,newproj("left",pts),(90,255,90))
    if i in ball_new: btrail.append(tuple(ball_new[i]))
    draw_ball(mm,btrail,i)
    vw.write(np.hstack([raw,mm])); i+=1
cap.release(); vw.release(); print("wrote left combo+ball:",i)

# ---------- fused minimap with ball ----------
n=max(max(f["frame_index"] for f in TR["left"]),max(f["frame_index"] for f in TR["right"]))+1
Lidx={f["frame_index"]:f for f in TR["left"]}; Ridx={f["frame_index"]:f for f in TR["right"]}
def feet(idx,side): fr=idx.get(side); return [t["bottom_center_px"] for t in fr["tracks"] if t.get("class_name")=="person"] if fr else []
vw2=cv2.VideoWriter(str(OUTD/"game4_FUSED_minimap_BALL_90s.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),30.0,(MW,H_OUT))
btrail=deque(maxlen=15)
for i in range(n):
    mm=mm_base(f"FUSED + BALL  left=green right=cyan  f{i}")
    plot(mm,newproj("left",feet(Lidx,i)),(90,255,90)); plot(mm,newproj("right",feet(Ridx,i)),(255,255,90))
    if i in ball_new: btrail.append(tuple(ball_new[i]))
    draw_ball(mm,btrail,i)
    vw2.write(mm)
vw2.release(); print("wrote fused+ball:",n)
