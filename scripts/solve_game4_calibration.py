"""
Solve per-camera field homography from game4 frame-236 clicks, using BOTH point
correspondences (corners, center-far) and LINE correspondences (far touchline,
midline L=18.625, near touchline / right sideline) via a normalized DLT.

World coords: X = L (0..37.25), Y = W (0..27.75).  Solve H : world -> undistorted image.
Runtime profile stored is H_i2w = inv(H) (undistorted image -> field metres), matching
the existing calibration_newpose_*.json schema.

Outputs:
  calibration_game4_cam0.json / _cam1.json
  scripts/_game4_overlay/{cam}_grid_overlay.png   (world grid reprojected on undistorted frame)
  scripts/_game4_overlay/{cam}_minimap.png        (top-down warp)
"""
import json
import numpy as np
import cv2
from pathlib import Path

ROOT = Path("/Users/adityanair/Dev/skillytics")
CAL = ROOT / "product_pipeline/calibration"
FR = ROOT / "output/game4_manual_calibration_frames"
OUT = ROOT / "scripts/_game4_overlay"
OUT.mkdir(exist_ok=True)

FIELD_L, FIELD_W = 37.25, 27.75
intr = json.loads((CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())
clicks = json.loads((CAL / "game4_frame236_clicks.json").read_text())

CAMS = {
    "cam0": {"intr": "left_camera", "frame": "left_frame_0236_raw.png"},
    "cam1": {"intr": "right_camera", "frame": "right_frame_0236_raw.png"},
}

# normalization transforms (fixed, well-conditioned)
T_img = np.array([[1/960., 0, -1.0], [0, 1/960., -540/960.], [0, 0, 1]])
T_world = np.array([[1/20., 0, -18.625/20.], [0, 1/20., -13.875/20.], [0, 0, 1]])
Ti_img = np.linalg.inv(T_img)
Ti_world = np.linalg.inv(T_world)


def undistort(uv, camkey):
    cam = intr["cameras"][camkey]
    K = np.array(cam["fisheye_K"]); D = np.array(cam["fisheye_D"]).reshape(-1, 1)
    P = np.array(cam["newK_P"])
    pts = np.asarray(uv, float).reshape(-1, 1, 2)
    return cv2.fisheye.undistortPoints(pts, K, D, P=P).reshape(-1, 2)


def fit_line(pts):
    """TLS line a*u+b*v+c=0, a^2+b^2=1, through undistorted points."""
    pts = np.asarray(pts, float)
    m = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - m)
    a, b = vt[-1]                      # normal = smallest-variance dir
    c = -(a * m[0] + b * m[1])
    return np.array([a, b, c])


def norm_point_rows(Xw, Yw, u, v):
    Xn = T_world @ np.array([Xw, Yw, 1.0]); Xn /= Xn[2]
    xn = T_img @ np.array([u, v, 1.0]); xn /= xn[2]
    Xw_, Yw_ = Xn[0], Xn[1]; u_, v_ = xn[0], xn[1]
    r1 = [0, 0, 0, -Xw_, -Yw_, -1, v_ * Xw_, v_ * Yw_, v_]
    r2 = [Xw_, Yw_, 1, 0, 0, 0, -u_ * Xw_, -u_ * Yw_, -u_]
    return [r1, r2]


def norm_line_rows(world_line, img_line):
    m = Ti_world.T @ np.asarray(world_line, float)      # normalized world line
    l = Ti_img.T @ np.asarray(img_line, float)          # normalized image line
    a, b, c = l; p, q, r = m
    # H^T l = (A,B,C); (A,B,C) x m = 0
    # A = a h11+b h21+c h31 ; B = a h12+b h22+c h32 ; C = a h13+b h23+c h33
    row1 = [0]*9; row2 = [0]*9
    # Row1: r*B - q*C
    row1[1] += r*a; row1[4] += r*b; row1[7] += r*c        # B terms (h12,h22,h32)
    row1[2] += -q*a; row1[5] += -q*b; row1[8] += -q*c     # C terms (h13,h23,h33)
    # Row2: p*C - r*A
    row2[2] += p*a; row2[5] += p*b; row2[8] += p*c        # C terms
    row2[0] += -r*a; row2[3] += -r*b; row2[6] += -r*c     # A terms (h11,h21,h31)
    return [row1, row2]


def solve(cam):
    pts = [c for c in clicks if c["cam"] == cam]
    full = [(c["L"], c["W"], c["u"], c["v"]) for c in pts if c["L"] is not None and c["W"] is not None]
    # line groups
    groups = {}   # key -> (world_line, [raw uv])
    for c in pts:
        L, W = c["L"], c["W"]
        if L is not None and W is not None:
            continue
        if L is not None and W is None:        # vertical line L=const
            key = ("L", L); wl = [1.0, 0.0, -L]
        elif W is not None and L is None:      # horizontal line W=const
            key = ("W", W); wl = [0.0, 1.0, -W]
        else:
            continue
        groups.setdefault(key, [wl, []])[1].append((c["u"], c["v"]))
    # also feed full points into their lines (they lie on field lines too)
    for L, W, u, v in full:
        if W in (0.0, FIELD_W):
            groups.setdefault(("W", W), [[0, 1, -W], []])[1].append((u, v))
        if L in (18.625, 37.25, 0.0):
            groups.setdefault(("L", L), [[1, 0, -L], []])[1].append((u, v))

    A = []
    # point rows
    full_und = undistort([(u, v) for _, _, u, v in full], CAMS[cam]["intr"])
    for (L, W, _, _), (u, v) in zip(full, full_und):
        A += norm_point_rows(L, W, u, v)
    # line rows
    line_fits = {}
    for key, (wl, uvs) in groups.items():
        if len(uvs) < 2:
            continue
        und = undistort(uvs, CAMS[cam]["intr"])
        il = fit_line(und)
        line_fits[key] = (wl, il, und)
        A += norm_line_rows(wl, il)

    A = np.array(A)
    _, _, vt = np.linalg.svd(A)
    Hn = vt[-1].reshape(3, 3)
    H = Ti_img @ Hn @ T_world          # world -> undistorted image
    H /= H[2, 2]
    Hi = np.linalg.inv(H); Hi /= Hi[2, 2]   # undistorted image -> field
    return H, Hi, full, full_und, line_fits


def proj(Hi, uv):
    p = Hi @ np.array([uv[0], uv[1], 1.0]); return p[:2] / p[2]


def audit(cam, Hi, full, full_und, line_fits):
    print(f"\n========== {cam} ==========")
    print("  full-point residuals (image->field):")
    errs = []
    for (L, W, ru, rv), (u, v) in zip(full, full_und):
        pl, pw = proj(Hi, (u, v))
        e = float(np.hypot(pl - L, pw - W)); errs.append(e)
        tag = "  <edge>" if (ru in (0, 1919) or rv in (0, 1080) or ru < 5 or ru > 1915) else ""
        print(f"    ({L:7.3f},{W:6.2f}) raw({ru:4d},{rv:4d}) -> ({pl:7.2f},{pw:6.2f})  err={e:5.2f} m{tag}")
    print(f"    mean={np.mean(errs):.2f}  max={np.max(errs):.2f} m")
    print("  line residuals (independent, traced pts -> field):")
    for key, (wl, il, und) in sorted(line_fits.items()):
        vals = np.array([proj(Hi, p) for p in und])
        if key[0] == "W":
            dev = np.abs(vals[:, 1] - key[1]); axis = "W"
        else:
            dev = np.abs(vals[:, 0] - key[1]); axis = "L"
        print(f"    {key[0]}={key[1]:<7} n={len(und):2d}  mean|{axis}-{key[1]}|={dev.mean():.2f}  max={dev.max():.2f} m")
    # derived near-center anchor by line intersection (sanity)
    if ("L", 18.625) in line_fits and ("W", FIELD_W) in line_fits:
        lmid = line_fits[("L", 18.625)][1]; lnear = line_fits[("W", FIELD_W)][1]
        x = np.cross(lmid, lnear); x = x[:2] / x[2]
        print(f"  midline x near-touchline -> field {proj(Hi,x)}  (expect ~18.625, 27.75)")
    return float(np.mean(errs)), float(np.max(errs))


def render(cam, H, Hi):
    cam_d = CAMS[cam]
    c = intr["cameras"][cam_d["intr"]]
    K = np.array(c["fisheye_K"]); D = np.array(c["fisheye_D"]).reshape(-1, 1)
    P = np.array(c["newK_P"])
    raw = cv2.imread(str(FR / cam_d["frame"]))
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), P, (1920, 1080), cv2.CV_16SC2)
    und = cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)
    und = cv2.convertScaleAbs(und, alpha=1.25, beta=0)

    # ---- grid overlay (world lines reprojected via H world->undist image) ----
    ov = und.copy()
    def w2i(L, W):
        p = H @ np.array([L, W, 1.0]); return p[:2] / p[2]
    grid = ov.copy()
    for L in np.arange(0, FIELD_L + 0.01, 37.25/8):
        poly = np.array([w2i(L, W) for W in np.linspace(0, FIELD_W, 40)], np.int32)
        cv2.polylines(grid, [poly], False, (0, 200, 255), 1, cv2.LINE_AA)
    for W in np.arange(0, FIELD_W + 0.01, 27.75/6):
        poly = np.array([w2i(L, W) for L in np.linspace(0, FIELD_L, 60)], np.int32)
        cv2.polylines(grid, [poly], False, (0, 200, 255), 1, cv2.LINE_AA)
    # emphasize boundary + midline
    for (a, b, col) in [((0,0),(FIELD_L,0),(0,0,255)), ((0,FIELD_W),(FIELD_L,FIELD_W),(0,0,255)),
                        ((0,0),(0,FIELD_W),(0,0,255)), ((FIELD_L,0),(FIELD_L,FIELD_W),(0,0,255)),
                        ((18.625,0),(18.625,FIELD_W),(255,0,255))]:
        poly = np.array([w2i(a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t) for t in np.linspace(0,1,60)], np.int32)
        cv2.polylines(grid, [poly], False, col, 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"{cam}_grid_overlay.png"), grid)

    # ---- top-down minimap ----
    s = 16.0; pad = 30
    Wm = int(FIELD_L * s + 2 * pad); Hm = int(FIELD_W * s + 2 * pad)
    S = np.array([[s, 0, pad], [0, s, pad], [0, 0, 1]])
    M = S @ Hi
    mini = cv2.warpPerspective(und, M, (Wm, Hm))
    cv2.rectangle(mini, (pad, pad), (int(FIELD_L*s+pad), int(FIELD_W*s+pad)), (0, 0, 255), 2)
    cv2.line(mini, (int(18.625*s+pad), pad), (int(18.625*s+pad), int(FIELD_W*s+pad)), (255, 0, 255), 2)
    cv2.imwrite(str(OUT / f"{cam}_minimap.png"), mini)
    print(f"  wrote {cam}_grid_overlay.png and {cam}_minimap.png")


summary = {}
for cam in CAMS:
    H, Hi, full, full_und, line_fits = solve(cam)
    mean_e, max_e = audit(cam, Hi, full, full_und, line_fits)
    render(cam, H, Hi)
    out = {
        "camera": cam, "camera_id": cam,
        "homography_image_to_field": Hi.tolist(),
        "coordinate_space": "fisheye_undistorted_balance_0.000",
        "undistort_mode": "fisheye", "fisheye_balance": 0.0,
        "intrinsics_reference_path": "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
        "clicked_points_path": "product_pipeline/calibration/game4_frame236_clicks.json",
        "calibration_frame_path": f"output/game4_manual_calibration_frames/{CAMS[cam]['frame']}",
        "image_size": {"width_px": 1920, "height_px": 1080},
        "solve_method": "normalized point+line DLT (corners + far/mid/near line traces)",
        "full_point_mean_error_m": mean_e, "full_point_max_error_m": max_e,
        "created_from_manual_clicks": True,
        "promotion_note": "CANDIDATE game4-pose profile. NOT promoted; validate minimap before replacing runtime profile B.",
    }
    (CAL / f"calibration_game4_{cam}.json").write_text(json.dumps(out, indent=2))
    summary[cam] = (mean_e, max_e)

print("\n==== SUMMARY ====")
for cam, (m, mx) in summary.items():
    print(f"  {cam}: full-point mean {m:.2f} m, max {mx:.2f} m")
