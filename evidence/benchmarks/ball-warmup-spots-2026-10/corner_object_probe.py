"""Does the survey (full-frame tiles) see the left camera's corner object that the global sweeps see?"""
import math, sys
import cv2, numpy as np
from product_pipeline import run_game
from product_pipeline.ball_track_manager_v2 import BallTrackManagerV2
from product_pipeline.ball_tracking import load_ball_track_config, make_ball_detector
from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration
from product_pipeline.compute_profile import resolve_compute_profile
from product_pipeline.field_of_play import build_field_of_play_mask

R = "/Users/adityanair/Dev/skillytics/output/ball_warmup_spots_2026_10"
Q = "/Users/adityanair/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"
argv = ["--left-video", f"{Q}/cam0_2025-07-05_16-52-17.mp4", "--right-video", f"{Q}/cam1_2025-07-05_16-52-17.mp4",
        "--calibration-points", f"{R}/calibration_qf_era_camera_model.yaml", "--camera-intrinsics", f"{R}/camera_intrinsics_qf_era.json",
        "--field-spec", "product_pipeline/calibration/field_37_25x27_75.yaml", "--undistort-mode", "fisheye", "--fisheye-balance", "0.0", "--output-dir", "/tmp/x"]
args = run_game.build_parser().parse_args(argv)
_, transforms = run_game.image_point_transforms_for(args)
cal = solve_field_calibration(args.calibration_points, args.field_spec)
H = np.asarray(cal["left_camera"]["homography_img_to_field"], dtype=np.float64)
config = load_ball_track_config()
mask = build_field_of_play_mask(1920, 1080, H, load_field_spec(args.field_spec), transforms.get("left_camera"), margin_m=3.0)
m = BallTrackManagerV2(make_ball_detector("rfdetr-base", "/Users/adityanair/Dev/skillytics/models/ball-rfdetr-base-phase2i.pth", resolve_compute_profile("standard")), 1920, 1080, config, field_of_play=mask)
cap = cv2.VideoCapture(args.left_video)
C = (1770, 670)
for f in [int(v) for v in sys.argv[1:]]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
    full = m._tiled_candidates(img, m._build_full_frame_tiles(), config.full_frame_tile_upscale, 0.0)
    glob = m._tiled_candidates(img, m._build_tiles(), config.global_tile_upscale, 0.0)
    near = lambda cs: [(round(float(c.center_xy[0]),1), round(float(c.center_xy[1]),1), round(c.score,3)) for c in cs if math.dist(c.center_xy, C) <= 15]
    print(f, "survey tiles (min 0.32):", near(full), "| global tiles (min 0.27):", near(glob), flush=True)
