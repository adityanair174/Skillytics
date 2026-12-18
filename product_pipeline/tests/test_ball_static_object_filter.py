import json

from product_pipeline.ball_static_object_filter import (
    StaticObjectFilterConfig,
    filter_coco_detections,
    filter_product_ball_tracks,
    find_static_point_indices,
    main,
    top_spot,
)


def _moving_points(n, start_frame=0):
    # diagonal trajectory, ~6px/frame: never static
    return [(100.0 + 6.0 * i, 200.0 + 6.0 * i, start_frame + i) for i in range(n)]


def test_static_cluster_detected_moving_ball_kept():
    moving = _moving_points(50)
    static = [(500.0 + (i % 2) * 0.5, 400.0, i * 10) for i in range(40)]  # spans 390 frames
    points = moving + static
    static_idx, clusters = find_static_point_indices(points)
    assert static_idx == set(range(len(moving), len(points)))
    assert len(clusters) == 1
    assert clusters[0]["hits"] == 40
    assert clusters[0]["frame_span"] == 390


def test_brief_stationary_ball_kept():
    # free-kick placement: stationary but only for 100 frames (< min_frame_span 300)
    static_brief = [(300.0, 300.0, i) for i in range(100)]
    static_idx, clusters = find_static_point_indices(static_brief)
    assert static_idx == set()
    assert clusters == []


def test_resting_match_ball_burst_kept():
    # qf1 regression: ball at rest for ~12s (an intense detection burst early
    # in the clip) must NOT be classified static — a dead ball spans most of
    # the clip, a resting match ball does not.
    rest_burst = [(800.0, 500.0, i) for i in range(0, 330, 10)]  # 33 hits, span 329
    rest_of_clip = _moving_points(30, start_frame=400)
    late_play = [(1500.0, 900.0 + 6.0 * i, 1300 + i) for i in range(10)]
    static_idx, clusters = find_static_point_indices(rest_burst + rest_of_clip + late_play)
    assert static_idx == set()  # observed range ~1310 -> required span 655 > 329
    assert clusters == []


def test_cluster_info_includes_frame_window():
    static = [(500.0, 400.0, i * 15) for i in range(60)]  # span 885
    _, clusters = find_static_point_indices(static + _moving_points(10))
    assert len(clusters) == 1
    assert clusters[0]["first_frame"] == 0
    assert clusters[0]["last_frame"] == 885
    assert 0 < clusters[0]["median_frame"] < 885


def test_static_seed_recovers_contaminated_neighbor_cell_without_chaining():
    # QF2 regression shape: a fixed object straddles both x/y round-to-grid
    # boundaries. One neighboring cell also contains a box-jitter outlier, so
    # its total wander exceeds the seed ceiling and the old whole-cell rule
    # leaked every otherwise-identical detection in that cell.
    seed = [(269.9, 618.1, i * 100) for i in range(10)]
    boundary_members = [(270.2, 617.8, 10 + i * 80) for i in range(12)]
    # This point is within 4px of a recovered boundary member but not within
    # 4px of the proven seed centroid. It must not create a recursive chain.
    chained_neighbor = (274.1, 617.8, 456)
    contaminating_outlier = (278.9, 611.1, 455)
    points = seed + boundary_members + [chained_neighbor, contaminating_outlier]

    static_idx, clusters = find_static_point_indices(points)

    assert static_idx == set(range(len(seed) + len(boundary_members)))
    assert len(clusters) == 1
    assert clusters[0]["seed_hits"] == len(seed)
    assert clusters[0]["expanded_hits"] == len(boundary_members)
    assert clusters[0]["hits"] == len(seed) + len(boundary_members)
    assert clusters[0]["expansion_radius_px"] == 4.0
    assert sum(cluster["hits"] for cluster in clusters) == len(static_idx)


def test_sparse_static_below_min_hits_kept():
    sparse = [(300.0, 300.0, i * 200) for i in range(5)]  # long span, only 5 hits
    static_idx, _ = find_static_point_indices(sparse)
    assert static_idx == set()


def test_config_overrides_apply():
    sparse = [(300.0, 300.0, i * 200) for i in range(5)]
    config = StaticObjectFilterConfig(min_hits=5, min_frame_span=300)
    static_idx, _ = find_static_point_indices(sparse, config)
    assert len(static_idx) == 5


def _make_coco(points):
    images = []
    annotations = []
    frames = sorted({frame for _, _, frame in points})
    frame_to_image = {frame: i + 1 for i, frame in enumerate(frames)}
    for frame, image_id in frame_to_image.items():
        images.append({"id": image_id, "width": 1920, "height": 1080, "frame_index": frame})
    for i, (cx, cy, frame) in enumerate(points):
        annotations.append(
            {
                "id": i + 1,
                "image_id": frame_to_image[frame],
                "bbox": [cx - 5.0, cy - 5.0, 10.0, 10.0],
                "score": 0.5,
                "source": "detection",
            }
        )
    return {"info": {}, "images": images, "annotations": annotations, "categories": []}


def test_filter_coco_detections_removes_only_static():
    moving = _moving_points(50)
    static = [(900.0, 700.0, 100 + i * 20) for i in range(30)]  # spans 580 frames
    coco = _make_coco(moving + static)
    filtered, report = filter_coco_detections(coco)
    assert report["input_annotations"] == 80
    assert report["removed_annotations"] == 30
    assert len(filtered["annotations"]) == 50
    kept_centers = {(a["bbox"][0] + 5.0, a["bbox"][1] + 5.0) for a in filtered["annotations"]}
    assert (900.0, 700.0) not in kept_centers
    # input payload untouched
    assert len(coco["annotations"]) == 80


def test_whole_clip_measuring_keeps_a_match_ball_resting_through_a_stoppage():
    """qf1_13m_cam1 (ball V3 round 3): a tracker reports the ball rolling in and resting 400 frames, and
    nothing near the clip's ends. Against its first-to-last report (550 frames) the rest is a dead ball;
    against the whole 1350-frame clip it is not."""
    moving = _moving_points(50, start_frame=550)
    rest = [(900.0, 700.0, f) for f in range(600, 1001, 10)]
    tail = [(1500.0 - 6.0 * i, 300.0, 1050 + i) for i in range(51)]
    coco = _make_coco(moving + rest + tail)
    present = {im["frame_index"] for im in coco["images"]}
    next_id = max(im["id"] for im in coco["images"]) + 1
    for f in range(1350):
        if f not in present:
            coco["images"].append({"id": next_id, "width": 1920, "height": 1080, "frame_index": f})
            next_id += 1
    _, by_reports = filter_coco_detections(coco)
    assert by_reports["removed_annotations"] == len(rest)
    filtered, by_clip = filter_coco_detections(coco, whole_clip=True)
    assert by_clip["removed_annotations"] == 0 and by_clip["whole_clip"]
    assert len(filtered["annotations"]) == len(moving + rest + tail)


def test_cli_writes_filtered_output_and_report(tmp_path):
    static = [(500.0, 400.0, i * 15) for i in range(40)]
    coco = _make_coco(_moving_points(20) + static)
    in_path = tmp_path / "detections_coco_test.json"
    in_path.write_text(json.dumps(coco))
    out_path = tmp_path / "filtered.json"
    report_path = tmp_path / "report.json"

    rc = main(
        [
            "--coco-json",
            str(in_path),
            "--out-json",
            str(out_path),
            "--report-json",
            str(report_path),
        ]
    )
    assert rc == 0
    filtered = json.loads(out_path.read_text())
    assert len(filtered["annotations"]) == 20
    report = json.loads(report_path.read_text())
    assert report["removed_annotations"] == 40
    assert report["static_clusters"][0]["hits"] == 40


def test_confirmed_location_filter_removes_only_matching():
    from product_pipeline.ball_static_object_filter import filter_confirmed_static_locations

    moving = _moving_points(20)
    dead = [(700.0, 300.0, i * 30) for i in range(10)]
    coco = _make_coco(moving + dead)
    filtered, removed = filter_confirmed_static_locations(coco, [(700.0, 300.0)])
    assert removed == 10
    assert len(filtered["annotations"]) == 20


def test_excursion_filter_drops_short_teleports_keeps_track():
    from product_pipeline.ball_static_object_filter import filter_track_excursions

    track_a = [(100.0 + 5 * i, 200.0, i) for i in range(30)]  # frames 0-29
    junk = [(1500.0, 900.0, 30), (1502.0, 901.0, 31)]  # 2-frame teleport
    track_b = [(260.0 + 5 * i, 205.0, 32 + i) for i in range(30)]  # resumes near track_a
    coco = _make_coco(track_a + junk + track_b)
    filtered, removed = filter_track_excursions(coco)
    assert removed == 2
    assert len(filtered["annotations"]) == 60


def _make_product_ball_tracks(points):
    frames = []
    for cx, cy, frame_index in sorted(points, key=lambda point: point[2]):
        frames.append(
            {
                "frame_index": frame_index,
                "camera_id": "left",
                "ball_detected": True,
                "center_px": [cx, cy],
                "raw_center_px": [cx, cy],
                "bbox_xyxy": [cx - 5.0, cy - 5.0, cx + 5.0, cy + 5.0],
                "ball_xy_m": [cx / 100.0, cy / 100.0],
                "score": 0.7,
                "source": "detection",
            }
        )
    return {
        "camera_id": "left",
        "fps": 30.0,
        "total_frames": max((point[2] for point in points), default=-1) + 1,
        "frames": frames,
        "stats": {},
    }


def test_product_ball_tracks_filter_removes_static_and_preserves_raw_evidence():
    moving = _moving_points(50)
    static = [(900.0, 700.0, 100 + i * 20) for i in range(30)]
    raw = _make_product_ball_tracks(moving + static)

    filtered, report = filter_product_ball_tracks(raw)

    assert sum(frame["ball_detected"] for frame in raw["frames"]) == 80
    assert sum(frame["ball_detected"] for frame in filtered["frames"]) == 50
    assert report["removed_static_object_frames"] == 30
    assert report["removed_static_seed_frames"] == 30
    assert report["removed_static_expanded_frames"] == 0
    assert (
        report["removed_static_seed_frames"] + report["removed_static_expanded_frames"]
        == report["removed_static_object_frames"]
    )
    assert report["removed_short_excursion_frames"] == 0
    assert report["confirmed_location_filter_applied"] is False
    assert len(report["static_clusters"]) == 1

    rejected = [frame for frame in filtered["frames"] if frame.get("post_filter_rejection_reason") == "static_object"]
    assert len(rejected) == 30
    assert all(frame["ball_detected"] is False for frame in rejected)
    assert all(frame["source"] == "rejected_static_object" for frame in rejected)
    assert all(frame["post_filter_original_source"] == "detection" for frame in rejected)
    assert all(frame.get("center_px") and frame.get("bbox_xyxy") for frame in rejected)
    assert "post_filter" not in raw


def test_product_ball_tracks_filter_removes_only_short_interior_excursion():
    track_a = [(100.0 + 5 * i, 200.0, i) for i in range(30)]
    junk = [(1500.0, 900.0, 30), (1502.0, 901.0, 31)]
    track_b = [(260.0 + 5 * i, 205.0, 32 + i) for i in range(30)]
    raw = _make_product_ball_tracks(track_a + junk + track_b)

    filtered, report = filter_product_ball_tracks(raw)

    assert report["removed_static_object_frames"] == 0
    assert report["removed_short_excursion_frames"] == 2
    assert report["input_detected_frames"] == 62
    assert report["output_detected_frames"] == 60
    rejected = [frame for frame in filtered["frames"] if frame.get("post_filter_rejection_reason") == "short_excursion"]
    assert [frame["frame_index"] for frame in rejected] == [30, 31]
    assert all(frame["source"] == "rejected_short_excursion" for frame in rejected)
    assert all(frame["ball_xy_m"] for frame in rejected)


def test_top_spot_counts_two_balls_side_by_side_as_one_spot():
    # Two spare balls 10 px apart, the tracker on one or the other for 600 frames in all; a moving ball elsewhere.
    still = [(270.0 + (10.0 if i % 3 == 0 else 0.0), 618.0, i) for i in range(600)]
    spot = top_spot(still + _moving_points(400, start_frame=600))
    assert spot["frames"] == 600 and spot["radius_px"] == 16.0
    assert 270.0 <= spot["center_px"][0] <= 280.0 and spot["center_px"][1] == 618.0
    assert top_spot(_moving_points(400))["frames"] <= 3  # a moving ball piles nowhere
    assert top_spot([]) == {"center_px": None, "frames": 0, "radius_px": 16.0}


def test_product_report_counts_frames_at_the_top_spot_before_any_filter():
    # Stuck on a spare ball for 300 frames, then the real ball: too short a span for the static rule to remove it.
    frames = [{"frame_index": i, "ball_detected": True, "center_px": [270.0, 618.0]} for i in range(300)]
    frames += [{"frame_index": 300 + i, "ball_detected": True, "center_px": [400.0 + 6 * i, 300.0]} for i in range(900)]
    frames += [{"frame_index": 1200 + i, "ball_detected": False} for i in range(300)]
    _, report = filter_product_ball_tracks({"frames": frames})
    assert report["removed_static_object_frames"] == 0
    assert report["track_frames"] == 1500 and report["top_spot"]["frames"] == 300
    assert report["top_spot"]["center_px"] == [270.0, 618.0]
