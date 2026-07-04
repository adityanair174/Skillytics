import json

from product_pipeline.ball_static_object_filter import (
    StaticObjectFilterConfig,
    filter_coco_detections,
    find_static_point_indices,
    main,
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


def test_cli_writes_filtered_output_and_report(tmp_path):
    static = [(500.0, 400.0, i * 15) for i in range(40)]
    coco = _make_coco(_moving_points(20) + static)
    in_path = tmp_path / "detections_coco_test.json"
    in_path.write_text(json.dumps(coco))
    out_path = tmp_path / "filtered.json"
    report_path = tmp_path / "report.json"

    rc = main(
        [
            "--coco-json", str(in_path),
            "--out-json", str(out_path),
            "--report-json", str(report_path),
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
    track_a = [(100.0 + 5 * i, 200.0, i) for i in range(30)]            # frames 0-29
    junk = [(1500.0, 900.0, 30), (1502.0, 901.0, 31)]                    # 2-frame teleport
    track_b = [(260.0 + 5 * i, 205.0, 32 + i) for i in range(30)]        # resumes near track_a
    coco = _make_coco(track_a + junk + track_b)
    filtered, removed = filter_track_excursions(coco)
    assert removed == 2
    assert len(filtered["annotations"]) == 60
