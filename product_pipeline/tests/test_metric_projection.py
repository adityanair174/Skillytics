from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import (
    build_projection_support_reference,
    classify_projection_support,
    summarize_projection_support,
)


def _calibration_payload():
    return {
        "left_camera": {
            "image_points": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]],
        },
        "right_camera": {
            "image_points": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]],
        },
    }


def test_classify_projection_support_exact_degraded_unsupported() -> None:
    support = build_projection_support_reference(_calibration_payload())

    exact = classify_projection_support((50.0, 40.0), support["left_camera"])
    assert exact["projection_quality"] == "exact"
    assert exact["inside_anchor_hull"] is True

    degraded = classify_projection_support((50.0, 95.0), support["left_camera"])
    assert degraded["projection_quality"] == "degraded"
    assert degraded["inside_anchor_hull"] is False

    unsupported = classify_projection_support((50.0, 220.0), support["left_camera"])
    assert unsupported["projection_quality"] == "unsupported"
    assert unsupported["projection_support_score"] == 0.0


def test_summarize_projection_support_reports_percentages() -> None:
    detections = {
        "left": {
            "frames": [
                {
                    "tracks": [
                        {
                            "class_name": "person",
                            "field_xy_m": [0.0, 4.0],
                            "projection_quality": "unsupported",
                            "inside_anchor_hull": False,
                        },
                        {
                            "class_name": "person",
                            "field_xy_m": [5.0, 4.0],
                            "projection_quality": "exact",
                            "inside_anchor_hull": True,
                        },
                    ]
                }
            ]
        },
        "right": {
            "frames": [
                {
                    "tracks": [
                        {
                            "class_name": "person",
                            "field_xy_m": [10.0, 4.0],
                            "projection_quality": "degraded",
                            "inside_anchor_hull": False,
                        }
                    ]
                }
            ]
        },
    }

    summary = summarize_projection_support(
        detections_by_camera=detections,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
    )

    assert summary["left_outside_hull_pct"] == 50.0
    assert summary["right_outside_hull_pct"] == 100.0
    assert abs(summary["exact_pct"] - 33.333333333333336) < 1e-9
    assert abs(summary["degraded_pct"] - 33.333333333333336) < 1e-9
    assert abs(summary["unsupported_pct"] - 33.333333333333336) < 1e-9
    assert abs(summary["edge_saturated_pct"] - 66.66666666666667) < 1e-9
