import pytest
from product_pipeline.research.sweep_ball_track_v2 import build_leaderboard, resolve_preset_names


def test_resolve_preset_names_defaults_to_all_presets():
    assert resolve_preset_names([]) == [
        "baseline",
        "continuity",
        "hybrid_fallback",
        "hybrid_moderate",
        "hybrid_moderate_finer_tiling_4k",
        "hybrid_moderate_finer_tiling_4x8",
        "wider_search",
        "aggressive_reacquire",
    ]


def test_resolve_preset_names_accepts_csv_and_deduplicates():
    assert resolve_preset_names(["baseline,continuity", "continuity", "wider_search"]) == [
        "baseline",
        "continuity",
        "wider_search",
    ]


def test_resolve_preset_names_rejects_unknown_preset():
    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_preset_names(["not_real"])


def test_build_leaderboard_prefers_higher_coverage_then_lower_gap():
    leaderboard = build_leaderboard(
        {
            "baseline": {
                "summary": {
                    "frame_metrics": {"coverage_ratio": 0.60},
                    "gap_metrics": {"longest_no_ball_gap_frames": 25},
                    "track_metrics": {"longest_track_frames": 50},
                    "manager_stats": {"track_resets": 6, "reacquire_successes": 3},
                }
            },
            "continuity": {
                "summary": {
                    "frame_metrics": {"coverage_ratio": 0.60},
                    "gap_metrics": {"longest_no_ball_gap_frames": 18},
                    "track_metrics": {"longest_track_frames": 48},
                    "manager_stats": {"track_resets": 8, "reacquire_successes": 5},
                }
            },
            "wider_search": {
                "summary": {
                    "frame_metrics": {"coverage_ratio": 0.72},
                    "gap_metrics": {"longest_no_ball_gap_frames": 22},
                    "track_metrics": {"longest_track_frames": 44},
                    "manager_stats": {"track_resets": 9, "reacquire_successes": 6},
                }
            },
        }
    )

    assert [row["preset"] for row in leaderboard] == [
        "wider_search",
        "continuity",
        "baseline",
    ]
