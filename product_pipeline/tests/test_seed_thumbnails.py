from pathlib import Path

from product_pipeline.seed_thumbnails import _load_global_track_map
from product_pipeline.team_detection import _build_global_to_local_maps


def test_csv_loader_preserves_reid_member_track_ids(tmp_path: Path) -> None:
    path = tmp_path / "global_track_map.csv"
    path.write_text(
        "global_player_id,left_track_id,right_track_id,"
        "left_member_track_ids,right_member_track_ids\n"
        "7,10,20,10|11|12,20|21\n",
        encoding="utf-8",
    )

    rows = _load_global_track_map(path)
    left, right = _build_global_to_local_maps(rows)

    assert rows[0]["left_member_track_ids"] == "10|11|12"
    assert rows[0]["right_member_track_ids"] == "20|21"
    assert left == {7: [10, 11, 12]}
    assert right == {7: [20, 21]}
