from pathlib import Path

from product_pipeline.detect_track import VideoDetectorTracker


def test_resolve_local_pretrain_weights_finds_repo_root_large_checkpoint() -> None:
    path = VideoDetectorTracker._resolve_local_pretrain_weights("rfdetr-large")
    assert path is not None
    assert path.name == "rf-detr-large-2026.pth"
    assert path.exists()


def test_resolve_local_pretrain_weights_returns_none_for_missing_model() -> None:
    path = VideoDetectorTracker._resolve_local_pretrain_weights("rfdetr-does-not-exist")
    assert path is None
