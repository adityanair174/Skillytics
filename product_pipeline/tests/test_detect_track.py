import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.detect_track import VideoDetectorTracker


def test_resolve_local_pretrain_weights_finds_models_dir_large_checkpoint(
    tmp_path: Path,
) -> None:
    # Hermetic: the resolver must not depend on which checkout carries the
    # real (untracked) weight files, so the models dir is a fixture.
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    weight = models_dir / "rf-detr-large-2026.pth"
    weight.write_bytes(b"stub")

    path = VideoDetectorTracker._resolve_local_pretrain_weights(
        "rfdetr-large", repo_root=tmp_path
    )
    assert path == weight
    assert path.exists()
    assert path.parent.name == "models"


def test_resolve_local_pretrain_weights_prefers_dated_name(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "rf-detr-large.pth").write_bytes(b"old")
    dated = models_dir / "rf-detr-large-2026.pth"
    dated.write_bytes(b"new")

    path = VideoDetectorTracker._resolve_local_pretrain_weights(
        "rfdetr-large", repo_root=tmp_path
    )
    assert path == dated


def test_resolve_local_pretrain_weights_falls_back_to_repo_root(tmp_path: Path) -> None:
    weight = tmp_path / "rf-detr-base.pth"
    weight.write_bytes(b"stub")

    path = VideoDetectorTracker._resolve_local_pretrain_weights(
        "rfdetr-base", repo_root=tmp_path
    )
    assert path == weight


def test_resolve_local_pretrain_weights_returns_none_for_missing_model(
    tmp_path: Path,
) -> None:
    path = VideoDetectorTracker._resolve_local_pretrain_weights(
        "rfdetr-does-not-exist", repo_root=tmp_path
    )
    assert path is None
