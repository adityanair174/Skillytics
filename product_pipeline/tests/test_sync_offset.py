from product_pipeline.associate_global import build_alignment_plan


def test_alignment_zero_offset() -> None:
    plan = build_alignment_plan(100, 90, 0)
    assert plan.left_start_frame == 0
    assert plan.right_start_frame == 0
    assert plan.aligned_frames == 90


def test_alignment_positive_offset() -> None:
    plan = build_alignment_plan(100, 90, 5)
    assert plan.left_start_frame == 0
    assert plan.right_start_frame == 5
    assert plan.aligned_frames == 85


def test_alignment_negative_offset() -> None:
    plan = build_alignment_plan(100, 90, -7)
    assert plan.left_start_frame == 7
    assert plan.right_start_frame == 0
    assert plan.aligned_frames == 90 - 0
