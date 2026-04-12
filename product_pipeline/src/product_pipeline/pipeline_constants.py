from __future__ import annotations


PROJECTION_QUALITY_EXACT = "exact"
PROJECTION_QUALITY_DEGRADED = "degraded"
PROJECTION_QUALITY_UNSUPPORTED = "unsupported"

FUSION_DECISION_UNSUPPORTED = "unsupported"
FUSION_DECISION_FUSED_AGREE = "fused_agree"
FUSION_DECISION_BEST_BY_WEIGHT = "best_by_weight"
FUSION_DECISION_LEFT_ONLY = "left_only"
FUSION_DECISION_RIGHT_ONLY = "right_only"
FUSION_DECISION_LEFT_DEGRADED = "left_degraded"
FUSION_DECISION_RIGHT_DEGRADED = "right_degraded"

FIELD_MAP_FUSION_MODE_DUAL_CAMERA_CONFIDENCE_WEIGHTED = "dual_camera_confidence_weighted"
FIELD_MAP_FUSION_MODE_SINGLE_CAMERA_FILTERED = "single_camera_filtered"


def camera_only_fusion_decision(camera_id: str) -> str:
    return f"{camera_id}_only"


def camera_degraded_fusion_decision(camera_id: str) -> str:
    return f"{camera_id}_degraded"
