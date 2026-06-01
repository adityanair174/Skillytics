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

FIELD_MAP_TRUST_STATE_FUSED_AGREE = "fused_agree"
FIELD_MAP_TRUST_STATE_SINGLE_CAMERA_EXACT = "single_camera_exact"
FIELD_MAP_TRUST_STATE_BEST_BY_WEIGHT_DISAGREEMENT = "best_by_weight_disagreement"
FIELD_MAP_TRUST_STATE_DEGRADED = "degraded"
FIELD_MAP_TRUST_STATE_UNSUPPORTED = "unsupported"

FIELD_MAP_POLISHED_TRUST_STATES = (
    FIELD_MAP_TRUST_STATE_FUSED_AGREE,
    FIELD_MAP_TRUST_STATE_SINGLE_CAMERA_EXACT,
)
FIELD_MAP_DEBUG_TRUST_STATES = (
    FIELD_MAP_TRUST_STATE_FUSED_AGREE,
    FIELD_MAP_TRUST_STATE_SINGLE_CAMERA_EXACT,
    FIELD_MAP_TRUST_STATE_BEST_BY_WEIGHT_DISAGREEMENT,
    FIELD_MAP_TRUST_STATE_DEGRADED,
)


def camera_only_fusion_decision(camera_id: str) -> str:
    return f"{camera_id}_only"


def camera_degraded_fusion_decision(camera_id: str) -> str:
    return f"{camera_id}_degraded"


def classify_field_map_trust_state(projection_quality: str | None, fusion_decision: str | None) -> str:
    quality = str(projection_quality or PROJECTION_QUALITY_EXACT)
    decision = str(fusion_decision or FUSION_DECISION_UNSUPPORTED)
    if quality == PROJECTION_QUALITY_DEGRADED:
        return FIELD_MAP_TRUST_STATE_DEGRADED
    if decision == FUSION_DECISION_FUSED_AGREE:
        return FIELD_MAP_TRUST_STATE_FUSED_AGREE
    if decision == FUSION_DECISION_BEST_BY_WEIGHT:
        return FIELD_MAP_TRUST_STATE_BEST_BY_WEIGHT_DISAGREEMENT
    if decision.endswith("_only"):
        return FIELD_MAP_TRUST_STATE_SINGLE_CAMERA_EXACT
    return FIELD_MAP_TRUST_STATE_UNSUPPORTED
