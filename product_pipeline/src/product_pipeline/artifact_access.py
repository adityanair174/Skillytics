from __future__ import annotations

from typing import Literal

ARTIFACT_ACCESS_POLICY_VERSION = "artifact_access/1.0.0"
ARTIFACT_ACCESS_DEFAULT_SCOPE = "operator_only"

ArtifactAudience = Literal["customer", "operator"]
SUPPORTED_ARTIFACT_AUDIENCES = frozenset(("customer", "operator"))

# Customer-visible artifacts must be explicitly named here and must also be
# allowed by the run manifest. A tuple keeps the contract immutable at runtime.
CUSTOMER_SAFE_ARTIFACTS = (("post_game_report_json", "post_game_report.json"),)
CUSTOMER_SAFE_OUTPUT_KEYS = tuple(artifact_key for artifact_key, _ in CUSTOMER_SAFE_ARTIFACTS)
