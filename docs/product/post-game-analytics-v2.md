---
title: Post-Game Analytics V2
page_type: product-spec
status: proposed
contract_version: 2.0.0
gate_policy_version: 1.0.0
insight_policy_version: 1.0.0
updated: 2026-08-02
---

# Post-Game Analytics V2

## Decision Summary

Post-Game Analytics V2 turns a completed Skillytics run into a useful, honest match report. It must help players and coaches answer three questions:

1. What happened in this game?
2. What pattern is worth reviewing?
3. What is one concrete thing we can try next time?

Every customer-facing metric and insight must be classified as `publish`, `directional`, or `suppressed`. A visually attractive chart is not evidence that its underlying number is reliable. The report must preserve that distinction all the way from the run manifest to the UI.

The current Game 4 visual package is a strong prototype and QA surface. It is not yet a publishable customer report: spatial outputs are directional, identity continuity fails the production gate, roster names are absent, and the possession/pass evidence is too incomplete for customer claims.

## Objective

Define the implementation contract, quality gates, information hierarchy, and insight rules for a pilot-quality post-game experience for amateur 5/6/7-a-side football.

Success means that:

- useful evidence reaches the player quickly;
- weak evidence is visibly qualified or withheld;
- the report produces specific, reviewable improvement actions rather than generic coaching copy;
- every displayed claim can be traced to source artifacts and gate evidence;
- future runs produce the same contract automatically and deterministically.

## Scope

V2 covers:

- match-level quality and trust state;
- all-player, team, and player heatmaps;
- distance, average speed, peak speed, and speed-zone splits;
- touches, possession, passes, pass accuracy, pass maps, and passing networks;
- match-local identity and roster eligibility;
- structured performance insights and improvement actions;
- customer, coach, and operator presentation rules;
- privacy, safety, retention, and audit requirements;
- the JSON artifact that a mobile or web application consumes.

## Non-Goals

V2 does not claim or implement:

- xG, shot quality, shot maps, PPDA, xT, defensive actions, or tactical event labels without separately validated event detectors;
- persistent biometric re-identification across matches;
- medical, injury, fatigue, recovery, or fitness-readiness advice;
- automated player selection, scouting, contracts, discipline, or public ranking;
- full-game extrapolation from short clips;
- a replacement for video review;
- detector, tracker, calibration, or ball-model improvements themselves;
- final production visual design, mobile integration, or hosted frontend implementation.

## Audiences and Jobs To Be Done

| Audience | Primary job | Required outcome |
|---|---|---|
| Player | Understand personal movement and involvement | A short personal card, two evidence-backed patterns, and one action for the next game |
| Captain or coach | Understand team shape and shared patterns | A team summary, comparisons among eligible players, video-review prompts, and team actions |
| Match organizer | Deliver a credible post-match product | A report that is understandable, shareable, and never exposes internal IDs or false precision |
| Skillytics operator | Decide whether a run can be published | Explicit gate results, suppression reasons, roster exceptions, and source links |
| Support or ML engineer | Reproduce and debug a claim | Versioned thresholds, metric provenance, source artifacts, and deterministic reason codes |

## Experience Hierarchy

The application must render the report in this order.

### 1. Match story and trust banner

Show match label, date, duration, teams, processing completion, and a one-line trust state. The trust state is derived from the metric statuses, not from a single bundle-wide boolean.

- `publish`: “Verified match report”
- a mix containing `directional`: “Estimated patterns — some metrics are directional”
- no publishable or directional metrics: “Report needs review”

Do not show calibration, RMSE, track IDs, or model terminology in the default customer view.

### 2. Three useful headlines

Show at most three items, selected in this order:

1. a publishable team or player observation;
2. a publishable comparison with a valid baseline;
3. a directional pattern clearly labeled “Pattern to review.”

Never fill this space with a suppressed metric, an unqualified zero, or generic generated prose.

### 3. Team view

Show team heatmaps, possession, passing, and team-shape content only when their individual gates permit it. If team analytics are suppressed, replace the section with a short explanation for the operator; do not show it to customers as an empty chart.

### 4. Player view

Show roster names and shirt numbers, not `global_player_id`. Each eligible card may contain movement map, minutes observed, distance, work-rate zones, involvement, and one action. Goalkeepers use a separate comparison group and presentation. Non-players never enter player cards or leaderboards.

### 5. Improvement plan

Present no more than three actions per player and three per team. Each action must be linked to an observation, evidence, and a video-review window or measurable next-match target.

### 6. Methods and limitations

Expose metric status, coverage, reason codes, and source provenance in an expandable section. Operators get the complete gate audit; customers get plain-language limitations.

## Versioned Output Contract

The pipeline must write:

`<output_dir>/post_game_analytics_v2.json`

The artifact is additive. Existing `player_metrics.json`, `game_analytics.json`, `team_identification.json`, `run_manifest.json`, and `analytics_visuals/` remain source artifacts until V2 is promoted.

### Current implementation bridge

The current canonical runtime writes `post_game_report.json` under
`post_game_report/0.4.0` and records `run_manifest.artifact_access` under
`artifact_access/1.0.0` while this V2 contract remains proposed.

- `analytics_visuals/` is raw operator/debug evidence even when its files look
  customer-ready. Its manifest explicitly sets `customer_publishable: false`.
- `post_game_report.report_scope` is the only authority that may authorize a
  customer artifact. File existence and `run_manifest.outputs` never do so.
- The default customer API catalog fails closed for missing, legacy, or denied
  access policies. Operators request `artifact_audience=operator` explicitly
  when they need the complete raw bundle.
- Even a future shareable run initially allowlists only the curated report
  JSON. Raw metre-derived tables, heatmaps, leaderboards, timelines, and debug
  videos remain excluded until a separately reviewed customer export exists.

### Version rules

- `schema_version` uses semantic versioning and starts at `post_game_analytics/2.0.0`.
- `gate_policy_version` changes whenever a threshold, formula, or suppression dependency changes.
- `insight_policy_version` changes whenever insight selection or wording eligibility changes.
- Removing or renaming a required field requires a schema major version.
- Adding an optional field requires a schema minor version.
- Fixing implementation without changing meaning requires a patch version.
- A report stores the exact versions used; regeneration never silently applies new gates to an old artifact.

### Top-level shape

```json
{
  "schema_version": "post_game_analytics/2.0.0",
  "gate_policy_version": "post_game_analytics_gates/1.0.0",
  "insight_policy_version": "post_game_insights/1.0.0",
  "run_id": "game4_prokick_90s_production_v3",
  "generated_at_utc": "2026-07-18T00:00:00Z",
  "source_run_manifest": "output/<run>/run_manifest.json",
  "match": {
    "duration_s": 90.0,
    "fps": 30.0,
    "field_length_m": 37.25,
    "field_width_m": 27.75,
    "is_partial_match": true
  },
  "quality": {
    "run_integrity": "publish",
    "spatial": "directional",
    "identity": "suppressed",
    "team_labels": "directional",
    "ball": "directional",
    "events": "suppressed",
    "reason_codes": []
  },
  "roster": [],
  "metrics": [],
  "insights": [],
  "provenance": {
    "source_artifacts": [],
    "thresholds": {}
  }
}
```

### Metric envelope

Every metric instance must use the same envelope:

```json
{
  "metric_id": "player.distance_m",
  "scope": "player",
  "subject_id": "roster:player-7",
  "status": "directional",
  "value": 100.0,
  "unit": "m",
  "display_value": "about 100 m",
  "sample": {
    "valid_frames": 2186,
    "eligible_seconds": 72.9,
    "coverage_ratio": 1.0
  },
  "gate": {
    "policy_id": "movement.distance.v1",
    "passed": ["calibration", "minimum_samples"],
    "failed": ["bundle_spatial_publish"],
    "reason_codes": ["SPATIAL_DIRECTIONAL_ONLY"]
  },
  "confidence": {
    "level": "medium",
    "score": 0.68
  },
  "source_refs": [
    "player_metrics.json#global_player_id=7",
    "run_manifest.json#distance_quality"
  ]
}
```

`display_value` is generated deterministically from status and unit. It is not free-form model output.

## Status Semantics

### `publish`

The metric passed every publish threshold and has all required gate evidence.

- May appear as a number, chart, comparison, ranking, or insight input.
- Must use the display precision defined in this spec.
- May be shared outside the operator view.
- Still carries provenance and limitations.

### `directional`

The metric passed the minimum useful threshold but not the publish threshold.

- Must show “Estimated” or “Pattern to review.”
- Must use rounded values, ranges, or qualitative comparison.
- Must not create a precise leaderboard, winner/loser claim, record, or publishable player comparison.
- May support only a directional insight.
- May be customer-visible only when the subject has a confirmed roster mapping; otherwise it is operator-only.

### `suppressed`

The metric failed a minimum threshold, has a suppressed dependency, or lacks required minimum evidence.

- Must not appear in the customer response payload or UI.
- Must remain in the operator audit with reason codes and raw-source references.
- Must not be represented as zero, `N/A`, an empty chart, or generated prose.
- Must not feed any downstream metric or insight.

### Status propagation

- A derived metric cannot have a stronger status than its weakest required dependency.
- A player metric cannot have a stronger status than that player’s identity/roster eligibility.
- A team metric cannot have a stronger status than team-label quality.
- A ball event metric cannot have a stronger status than ball and spatial quality.
- Missing publish-only evidence blocks `publish`.
- Missing minimum evidence yields `suppressed`; it does not default to `directional`.

## Quality Primitives and Formulas

Implementations must calculate and persist these fields before evaluating metrics.

| Primitive | Formula |
|---|---|
| `match_frames` | `alignment.aligned_frames` |
| `match_duration_s` | `match_frames / fps` |
| `ball_coverage_ratio` | fused frames with a measured ball / `match_frames` |
| `trusted_position_coverage_ratio(subject)` | trusted exact player frames / frames in the subject’s active interval |
| `presence_ratio(subject)` | rendered subject frames / frames in the subject’s active interval |
| `longest_gap_s(subject)` | longest missing interval inside the active interval / `fps` |
| `fusion_disagreement_ratio` | disagreement observations / total fused player observations |
| `projection_clamp_ratio` | clamped player projections / player projection observations |
| `distance_clamp_ratio(subject)` | speed-clamped steps / candidate movement steps |
| `interpolated_step_ratio(subject)` | interpolated movement steps / accepted movement steps |
| `labeled_touch_ratio` | touches whose player maps to `team_a` or `team_b` / all touches |
| `confirmed_possession_coverage_ratio` | confirmed competitive-team possession frames / `match_frames` |
| `unknown_pass_ratio` | accepted passes with an unknown endpoint team / accepted passes |
| `pass_rejection_ratio` | rejected candidates / (`accepted passes + rejected candidates`) |

An active interval begins at a player’s first trusted observation and ends at the last trusted observation. Time before entry and after exit is not counted as a tracking gap.

## Shared Quality Gates

### Run integrity

`publish` requires all of the following:

- `aligned_frames > 0`;
- `15 <= fps <= 120`;
- field length and width are positive;
- source artifacts parse successfully;
- calibration and runtime coordinate spaces match;
- both runtime image sizes match the declared calibration image sizes;
- the run is not marked failed or incomplete.

Failure of any item suppresses all spatial, movement, ball-position, and event metrics.

### Spatial bundle gate

| Evidence | `publish` | `directional` | Otherwise |
|---|---:|---:|---|
| Calibration gate | passed | passed | suppressed |
| RMSE, each camera | `<= 0.50 m` | `<= 0.50 m` | suppressed |
| Mean trusted render fraction | `>= 0.85` | `>= 0.50` | suppressed |
| Unsupported projection rate | `<= 5%` | `< 25%` | suppressed |
| Degraded projection rate | `<= 10%` | `< 50%` | suppressed |
| Projection clamp rate | `<= 5%` | `< 25%` | suppressed |
| Fusion disagreement ratio | `< 1%` | `< 5%` | suppressed |
| Coordinate/image-size mismatch | none | none | suppressed |

Any explicit calibration-space mismatch is an immediate suppression regardless of the numeric RMSE.

### Player identity gate

| Evidence | `publish` | `directional` | Otherwise |
|---|---:|---:|---|
| Observed coverage (share of analyzed period) | `>= 70%` | `>= 40%` | suppressed |
| Presence ratio | `>= 0.90` | `>= 0.60` | suppressed |
| Longest internal gap | `<= 1.0 s` | `<= 10.0 s` | suppressed |
| Teleports `>= 8 m` in one accepted step | `0` | `0` | suppressed |
| Unresolved duplicate identity | `0` | `0` | suppressed |
| Roster mapping | confirmed/operator-mapped | confirmed/operator-mapped | customer-suppressed |

An unmapped but otherwise directional track may appear only in the operator preview under its match-local ID.

Coverage gates are percentages of the analyzed period, never absolute seconds: a
31-second fragment must not qualify in a 60-minute match. The implemented policy
(`post_game_report_gates/0.3.0`) applies per-player, per-metric coverage gates —
heatmap `>= 40%`, distance and speed zones `>= 70%`, work rate and effort counts
`>= 60%`, sustained top speed `>= 40%` plus `>= 5 s` of fully-observed window
time — and withholds any value that hit a report cap (the cap event is recorded
in the player's quality block instead of displaying the capped number).

The implemented contract separates two concepts this spec previously conflated
under `publish`:

- **Metric status** (`available` / `directional` / `withheld`): statistical
  trust in one number. Withheld metrics carry machine-readable `reason_codes`
  for operators plus a plain-language `user_message` for players.
- **Report visibility** (`report_scope.visibility`:
  `operator_preview` -> `player_private` -> `shareable`): whether the report as
  a whole may leave the operator surface. A metric can be `available` while the
  report stays `operator_preview` because roster identity is unconfirmed.

Where this spec's gate tables say `publish`, read the implemented status
`available`; `suppressed` maps to `withheld`. Maximum acceleration and
deceleration magnitudes are never user-facing — only sustained effort counts,
each carrying its observation basis (observed time and per-10-minute rate).

### Team-label gate

| Evidence | `publish` | `directional` | Otherwise |
|---|---:|---:|---|
| Team-identification status | `ok` | `ok` | suppressed |
| Outfield seeds | `>= 2/team` | `>= 1/team` | suppressed |
| Balanced holdout | `>= 1/team` | optional | n/a |
| Holdout accuracy | `>= 0.90` | `>= 0.80` when present | suppressed |
| Low-confidence assignments / eligible players | `<= 10%` | `<= 25%` | suppressed |
| Inferred assignment margin | `>= 0.15` | `>= 0.08` | subject suppressed |
| Labeled competitive teams | exactly 2 | exactly 2 | suppressed |

Seed labels still require operator roster confirmation before named customer publication. Goalkeepers and non-players never train team prototypes or enter outfield comparisons.

### Ball gate

| Evidence | `publish` | `directional` | Otherwise |
|---|---:|---:|---|
| Ball coverage ratio | `>= 0.75` | `>= 0.50` | suppressed |
| Longest missing ball gap | `<= 2.0 s` | `<= 10.0 s` | suppressed |
| Implausible accepted ball steps | `<= 1%` | `<= 5%` | suppressed |
| Spatial bundle | publish | directional or publish | suppressed |

Predicted-only frames do not count as measured ball coverage. If gap and step evidence are absent, ball quality cannot be `publish`.

## Exact Per-Metric Gates

The following thresholds are normative. “Base” means all listed shared dependencies must pass at the same status or better.

### Spatial and movement metrics

| Metric | `publish` requirements | `directional` requirements | Display rule |
|---|---|---|---|
| All-player heatmap | Spatial `publish`; `>= 5,000` trusted points | Spatial `directional`; `>= 1,000` trusted points | Publish as density; directional label required |
| Team heatmap | Spatial and team labels `publish`; `>= 3` eligible players/team; `>= 2,000` trusted points/team | Both bases directional; `>= 2` players/team; `>= 500` points/team | Never compare raw peak values across unequal sample counts; normalize by eligible player-minute |
| Player heatmap | Spatial and identity `publish`; `>= 300` trusted points; trusted coverage `>= 0.85` | Both bases directional; `>= 150` points; coverage `>= 0.50` | Publish density per observed minute; directional map says “Estimated movement areas” |
| Distance | Spatial and identity `publish`; `>= 300` accepted steps; trusted coverage `>= 0.90`; longest gap `<= 1 s`; distance-clamp ratio `<= 0.5%`; interpolated-step ratio `<= 10%` | Bases directional; `>= 150` steps; coverage `>= 0.60`; gap `<= 10 s`; clamp ratio `<= 2%`; interpolation `<= 25%` | Publish nearest `10 m` when `>=1 km`, otherwise nearest `1 m`; directional nearest `10 m`; never extrapolate |
| Average moving speed | Distance at same status; `>= 30 s` valid moving time for publish | Distance directional; `>= 15 s` valid moving time | Publish `0.1 m/s`; directional `0.5 m/s`; denominator is valid moving time, not match duration |
| Peak speed | Use 95th percentile of 1-second rolling speed windows; distance publish; `>= 10` valid windows; cap-saturated windows `= 0`; clamp ratio `<= 0.5%` | Distance directional; `>= 5` windows; cap-saturated windows `<= 2%`; clamp ratio `<= 2%` | Publish `0.1 m/s`; directional `0.5 m/s`; raw single-frame `max_speed_mps` is always suppressed |
| Speed-zone split | Distance at same status; zone thresholds stored; zone sum reconciles to distance within `1%` | Distance directional; reconciliation within `5%` | Zones: walk `<2`, jog `2-<4`, run `4-<6`, sprint `>=6 m/s`; show percentage and distance |
| Distance leaderboard | Every included player distance is publish; `>= 3` eligible players in the same role group; observed-minute spread between players `<= 20%` | Not permitted | Separate goalkeeper/outfield groups; ties within display precision share rank |

If per-player clamp/interpolation counters are not exported, distance, average speed, peak speed, and speed zones cannot be `publish`.

### Ball, possession, touch, and pass metrics

| Metric | `publish` requirements | `directional` requirements | Display rule |
|---|---|---|---|
| Player touches | Ball, spatial, and identity publish; confirmed possession coverage `>= 0.40`; touch-audit precision `>= 0.85`; player has `>= 3` touches | Bases directional; ball coverage `>= 0.50`; player has `>= 1` touch | Integer count; a directional count cannot be ranked |
| Touch sequence | Same as player touches; `>= 20` match touches | Directional touch gate; `>= 10` touches | Every event links to a review frame range |
| Team possession | Ball, spatial, and team labels publish; labeled-touch ratio `>= 0.85`; confirmed possession coverage `>= 0.40`; `>= 20` touches; both teams present | Bases directional; labeled-touch ratio `>= 0.60`; confirmed coverage `>= 0.20`; `>= 10` touches | Publish whole percent; directional only as “more/even/less,” never a precise percentage |
| Player possession | Team possession at same status; identity at same status; player has `>= 3` confirmed possession segments for publish | Team possession directional; player has `>= 1` segment | Share denominator is confirmed competitive-team possession, shown explicitly |
| Pass event/map | Ball, spatial, team labels, and team possession publish; `>= 10` accepted passes; unknown-pass ratio `<= 0.15`; pass-rejection ratio `<= 0.20` | Bases directional; `>= 5` accepted; unknown ratio `<= 0.40`; rejection ratio `<= 0.40` | Directional arrows are review candidates, not completed-pass claims |
| Player pass accuracy | Pass event publish; player has `>= 5` attempts | Pass event directional; player has `>= 3` attempts | Below sample minimum show attempts/completions only; no percentage |
| Team passing network | Pass event publish; `>= 20` accepted team-labeled passes; `>= 3` eligible nodes/team; every displayed edge has `>= 2` passes | Pass event directional; `>= 10` team-labeled passes; `>= 3` nodes total | Normalize node position by trusted touches; never mix unknown-team events |
| Turnovers | Pass event publish; `>= 5` team changes; event audit precision `>= 0.85` | Not customer-visible as directional | Do not infer blame from a turnover without a validated event window |

`touch_audit_precision` and `event_audit_precision` come from a reproducible labeled audit pack, not operator intuition. Until those fields exist, the affected metric can be directional at best.

## Identity and Roster Eligibility

### Required roster record

```json
{
  "roster_player_id": "player-7",
  "display_name": "A. Player",
  "shirt_number": "7",
  "role_group": "outfield",
  "team_id": "team_b",
  "global_player_ids": [7],
  "mapping_status": "operator_confirmed",
  "consent_status": "granted"
}
```

Rules:

- `global_player_id` is match-local and must never be treated as a persistent person identifier.
- A named customer card requires `operator_confirmed` or `player_confirmed` mapping.
- One match-local identity may map to at most one roster player.
- Multiple fragments may map to one roster player only after duplicate resolution proves they do not overlap implausibly; the mapping and merge evidence must be recorded.
- An unresolved duplicate, team conflict, or simultaneous appearance suppresses the player card.
- `non_player` is always excluded.
- Goalkeepers use a goalkeeper role group; they are not compared with outfield distance or speed leaders.
- A substitute’s active interval is used for coverage. The report must not penalize time before entry or after exit.
- Players observed for `<15 s` are suppressed, even if a raw metric exists.
- Unassigned or margin `<0.08` identities are excluded from team metrics.
- Consent withdrawal removes the named mapping and shareable player card without deleting the run audit required for system integrity.

## Insight Contract

Every insight must follow observation → why → evidence → action → confidence.

```json
{
  "insight_id": "insight:player-7:wide-right-occupation",
  "subject_id": "roster:player-7",
  "status": "directional",
  "category": "positioning",
  "observation": {
    "text": "Your estimated movement was concentrated on the right side.",
    "metric_refs": ["metric:player-7:heatmap"]
  },
  "why_it_matters": {
    "text": "Staying in one lane can make your next option easier for opponents to anticipate."
  },
  "evidence": [
    {
      "metric_ref": "metric:player-7:heatmap",
      "comparison": "right-channel share versus own central-channel share",
      "frame_ranges": [[630, 780], [1510, 1660]]
    }
  ],
  "action": {
    "title": "Add one inside movement after releasing the ball",
    "steps": [
      "Review the two linked clips.",
      "In the next game, make one inside supporting run after three wide receptions.",
      "Check whether a central passing option appears."
    ],
    "next_match_measure": "inside_support_runs_reviewed"
  },
  "confidence": {
    "level": "medium",
    "score": 0.68,
    "basis": ["directional heatmap", "two review windows"],
    "limitations": ["tracking coverage below publish threshold"]
  }
}
```

### Insight eligibility rules

- An insight is suppressed if any cited metric is suppressed.
- A `publish` insight requires either two publish metrics or one publish metric plus a validated video event.
- A `directional` insight must use “estimated,” “appears,” or “review” language and cannot assert causality.
- A comparison requires one of:
  - at least `3` eligible same-role teammates;
  - at least `3` prior publishable matches for the same player and format;
  - a documented format-specific coaching threshold.
- A numerical difference must be at least `15%` and greater than display rounding before it can trigger an insight.
- A spatial behavior must occur in at least `20%` of the player’s trusted active frames or in at least `2` separate review windows.
- No more than one insight may be generated from the same primary metric.
- Actions must be observable in the next match; generic advice such as “work harder” is prohibited.
- Insights may describe behavior, not character, intent, effort, or worth.
- The system must never infer injury risk, fatigue, mental state, or medical condition.

Confidence scores are deterministic. Start at `1.0`, cap at the status maximum (`1.0` publish, `0.79` directional), and subtract recorded penalties from the gate policy. Do not ask a language model to invent confidence.

## Current Game 4 Disposition

Source: `output/game4_prokick_90s_production_v3` after its latest reseed/regeneration.

### Evidence snapshot

| Evidence | Current value | V2 consequence |
|---|---:|---|
| Aligned duration | `2700` frames / `90 s` | Partial-match label required; no full-match extrapolation |
| Calibration RMSE | left `0.000081 m`, right `0.000132 m` | Numeric hard gate passes |
| Calibration warning | `limited_length_coverage` | Keep limitation; spatial publish still blocked by downstream gates |
| Mean trusted render fraction | `0.6256` | Spatial is directional, below `0.85` publish threshold |
| Degraded projections | `32.4394%` | Spatial is directional, above `10%` publish threshold |
| Unsupported projections | `10.6193%` | Directional range, above `5%` publish threshold |
| Fusion disagreement | `502 / 37456 = 1.34%` | Directional range, above `<1%` publish threshold |
| Identity mean/worst presence | `0.8568 / 0.2957` | Bundle identity gate fails |
| Longest identity gap | `1124` frames = `37.47 s` | Bundle and affected players suppressed |
| Teleports | `0` | Teleport gate passes |
| Roster mapping | absent | Named customer player cards suppressed |
| Team identification | `ok`, holdout accuracy `1.0` | Directional only: balanced holdout evidence is not recorded and warning flags remain |
| Ball coverage | `2232 / 2700 = 82.67%` | Coverage passes publish threshold, but gap/step evidence is absent, so ball is directional at best |
| Touches/labeled touches | `29 / 14` (`48.28%` labeled) | Team possession suppressed; below `60%` directional threshold |
| Confirmed team possession | `224 / 2700 = 8.30%` | Team possession suppressed; below `20%` directional threshold |
| Accepted/unknown passes | `17 / 15` (`88.24%` unknown) | Pass map, accuracy, and network suppressed |
| Rejected pass candidates | `11 / 28 = 39.29%` | Only just within directional rejection limit, but other pass gates fail |
| Raw max-speed cap | six leaderboard values at `11.0 m/s` | Raw max-speed leaderboard suppressed |

### Allowed Game 4 presentation

| Surface | Disposition |
|---|---|
| Match metadata and 90-second duration | `publish` |
| All-player heatmap | `directional`, labeled estimated |
| Team heatmaps | `directional` operator preview; customer visibility requires confirmed roster/team review |
| Player heatmaps | Directional operator preview only for identities passing individual minimum gates; named customer cards suppressed until roster mapping |
| Distance and speed-zone values | Directional operator preview for individually eligible tracks; no leaderboard |
| Raw max-speed leaderboard | `suppressed` |
| Player touches/touch sequence | Directional review candidates only; no ranking |
| Team possession percentage | `suppressed` |
| Player possession percentage | `suppressed` |
| Pass map, pass accuracy, turnovers, passing network | `suppressed` |
| Improvement insights | Only directional video-review prompts; no definitive player/team improvement claim |

The existing `analytics_visuals/` images are therefore prototype/QA assets. V2 must not ingest an image and assume it is publishable; it evaluates the underlying metric instance first.

## Privacy and Safety

- Obtain venue/team consent before processing and explicit guardian consent where required for minors.
- Treat video, face/torso crops, appearance embeddings, roster names, and shirt numbers as sensitive match data.
- Use appearance features only for the current match unless a separate consented cross-match identity product is approved.
- Do not expose embeddings, source paths, internal IDs, or calibration artifacts to customers.
- Default sharing is private to the player/team workspace; public links require an explicit action and expiry.
- Support per-player access removal, export, and deletion workflows.
- Record retention periods for raw video, crops, derived timelines, reports, and audit metadata separately.
- Encrypt stored and transferred customer data and log access to shareable reports.
- Never label a player lazy, selfish, unfit, injured, tired, anxious, or low effort from tracking data.
- Never use the report for employment, selection, discipline, gambling, or medical decisions.
- Avoid public youth leaderboards and cross-team comparisons by default.
- Improvement copy must be supportive, specific, and behavior-based.
- Suppressed raw values remain operator-only and must not leak through exports, notifications, alt text, or generated summaries.

## Acceptance Criteria

V2 is implementation-complete when all of the following are true:

1. A successful canonical run writes a schema-valid `post_game_analytics_v2.json`.
2. Every metric instance has `status`, gate policy, reason codes, confidence, sample evidence, and source references.
3. Boundary tests exist for every numeric threshold in this document.
4. A missing required evidence field cannot accidentally produce `publish`.
5. Derived status never exceeds the weakest required dependency.
6. Goalkeepers, non-players, unresolved duplicates, and tracks under `15 s` are excluded correctly.
7. No customer-facing player card uses `global_player_id` as the displayed identity.
8. Directional values are rounded and visibly labeled; directional metrics never create a precise leaderboard.
9. Suppressed metrics are absent from the customer payload and present in the operator audit with reasons.
10. Raw single-frame max speed is never customer-facing.
11. Each insight validates against the required schema and references non-suppressed evidence.
12. Each action is measurable or linked to at least one review frame range.
13. A Game 4 golden test produces the dispositions in this spec.
14. Regenerating with the same inputs and policy versions produces identical statuses and metric values.
15. The UI has screenshot/DOM tests proving suppressed data cannot render and directional labels cannot disappear.
16. Privacy tests prove internal paths, embeddings, and match-local IDs are absent from customer exports.
17. The operator can see why a metric was withheld without reading code or logs.
18. Documentation and manifest examples are updated with the implemented contract.

## Phased Rollout

### Phase 0 — Contract and gate engine

- Implement schema models, quality primitives, status propagation, reason codes, and deterministic display formatting.
- Add Game 4 as a golden fixture.
- Do not change customer UI.

Exit: acceptance criteria 1–5 and 13–14 pass.

### Phase 1 — Operator report preview

- Render trust banner, match metadata, directional heatmaps, eligible movement cards, and full gate audit.
- Keep Game 4 customer sharing disabled.

Exit: an operator can reproduce every displayed value and suppression reason.

### Phase 2 — Roster-confirmed player experience

- Add roster mapping/confirmation, consent state, player cards, role groups, and private sharing.
- Publish movement metrics only for tracks meeting individual gates.

Exit: at least three representative matches pass roster, identity, spatial, privacy, and UI acceptance tests.

### Phase 3 — Validated ball and team analytics

- Add ball-gap/step quality fields and labeled touch/pass audit packs.
- Enable possession, touches, passes, and networks only after their exact gates pass.

Exit: touch and event audit precision are each `>=0.85`, and at least three full pilot matches meet publish gates.

### Phase 4 — Longitudinal improvement insights

- Add consented cross-match roster identity, own-history baselines, progress tracking, and action follow-up.
- Keep embeddings match-local; persistent linkage uses the roster account, not biometric matching.

Exit: each player baseline contains at least three publishable comparable-format matches.

## Branch and Provenance Note

The analytics exporter was introduced in commit `a281bf8bdc70ab9e39b134695857e54365b28140` (`analytics: Soccermatics-style visual exports`). That commit is not an ancestor of the current HEAD on `player-tracking/global-identity-reid-2026-06-22`.

Implementation must therefore begin with an explicit integration decision:

1. branch from a line that already contains `a281bf8` (for example `player-metrics` or the relevant later integration branch); or
2. cherry-pick/merge `a281bf8` and verify its dependencies and later review fixes against current tracking work.

Do not recreate the exporter from the local `output/` folder. Outputs are untracked run artifacts, not source code. Before implementation, verify that the selected branch contains:

- `product_pipeline/src/product_pipeline/analytics_visuals.py`;
- its `run_game.py` and `report_export.py` wiring;
- `scripts/rerun_team_identification.py` regeneration behavior;
- `product_pipeline/tests/test_analytics_visuals.py`.

This specification is the V2 product contract; it does not by itself integrate `a281bf8` into the current branch.
