# Skillytics 4-Week Execution Plan: Toward a Reliable Pilot

## Objective
Move Skillytics from “promising prototype” to “pilot-ready product” in 4 weeks by improving tracking reliability, packaging insights into user-facing analytics, and delivering a repeatable turf demo that can convert into a paid pilot.

## Current situation
Technical priorities are clear:
1) Fix minimap projection reliability
2) Stabilize player tracking
3) Improve ball tracking
4) Generate user-facing analytics
5) Prepare a demo/pilot with a turf

The biggest risk is shipping isolated technical improvements without proving end-user reliability and decision value for turf operators/coaches.

## Operating principles for the next 4 weeks
- Reliability over feature breadth: prioritize consistency and trust.
- Productize every technical win: convert metric improvements into visible user value.
- Pilot readiness > perfection: ship with guardrails, known limitations, and SOPs.
- Weekly proof points: every week must create evidence that de-risks pilot conversion.

---

## Week 1 — Reliability baseline + instrumentation

### Weekly goal
Establish a measurable baseline and remove major minimap projection failures in representative conditions.

### Technical tasks
- Define reliability scorecard for tracking stack:
  - Minimap projection error (median and P95)
  - Player track continuity (% uninterrupted tracks per session)
  - Ball detection/tracking precision/recall
  - End-to-end processing success rate per video/session
- Build/clean a “pilot-like” validation set:
  - 6–10 sessions across lighting, camera angle, and player density conditions
- Minimap projection fixes:
  - Calibrate homography pipeline and fallback logic
  - Add confidence output and failure flags
  - Add automatic sanity checks (bounds checks, jitter thresholds)
- Instrument pipeline logs and dashboards:
  - Per-session reliability summary
  - Error taxonomy (calibration error, occlusion, track loss, etc.)

### Product tasks
- Define “minimum reliable experience” for pilot users:
  - What outputs must be trustworthy to use in coaching/turf ops decisions
- Create simple “data trust” labels in UI/report outputs:
  - High/Medium confidence markers
- Draft known-limitations doc (internal + pilot-facing)

### GTM/user tasks
- Identify and confirm 1 design-partner turf for pilot target
- Run 2 discovery calls (turf owner/operator + coach persona)
  - Validate top 3 must-have metrics and acceptable error thresholds
- Prepare pilot success narrative draft:
  - “Before Skillytics / After Skillytics” value statement

### Demo outputs
- Reliability baseline dashboard (internal)
- Before/after minimap projection clips
- 1-page “what’s reliable now” summary for founder and pilot partner

### Success criteria
- Baseline scorecard exists and is auto-generated per test session
- Minimap projection P95 error improved by >=30% vs current baseline
- <5% sessions fail completely due to projection issues on validation set
- Design-partner turf verbally commits to a pilot evaluation window

### Risks
- Validation set not representative, masking real-world failures
- Calibration fixes overfit to one camera setup
- Lack of clear confidence labeling reduces trust despite improvements

### Decisions needed from founder
- Approve Week 1 reliability thresholds (what is “good enough”)
- Choose target turf profile (premium academy vs casual turf chain)
- Confirm who is economic buyer in pilot (owner vs coach)

---

## Week 2 — Player tracking stability + ball tracking uplift

### Weekly goal
Make tracking outputs consistently usable over full sessions, especially during occlusions and fast transitions.

### Technical tasks
- Player tracking stabilization:
  - Improve ID persistence and re-identification logic
  - Reduce ID switches and dropped tracks under occlusion
  - Add smoothing + continuity constraints
- Ball tracking improvements:
  - Tune detection thresholds by scene context
  - Add temporal consistency checks and trajectory plausibility filters
  - Add fallback handling for missed frames and motion blur
- Error-focused test loops:
  - Build failure-case bank from Week 1 logs
  - Re-run regression suite daily
- Define and monitor quality gates:
  - Max acceptable ID switch rate
  - Min acceptable ball track coverage

### Product tasks
- Convert technical metrics into user-facing reliability indicators:
  - “Session confidence score”
  - “Metric availability” badges (e.g., sprint map available/unavailable)
- Decide which analytics to hide when confidence is low
- Draft in-product messaging for uncertain outputs

### GTM/user tasks
- 1 feedback session with potential pilot user using Week 2 outputs
- Validate which errors are unacceptable vs tolerable in practice
- Start pilot logistics checklist:
  - Camera setup, upload flow, turnaround time expectations, support process

### Demo outputs
- Side-by-side clips showing reduced ID switches
- Ball trajectory examples in difficult scenarios
- Reliability report template (shareable PDF/notion-style output)

### Success criteria
- Player ID switch rate reduced by >=40% vs Week 1 baseline
- Track continuity reaches agreed threshold on >=80% of validation sessions
- Ball tracking precision/recall improves by >=20% relative on failure-case bank
- Regression suite catches newly introduced failures before merge

### Risks
- Improvements in one condition degrade another (e.g., low light)
- Ball tracking gains are noisy due to annotation inconsistency
- Product hides too much data and reduces perceived value

### Decisions needed from founder
- Set hard quality gates for pilot inclusion/exclusion
- Choose tradeoff: conservative outputs (fewer, higher confidence) vs broader outputs (more, lower confidence)
- Confirm pilot support model (white-glove vs lightweight)

---

## Week 3 — User-facing analytics packaging + pilot workflow

### Weekly goal
Ship a coherent analytics experience that users can interpret quickly and act on.

### Technical tasks
- Implement analytics generation pipeline (stable + repeatable):
  - Session summary metrics
  - Player movement heatmaps/minimap overlays
  - Ball movement and possession proxies (if confidence supports it)
- Add analytics readiness gating:
  - Only produce specific analytics when input quality threshold is met
- Build export/share layer:
  - Standardized report output format
  - Timestamped artifacts for each session
- End-to-end dry runs on full pilot workflow:
  - Ingest -> process -> QA -> deliver report

### Product tasks
- Define “v1 analytics pack” (3–5 metrics max) with clear interpretation:
  - Metric name, meaning, why it matters, action suggestion
- Write concise UX copy for metrics and caveats
- Create pilot onboarding materials:
  - “How to capture usable footage”
  - “How to read your first report”

### GTM/user tasks
- Conduct 1 mock pilot review with friendly user/design partner
- Collect qualitative feedback on report clarity and actionability
- Draft pilot commercial structure:
  - Pilot duration, session volume, pricing (or discounted pilot), conversion trigger

### Demo outputs
- Demo-ready analytics report from real session data
- 5–7 minute founder demo script with narrative:
  - Problem -> capture -> analytics -> action -> ROI
- Pilot onboarding one-pager for turf staff/coaches

### Success criteria
- End-to-end workflow completes within target turnaround time (set by founder)
- >=80% of mock users can explain at least 3 metrics without help
- At least 2 analytics are judged “immediately actionable” by pilot stakeholder
- Zero critical blockers in ingest-to-report dry run across 3 consecutive sessions

### Risks
- Analytics are technically correct but not decision-relevant
- Report complexity overwhelms first-time users
- Turnaround time too slow for operational usefulness

### Decisions needed from founder
- Finalize v1 analytics pack (what is in/out for pilot)
- Approve pilot pricing hypothesis and conversion path
- Choose primary demo narrative (performance coaching vs turf utilization/value-add)

---

## Week 4 — Pilot execution readiness + live demo conversion

### Weekly goal
Run a near-real pilot simulation and lock launch checklist for a reliable first turf pilot.

### Technical tasks
- Pilot hardening sprint:
  - Fix top priority defects from Week 3 dry runs
  - Add operational runbook for failures and fallbacks
  - Freeze “pilot candidate” build with regression sign-off
- Monitoring and support setup:
  - Session-level health checks
  - Alerting on pipeline failures or low-confidence outputs
- Create pilot QA checklist for every delivered session

### Product tasks
- Final polish of report template and confidence messaging
- Pilot SLA definition (delivery timelines, support response, retry policy)
- Build pilot feedback loop:
  - Structured form + weekly check-in questions

### GTM/user tasks
- Run live demo with target turf decision-maker(s)
- Present pilot plan with clear scope, responsibilities, and success metrics
- Secure pilot start date and implementation logistics
- Prepare investor/updates artifact:
  - Reliability trend, product readiness, pilot commitment status

### Demo outputs
- Live end-to-end demo (or recorded fallback) from ingest to report
- Pilot proposal deck/doc (scope, timeline, expected outcomes, commercials)
- “Day-0 Pilot Ops” checklist

### Success criteria
- Pilot candidate build passes all defined quality gates
- Live demo completes without critical failure
- Turf partner confirms pilot start window and operational readiness
- Founder can send a credible traction update backed by metrics + partner signal

### Risks
- Last-mile operational issues (upload quality, inconsistent camera setup)
- Demo-day edge cases cause visible trust drop
- Pilot partner delays due to internal scheduling

### Decisions needed from founder
- Go/No-go decision for pilot launch at end of Week 4
- Final pilot commercial terms and fallback offer
- Who owns weekly pilot account management (founder vs operator)

---

## Cross-week owner map (suggested)
- Tech Lead/ML Engineer: reliability, tracking, analytics pipeline, QA gates
- Product/Operator: analytics packaging, onboarding, confidence UX, pilot SOP
- Founder: turf partner closes, pricing decisions, pilot scope sign-off, narrative

## Cross-week KPI dashboard (must update weekly)
- Minimap projection error (median, P95)
- Player ID switch rate
- Player track continuity
- Ball precision/recall + coverage
- End-to-end session success rate
- Turnaround time from ingest to report
- Number of pilot-ready sessions delivered
- Partner commitment status (discovery, demo done, pilot date locked)

## Founder decision calendar (by week)
- End Week 1: reliability thresholds + target pilot persona
- End Week 2: confidence-vs-coverage product strategy
- End Week 3: analytics pack + pilot pricing hypothesis
- End Week 4: pilot launch go/no-go + account ownership

## Next 3 tasks (immediate)
1) Lock the Week 1 reliability scorecard definitions and thresholds (today).
2) Schedule design-partner turf discovery/demo calls and secure attendance (within 48 hours).
3) Create the validation dataset + failure taxonomy board and start daily reliability reporting (this week).