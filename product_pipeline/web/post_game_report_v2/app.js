"use strict";

(function postGameReportApp() {
  const SAMPLE_REPORT = window.SKILLYTICS_SAMPLE_REPORT;
  const STATUS_LABELS = {
    available: "Available",
    directional: "Directional",
    withheld: "Withheld",
  };
  const MAX_JSON_BYTES = 3 * 1024 * 1024;

  let activeReport = SAMPLE_REPORT;
  let activeHeatSeries = "all";
  let selectedMoment = null;
  let mapFrame = null;

  const byId = (id) => document.getElementById(id);
  const elements = {
    headerReportState: byId("header-report-state"),
    matchContext: byId("match-context"),
    sampleLabel: byId("sample-label"),
    matchHeading: byId("match-heading"),
    matchSummary: byId("match-summary"),
    releaseLabel: byId("release-label"),
    releaseDetail: byId("release-detail"),
    reportScope: byId("report-scope"),
    scoreLabel: byId("score-label"),
    identityFact: byId("identity-fact"),
    playerInitials: byId("player-initials"),
    playerName: byId("player-name"),
    playerTeam: byId("player-team"),
    identityNote: byId("identity-note"),
    confidenceList: byId("confidence-list"),
    metricStrip: byId("metric-strip"),
    movementHeading: byId("movement-heading"),
    movementSubtitle: byId("movement-subtitle"),
    movementStatus: byId("movement-status"),
    mapOrientation: byId("map-orientation"),
    mapAnnouncement: byId("map-announcement"),
    mapReadHeading: byId("map-read-heading"),
    mapReadBody: byId("map-read-body"),
    coachCue: byId("coach-cue"),
    mapRuleText: byId("map-rule-text"),
    momentsList: byId("moments-list"),
    progressHeading: byId("progress-heading"),
    progressBody: byId("progress-body"),
    progressSteps: byId("progress-steps"),
    teamTabState: byId("team-tab-state"),
    teamHeading: byId("team-heading"),
    teamBody: byId("team-body"),
    qualityFacts: byId("quality-facts"),
    unavailableMetrics: byId("unavailable-metrics"),
    unlockRequirements: byId("unlock-requirements"),
    reportSource: byId("report-source"),
    movementMap: byId("movement-map"),
    reportFile: byId("report-file"),
    dropZone: byId("drop-zone"),
    restoreSample: byId("restore-sample"),
    loadStatus: byId("load-status"),
    confidenceToggle: byId("confidence-toggle"),
    statusGuide: byId("status-guide"),
  };

  function statusKey(value) {
    // Accepts both the 0.3.0 vocabulary (available/withheld) and the legacy
    // 0.1-0.2 vocabulary (publish/suppressed/unavailable) from older JSONs.
    if (value === "available" || value === "publish") {
      return "available";
    }
    if (value === "directional") {
      return "directional";
    }
    return "withheld";
  }

  function statusLabel(value) {
    return STATUS_LABELS[statusKey(value)];
  }

  function setText(element, value, fallback = "Unavailable") {
    element.textContent = value === null || value === undefined || value === "" ? fallback : String(value);
  }

  function setStatusChip(element, status, label) {
    const normalized = statusKey(status);
    element.className = `status-chip status-${normalized}`;
    element.textContent = label || STATUS_LABELS[normalized];
  }

  function makeStatusChip(status, label) {
    const chip = document.createElement("span");
    setStatusChip(chip, status, label);
    return chip;
  }

  function formatNumber(value, digits = 0) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) {
      return null;
    }
    return new Intl.NumberFormat("en", {
      maximumFractionDigits: digits,
      minimumFractionDigits: digits,
    }).format(numeric);
  }

  function formatDuration(seconds) {
    const numeric = Number(seconds);
    if (!Number.isFinite(numeric) || numeric <= 0) {
      return "Duration unavailable";
    }
    if (numeric < 120) {
      return `${Math.round(numeric)}-second analyzed sample`;
    }
    const minutes = Math.floor(numeric / 60);
    const remaining = Math.round(numeric % 60);
    return remaining ? `${minutes}m ${remaining}s analyzed` : `${minutes} minutes analyzed`;
  }

  function titleCaseIdentifier(value) {
    if (!value) {
      return "Generated match";
    }
    return String(value)
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  function basename(value) {
    return value ? String(value).split(/[\\/]/).pop() : null;
  }

  function mapGeneratedStatus(entry) {
    return statusKey(entry && entry.status);
  }

  function metricExplanation(eligibility, key, fallback) {
    return eligibility[key] && eligibility[key].explanation
      ? eligibility[key].explanation
      : fallback;
  }

  // Player-level withholding codes emitted by post_game_report/0.2.0.
  const PLAYER_REASON_MESSAGES = {
    coverage_below_minimum:
      "This player was observed for too small a share of the match for this metric's coverage gate.",
    coverage_unknown:
      "This player's observation coverage could not be computed, so coverage-gated metrics stay withheld.",
    player_speed_cap_hit:
      "The sustained top speed hit the report cap, so the capped value is withheld and only the cap event is recorded.",
    sustained_windows_insufficient:
      "Too little fully-observed window time exists for a reliable sustained top speed.",
  };

  function payloadStatus(payload, eligibilityEntry) {
    if (payload && payload.status) {
      return statusKey(payload.status);
    }
    return mapGeneratedStatus(eligibilityEntry);
  }

  function payloadExplanation(payload, fallback) {
    // The generator's plain-language message is authoritative for users; raw
    // reason codes stay operator/diagnostic material.
    if (payload && payload.user_message) {
      return payload.user_message;
    }
    const codes = payload && Array.isArray(payload.reason_codes) ? payload.reason_codes : [];
    const messages = codes.map((code) => PLAYER_REASON_MESSAGES[code]).filter(Boolean);
    return messages.length ? messages.join(" ") : fallback;
  }

  function adaptGeneratedReport(source) {
    const players = Array.isArray(source.players) ? source.players : [];
    const player = players.find((entry) => Number(entry.global_player_id) === 7) || players[0];
    if (!player) {
      throw new Error("This report has no confirmed core player to display.");
    }

    const match = source.match || {};
    const quality = source.data_quality || {};
    const eligibility = source.metric_eligibility || {};
    const metrics = player.metrics || {};
    const coverage = player.coverage || {};
    const playerFilter = source.player_filter || {};
    const reportScope = source.report_scope || {};
    const insightCards = Array.isArray(source.insight_cards) ? source.insight_cards : [];
    const movementInsight = insightCards.find((card) => card.type === "movement") || insightCards[0];
    const speedMetric = metrics.sustained_top_speed || metrics.sustained_speed_p95;
    const workRateMetric = metrics.work_rate;
    const effortsMetric = metrics.accel_efforts;
    const movementStatus = payloadStatus(metrics.movement_heatmap, eligibility.movement_heatmap);
    const distanceStatus = payloadStatus(metrics.distance, eligibility.distance);
    const speedStatus = payloadStatus(speedMetric, eligibility.sustained_speed);
    const workRateStatus = payloadStatus(workRateMetric, eligibility.work_rate);
    const effortsStatus = payloadStatus(effortsMetric, eligibility.physical_efforts);
    const teamStatuses = ["touches", "possession", "passing"].map((key) =>
      mapGeneratedStatus(eligibility[key]),
    );
    const teamStatus = teamStatuses.every((value) => value === "available") ? "available" : "withheld";
    const distanceValue = metrics.distance && metrics.distance.value;
    const speedValue = speedMetric && speedMetric.value;
    const workRateValue = workRateMetric && workRateMetric.value;
    const effortsValue = effortsMetric && effortsMetric.value;
    const coveragePct = Number.isFinite(Number(coverage.coverage_pct))
      ? Number(coverage.coverage_pct)
      : null;
    const coverageStatus =
      coveragePct === null ? "withheld" : coveragePct >= 70 ? "available" : coveragePct >= 40 ? "directional" : "withheld";
    const framesSeen = coverage.frames_seen;
    const analyzedDuration = match.analyzed_duration_s;
    const playerId = Number(player.global_player_id);
    const teamName = player.team_id ? titleCaseIdentifier(player.team_id) : "Team unavailable";
    const overallStatus = statusKey(quality.status);
    const sharingDisabled = reportScope.sharing_allowed === false;
    const movementExplanation = payloadExplanation(
      metrics.movement_heatmap,
      metricExplanation(
        eligibility,
        "movement_heatmap",
        "Movement coverage is useful only as a broad pattern.",
      ),
    );
    const distanceExplanation = payloadExplanation(
      metrics.distance,
      metricExplanation(eligibility, "distance", "Distance quality could not be verified."),
    );
    const speedExplanation = payloadExplanation(
      speedMetric,
      metricExplanation(
        eligibility,
        "sustained_speed",
        "A robust sustained-speed statistic is unavailable.",
      ),
    );
    const unavailableExplanations = ["touches", "possession", "passing"]
      .filter((key) => mapGeneratedStatus(eligibility[key]) === "withheld")
      .map((key) => metricExplanation(eligibility, key, `${titleCaseIdentifier(key)} is unavailable.`));
    const heatmapArtifact = player.artifacts && player.artifacts.heatmap;
    const trustedPositions = quality.projection && quality.projection.trusted_position_count;
    const labelCoverage = quality.ball_analytics && quality.ball_analytics.touch_team_label_coverage_pct;

    return {
      schemaVersion: "post_game_report_v2",
      generatedFrom: match.match_id || "generated-report",
      match: {
        competition: "Skillytics",
        label: titleCaseIdentifier(match.label || match.match_id),
        sampleLabel: formatDuration(analyzedDuration),
        sampleDurationSeconds: analyzedDuration,
        score: null,
        reportState: sharingDisabled
          ? "Operator preview · sharing disabled"
          : `${statusLabel(overallStatus)} report`,
        summary: sharingDisabled
          ? "This local operator preview keeps customer sharing disabled."
          : overallStatus === "available"
            ? "This report passed the available release checks."
            : "Movement patterns are shown carefully. Fragile claims stay hidden.",
      },
      player: {
        trackerId: playerId,
        displayLabel: player.display_label || `Player G:${playerId}`,
        initials: `G${playerId}`,
        identityConfirmed: false,
        teamCandidate: `${teamName} · confirmed core track`,
        identityNote:
          "The tracker and team assignment are confirmed; the real-world player identity is not encoded in this JSON.",
      },
      releaseSummary: {
        status: sharingDisabled ? "withheld" : overallStatus,
        label: sharingDisabled
          ? "Operator preview · sharing disabled"
          : overallStatus === "available"
            ? "Release checks passed"
            : "Directional report · fragile metrics suppressed",
        detail: sharingDisabled
          ? reportScope.explanation || "Customer sharing is disabled for this operator preview."
          : quality.production_ready
            ? "The run passed its production-readiness gate."
            : "The run did not pass every production-readiness gate.",
      },
      confidence: [
        {
          label: "Player coverage",
          status: coverageStatus,
          detail:
            coveragePct === null
              ? "Observation coverage could not be computed for this player."
              : `Observed for ${formatNumber(coveragePct, 0)}% of the analyzed period (${coverage.coverage_basis || "coverage"} basis).`,
        },
        { label: "Movement map", status: movementStatus, detail: movementExplanation },
        { label: "Observed distance", status: distanceStatus, detail: distanceExplanation },
        {
          label: "Team and ball events",
          status: teamStatus,
          detail:
            unavailableExplanations[0] || "Team and ball events passed the available release checks.",
        },
      ],
      yourGame: {
        metrics: [
          {
            label: "Tracking coverage",
            value:
              coveragePct === null ? formatNumber(framesSeen) || "Unavailable" : `${formatNumber(coveragePct, 0)}%`,
            context: coveragePct === null ? "tracked frames" : "of the analyzed period",
            status: coverageStatus,
          },
          {
            label: "Observed distance",
            value:
              distanceStatus === "withheld" || distanceValue === null || distanceValue === undefined
                ? "Held back"
                : `${formatNumber(distanceValue, 0)} m`,
            context:
              distanceStatus === "withheld" ? distanceExplanation : formatDuration(analyzedDuration),
            status: distanceStatus,
          },
          {
            label: "Work rate",
            value:
              workRateStatus === "withheld" || workRateValue === null || workRateValue === undefined
                ? "Held back"
                : `${formatNumber(workRateValue, 0)} m/min`,
            context: "distance per observed minute",
            status: workRateStatus,
          },
          {
            label: "Sustained speed",
            value:
              speedStatus === "withheld" || speedValue === null || speedValue === undefined
                ? "Held back"
                : `${formatNumber(speedValue, 1)} m/s`,
            context: speedStatus === "withheld" ? speedExplanation : "best sustained 1s window",
            status: speedStatus,
          },
          {
            label: "Strong accelerations",
            value:
              effortsStatus === "withheld" || effortsValue === null || effortsValue === undefined
                ? "Held back"
                : formatNumber(effortsValue),
            context:
              effortsStatus !== "withheld" &&
              effortsMetric &&
              Number.isFinite(Number(effortsMetric.rate_per_10min_observed))
                ? `${formatNumber(effortsMetric.rate_per_10min_observed, 1)} per 10 min observed`
                : "sustained effort count, not raw peaks",
            status: effortsStatus,
          },
        ],
        story: {
          highlight: {
            title: movementInsight ? movementInsight.title : "Movement evidence is available",
            body: movementInsight ? movementInsight.summary : movementExplanation,
            evidence: movementExplanation,
            status: movementStatus,
          },
          focus: {
            title: "Understand why this remains directional",
            body: movementExplanation,
            evidence: `${formatNumber(trustedPositions) || "No"} trusted position samples across the run.`,
            status: movementStatus,
          },
          target: {
            title: "Review the movement pattern against video",
            body: movementInsight
              ? movementInsight.recommendation
              : "Confirm role context and identity before setting a next-game target.",
            evidence: "Choose one coaching cue only after the video confirms the context.",
            status: "directional",
          },
        },
      },
      heatmap: {
        title: `${player.display_label || `Player G:${playerId}`} movement footprint`,
        subtitle: heatmapArtifact
          ? `Referenced artifact: ${basename(heatmapArtifact)}`
          : "No player heatmap artifact is referenced",
        orientation: "Pitch orientation shown · attacking direction unavailable",
        emptyMessage: heatmapArtifact
          ? "Heatmap coordinates are not embedded in this JSON."
          : "Movement heatmap is unavailable for this player.",
        series: { all: [], first: [], second: [] },
      },
      movementRead: {
        title: "The generated report loaded without embedded map coordinates.",
        body: heatmapArtifact
          ? "The JSON references a companion heatmap image. The standalone loader does not invent a movement pattern when those coordinates are absent."
          : "No movement artifact was included, so the pitch remains intentionally empty.",
        coachCue: movementInsight
          ? movementInsight.recommendation
          : "Review the source video before setting a player target.",
        rule: movementExplanation,
      },
      evidenceMoments: [],
      progress: {
        title: "This report becomes the next baseline",
        body: "Comparable, identity-confirmed reports are required before the app claims progress over time.",
        steps: [
          { label: "Generated report", state: "complete", detail: match.match_id || "Report loaded" },
          { label: "Confirm player identity", state: "next", detail: "Map the core track to the roster" },
          { label: "Trend unlocked", state: "locked", detail: "Add a comparable report" },
        ],
      },
      team: {
        status: teamStatus,
        title: teamStatus === "available" ? "Team release checks passed" : "Team insights are held back",
        body:
          teamStatus === "available"
            ? "This contract marks the team metrics publishable; a full team view is outside this player-first prototype."
            : "We would rather show no number than a confident-looking guess.",
        qualityFacts: [
          {
            label: "Team-labeled touches",
            value: Number.isFinite(Number(labelCoverage)) ? `${formatNumber(labelCoverage, 0)}%` : "Unavailable",
          },
          {
            label: "Trusted positions",
            value: formatNumber(trustedPositions) || "Unavailable",
          },
          {
            label: "Eligible core tracks",
            value:
              formatNumber(
                playerFilter.eligible_track_count ?? playerFilter.confirmed_player_count,
              ) || "Unavailable",
          },
        ],
        unavailableMetrics: ["Possession", "Pass completion", "Passing network", "Team shape comparison"],
        unlockRequirements:
          unavailableExplanations.length > 0
            ? unavailableExplanations.slice(0, 3)
            : ["Open the production team-report renderer for publishable team metrics."],
      },
    };
  }

  function normalizeReport(payload) {
    const candidates = [payload && payload.report, payload && payload.post_game_report, payload];
    const source = candidates.find((candidate) => candidate && typeof candidate === "object");
    if (!source) {
      throw new Error("The selected file does not contain a report object.");
    }
    if (source.schemaVersion === "post_game_report_v2" && source.yourGame && source.heatmap) {
      return source;
    }
    if (source.version === "post_game_report_v2" && Array.isArray(source.players)) {
      return adaptGeneratedReport(source);
    }
    throw new Error("Unsupported JSON schema. Expected post_game_report_v2.");
  }

  function renderHero(report) {
    setStatusChip(
      elements.headerReportState,
      report.releaseSummary.status || "withheld",
      report.match.reportState,
    );
    setText(elements.matchContext, `${report.match.competition} · ${report.match.label}`);
    setText(elements.sampleLabel, report.match.sampleLabel);
    setText(elements.matchHeading, "Your movement report is ready.");
    setText(elements.matchSummary, report.match.summary);
    setText(elements.releaseLabel, report.releaseSummary.label);
    setText(elements.releaseDetail, report.releaseSummary.detail);
    setText(elements.reportScope, report.match.sampleLabel);
    setText(elements.scoreLabel, report.match.score, "Unavailable");
    setText(elements.identityFact, report.player.identityConfirmed ? "Confirmed" : "Needs confirmation");
    setText(elements.playerInitials, report.player.initials);
    setText(elements.playerName, report.player.displayLabel);
    setText(elements.playerTeam, report.player.teamCandidate);
    setText(elements.identityNote, report.player.identityNote);
  }

  function renderConfidence(items) {
    const fragment = document.createDocumentFragment();
    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "confidence-row";
      const label = document.createElement("strong");
      label.textContent = item.label;
      const detail = document.createElement("p");
      detail.textContent = item.detail;
      row.append(label, detail, makeStatusChip(item.status));
      fragment.append(row);
    });
    elements.confidenceList.replaceChildren(fragment);
  }

  function renderMetrics(metrics) {
    const fragment = document.createDocumentFragment();
    metrics.forEach((metric) => {
      const card = document.createElement("article");
      card.className = "metric-card";
      const top = document.createElement("div");
      top.className = "metric-card-topline";
      const label = document.createElement("span");
      label.className = "metric-card-label";
      label.textContent = metric.label;
      top.append(label, makeStatusChip(metric.status));
      const value = document.createElement("strong");
      value.className = "metric-card-value";
      value.textContent = metric.value;
      const context = document.createElement("span");
      context.className = "metric-card-context";
      context.textContent = metric.context;
      card.append(top, value, context);
      fragment.append(card);
    });
    elements.metricStrip.replaceChildren(fragment);
  }

  function renderStorySlot(prefix, story) {
    setStatusChip(byId(`${prefix}-status`), story.status);
    setText(byId(`${prefix}-title`), story.title);
    setText(byId(`${prefix}-body`), story.body);
    setText(byId(`${prefix}-evidence`), story.evidence);
  }

  function renderMovement(report) {
    setText(elements.movementHeading, report.heatmap.title);
    setText(elements.movementSubtitle, report.heatmap.subtitle);
    const movementRow =
      report.confidence.find((row) => row.label === "Movement map") || report.confidence[0];
    setStatusChip(elements.movementStatus, movementRow.status);
    setText(elements.mapOrientation, report.heatmap.orientation);
    const read = report.movementRead || {
      title: "Observed density through the middle, with a right-central bias.",
      body: "Warm areas show where this track appeared most often. They describe a directional pattern, not quality or intent.",
      coachCue: "Review the mapped moments with your coach before setting a target.",
      rule: "No attacking direction is claimed until team orientation is confirmed.",
    };
    setText(elements.mapReadHeading, read.title);
    setText(elements.mapReadBody, read.body);
    setText(elements.coachCue, read.coachCue);
    setText(elements.mapRuleText, read.rule);
  }

  function renderMoments(moments) {
    const fragment = document.createDocumentFragment();
    if (!moments.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      const title = document.createElement("h3");
      title.textContent = "Timestamped evidence is not embedded";
      const body = document.createElement("p");
      body.textContent = "This report loaded successfully, but it does not include moment coordinates or video timestamps.";
      empty.append(title, body);
      fragment.append(empty);
    } else {
      moments.forEach((moment, index) => {
        const card = document.createElement("article");
        card.className = "moment-card";
        const time = document.createElement("time");
        time.className = "moment-time";
        time.textContent = moment.time;
        const copy = document.createElement("div");
        copy.className = "moment-copy";
        const title = document.createElement("h3");
        title.textContent = moment.title;
        const body = document.createElement("p");
        body.textContent = moment.body;
        copy.append(title, body);
        const detail = document.createElement("span");
        detail.className = "moment-detail";
        detail.textContent = moment.detail;
        const action = document.createElement("button");
        action.className = "moment-action";
        action.type = "button";
        action.textContent = "Show on map";
        action.setAttribute("aria-label", `Show ${moment.time} ${moment.title} on movement map`);
        action.addEventListener("click", () => showMomentOnMap(index));
        card.append(time, copy, makeStatusChip(moment.status), detail, action);
        fragment.append(card);
      });
    }
    elements.momentsList.replaceChildren(fragment);
  }

  function renderProgress(progress) {
    setText(elements.progressHeading, progress.title);
    setText(elements.progressBody, progress.body);
    const fragment = document.createDocumentFragment();
    progress.steps.forEach((step) => {
      const item = document.createElement("li");
      item.className = `progress-step is-${step.state}`;
      const dot = document.createElement("span");
      dot.className = "step-dot";
      dot.setAttribute("aria-hidden", "true");
      const copy = document.createElement("div");
      const label = document.createElement("strong");
      label.textContent = step.label;
      const detail = document.createElement("small");
      detail.textContent = step.detail;
      copy.append(label, detail);
      item.append(dot, copy);
      fragment.append(item);
    });
    elements.progressSteps.replaceChildren(fragment);
  }

  function renderSimpleList(target, items) {
    const fragment = document.createDocumentFragment();
    items.forEach((value) => {
      const item = document.createElement("li");
      item.textContent = value;
      fragment.append(item);
    });
    target.replaceChildren(fragment);
  }

  function renderTeam(team) {
    const isLocked = statusKey(team.status) !== "available";
    setText(elements.teamTabState, isLocked ? "Locked" : "Ready");
    setText(elements.teamHeading, team.title);
    setText(elements.teamBody, team.body);
    const facts = document.createDocumentFragment();
    team.qualityFacts.forEach((fact) => {
      const card = document.createElement("div");
      card.className = "quality-fact";
      const label = document.createElement("span");
      label.textContent = fact.label;
      const value = document.createElement("strong");
      value.textContent = fact.value;
      card.append(label, value);
      facts.append(card);
    });
    elements.qualityFacts.replaceChildren(facts);
    renderSimpleList(elements.unavailableMetrics, team.unavailableMetrics);
    renderSimpleList(elements.unlockRequirements, team.unlockRequirements);
  }

  function renderReport(report) {
    activeReport = report;
    activeHeatSeries = "all";
    selectedMoment = null;
    document.querySelectorAll(".map-filter").forEach((button) => {
      const isActive = button.dataset.series === "all";
      button.classList.toggle("is-active", isActive);
      button.setAttribute("aria-pressed", String(isActive));
    });
    renderHero(report);
    renderConfidence(report.confidence);
    renderMetrics(report.yourGame.metrics);
    renderStorySlot("highlight", report.yourGame.story.highlight);
    renderStorySlot("focus", report.yourGame.story.focus);
    renderStorySlot("target", report.yourGame.story.target);
    renderMovement(report);
    renderMoments(report.evidenceMoments || []);
    renderProgress(report.progress);
    renderTeam(report.team);
    setText(elements.reportSource, `${report.generatedFrom} · local static prototype`);
    requestMapRender();
  }

  function drawPitch(ctx, width, height, field) {
    ctx.save();
    ctx.fillStyle = "#0d1814";
    ctx.fillRect(0, 0, width, height);

    const stripeCount = 8;
    for (let index = 0; index < stripeCount; index += 1) {
      if (index % 2 === 0) {
        ctx.fillStyle = "rgba(154, 207, 170, 0.018)";
        ctx.fillRect(field.x + (field.width / stripeCount) * index, field.y, field.width / stripeCount, field.height);
      }
    }
    ctx.restore();
  }

  function drawDensity(ctx, points, field) {
    ctx.save();
    ctx.globalCompositeOperation = "screen";
    points
      .slice()
      .sort((left, right) => left.weight - right.weight)
      .forEach((point) => {
        const x = field.x + point.x * field.width;
        const y = field.y + point.y * field.height;
        const radius = Math.max(18, (point.radius || 0.085) * field.width);
        const alpha = Math.min(0.92, 0.48 + (point.weight || 0.5) * 0.42);
        const gradient = ctx.createRadialGradient(x, y, 0, x, y, radius);
        gradient.addColorStop(0, `rgba(232, 69, 44, ${alpha})`);
        gradient.addColorStop(0.18, `rgba(255, 157, 63, ${alpha * 0.92})`);
        gradient.addColorStop(0.38, `rgba(219, 223, 66, ${alpha * 0.8})`);
        gradient.addColorStop(0.62, `rgba(37, 174, 176, ${alpha * 0.62})`);
        gradient.addColorStop(0.82, `rgba(41, 69, 166, ${alpha * 0.44})`);
        gradient.addColorStop(1, "rgba(24, 39, 104, 0)");
        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
      });
    ctx.restore();
  }

  function drawPitchLines(ctx, field) {
    const line = "rgba(151, 226, 169, 0.68)";
    ctx.save();
    ctx.strokeStyle = line;
    ctx.lineWidth = Math.max(1, field.width / 650);
    ctx.strokeRect(field.x, field.y, field.width, field.height);

    const centreX = field.x + field.width / 2;
    const centreY = field.y + field.height / 2;
    ctx.beginPath();
    ctx.moveTo(centreX, field.y);
    ctx.lineTo(centreX, field.y + field.height);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(centreX, centreY, field.height * 0.13, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = line;
    ctx.beginPath();
    ctx.arc(centreX, centreY, 2, 0, Math.PI * 2);
    ctx.fill();

    const boxWidth = field.width * 0.13;
    const boxHeight = field.height * 0.44;
    ctx.strokeRect(field.x, centreY - boxHeight / 2, boxWidth, boxHeight);
    ctx.strokeRect(field.x + field.width - boxWidth, centreY - boxHeight / 2, boxWidth, boxHeight);

    const goalDepth = Math.max(7, field.width * 0.014);
    const goalHeight = field.height * 0.22;
    ctx.strokeRect(field.x - goalDepth, centreY - goalHeight / 2, goalDepth, goalHeight);
    ctx.strokeRect(field.x + field.width, centreY - goalHeight / 2, goalDepth, goalHeight);
    ctx.restore();
  }

  function drawMomentMarker(ctx, moment, field) {
    if (!moment || !moment.position) {
      return;
    }
    const x = field.x + moment.position.x * field.width;
    const y = field.y + moment.position.y * field.height;
    ctx.save();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "#c7f36b";
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = "700 12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillStyle = "#f3f7f4";
    ctx.fillText(moment.time, x + 15, y - 10);
    ctx.restore();
  }

  function drawEmptyMessage(ctx, message, width, height) {
    ctx.save();
    ctx.fillStyle = "rgba(243, 247, 244, 0.82)";
    ctx.font = "700 15px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(message || "Movement coordinates unavailable", width / 2, height / 2 - 4);
    ctx.fillStyle = "rgba(147, 162, 157, 0.9)";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText("The pitch remains empty rather than inventing a pattern.", width / 2, height / 2 + 20);
    ctx.restore();
  }

  function drawMovementMap() {
    const canvas = elements.movementMap;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) {
      return;
    }
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * ratio);
    canvas.height = Math.round(rect.height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const width = rect.width;
    const height = rect.height;
    const paddingX = Math.max(22, width * 0.045);
    const paddingY = Math.max(18, height * 0.055);
    const field = {
      x: paddingX,
      y: paddingY,
      width: width - paddingX * 2,
      height: height - paddingY * 2,
    };
    drawPitch(ctx, width, height, field);
    const series = activeReport.heatmap.series || {};
    const points = Array.isArray(series[activeHeatSeries]) ? series[activeHeatSeries] : [];
    if (points.length) {
      drawDensity(ctx, points, field);
    }
    drawPitchLines(ctx, field);
    if (!points.length) {
      drawEmptyMessage(ctx, activeReport.heatmap.emptyMessage, width, height);
    }
    drawMomentMarker(ctx, selectedMoment, field);
  }

  function requestMapRender() {
    if (mapFrame) {
      cancelAnimationFrame(mapFrame);
    }
    mapFrame = requestAnimationFrame(() => {
      mapFrame = null;
      drawMovementMap();
    });
  }

  function showMomentOnMap(index) {
    selectedMoment = activeReport.evidenceMoments[index];
    activeHeatSeries = "all";
    document.querySelectorAll(".map-filter").forEach((button) => {
      const isActive = button.dataset.series === "all";
      button.classList.toggle("is-active", isActive);
      button.setAttribute("aria-pressed", String(isActive));
    });
    requestMapRender();
    setText(elements.mapAnnouncement, `Movement map focused on the ${selectedMoment.time} evidence moment.`);
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    elements.movementMap.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "center" });
  }

  async function loadReportFile(file) {
    elements.loadStatus.classList.remove("is-error");
    if (!file) {
      return;
    }
    if (file.size > MAX_JSON_BYTES) {
      throw new Error("The JSON file is larger than the 3 MB preview limit.");
    }
    const text = await file.text();
    let payload;
    try {
      payload = JSON.parse(text);
    } catch (error) {
      throw new Error(`Could not parse JSON: ${error.message}`);
    }
    const normalized = normalizeReport(payload);
    renderReport(normalized);
    elements.restoreSample.hidden = false;
    setText(elements.loadStatus, `Loaded ${file.name}.`);
  }

  function handleFile(file) {
    loadReportFile(file).catch((error) => {
      elements.loadStatus.classList.add("is-error");
      setText(elements.loadStatus, error.message);
    });
  }

  function setupFileLoader() {
    elements.reportFile.addEventListener("change", () => {
      const file = elements.reportFile.files && elements.reportFile.files[0];
      handleFile(file);
      elements.reportFile.value = "";
    });

    const chooseLabel = document.querySelector('label[for="report-file"]');
    chooseLabel.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        elements.reportFile.click();
      }
    });

    elements.dropZone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        elements.reportFile.click();
      }
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      elements.dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        elements.dropZone.classList.add("is-dragging");
      });
    });
    ["dragleave", "drop"].forEach((eventName) => {
      elements.dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        elements.dropZone.classList.remove("is-dragging");
      });
    });
    elements.dropZone.addEventListener("drop", (event) => {
      const files = event.dataTransfer && event.dataTransfer.files;
      handleFile(files && files[0]);
    });
    elements.dropZone.addEventListener("click", () => elements.reportFile.click());

    elements.restoreSample.addEventListener("click", () => {
      renderReport(SAMPLE_REPORT);
      elements.restoreSample.hidden = true;
      elements.loadStatus.classList.remove("is-error");
      setText(elements.loadStatus, "Showing the bundled Game4 V3 sample.");
    });
  }

  function setupTabs() {
    const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
    function activateTab(tab, focusTab) {
      tabs.forEach((candidate) => {
        const isActive = candidate === tab;
        candidate.classList.toggle("is-active", isActive);
        candidate.setAttribute("aria-selected", String(isActive));
        candidate.tabIndex = isActive ? 0 : -1;
        byId(candidate.getAttribute("aria-controls")).hidden = !isActive;
      });
      if (focusTab) {
        tab.focus();
      }
      if (tab.id === "player-tab") {
        requestMapRender();
      }
    }

    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => activateTab(tab, false));
      tab.addEventListener("keydown", (event) => {
        let targetIndex = null;
        if (event.key === "ArrowRight") {
          targetIndex = (index + 1) % tabs.length;
        } else if (event.key === "ArrowLeft") {
          targetIndex = (index - 1 + tabs.length) % tabs.length;
        } else if (event.key === "Home") {
          targetIndex = 0;
        } else if (event.key === "End") {
          targetIndex = tabs.length - 1;
        }
        if (targetIndex !== null) {
          event.preventDefault();
          activateTab(tabs[targetIndex], true);
        }
      });
    });
  }

  function setupInteractions() {
    elements.confidenceToggle.addEventListener("click", () => {
      const shouldShow = elements.statusGuide.hidden;
      elements.statusGuide.hidden = !shouldShow;
      elements.confidenceToggle.setAttribute("aria-expanded", String(shouldShow));
      elements.confidenceToggle.textContent = shouldShow ? "Hide status guide" : "How statuses work";
    });

    document.querySelectorAll(".map-filter").forEach((button) => {
      button.addEventListener("click", () => {
        activeHeatSeries = button.dataset.series;
        selectedMoment = null;
        document.querySelectorAll(".map-filter").forEach((candidate) => {
          const isActive = candidate === button;
          candidate.classList.toggle("is-active", isActive);
          candidate.setAttribute("aria-pressed", String(isActive));
        });
        requestMapRender();
        setText(elements.mapAnnouncement, `${button.textContent.trim()} movement density displayed.`);
      });
    });

    if ("ResizeObserver" in window) {
      const observer = new ResizeObserver(requestMapRender);
      observer.observe(elements.movementMap.parentElement);
    } else {
      window.addEventListener("resize", requestMapRender);
    }
  }

  setupTabs();
  setupFileLoader();
  setupInteractions();
  renderReport(SAMPLE_REPORT);
})();
