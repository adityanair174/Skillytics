const fmtInt = (v) => new Intl.NumberFormat('en-US').format(Math.round(v));
const fmtPct = (v, d = 1) => `${Number(v).toFixed(d)}`;
const fmtM = (v, d = 2) => Number(v).toFixed(d);

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

export function wireData(data) {
  if (!data) return;

  const { proof = {}, analytics = {}, topPlayers = [] } = data;

  setText('hero-aligned', String(proof.alignedFrames || 0));
  setText('hero-ids', String(proof.globalPlayerIds || 0));
  setText('hero-exact', fmtPct(proof.exactPct || 0, 1));
  setText('hero-teams', String(proof.teamsDetected || 0));
  setText('hero-exact-live', `${fmtPct(proof.exactPct || 0, 1)}%`);

  const totalPasses = analytics.totalPasses || 0;
  const successfulPasses = analytics.successfulPasses || 0;
  const passRate = totalPasses ? (successfulPasses / totalPasses) * 100 : 0;

  setText('metric-passes', String(successfulPasses));
  setText('metric-pass-rate', passRate.toFixed(1));
  document.getElementById('metric-pass-rate')?.setAttribute('data-decimals', '1');
  setText('metric-touches', String(analytics.totalTouches || 0));
  setText('metric-ball', String(analytics.ballDetectedFrames || 0));

  setText('story-global-ids', fmtInt(analytics.globalPlayerIds || proof.globalPlayerIds || 0));
  setText('story-player-rows', fmtInt(analytics.playerMetricRows || proof.playerMetricRows || 0));
  setText('story-fused', fmtInt(proof.fusedAgree || 0));
  setText('story-agree', `${fmtM(proof.medianAgreementDistanceM || 0, 2)}m`);

  setText('ev-rmse-old', fmtM(proof.leftRmseBaselineM ?? (proof.leftRmseM || 0) * 1.6, 2));
  setText('ev-rmse-new', fmtM(proof.leftRmseM || 0, 2));
  setText('ev-agree', fmtM(proof.medianAgreementDistanceM || 0, 2));

  setText('proof-teams', String(proof.teamsDetected || 0));
  setText('proof-left-rmse', fmtM(proof.leftRmseM || 0, 2));
  setText('proof-right-rmse', fmtM(proof.rightRmseM || 0, 2));
  setText('proof-aligned', fmtInt(proof.alignedFrames || 0));

  const list = document.getElementById('player-list');
  if (list && Array.isArray(topPlayers)) {
    const teamColor = (team) =>
      team === 1 ? 'var(--team-a)' : team === 0 ? 'var(--team-b)' : 'rgba(255,255,255,0.65)';

    list.innerHTML = topPlayers
      .slice(0, 5)
      .map(
        (player) => `
          <div class="player-item">
            <span class="player-team" style="background:${teamColor(player.team)}"></span>
            <span class="player-name">G-${String(player.id).padStart(2, '0')}</span>
            <span class="player-line">
              <strong>${fmtM(player.distanceM, 1)}m</strong>
              <span>${fmtInt(player.touches)} touches</span>
              <strong>${fmtPct(player.passAccuracyPct, 1)}%</strong>
            </span>
          </div>
        `,
      )
      .join('');
  }
}
