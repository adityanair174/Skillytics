function wave(seed, frame, speed, amplitude) {
  return Math.sin(seed + frame * speed) * amplitude;
}

function drift(seed, frame, speed, amplitude) {
  return Math.cos(seed + frame * speed) * amplitude;
}

function buildTimeline() {
  const field = { lengthM: 105, widthM: 68 };
  const sampleRate = 12;
  const frames = [];

  const players = [
    { id: 3, team: 1, x: 24, y: 42, dx: 0.45, dy: -0.06 },
    { id: 7, team: 1, x: 31, y: 30, dx: 0.34, dy: 0.08 },
    { id: 8, team: 1, x: 41, y: 35, dx: 0.26, dy: 0.03 },
    { id: 11, team: 1, x: 55, y: 48, dx: 0.41, dy: -0.02 },
    { id: 15, team: 1, x: 64, y: 25, dx: 0.32, dy: 0.06 },
    { id: 21, team: 0, x: 58, y: 40, dx: -0.24, dy: 0.05 },
    { id: 24, team: 0, x: 68, y: 30, dx: -0.28, dy: -0.04 },
    { id: 28, team: 0, x: 76, y: 47, dx: -0.36, dy: 0.02 },
    { id: 31, team: 0, x: 84, y: 37, dx: -0.2, dy: 0.08 },
    { id: 33, team: 0, x: 92, y: 28, dx: -0.17, dy: -0.06 },
  ];

  for (let step = 0; step < 160; step += 1) {
    const frameNumber = step * 6;
    const framePlayers = players.map((player, index) => {
      const x = Math.max(
        3,
        Math.min(
          field.lengthM - 3,
          player.x + player.dx * step + wave(index * 0.7, step, 0.15, 2.2),
        ),
      );
      const y = Math.max(
        4,
        Math.min(
          field.widthM - 4,
          player.y + player.dy * step + drift(index * 0.54, step, 0.12, 3.4),
        ),
      );

      return {
        id: player.id,
        team: player.team,
        x: Number(x.toFixed(2)),
        y: Number(y.toFixed(2)),
        quality: step % 11 === 0 && index % 3 === 0 ? 'degraded' : 'exact',
      };
    });

    const carrier = framePlayers[step < 78 ? 1 : 3];
    const ball = {
      x: Number((carrier.x + wave(1.9, step, 0.28, 1.1)).toFixed(2)),
      y: Number((carrier.y + drift(0.8, step, 0.24, 0.8)).toFixed(2)),
      score: Number((0.74 + wave(0.5, step, 0.18, 0.15)).toFixed(2)),
      camera: step % 2 === 0 ? 'left' : 'right',
    };

    frames.push({
      frame: frameNumber,
      players: framePlayers,
      ball,
    });
  }

  return { sampleRate, field, frames };
}

export const siteData = {
  hero: {
    headline: 'Fixed cameras. Full match context.',
    subhead:
      'Skillytics turns ordinary football footage into calibrated movement, ball context, and export-ready player intelligence.',
  },
  proof: {
    alignedFrames: 2436,
    globalPlayerIds: 22,
    playerMetricRows: 48,
    teamsDetected: 2,
    leftRmseM: 0.23,
    rightRmseM: 0.17,
    exactPct: 84.6,
    fusedAgree: 8124,
    medianAgreementDistanceM: 0.18,
  },
  analytics: {
    totalPasses: 74,
    successfulPasses: 68,
    turnovers: 6,
    totalTouches: 112,
    ballDetectedFrames: 2180,
    globalPlayerIds: 22,
    playerMetricRows: 48,
  },
  topPlayers: [
    { id: 7, team: 1, distanceM: 924.4, touches: 19, passAccuracyPct: 91.7 },
    { id: 11, team: 1, distanceM: 876.8, touches: 16, passAccuracyPct: 88.4 },
    { id: 24, team: 0, distanceM: 902.1, touches: 14, passAccuracyPct: 84.9 },
    { id: 3, team: 1, distanceM: 811.3, touches: 12, passAccuracyPct: 93.5 },
    { id: 28, team: 0, distanceM: 844.6, touches: 11, passAccuracyPct: 82.6 },
  ],
  timeline: buildTimeline(),
};
