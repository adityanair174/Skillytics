// A run on the pitch, as data: what it adds up to for a card. No DOM here,
// so the tests can import it.
//
// A run is a list of samples { x, y, dt, clear, stroke }: metres on the pitch (x along
// its length, attacking towards larger x), the seconds that sample lasted, the distance
// to the nearest other player at that moment, and which unbroken piece of tracking it is in.

// Ground counts as open when nobody is within this many metres.
export const OPEN_M = 4;
// A run needs to cover at least this much ground before it can become a card.
export const MIN_RUN_M = 6;

// Where the pitch sits in a box of pixels: upright (attack upwards) when the box is tall.
export function runFit(field, box, pad = 14) {
  const upright = box.h > box.w * 1.05;
  const across = upright ? field.width_m : field.length_m;
  const down = upright ? field.length_m : field.width_m;
  const scale = Math.max(0.01, Math.min((box.w - pad * 2) / across, (box.h - pad * 2) / down));
  const ox = box.x + (box.w - across * scale) / 2;
  const oy = box.y + (box.h - down * scale) / 2;
  const at = upright
    ? (x, y) => [ox + y * scale, oy + (field.length_m - x) * scale]
    : (x, y) => [ox + x * scale, oy + y * scale];
  const back = upright
    ? (px, py) => [field.length_m - (py - oy) / scale, (px - ox) / scale]
    : (px, py) => [(px - ox) / scale, (py - oy) / scale];
  return { upright, scale, at, back };
}

// Metres covered, not counting the jump between two strokes.
export function runDistance(samples) {
  let total = 0;
  for (let i = 1; i < samples.length; i += 1) {
    if (samples[i].stroke !== samples[i - 1].stroke) continue;
    total += Math.hypot(samples[i].x - samples[i - 1].x, samples[i].y - samples[i - 1].y);
  }
  return total;
}

// The share of the run's time spent on open ground.
export function spaceShare(samples) {
  let open = 0;
  let total = 0;
  for (const sample of samples) {
    total += sample.dt;
    if (sample.clear >= OPEN_M) open += sample.dt;
  }
  return total > 0 ? open / total : 0;
}

// How many of the pitch's nine zones (thirds each way) the run touched.
export function zonesFound(samples, field) {
  const seen = new Set();
  for (const { x, y } of samples) {
    const zx = Math.min(2, Math.floor((x / field.length_m) * 3));
    const zy = Math.min(2, Math.floor((y / field.width_m) * 3));
    seen.add(zx * 3 + zy);
  }
  return seen.size;
}

// What kind of run it was, from where it went. Said about the drawing, not the person.
export function runStyle(samples, field) {
  if (!samples.length) return { title: 'Still finding out.', line: 'Pick a player to start your card.' };
  const xs = samples.map((s) => s.x / field.length_m);
  const ys = samples.map((s) => s.y / field.width_m);
  const span = Math.max(...xs) - Math.min(...xs);
  const cross = Math.max(...ys) - Math.min(...ys);
  const meanX = xs.reduce((a, b) => a + b, 0) / xs.length;
  const wide = ys.reduce((a, b) => a + Math.abs(b - 0.5), 0) / ys.length;
  if (span >= 0.6) return { title: 'The box-to-box runner.', line: 'From one end to the other, without being asked.' };
  // someone who barely left their patch (a keeper, a holder) is not a finisher or a winger
  if (span < 0.25 && cross < 0.3) return { title: 'The anchor.', line: 'Holding the shape while everything moves.' };
  if (wide >= 0.3) return { title: 'The touchline runner.', line: 'Out wide, where the pitch gets bigger.' };
  if (cross >= 0.55) return { title: 'The space hunter.', line: 'Across the pitch, looking for the gap.' };
  if (meanX >= 0.66) return { title: 'The finisher.', line: 'Always arriving where it ends.' };
  if (meanX <= 0.34) return { title: 'The last line.', line: 'Behind the ball, reading everything.' };
  return { title: 'The playmaker.', line: 'In the middle of it, wanting the ball.' };
}

export function runStats(samples, field) {
  return {
    metres: Math.round(runDistance(samples)),
    space: Math.round(spaceShare(samples) * 100),
    zones: zonesFound(samples, field),
    style: runStyle(samples, field),
  };
}

// Where the run spent its time, as a grid of shares of its busiest spot (0..1), row by
// row. Time on the spot counts, and so does ground covered, so a fast run still shows.
export function runHeat(samples, field, nx = 96, sigma = 1.7) {
  const cell = field.length_m / nx;
  const ny = Math.max(2, Math.round(field.width_m / cell));
  const values = new Float32Array(nx * ny);
  const reach = Math.ceil((sigma * 2.6) / cell);
  let previous = null;
  for (const sample of samples) {
    const moved = previous && previous.stroke === sample.stroke ? Math.hypot(sample.x - previous.x, sample.y - previous.y) : 0;
    previous = sample;
    const weight = sample.dt + moved * 0.035;
    if (weight <= 0) continue;
    const cx = sample.x / cell - 0.5;
    const cy = sample.y / cell - 0.5;
    for (let gy = Math.max(0, Math.floor(cy - reach)); gy <= Math.min(ny - 1, Math.ceil(cy + reach)); gy += 1) {
      for (let gx = Math.max(0, Math.floor(cx - reach)); gx <= Math.min(nx - 1, Math.ceil(cx + reach)); gx += 1) {
        const d2 = ((gx - cx) * cell) ** 2 + ((gy - cy) * cell) ** 2;
        values[gy * nx + gx] += weight * Math.exp(-d2 / (2 * sigma * sigma));
      }
    }
  }
  let peak = 0;
  for (const value of values) if (value > peak) peak = value;
  // a soft knee, so one long pause does not flatten the rest of the run
  if (peak > 0) for (let i = 0; i < values.length; i += 1) values[i] = Math.pow(values[i] / peak, 0.6);
  return { values, nx, ny, cell };
}

// The name as it goes on the card: trimmed, short, upper case; a stand-in when empty.
export function cardName(raw) {
  const name = (raw || '').replace(/\s+/g, ' ').trim().slice(0, 14);
  return name ? name.toUpperCase() : 'YOUR NAME';
}
