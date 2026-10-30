// Contour lines (marching squares) for the player card: where a player plays,
// drawn like a terrain map from the real heat grid in player_portrait.json.
// No DOM here, so the tests can import it.

// Bilinear 2x upsample, so the lines from the 0.4 m grid come out smooth.
export function upsample(values, nx, ny) {
  const mx = nx * 2 - 1;
  const my = ny * 2 - 1;
  const out = new Float32Array(mx * my);
  for (let y = 0; y < my; y += 1) {
    const y0 = y >> 1;
    const y1 = Math.min(ny - 1, y0 + (y & 1));
    const v = (y & 1) * 0.5;
    for (let x = 0; x < mx; x += 1) {
      const x0 = x >> 1;
      const x1 = Math.min(nx - 1, x0 + (x & 1));
      const u = (x & 1) * 0.5;
      const top = values[y0 * nx + x0] * (1 - u) + values[y0 * nx + x1] * u;
      const bottom = values[y1 * nx + x0] * (1 - u) + values[y1 * nx + x1] * u;
      out[y * mx + x] = top * (1 - v) + bottom * v;
    }
  }
  return { values: out, nx: mx, ny: my };
}

// The segments where a grid crosses `level`, in grid coordinates.
// Corners of each cell: a (top left) = 8, b (top right) = 4, c (bottom right) = 2, d (bottom left) = 1.
export function contourSegments(values, nx, ny, level) {
  const segments = [];
  const at = (x, y) => values[y * nx + x];
  const cross = (p, q) => (level - p) / (q - p);
  for (let y = 0; y < ny - 1; y += 1) {
    for (let x = 0; x < nx - 1; x += 1) {
      const a = at(x, y);
      const b = at(x + 1, y);
      const c = at(x + 1, y + 1);
      const d = at(x, y + 1);
      const code = (a >= level ? 8 : 0) | (b >= level ? 4 : 0) | (c >= level ? 2 : 0) | (d >= level ? 1 : 0);
      if (code === 0 || code === 15) continue;
      const top = () => [x + cross(a, b), y];
      const right = () => [x + 1, y + cross(b, c)];
      const bottom = () => [x + cross(d, c), y + 1];
      const left = () => [x, y + cross(a, d)];
      switch (code) {
        case 1: case 14: segments.push([left(), bottom()]); break;
        case 2: case 13: segments.push([bottom(), right()]); break;
        case 3: case 12: segments.push([left(), right()]); break;
        case 4: case 11: segments.push([top(), right()]); break;
        case 6: case 9: segments.push([top(), bottom()]); break;
        case 7: case 8: segments.push([left(), top()]); break;
        case 5: segments.push([left(), bottom()], [top(), right()]); break;
        case 10: segments.push([left(), top()], [bottom(), right()]); break;
        default: break;
      }
    }
  }
  return segments;
}

// The levels the card draws, as shares of the busiest spot: one more ring of the
// map fills in with each stage.
export const CONTOUR_LEVELS = [0.08, 0.16, 0.26, 0.38, 0.52, 0.68, 0.84];

// The heat grid as shares of its busiest spot, upsampled for smooth edges.
export function heatField(bytes, nx, ny) {
  const peak = Math.max(1, ...bytes);
  return upsample(Float32Array.from(bytes, (value) => value / peak), nx, ny);
}

// Contour segments for a heat grid at every level, in metres.
// bytes: 0..255 per cell, row by row; cell: metres per cell.
export function heatContours(bytes, nx, ny, cell, levels = CONTOUR_LEVELS, field = heatField(bytes, nx, ny)) {
  const metres = ([gx, gy]) => [(gx / 2 + 0.5) * cell, (gy / 2 + 0.5) * cell];
  return levels.map((level) => contourSegments(field.values, field.nx, field.ny, level).map(([p, q]) => [metres(p), metres(q)]));
}

// Where the player spent the most time, in metres.
export function heatPeak(bytes, nx, cell) {
  let best = 0;
  for (let index = 1; index < bytes.length; index += 1) if (bytes[index] > bytes[best]) best = index;
  return [((best % nx) + 0.5) * cell, (Math.floor(best / nx) + 0.5) * cell];
}
