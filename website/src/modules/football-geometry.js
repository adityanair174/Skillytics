const unit = (point) => {
  const length = Math.hypot(...point);
  return point.map((value) => value / length);
};
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// Truncating each icosahedron edge gives a classic 12-pentagon, 20-hexagon football.
export function createFootball() {
  const phi = (1 + Math.sqrt(5)) / 2;
  const corners = [];
  for (const a of [-1, 1]) {
    for (const b of [-phi, phi]) corners.push(unit([0, a, b]), unit([a, b, 0]), unit([b, 0, a]));
  }
  const neighbours = corners.map((point, index) => corners.flatMap((other, otherIndex) => (
    index !== otherIndex && dot(point, other) > 0.44 ? [otherIndex] : []
  )));
  const vertices = [];
  const edges = new Map();
  neighbours.forEach((adjacent, index) => adjacent.forEach((other) => {
    edges.set(`${index}:${other}`, vertices.length);
    vertices.push(unit(corners[index].map((value, axis) => (2 * value + corners[other][axis]) / 3)));
  }));
  const faces = corners.map((normal, index) => {
    const tangent = unit(cross(normal, Math.abs(normal[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
    const bitangent = cross(normal, tangent);
    const indices = neighbours[index].map((other) => edges.get(`${index}:${other}`));
    indices.sort((a, b) => Math.atan2(dot(vertices[a], bitangent), dot(vertices[a], tangent)) - Math.atan2(dot(vertices[b], bitangent), dot(vertices[b], tangent)));
    return { indices, dark: true, normal };
  });
  corners.forEach((point, a) => {
    neighbours[a].filter((b) => b > a).forEach((b) => {
      neighbours[b].filter((c) => c > b && neighbours[a].includes(c)).forEach((c) => {
        faces.push({
          indices: [edges.get(`${a}:${b}`), edges.get(`${b}:${a}`), edges.get(`${b}:${c}`), edges.get(`${c}:${b}`), edges.get(`${c}:${a}`), edges.get(`${a}:${c}`)],
          dark: false,
          normal: unit(point.map((value, axis) => value + corners[b][axis] + corners[c][axis])),
        });
      });
    });
  });
  return { vertices, faces };
}

// Sample curved panels rather than a plain sphere, leaving narrow stitched seams.
export function sampleFootball(football, count) {
  let seed = 7;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const particles = [];
  const totalSides = football.faces.reduce((sum, face) => sum + face.indices.length, 0);
  for (const face of football.faces) {
    const perTriangle = Math.round(count / totalSides);
    face.indices.forEach((index, side) => {
      const a = football.vertices[index];
      const b = football.vertices[face.indices[(side + 1) % face.indices.length]];
      for (let sample = 0; sample < perTriangle; sample += 1) {
        const seam = random() < 0.08;
        const radius = seam ? 0.993 : Math.sqrt(random()) * 0.965;
        const along = random();
        const position = unit(face.normal.map((value, axis) => value * (1 - radius) + radius * (a[axis] * (1 - along) + b[axis] * along)));
        particles.push({ position, dark: face.dark, seam, seed: random(), size: 0.45 + random() * 0.7 });
      }
    });
  }
  return particles;
}
