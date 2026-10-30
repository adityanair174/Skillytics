import test from 'node:test';
import assert from 'node:assert/strict';
import { createFootball, sampleFootball } from '../src/modules/football-geometry.js';

test('football has a closed classic 32-panel surface', () => {
  const { vertices, faces } = createFootball();
  assert.equal(vertices.length, 60);
  assert.equal(faces.filter((face) => face.dark && face.indices.length === 5).length, 12);
  assert.equal(faces.filter((face) => !face.dark && face.indices.length === 6).length, 20);
  const edges = new Map();
  for (const face of faces) {
    face.indices.forEach((a, index) => {
      const b = face.indices[(index + 1) % face.indices.length];
      const key = [a, b].sort((x, y) => x - y).join(':');
      edges.set(key, (edges.get(key) || 0) + 1);
    });
  }
  assert.equal(edges.size, 90);
  assert.ok([...edges.values()].every((uses) => uses === 2));
  assert.equal(vertices.length - edges.size + faces.length, 2);
});

test('surface particles are finite, spherical and include contrasting panels', () => {
  const particles = sampleFootball(createFootball(), 6200);
  assert.ok(particles.length > 6000 && particles.length < 6500);
  assert.ok(particles.some((particle) => particle.dark));
  assert.ok(particles.some((particle) => !particle.dark));
  for (const particle of particles) {
    assert.ok(particle.position.every(Number.isFinite));
    assert.ok(Math.abs(Math.hypot(...particle.position) - 1) < 1e-12);
  }
});
