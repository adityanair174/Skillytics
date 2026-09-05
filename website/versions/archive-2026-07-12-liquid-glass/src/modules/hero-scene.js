import * as THREE from 'three';
import { gsap } from 'gsap';

export function initHeroScene({ canvas, data }) {
  if (!canvas) return;

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x000000, 24, 76);

  const frames = (data?.timeline?.frames || []).filter((frame) => frame.players?.length);
  const FIELD_L = data?.timeline?.field?.lengthM ?? data?.proof?.fieldLengthM ?? 37.25;
  const FIELD_W = data?.timeline?.field?.widthM ?? data?.proof?.fieldWidthM ?? 27.75;
  const SCALE = 0.42;
  const L = FIELD_L * SCALE;
  const W = FIELD_W * SCALE;

  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 180);
  camera.position.set(L * 0.9, L * 0.68, W * 1.7);
  camera.lookAt(0, 0, 0);

  scene.add(new THREE.AmbientLight(0xffffff, 0.32));

  const key = new THREE.DirectionalLight(0xffffff, 1.5);
  key.position.set(-L, L * 1.6, W);
  scene.add(key);

  const rim = new THREE.DirectionalLight(0xaaaaaa, 0.68);
  rim.position.set(L, L * 0.7, -W * 1.2);
  scene.add(rim);

  const topLight = new THREE.PointLight(0xffffff, 0.9, L * 2.8);
  topLight.position.set(0, L * 1.1, 0);
  scene.add(topLight);

  const root = new THREE.Group();
  root.rotation.y = -0.14;
  scene.add(root);

  const pitchGroup = new THREE.Group();
  root.add(pitchGroup);

  const pitch = new THREE.Mesh(
    new THREE.PlaneGeometry(L, W, 1, 1),
    new THREE.MeshStandardMaterial({
      color: 0x020202,
      roughness: 0.96,
      metalness: 0.0,
    }),
  );
  pitch.rotation.x = -Math.PI / 2;
  pitchGroup.add(pitch);

  addPitchGrid(pitchGroup, L, W);
  addPitchLines(pitchGroup, L, W);
  addCalibrationAnchors(pitchGroup, L, W);

  const camLeft = makeCameraRig(new THREE.Vector3(-L / 2 - 2.2, 0, W / 2 + 1.8), new THREE.Vector3(0, 1.2, 0), L, W, 0xffffff);
  const camRight = makeCameraRig(new THREE.Vector3(L / 2 + 2.2, 0, W / 2 + 1.8), new THREE.Vector3(0, 1.2, 0), L, W, 0xbdbdbd);
  root.add(camLeft, camRight);

  const playerMeshes = new Map();
  const ballTrail = [];
  const ballTrailLen = 24;

  const ball = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 16, 16),
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: 0xffffff,
      emissiveIntensity: 0.45,
      roughness: 0.22,
    }),
  );
  root.add(ball);

  const ballHalo = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: createHaloTexture(0xffffff),
      transparent: true,
      depthWrite: false,
      opacity: 0.85,
    }),
  );
  ballHalo.scale.set(1.5, 1.5, 1);
  root.add(ballHalo);

  const ballTrailGeo = new THREE.BufferGeometry();
  ballTrailGeo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(ballTrailLen * 3), 3));
  const ballTrailLine = new THREE.Line(
    ballTrailGeo,
    new THREE.LineBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.5,
    }),
  );
  root.add(ballTrailLine);

  function toneForTeam(team) {
    if (team === 1) return 0xf5f5f5;
    if (team === 0) return 0x9b9b9b;
    return 0x5e5e5e;
  }

  function toScene(xM, yM) {
    return {
      x: (xM / FIELD_L - 0.5) * L,
      z: -(yM / FIELD_W - 0.5) * W,
    };
  }

  function ensurePlayer(id, team) {
    if (playerMeshes.has(id)) return playerMeshes.get(id);

    const tone = toneForTeam(team);
    const group = new THREE.Group();
    const visual = makePlayerSilhouette(tone);
    group.add(visual);
    root.add(group);

    const trailLen = 14;
    const trailGeo = new THREE.BufferGeometry();
    trailGeo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(trailLen * 3), 3));
    const trail = new THREE.Line(
      trailGeo,
      new THREE.LineBasicMaterial({
        color: tone,
        transparent: true,
        opacity: team === null ? 0.16 : 0.34,
      }),
    );
    root.add(trail);

    const record = {
      id,
      group,
      visual,
      trail,
      trailLen,
      trailPoints: [],
      last: null,
      bob: Math.random() * Math.PI * 2,
    };
    playerMeshes.set(id, record);
    return record;
  }

  function applyFrame(frame) {
    const seen = new Set();

    for (const player of frame.players || []) {
      const rec = ensurePlayer(player.id, player.team);
      seen.add(player.id);
      const pos = toScene(player.x, player.y);

      if (rec.last) {
        const dx = pos.x - rec.last.x;
        const dz = pos.z - rec.last.z;
        if (Math.hypot(dx, dz) > 0.01) {
          rec.group.rotation.y = Math.atan2(dx, dz);
        }
      }

      rec.group.position.set(pos.x, 0, pos.z);
      rec.group.visible = true;
      rec.trail.visible = true;
      rec.last = pos;

      rec.trailPoints.unshift(pos);
      if (rec.trailPoints.length > rec.trailLen) rec.trailPoints.pop();

      const posAttr = rec.trail.geometry.getAttribute('position');
      for (let i = 0; i < rec.trailLen; i += 1) {
        const point = rec.trailPoints[i] || rec.trailPoints[rec.trailPoints.length - 1] || pos;
        posAttr.array[i * 3] = point.x;
        posAttr.array[i * 3 + 1] = 0.05;
        posAttr.array[i * 3 + 2] = point.z;
      }
      posAttr.needsUpdate = true;
    }

    playerMeshes.forEach((rec, id) => {
      if (!seen.has(id)) {
        rec.group.visible = false;
        rec.trail.visible = false;
      }
    });

    if (frame.ball) {
      const pos = toScene(frame.ball.x, frame.ball.y);
      ball.position.set(pos.x, 0.22, pos.z);
      ballHalo.position.set(pos.x, 0.24, pos.z);
      ball.visible = true;
      ballHalo.visible = true;

      ballTrail.unshift(pos);
      if (ballTrail.length > ballTrailLen) ballTrail.pop();
      const attr = ballTrailLine.geometry.getAttribute('position');
      for (let i = 0; i < ballTrailLen; i += 1) {
        const point = ballTrail[i] || ballTrail[ballTrail.length - 1] || pos;
        attr.array[i * 3] = point.x;
        attr.array[i * 3 + 1] = 0.2;
        attr.array[i * 3 + 2] = point.z;
      }
      attr.needsUpdate = true;
      ballTrailLine.visible = true;
    } else {
      ball.visible = false;
      ballHalo.visible = false;
      ballTrailLine.visible = false;
    }
  }

  const pointer = { x: 0, y: 0 };
  const pointerTarget = { x: 0, y: 0 };
  const heroEl = canvas.parentElement || document.body;

  heroEl.addEventListener('pointermove', (event) => {
    const rect = heroEl.getBoundingClientRect();
    pointerTarget.x = (event.clientX - rect.left) / rect.width - 0.5;
    pointerTarget.y = (event.clientY - rect.top) / rect.height - 0.5;
  });

  function resize() {
    const rect = canvas.getBoundingClientRect();
    renderer.setSize(rect.width, rect.height, false);
    camera.aspect = rect.width / rect.height;
    camera.updateProjectionMatrix();
  }

  window.addEventListener('resize', resize);
  resize();

  const clock = new THREE.Clock();
  let frameIndex = 0;
  let frameTimer = 0;
  const frameInterval = 0.072;

  function tick() {
    const dt = clock.getDelta();
    const t = clock.elapsedTime;
    frameTimer += dt;

    if (frames.length && frameTimer > frameInterval) {
      frameTimer = 0;
      frameIndex = (frameIndex + 1) % frames.length;
      applyFrame(frames[frameIndex]);
    }

    pointer.x += (pointerTarget.x - pointer.x) * 0.045;
    pointer.y += (pointerTarget.y - pointer.y) * 0.045;

    root.rotation.y = -0.14 + Math.sin(t * 0.2) * 0.04;
    topLight.intensity = 0.72 + Math.sin(t * 1.6) * 0.08;

    playerMeshes.forEach((rec) => {
      rec.visual.position.y = Math.sin(t * 5.4 + rec.bob) * 0.025;
    });

    const orbit = t * 0.034;
    camera.position.x = Math.sin(orbit + pointer.x * 0.58) * L * 1.15;
    camera.position.z = Math.cos(orbit + pointer.x * 0.58) * W * 1.62 + W * 0.08;
    camera.position.y = L * 0.68 + pointer.y * -2.2;
    camera.lookAt(0, 0, 0);

    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  if (frames[0]) applyFrame(frames[0]);
  tick();

  gsap.from(camera.position, {
    x: L * 2.1,
    y: L * 1.15,
    z: W * 2.25,
    duration: 2.4,
    ease: 'expo.out',
  });
}

function addPitchGrid(group, L, W) {
  const gridMat = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.08,
  });
  const points = [];
  const xSteps = 12;
  const zSteps = 9;

  for (let i = 0; i <= xSteps; i += 1) {
    const x = -L / 2 + (L / xSteps) * i;
    points.push(new THREE.Vector3(x, 0.006, -W / 2), new THREE.Vector3(x, 0.006, W / 2));
  }

  for (let i = 0; i <= zSteps; i += 1) {
    const z = -W / 2 + (W / zSteps) * i;
    points.push(new THREE.Vector3(-L / 2, 0.006, z), new THREE.Vector3(L / 2, 0.006, z));
  }

  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  group.add(new THREE.LineSegments(geometry, gridMat));
}

function addPitchLines(group, L, W) {
  const lineMat = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.46,
  });

  const addLine = (points, opacity = 0.46) => {
    const mat = lineMat.clone();
    mat.opacity = opacity;
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), mat));
  };

  addLine([
    new THREE.Vector3(-L / 2, 0.02, -W / 2),
    new THREE.Vector3(L / 2, 0.02, -W / 2),
    new THREE.Vector3(L / 2, 0.02, W / 2),
    new THREE.Vector3(-L / 2, 0.02, W / 2),
    new THREE.Vector3(-L / 2, 0.02, -W / 2),
  ], 0.62);

  addLine([new THREE.Vector3(0, 0.02, -W / 2), new THREE.Vector3(0, 0.02, W / 2)], 0.4);

  const circle = [];
  const radius = W * 0.16;
  for (let i = 0; i <= 96; i += 1) {
    const angle = (i / 96) * Math.PI * 2;
    circle.push(new THREE.Vector3(Math.cos(angle) * radius, 0.02, Math.sin(angle) * radius));
  }
  addLine(circle, 0.38);

  const boxW = W * 0.5;
  const boxD = L * 0.14;
  [-1, 1].forEach((side) => {
    const xOuter = side * L / 2;
    const xInner = side * (L / 2 - boxD);
    addLine([
      new THREE.Vector3(xOuter, 0.02, -boxW / 2),
      new THREE.Vector3(xInner, 0.02, -boxW / 2),
      new THREE.Vector3(xInner, 0.02, boxW / 2),
      new THREE.Vector3(xOuter, 0.02, boxW / 2),
    ], 0.34);
  });
}

function addCalibrationAnchors(group, L, W) {
  const mat = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.7,
  });
  const anchorPositions = [
    [-L / 2, -W / 2],
    [0, -W / 2],
    [L / 2, -W / 2],
    [-L / 2, 0],
    [L / 2, 0],
    [-L / 2, W / 2],
    [0, W / 2],
    [L / 2, W / 2],
  ];

  anchorPositions.forEach(([x, z], index) => {
    const size = index % 2 ? 0.22 : 0.16;
    const points = [
      new THREE.Vector3(x - size, 0.045, z),
      new THREE.Vector3(x + size, 0.045, z),
      new THREE.Vector3(x, 0.045, z - size),
      new THREE.Vector3(x, 0.045, z + size),
    ];
    group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), mat));
  });
}

function makeCameraRig(position, target, L, W, color) {
  const group = new THREE.Group();

  const pole = new THREE.Mesh(
    new THREE.CylinderGeometry(0.045, 0.045, 1.8, 6),
    new THREE.MeshStandardMaterial({ color: 0x191919, roughness: 0.5, metalness: 0.3 }),
  );
  pole.position.y = 0.9;
  group.add(pole);

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.42, 0.24, 0.3),
    new THREE.MeshStandardMaterial({ color: 0xe8e8e8, roughness: 0.34, metalness: 0.1 }),
  );
  body.position.y = 1.85;
  group.add(body);

  const coneDepth = L * 0.78;
  const coneWidth = W * 0.86;
  const coneHeight = W * 0.44;
  const apex = new THREE.Vector3(0, 1.85, 0);
  const far1 = new THREE.Vector3(-coneWidth / 2, 1.85 - coneHeight / 2, -coneDepth);
  const far2 = new THREE.Vector3(coneWidth / 2, 1.85 - coneHeight / 2, -coneDepth);
  const far3 = new THREE.Vector3(coneWidth / 2, 1.85 + coneHeight / 2, -coneDepth);
  const far4 = new THREE.Vector3(-coneWidth / 2, 1.85 + coneHeight / 2, -coneDepth);

  const lines = [apex, far1, apex, far2, apex, far3, apex, far4, far1, far2, far2, far3, far3, far4, far4, far1];
  group.add(new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(lines),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.32 }),
  ));

  const faceGeom = new THREE.BufferGeometry();
  const verts = [];
  [
    [apex, far1, far2],
    [apex, far2, far3],
    [apex, far3, far4],
    [apex, far4, far1],
  ].forEach(([a, b, c]) => {
    verts.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
  });
  faceGeom.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  faceGeom.computeVertexNormals();

  group.add(new THREE.Mesh(
    faceGeom,
    new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.045,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  ));

  group.position.copy(position);
  group.lookAt(target);
  return group;
}

function makePlayerSilhouette(tone) {
  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({
    color: tone,
    roughness: 0.55,
    metalness: 0.0,
    emissive: tone,
    emissiveIntensity: 0.05,
  });
  const darkMat = new THREE.MeshBasicMaterial({
    color: 0x000000,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });

  const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.34, 24), darkMat);
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.012;
  group.add(shadow);

  const body = new THREE.Group();
  body.position.y = 0.06;
  group.add(body);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.105, 12, 12), mat);
  head.position.y = 0.72;
  body.add(head);

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.085, 0.32, 4, 8), mat);
  torso.position.y = 0.45;
  body.add(torso);

  const armGeo = new THREE.CylinderGeometry(0.024, 0.024, 0.38, 6);
  const leftArm = new THREE.Mesh(armGeo, mat);
  leftArm.position.set(-0.13, 0.45, 0.02);
  leftArm.rotation.z = 0.42;
  leftArm.rotation.x = 0.18;
  body.add(leftArm);

  const rightArm = new THREE.Mesh(armGeo, mat);
  rightArm.position.set(0.13, 0.45, -0.02);
  rightArm.rotation.z = -0.46;
  rightArm.rotation.x = -0.18;
  body.add(rightArm);

  const legGeo = new THREE.CylinderGeometry(0.028, 0.024, 0.46, 6);
  const leftLeg = new THREE.Mesh(legGeo, mat);
  leftLeg.position.set(-0.06, 0.18, 0.03);
  leftLeg.rotation.z = 0.18;
  body.add(leftLeg);

  const rightLeg = new THREE.Mesh(legGeo, mat);
  rightLeg.position.set(0.07, 0.18, -0.03);
  rightLeg.rotation.z = -0.22;
  body.add(rightLeg);

  body.scale.setScalar(1.12);
  return group;
}

function createHaloTexture(hexColor) {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const c = `#${hexColor.toString(16).padStart(6, '0')}`;
  const gradient = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  gradient.addColorStop(0, `${c}dd`);
  gradient.addColorStop(0.42, `${c}45`);
  gradient.addColorStop(1, `${c}00`);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, size, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  return texture;
}
