import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const CANDIDATES = [process.env.ANATOMY_HOME, join(homedir(), ".claude/skills/anatomy"), join(HERE, "../../../../wheresryan22/anatomy")].filter(Boolean);
const ANATOMY = CANDIDATES.map((p) => resolve(p)).find((p) => existsSync(join(p, "kit/iso-kit.mjs")));
if (!ANATOMY) throw new Error("Anatomy skill not found: set ANATOMY_HOME to the skill folder (npx skills add wheresryan22/anatomy -g -a claude-code)");
const kit = (file) => import(pathToFileURL(join(ANATOMY, file)).href);
const k = await kit("kit/iso-kit.mjs");
const G = await kit("kit/lathe.mjs");
const { tubePieces, tubeSvg } = await kit("kit/tube.mjs");
const A = await kit("kit/audit.mjs");

const THEME = process.argv.includes("--light") ? "light" : "dark";
const SPEC = JSON.parse(readFileSync(join(HERE, "../spec/touchline_cam.json"), "utf8"));
const FIT = JSON.parse(readFileSync(join(HERE, "../cad/out/fit_report.json"), "utf8"));

const W = 600;
const H = 660;
const AZIMUTH = 50;
const ELEVATION = 26;
const RAD = Math.PI / 180;

const BODY = SPEC.body;
const FRONT = SPEC.front;
const JOINT = FRONT.joint;
const CAMS = SPEC.cameras;
const PI5 = SPEC.pi5;
const HAT = SPEC.m2_hat;
const PCH = SPEC.pichondria;
const CAP = SPEC.cap;
const FOOT = SPEC.foot;
const PM = SPEC.pole_mount;
const R_OUT = BODY.front_radius;
const R_IN = R_OUT - BODY.wall;
const TOP = BODY.top_z;
const FLOOR = BODY.floor;
const CLR = SPEC.print.clearance;
const HALF = FRONT.visor_half_angle - CLR / R_OUT / RAD;
const Z_SKIRT = FRONT.skirt_top_z - JOINT.gap / 2;
const Z_BAND = [FRONT.skirt_top_z + JOINT.gap / 2, FRONT.visor_top_z - JOINT.gap / 2];
const Z_BROW = FRONT.visor_top_z + JOINT.gap / 2;
const TOE = CAMS.toe_out;
const HFOV = CAMS.optics.hfov;
const COVERAGE = HFOV + 2 * TOE;
const OVERLAP = HFOV - 2 * TOE;
const ZL = CAMS.lens_axis_z;
const LENS = CAMS.lens;
const LENS_LEN = LENS.holder_h + LENS.barrel_len + LENS.cap_len;
const A_BOARD_FRONT = CAMS.lens_front_radius - LENS_LEN;
const A_BOARD_BACK = A_BOARD_FRONT - CAMS.pcb.t;
const A_PLATE_BACK = A_BOARD_FRONT + CAMS.standoff;
const A_PLATE_FRONT = A_PLATE_BACK + CAMS.plate_t;
const Z_BOARD_BOT = ZL - CAMS.pcb.lens_from_bottom;
const Z_BOARD_TOP = Z_BOARD_BOT + CAMS.pcb.h;
const PUPIL = CAMS.lens_front_radius - CAMS.pupil_behind_front;
const BASELINE = 2 * PUPIL * Math.sin(TOE * RAD);
const REC = SPEC.recording;
const GB_PER_H = (REC.streams * REC.mbps_each * 3600) / 8 / 1000;
const POWER = SPEC.power;
const LOAD_W = (POWER.pi5_typical_w + POWER.nvme_w + POWER.cameras_w) / POWER.converter_eff;
const BATTERY_H = (POWER.bank_wh * POWER.bank_usable) / LOAD_W;
const MASS = (names) => names.reduce((sum, n) => sum + FIT.parts[n].mass_g * FIT.parts[n].qty, 0);
const HEAD_G = MASS(["chassis", "cover", "bench", "cap", "foot", "halo"]);
const CLAMP_G = MASS(["saddle", "bar", "knob"]);

// The clamp, in the head's own frame (z = 0 under the chassis), exactly as cad/build_enclosure.py places it.
const PAN = FOOT.tripod_at;
const Z_FOOT = -FOOT.h;
const Z_PLAT = Z_FOOT - PM.ball_head.height;
const POLE_Y = PAN[1] - PM.pan_offset;
const Y_SAD = POLE_Y + PM.saddle.t;
const Z_SAD = [Z_PLAT - PM.saddle.h, Z_PLAT];
const Z_ROD = (Z_SAD[0] + Z_SAD[1]) / 2;
const ROD_X = PM.rod.spacing / 2;
const PLAT_R = PM.platform.d / 2;
const POLE = { w: PM.demo_pole.w, front: POLE_Y - PM.pad.t, back: POLE_Y - PM.pad.t - PM.demo_pole.d };
const Y_BAR = POLE.back - (PM.pad.t - PM.pad.recess);
const BAR_T = PM.bar.t;

const Z0 = 138;
const zh = (z) => Z0 + z;
const PLATE = { c: [0, -31], r: 118, t: 9 };
const GAUGE = { r0: 56, r1: 74, rim: 80 };
const POLE_TOP = zh(Z_SAD[1]) + 22;

const PIECES = {
  cap: { name: "Sun cap", say: `sun cap · ${CAP.gap} mm shaded air gap · bubble level`, move: [0, 0, 80] },
  cover: { name: "Cover and halo", say: `cover · halo light line on GPIO ${FRONT.halo.gpio} · ${SPEC.vents.exhaust_slots_x.length} roof vents`, move: [0, 0, 70] },
  hat: { name: "M.2 HAT+ and 256 GB NVMe", say: `M.2 HAT+ · 256 GB NVMe · ${(REC.ssd_gb / GB_PER_H).toFixed(0)} h of 2 × ${REC.mbps_each} Mb/s`, move: [0, 0, 24] },
  pi: { name: "Raspberry Pi 5 and Active Cooler", say: `Raspberry Pi 5 · ${LOAD_W.toFixed(1)} W recording · Active Cooler`, move: [0, 0, 12] },
  cameras: { name: "Two IMX708 cameras", say: `2 × IMX708 · ${HFOV}° × ${CAMS.optics.vfov}° each · ${COVERAGE}° together`, move: [0, 0, 28] },
  pichondria: { name: "Pichondria USB-PD to 5 V 5 A", say: `Pichondria · USB-PD in · 5 V 5 A out · ${BATTERY_H.toFixed(1)} h on ${POWER.bank_wh} Wh`, move: [0, 0, 6] },
  bench: { name: "Optical bench and visor", say: `optical bench · ±${TOE}° toe-out · ${BASELINE.toFixed(0)} mm baseline · black visor`, move: [0, 0, 0] },
  clamp: { name: "Pole clamp", say: `pole clamp · ${PM.pole_range.w[0]}–${PM.pole_range.w[1]} mm poles · 2 × M8 · knobs on the pitch side`, move: [0, -30, 0] },
  stand: { name: "Stand", say: "", move: [0, 0, 0] },
};
const STAGGER = ["cap", "cover", "hat", "cameras", "pi", "pichondria", "clamp", "bench", "stand"];
const ORDER = ["cap", "cover", "hat", "pi", "cameras", "pichondria", "bench", "clamp"];
const SPRING = { stagger: 0.045, stiffness: 64, damping: 14.2, substeps: 4 };

const HEAD_TOP = zh(TOP + CAP.gap + CAP.t);
const fitPoints = [];
for (let i = 0; i < 32; i++) {
  const t = (i / 32) * Math.PI * 2;
  fitPoints.push([PLATE.c[0] + PLATE.r * Math.cos(t), PLATE.c[1] + PLATE.r * Math.sin(t), -PLATE.t - 7]);
}
for (const [x, y] of [[-CAP.front_radius, CAP.front_centre_y + CAP.front_radius], [CAP.front_radius, CAP.front_centre_y + CAP.front_radius], [-CAP.front_radius, CAP.rear_y], [CAP.front_radius, CAP.rear_y]]) fitPoints.push([x, y, HEAD_TOP + PIECES.cap.move[2]]);
for (const sx of [-1, 1]) fitPoints.push([sx * (PM.bar.w / 2), Y_BAR - BAR_T + PIECES.clamp.move[1], zh(Z_ROD) + PM.bar.h / 2]);
fitPoints.push([POLE.w / 2, POLE.back, POLE_TOP + 4]);
const P = k.fitProjection(fitPoints, W, H, { pad: 22, azimuth: AZIMUTH, elevation: ELEVATION });
const V = G.viewOf(P);
const L = G.lightOf(P);
const KS = G.scaleOf(P);
const at = (p) => k.iso(p, P);
const S = (paths, style) => k.solidSvg(paths, style);
const Ln = (d, style) => k.lineSvg(d, style);
const Dots = (points, style) => k.dotsSvg(points, style);
const Faded = (list, style) => k.fadedSvg(list, style);
const path3 = (points, closed = false) => k.pathOf(points.map(at), closed);
const polar = (th, r) => [r * Math.sin(th * RAD), r * Math.cos(th * RAD)];
const arcPts = (r, th0, th1, n) => Array.from({ length: n + 1 }, (_, i) => polar(th0 + ((th1 - th0) * i) / n, r));
const sectorRing = (rIn, rOut, th0, th1, n = 48) => [...arcPts(rOut, th0, th1, n), ...arcPts(rIn, th1, th0, n)];
const f2 = (v) => Math.round(v * 100) / 100;
const rect = (u0, u1, v0, v1) => [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
function roundRect(u0, u1, v0, v1, r, n = 6) {
  const pts = [];
  const corners = [[u1 - r, v0 + r, -90], [u1 - r, v1 - r, 0], [u0 + r, v1 - r, 90], [u0 + r, v0 + r, 180]];
  for (const [cu, cv, start] of corners) for (let i = 0; i <= n; i++) {
    const t = (start + (90 * i) / n) * RAD;
    pts.push([cu + r * Math.cos(t), cv + r * Math.sin(t)]);
  }
  return pts;
}
function arc3(p0, pm, p1, n) {
  // points on the circle through p0, pm and p1, from p0 to p1
  const [ax, ay] = p0;
  const [bx, by] = pm;
  const [cx, cy] = p1;
  const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
  const ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d;
  const uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d;
  const r = Math.hypot(ax - ux, ay - uy);
  const a0 = Math.atan2(ay - uy, ax - ux);
  const ccw = (to) => (to - a0 + 4 * Math.PI) % (2 * Math.PI);
  let sweep = ccw(Math.atan2(cy - uy, cx - ux));
  if (ccw(Math.atan2(by - uy, bx - ux)) > sweep) sweep -= 2 * Math.PI;
  return Array.from({ length: n + 1 }, (_, i) => {
    const a = a0 + (sweep * i) / n;
    return [ux + r * Math.cos(a), uy + r * Math.sin(a)];
  });
}

function dRing(Rf, rearY, rr, inset = 0, n = 64, frontY = 0) {
  const r = Rf - inset;
  const rear = rearY + inset;
  const c = Math.max(rr - inset, 0.5);
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const t = (i / n) * Math.PI;
    pts.push([r * Math.cos(t), frontY + r * Math.sin(t)]);
  }
  for (let i = 0; i <= 8; i++) {
    const t = Math.PI + ((i / 8) * Math.PI) / 2;
    pts.push([-r + c + c * Math.cos(t), rear + c + c * Math.sin(t)]);
  }
  for (let i = 0; i <= 8; i++) {
    const t = 1.5 * Math.PI + ((i / 8) * Math.PI) / 2;
    pts.push([r - c + c * Math.cos(t), rear + c + c * Math.sin(t)]);
  }
  return pts;
}

const R = A.recorder(P, { order: STAGGER, spring: SPRING });
const record = R.solid;
const back = [];

function put(piece, name, ref, svg, shapes = [], { bias = 0, move, ride, cls = "", attrs = "", route, chunk } = {}) {
  return R.put({ piece, ride: ride ?? piece, name, at: ref, bias, svg, move: move ?? PIECES[piece].move, shapes, cls, attrs, route, chunk });
}
const named = (piece, name) => (name.includes(".") ? name : `${piece}.${name}`);
function slab(piece, name, plan, z0, z1, style = {}, { steps = 4, bevel = 0, extra = "", inner = "", bias = 0, cls = "", owner } = {}) {
  const shape = record(A.slab(plan, z0, z1 - z0, { name: named(piece, name), ...(owner ? { owner } : {}) }, steps));
  return put(piece, named(piece, name), [plan.x + plan.w / 2, plan.y + plan.d / 2, (z0 + z1) / 2], S(k.slabOf(plan, z0, z1 - z0, P, steps, bevel), { tone: "mid", ...style, inner }) + extra, [shape], { bias, cls });
}
function boxXYZ(piece, name, [x0, y0, z0], [x1, y1, z1], style = {}, opts = {}) {
  return slab(piece, name, { x: Math.min(x0, x1), y: Math.min(y0, y1), w: Math.abs(x1 - x0), d: Math.abs(y1 - y0), r: opts.r ?? 0.4 }, Math.min(z0, z1), Math.max(z0, z1), style, { steps: 2, ...opts });
}
function ringSolid(piece, name, ring, z0, z1, style = {}, { convex = false, bevel = 0, extra = "", inner = "", bias = 0, cls = "", ref, wrap } = {}) {
  const shape = record(A.extruded(ring, z0, z1 - z0, { name: named(piece, name) }));
  const cx = ring.reduce((s, p) => s + p[0], 0) / ring.length;
  const cy = ring.reduce((s, p) => s + p[1], 0) / ring.length;
  let svg = S(k.extrude(ring, z0, z1 - z0, P, { convex, bevel }), { tone: "mid", ...style, inner }) + extra;
  if (wrap) svg = wrap(svg);
  return put(piece, named(piece, name), ref ?? [cx, cy, (z0 + z1) / 2], svg, [shape], { bias, cls });
}
function cyl(piece, name, cx, cy, r, z0, z1, style = {}, { steps = 32, bevel = 0, extra = "", inner = "", bias = 0, cls = "", owner } = {}) {
  const shape = record(A.cylinder(cx, cy, r, z0, z1 - z0, { name: named(piece, name), ...(owner ? { owner } : {}) }));
  return put(piece, named(piece, name), [cx, cy, (z0 + z1) / 2], S(k.cylinder(cx, cy, r, z0, z1 - z0, P, steps, bevel), { tone: "mid", ...style, inner }) + extra, [shape], { bias, cls });
}
function prism(piece, name, F, poly, s0, s1, style = {}, { extra = "", inner = "", bias = 0, cls = "", cut, owner } = {}) {
  const meta = { name: named(piece, name), ...(cut ? { cut } : {}), ...(owner ? { owner } : {}) };
  const shape = record(A.prism(F, poly, s0, s1, meta));
  const cx = poly.reduce((s, p) => s + p[0], 0) / poly.length;
  const cy = poly.reduce((s, p) => s + p[1], 0) / poly.length;
  const ref = G.add3(G.add3(G.add3(F.o, G.mul3(F.a, (s0 + s1) / 2)), G.mul3(F.u, cx)), G.mul3(F.v, cy));
  return put(piece, named(piece, name), ref, S(G.prismOf(F, poly, s0, s1, P), { tone: "mid", ...style, inner }) + extra, [shape], { bias, cls });
}
// An extruded polygon with notches (a star knob, the arm's swept underside, the dovetail foot). G.prismOf fills the
// hull, which bridges every notch, so this paints the visible faces far to near, each with its own outline edges.
function prismNC(piece, name, F, poly, s0, s1, { tone = "mid", extra = "", inner = "", bias = 0, cls = "", cut, owner, hidden = [], ref: at0, wrap } = {}) {
  const meta = { name: named(piece, name), ...(cut ? { cut } : {}), ...(owner ? { owner } : {}) };
  const shape = record(A.prism(F, poly, s0, s1, meta));
  let svg = ncSolid(F, poly, s0, s1, { tone, inner, hidden }) + extra;
  if (wrap) svg = wrap(svg);
  const cx = poly.reduce((sum, q) => sum + q[0], 0) / poly.length;
  const cy = poly.reduce((sum, q) => sum + q[1], 0) / poly.length;
  const ref = at0 ?? G.add3(G.add3(G.add3(F.o, G.mul3(F.a, (s0 + s1) / 2)), G.mul3(F.u, cx)), G.mul3(F.v, cy));
  return put(piece, named(piece, name), ref, svg, [shape], { bias, cls });
}
function ncSolid(F, poly, s0, s1, { tone = "mid", inner = "", hidden = [] } = {}) {
  const area = poly.reduce((sum, [x0, y0], i) => {
    const [x1, y1] = poly[(i + 1) % poly.length];
    return sum + x0 * y1 - x1 * y0;
  }, 0);
  const ring = area > 0 ? poly : [...poly].reverse();
  const n = ring.length;
  const hide = new Set(hidden.map((j) => (area > 0 ? j : n - 2 - j)).map((j) => (j + n) % n));
  const at3 = (s, [x, y]) => G.add3(G.add3(G.add3(F.o, G.mul3(F.a, s)), G.mul3(F.u, x)), G.mul3(F.v, y));
  const lo = ring.map((p) => at3(s0, p));
  const hi = ring.map((p) => at3(s1, p));
  const faces = [];
  for (let j = 0; j < n; j++) {
    const j1 = (j + 1) % n;
    const [x0, y0] = ring[j];
    const [x1, y1] = ring[j1];
    const normal = G.unit3(G.add3(G.mul3(F.u, y1 - y0), G.mul3(F.v, -(x1 - x0))));
    faces.push({ ids: [`l${j}`, `l${j1}`, `h${j1}`, `h${j}`], pts: [lo[j], lo[j1], hi[j1], hi[j]], normal, hidden: hide.has(j) });
  }
  faces.push({ ids: ring.map((_, j) => `l${j}`), pts: lo, normal: G.mul3(F.a, -1) });
  faces.push({ ids: ring.map((_, j) => `h${j}`), pts: hi, normal: F.a });
  const seen = faces.filter((f) => G.dot3(f.normal, V) > 1e-6 || f.hidden);
  const owners = new Map();
  for (const f of seen) f.ids.forEach((id, i) => {
    const key = [id, f.ids[(i + 1) % f.ids.length]].sort().join("|");
    owners.set(key, [...(owners.get(key) || []), f]);
  });
  const depth = (f) => G.dot3(f.pts.reduce((s, p) => G.add3(s, p), [0, 0, 0]), V) / f.pts.length;
  const parts = [];
  const fill = [];
  let run = null;
  const flush = () => {
    if (run) parts.push(run.band === 4 ? `<path class="iso-top" d="${run.d}"/>` : `<path class="iso-shade" data-shade="${run.band}" d="${run.d}"/>`);
    run = null;
  };
  for (const f of [...seen].filter((g) => !g.hidden).sort((a, b) => depth(a) - depth(b))) {
    const d = path3(f.pts, true);
    fill.push(d);
    const band = G.bandOf(G.dot3(f.normal, L));
    // neighbouring facets of one tone share a path, so no anti-aliased hairline shows between them
    if (run && run.band === band) run.d += d;
    else {
      flush();
      run = { band, d };
    }
    const edges = [];
    const creases = [];
    f.ids.forEach((id, i) => {
      const j = (i + 1) % f.ids.length;
      const key = [id, f.ids[j]].sort().join("|");
      const list = owners.get(key);
      const seg = path3([f.pts[i], f.pts[j]]);
      if (list.length === 1) edges.push(seg);
      else if (list[0] === f && !list[1].hidden && G.dot3(list[0].normal, list[1].normal) < Math.cos(0.35)) creases.push(seg);
    });
    if (creases.length || edges.length) flush();
    if (creases.length) parts.push(`<path class="iso-line iso-crease" data-tone="faint" d="${creases.join("")}"/>`);
    if (edges.length) parts.push(`<path class="iso-line iso-edge" data-tone="${tone}" d="${edges.join("")}"/>`);
  }
  flush();
  return `<g class="iso-solid" data-seamless=""><path class="iso-fill" d="${fill.join("")}"/>${parts.join("")}${inner}</g>`;
}
function turned(piece, name, F, profile, style = {}, { extra = "", inner = "", bias = 0, cls = "", smooth, steps, rims, bevel = 0, owner, cut } = {}) {
  const opts = { bevel, ...(smooth !== undefined ? { smooth } : {}), ...(steps ? { steps } : {}), ...(rims ? { rims } : {}) };
  const shape = record(A.solid(F, profile, { name: named(piece, name), ...(owner ? { owner } : {}), ...(cut ? { cut } : {}) }));
  const mid = (profile[0][0] + profile[profile.length - 1][0]) / 2;
  return put(piece, named(piece, name), G.add3(F.o, G.mul3(F.a, mid)), S(G.solidOf(profile, F, P, opts), { tone: "mid", ...style, inner }) + extra, [shape], { bias, cls });
}
function disc(piece, name, F, s0, s1, r, style = {}, options = {}) {
  return turned(piece, name, F, [[s0, r], [s1, r]], style, options);
}
function ball(piece, name, c, r, style = {}, { bias = 0, extra = "", cls = "", owner } = {}) {
  const shape = record(A.ball(c, r, { name: named(piece, name), ...(owner ? { owner } : {}) }));
  return put(piece, named(piece, name), c, S(G.sphereOf(c, r, P, { steps: 40 }), { tone: "mid", ...style }) + extra, [shape], { bias, cls });
}
const camAxis = (yaw) => [Math.sin(yaw * RAD), Math.cos(yaw * RAD), 0];
const camU = (yaw) => [Math.cos(yaw * RAD), -Math.sin(yaw * RAD), 0];
const camFrame = (yaw) => G.frameOf([0, 0, Z0], camAxis(yaw), camU(yaw), [0, 0, 1]);
const lensFrame = (yaw) => G.frameOf([0, 0, Z0 + ZL], camAxis(yaw), camU(yaw), [0, 0, 1]);
const camPoint = (yaw, s, u, v) => G.add3(G.add3(G.add3([0, 0, Z0], G.mul3(camAxis(yaw), s)), G.mul3(camU(yaw), u)), [0, 0, v]);
const YAWS = { cam0: -TOE, cam1: TOE };
const alongY = (x, z) => G.frameOf([x, 0, z], [0, 1, 0], [1, 0, 0], [0, 0, 1]);
const alongX = (y, z) => G.frameOf([0, y, z], [1, 0, 0], [0, 1, 0], [0, 0, 1]);

const CABLES = [];
function cable(piece, name, points, r = 0.6, { tone = "mid", bend = 3, ends = [true, true], shells = [false, false], free = [false, false], rings, maxLength = 14, bias = 0.05, limp = true, move, ride, bundle, touch } = {}) {
  const route = G.fillet(points, Math.max(bend, r * 2.6), 10, { P, tube: r });
  const total = G.pathLength(route);
  const SHELL = Math.max(2.2, r * 2.6);
  const gaps = [...(shells[0] ? [[0, SHELL]] : []), ...(shells[1] ? [[total - SHELL, total]] : [])];
  const full = named(piece, name);
  const mv = move ?? PIECES[piece].move;
  R.route(full, route, r, { gaps, limp, touch, bundle, free, rims: shells.map((on) => (on ? r * 1.9 : r)), piece, move: mv, ride: ride ?? piece });
  CABLES.push(full);
  tubePieces(route, r, P, { maxLength, spacing: Math.max(0.6, Math.min(1.6, r)), gaps, ...(rings ? { rings } : {}) }).forEach((pc, index) =>
    put(piece, `${full}:${index}`, pc.mid, tubeSvg(pc, { tone }), [A.tube(pc.points, pc.radii)], { bias, move: mv, ride, route: full, chunk: index }),
  );
  [0, 1].forEach((index) => {
    const end = index ? route[route.length - 1] : route[0];
    if (shells[index]) {
      const tangent = G.tangentAlong(route, index ? total : 0);
      const F = G.frameAlong(end, tangent);
      const [s0, s1] = index ? [-SHELL, 0] : [0, SHELL];
      const shape = record(A.disc(F, s0, s1, r * 1.9, { name: `${full}.shell${index}`, owner: full }));
      put(piece, `${full}.shell${index}`, G.add3(end, G.mul3(tangent, (s0 + s1) / 2)), S(G.disc(s0, s1, r * 1.9, F, P, { steps: 24, bevel: 0.2 }), { tone: "mid" }), [shape], { bias: bias + 0.1, move: mv, ride });
    } else if (ends[index]) {
      const size = Math.max(0.5, r * KS * 0.9);
      put(piece, `${full}.end${index}`, end, Dots([at(end)], { size, tone: "hi" }), [A.ball(end, size / KS, { name: `${full}.end${index}`, owner: full })], { bias: bias + 0.15, move: mv, ride });
    }
  });
  return route;
}

function ribbon(piece, name, legs, width, { t = 0.35, tone = "hi", bias = 0, move, ride } = {}) {
  const shapes = [];
  const drawn = [];
  legs.forEach(([p0, p1, across], index) => {
    const along = G.unit3(G.sub3(p1, p0));
    const u = G.unit3(across);
    const n = G.unit3(G.cross3(along, u));
    const F = G.frameOf(p0, along, u, n);
    const len = G.len3(G.sub3(p1, p0));
    const poly = rect(-width / 2, width / 2, -t / 2, t / 2);
    shapes.push(record(A.prism(F, poly, 0, len, { name: `${named(piece, name)}.${index}`, limp: true })));
    drawn.push({ depth: G.dot3(G.add3(p0, G.mul3(along, len / 2)), V), svg: S(G.prismOf(F, poly, 0, len, P), { tone, crease: "none" }) });
  });
  const svg = drawn.sort((a, b) => a.depth - b.depth).map((d) => d.svg).join("");
  return put(piece, named(piece, name), legs[Math.floor(legs.length / 2)][0], svg, shapes, { bias, move, ride, cls: "tc-ffc" });
}
const ZF = G.frameOf([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]);

// ------------------------------------------------------------------ stand: plate and field gauge

const byDepth = (pts) => [...pts].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));
{
  const [px, py] = PLATE.c;
  back.push(`<path class="iso-halo" d="${k.cylinder(px, py, PLATE.r, -PLATE.t - 7, PLATE.t, P, 96).fill}"/>`);
  for (const [x, y] of byDepth([45, 135, 225, 315].map((a) => [px + 100 * Math.cos(a * RAD), py + 100 * Math.sin(a * RAD)]))) {
    back.push(S(k.cylinder(x, y, 8.5, -PLATE.t - 7, 1.6, P, 36), { tone: "lo" }));
    back.push(S(k.cylinder(x, y, 6.6, -PLATE.t - 5.4, 5.4, P, 36), { tone: "mid" }));
    record(A.cylinder(x, y, 8.5, -PLATE.t - 7, 7, { name: "stand.plate-foot", ground: true }));
  }
  back.push(S(k.cylinder(px, py, PLATE.r, -PLATE.t, PLATE.t, P, 180, 1.4), { tone: "mid", inner: Ln(k.sideArc(px, py, PLATE.r, -PLATE.t / 2, P, 72), { tone: "faint" }) }));
  record(A.cylinder(px, py, PLATE.r, -PLATE.t, PLATE.t, { name: "stand.plate", ground: true }));
  back.push(Ln(k.ring(px, py, PLATE.r - 3.5, 0, P, 180), { tone: "faint" }));
  const inlay = (th0, th1, cls) => `<g class="${cls}">${S(k.extrude(sectorRing(GAUGE.r0, GAUGE.r1, th0, th1, 48), 0, 0.4, P, { convex: false }), { tone: "lo", flat: true, crease: "none" })}</g>`;
  const e = HFOV / 2;
  back.push(inlay(-TOE - e, -(e - TOE), "tc-field"), inlay(-(e - TOE), e - TOE, "tc-field tc-overlap"), inlay(e - TOE, TOE + e, "tc-field"));
  back.push(Ln(k.ring(0, 0, GAUGE.rim, 0, P, 180), { tone: "lo" }));
  const minor = [];
  const major = [];
  for (let a = -90; a <= 90; a += 2) {
    const big = a % 10 === 0;
    (big ? major : minor).push(k.lineOnTop(polar(a, GAUGE.rim), polar(a, GAUGE.rim - (big ? 4.4 : 2.2)), 0, P));
  }
  // the scale is a strip: major ticks run edge to edge, minor ones hang from the rim
  back.push(Ln(k.pathOf(arcPts(GAUGE.rim - 4.4, -90, 90, 90).map(([x, y]) => at([x, y, 0]))), { tone: "lo" }));
  back.push(Ln(minor.join(""), { tone: "lo" }), Ln(major.join(""), { tone: "mid" }));
  back.push(Ln(k.lineOnTop(polar(0, GAUGE.rim), polar(0, GAUGE.rim - 7), 0, P), { tone: "hi" }));
  const edges = [-TOE - e, -(e - TOE), e - TOE, TOE + e].map((a) => k.lineOnTop(polar(a, GAUGE.r0), polar(a, GAUGE.rim), 0.4, P));
  back.push(Ln(edges.join(""), { tone: "mid" }));
  const screws = [160, 20, 228, 312].map((a) => [px + 109 * Math.cos(a * RAD), py + 109 * Math.sin(a * RAD)]);
  back.push(Ln(screws.map(([x, y]) => k.ring(x, y, 2.4, 0, P, 18)).join(""), { tone: "lo" }), Dots(screws.map(([x, y]) => at([x, y, 0])), { size: 0.55 }));
  const label = { x: -92, y: -64, w: 36, d: 15, r: 1.4 };
  back.push(S(k.slabOf(label, 0, 0.8, P, 3), { tone: "lo", crease: "none" }));
  back.push(Ln(k.planOutline(k.insetPlan(label, 1.5), 0.8, P, 3), { tone: "faint" }));
  back.push(Ln([23, 16, 19].map((w, i) => k.lineOnTop([label.x + 4, label.y + 4 + i * 3.3], [label.x + 4 + w, label.y + 4 + i * 3.3], 0.8, P)).join(""), { tone: "lo", free: true }));
  back.push(Dots([at([label.x + label.w - 2.8, label.y + 2.8, 0.8]), at([label.x + label.w - 2.8, label.y + label.d - 2.8, 0.8])], { size: 0.45 }));
}

// ------------------------------------------------------------------ stand: RHS pole on its flange

const POLE_C = [0, (POLE.front + POLE.back) / 2];
{
  const flange = { x: -40, y: POLE_C[1] - 28, w: 80, d: 56, r: 4 };
  slab("stand", "stand.flange", flange, 0, 6, { tone: "mid" }, { bevel: 0.6 });
  for (const [x, y] of byDepth([[-35, POLE_C[1] - 23], [35, POLE_C[1] - 23], [-35, POLE_C[1] + 23], [35, POLE_C[1] + 23]])) {
    cyl("stand", "stand.flange-bolt", x, y, 3.6, 6, 9.2, { tone: "mid" }, { steps: 6, extra: Dots([at([x, y, 9.2])], { size: 0.45 }) });
  }
  const pole = { x: -POLE.w / 2, y: POLE.back, w: POLE.w, d: POLE.front - POLE.back, r: 3 };
  const seam = Ln(path3([[POLE.w / 2, POLE.back + 13, 6], [POLE.w / 2, POLE.back + 13, POLE_TOP]]), { tone: "faint" });
  slab("stand", "stand.pole", pole, 6, POLE_TOP, { tone: "mid" }, { steps: 4, inner: seam });
  slab("stand", "stand.pole-cap", { x: pole.x - 0.6, y: pole.y - 0.6, w: pole.w + 1.2, d: pole.d + 1.2, r: 3.4 }, POLE_TOP, POLE_TOP + 3.5, { tone: "lo" }, { steps: 4, bevel: 0.8, cls: "tc-black" });
}

// ------------------------------------------------------------------ stand: saddle with its paddle arm, rods, knobs

const rodHole = (x, r) => A.disc(alongY(x, zh(Z_ROD)), Y_BAR - BAR_T - 30, Y_SAD + 60, r, { name: "hole" });
const hexHole = (x, y0, y1) => A.disc(alongY(x, zh(Z_ROD)), y0, y1, 7.7, { name: "pocket" });
{
  const pw = PM.pad.w / 2;
  boxXYZ("stand", "stand.saddle-pad", [-pw, POLE.front, zh(Z_SAD[0]) + 5], [pw, POLE_Y, zh(Z_SAD[1]) - 5], { tone: "lo" }, { cls: "tc-black" });
  const sw = PM.saddle.w / 2;
  prism("stand", "stand.saddle", alongY(0, 0), roundRect(-sw, sw, zh(Z_SAD[0]), zh(Z_SAD[1]), 6), POLE_Y, Y_SAD, { tone: "mid" }, { cut: [rodHole(-ROD_X, 4.2), rodHole(ROD_X, 4.2)], owner: "stand.saddle" });
  // the paddle: the arm's top 10 mm, flaring on tangents from the saddle into the round platform
  const aw = PM.arm.w / 2;
  const t = PM.platform.t;
  const ang = Math.atan2(Y_SAD - PAN[1], aw - PAN[0]) + Math.acos(PLAT_R / Math.hypot(aw - PAN[0], Y_SAD - PAN[1]));
  const paddle = [[-aw, Y_SAD], [aw, Y_SAD]];
  for (let i = 0; i <= 40; i++) {
    const a = ang + ((Math.PI - 2 * ang) * i) / 40;
    paddle.push([PAN[0] + PLAT_R * Math.cos(a), PAN[1] + PLAT_R * Math.sin(a)]);
  }
  ringSolid("stand", "stand.paddle", paddle, zh(Z_PLAT - t), zh(Z_PLAT), { tone: "mid" }, { convex: true, bevel: 0.8 });
  // the web under it: a deep seat round the bolt, then a concave sweep back to the saddle
  const zr = zh(Z_PLAT - PM.arm.depth_root);
  const zt = zh(Z_PLAT - PM.arm.depth_tip);
  const sweep = arc3([PAN[1] - 12, zt], [(PAN[1] - 12 + Y_SAD) / 2, (zt + zr) / 2 + 3], [Y_SAD, zr], 10);
  const web = [[Y_SAD, zh(Z_PLAT - t)], [PAN[1] + 14, zh(Z_PLAT - t)], [PAN[1] + 6, zt], ...sweep];
  const HF = G.frameAlong([aw, Y_SAD + 16, zh(Z_PLAT - 14)], [1, 0, 0]);
  const tether = `<path class="tc-glass" d="${G.circleOf(HF, 0, PM.tether_d / 2, P)}"/>` + Ln(G.circleOf(HF, 0, PM.tether_d / 2, P), { tone: "lo" });
  prismNC("stand", "stand.web", alongX(0, 0), web, -aw, aw, { tone: "mid", extra: tether, owner: "stand.saddle" });
  for (const sx of [-1, 1]) {
    const x = sx * ROD_X;
    const tag = sx < 0 ? "L" : "R";
    const RF = alongY(x, zh(Z_ROD));
    // only the spans you can see: beside the pole, out of the knob, and out of the bar's nut
    disc("stand", `stand.rod${tag}`, RF, Y_BAR, POLE_Y, PM.rod.d / 2, { tone: "mid" }, { steps: 20 });
    disc("stand", `stand.rod-tip${tag}`, RF, Y_SAD + PM.knob.t + 6, Y_SAD + PM.knob.t + 9, PM.rod.d / 2, { tone: "mid" }, { steps: 20 });
    // star knob on the saddle's front face: five round lobes and tangent valleys round the M8 nut it carries
    const n = PM.knob.lobes;
    const rl = 7;
    const rc = PM.knob.d / 2 - rl;
    const rv = 5;
    const h = Math.PI / n;
    const dv = rc * Math.cos(h) + Math.sqrt((rl + rv) ** 2 - (rc * Math.sin(h)) ** 2);
    const star = [];
    const touch = (lc, vc) => {
      const dx = vc[0] - lc[0];
      const dz = vc[1] - lc[1];
      const k2 = rl / Math.hypot(dx, dz);
      return [lc[0] + dx * k2, lc[1] + dz * k2];
    };
    const at2 = (r, a) => [x + r * Math.cos(a), zh(Z_ROD) + r * Math.sin(a)];
    for (let i = 0; i < n; i++) {
      const a = 2 * h * i + Math.PI / 2;
      const lc = at2(rc, a);
      const tip = [lc[0] + rl * Math.cos(a), lc[1] + rl * Math.sin(a)];
      star.push(...arc3(touch(lc, at2(dv, a - h)), tip, touch(lc, at2(dv, a + h)), 8).slice(0, -1));
      star.push(...arc3(touch(lc, at2(dv, a + h)), at2(dv - rv, a + h), touch(at2(rc, a + 2 * h), at2(dv, a + h)), 4).slice(0, -1));
    }
    prismNC("stand", `stand.knob${tag}`, alongY(0, 0), star, Y_SAD, Y_SAD + PM.knob.t, { tone: "mid", cls: "tc-black", cut: [rodHole(x, 4.2)], owner: `stand.knob${tag}` });
    turned("stand", `stand.knob-boss${tag}`, RF, [[Y_SAD + PM.knob.t, 9], [Y_SAD + PM.knob.t + 5, 9], [Y_SAD + PM.knob.t + 6, 8]], { tone: "mid" }, { cls: "tc-black", cut: [rodHole(x, 4.2)], owner: `stand.knob${tag}` });
  }
}

// ------------------------------------------------------------------ clamp: rear bar with its pad and captured nuts

{
  const bw = PM.bar.w / 2;
  const bh = PM.bar.h / 2;
  const pockets = [-1, 1].map((sx) => hexHole(sx * ROD_X, Y_BAR - BAR_T - 0.1, Y_BAR - BAR_T + 6.8));
  prism("clamp", "clamp.bar", alongY(0, 0), roundRect(-bw, bw, zh(Z_ROD) - bh, zh(Z_ROD) + bh, 6), Y_BAR - BAR_T, Y_BAR, { tone: "mid" }, { cut: [rodHole(-ROD_X, 4.3), rodHole(ROD_X, 4.3), ...pockets] });
  const pw = PM.pad.w / 2;
  boxXYZ("clamp", "clamp.pad", [-pw, Y_BAR, zh(Z_ROD) - bh + 6], [pw, POLE.back, zh(Z_ROD) + bh - 6], { tone: "lo" }, { cls: "tc-black" });
}

// ------------------------------------------------------------------ stand: ball head and Arca-Swiss clamp

{
  const [cx, cy] = PAN;
  const F = G.frameOf([cx, cy, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]);
  const BH = PM.ball_head;
  const zb = zh(Z_PLAT);
  const owner = "stand.ballhead";
  turned("stand", "stand.pan-base", F, [[zb, BH.base_d / 2], [zb + 10.5, BH.base_d / 2], [zb + 12, BH.base_d / 2 - 1.5]], { tone: "mid" }, { cls: "tc-black", owner, extra: Faded(G.ribsOf(F, zb + 1.2, zb + 9.5, BH.base_d / 2, 80, P, { fade: [0.1, 0.55], seams: true }), { tone: "lo" }) });
  const KF = G.frameAlong([cx + BH.base_d / 2, cy, zb + 7], [1, 0, 0]);
  disc("stand", "stand.pan-knob", KF, -0.4, 6, 3.4, { tone: "mid" }, { cls: "tc-black", owner, extra: Faded(G.ribsOf(KF, 0.4, 5.6, 3.4, 18, P, { fade: [0.1, 0.55], seams: true }), { tone: "lo" }) });
  ball("stand", "stand.ball", [cx, cy, zb + 24], 12, { tone: "hi" }, { owner });
  const clampZ = zh(Z_FOOT) - BH.clamp[2];
  const clamp = { x: cx - BH.clamp[0] / 2, y: cy - BH.clamp[1] / 2, w: BH.clamp[0], d: BH.clamp[1], r: 3 };
  slab("stand", "stand.clamp", clamp, clampZ, zh(Z_FOOT), { tone: "mid" }, { steps: 4, bevel: 0.6, cls: "tc-black", owner, inner: Ln(k.sideSeam(clamp, clampZ + 4.5, P, 4), { tone: "faint" }) });
  for (const side of [-1, 1]) {
    const xa = cx + side * (FOOT.bottom_w / 2 + 0.6);
    const xb = cx + side * (BH.clamp[0] / 2);
    boxXYZ("stand", `stand.jaw${side < 0 ? "L" : "R"}`, [Math.min(xa, xb), clamp.y, zh(Z_FOOT)], [Math.max(xa, xb), clamp.y + clamp.d, zh(Z_FOOT) + 6], { tone: "mid" }, { bevel: 0.4, cls: "tc-black", owner, extra: side > 0 ? Dots([at([xb - 2, clamp.y + 4, zh(Z_FOOT) + 6]), at([xb - 2, clamp.y + clamp.d - 4, zh(Z_FOOT) + 6])], { size: 0.45 }) : "" });
  }
  const JF = G.frameAlong([cx + BH.clamp[0] / 2, cy, clampZ + BH.clamp[2] / 2], [1, 0, 0]);
  disc("stand", "stand.clamp-neck", JF, 0, 3, 2.4, { tone: "mid" }, { cls: "tc-black", owner });
  disc("stand", "stand.clamp-knob", JF, 3, 11, 6, { tone: "mid" }, { cls: "tc-black", owner, extra: Faded(G.ribsOf(JF, 3.4, 10.6, 6, 30, P, { fade: [0.1, 0.55], seams: true }), { tone: "lo" }) });
}

// ------------------------------------------------------------------ head: Arca foot and chassis (static)

{
  const hwF = FOOT.bottom_w / 2;
  const nw = FOOT.neck_w / 2;
  const h = FOOT.h;
  const prof = [[-hwF, -h], [hwF, -h], [hwF, -h + FOOT.vertical], [nw, -h + FOOT.vertical + FOOT.bevel], [nw, 0], [-nw, 0], [-nw, -h + FOOT.vertical + FOOT.bevel], [-hwF, -h + FOOT.vertical]];
  const F = G.frameOf([0, FOOT.y[0], Z0], [0, 1, 0], [1, 0, 0], [0, 0, 1]);
  prismNC("stand", "stand.foot-dovetail", F, prof, 0, FOOT.y[1] - FOOT.y[0], { tone: "lo", cls: "tc-black" });
}

const PI_HOLES = PI5.holes.map(([xb, yb]) => [PI5.pcie_end_x - xb, PI5.hdmi_edge_y - yb]);
function slotPts(x, y0, y1, w, n = 8) {
  const r = w / 2;
  const pts = [];
  for (let i = 0; i <= n; i++) pts.push([x + r * Math.cos(Math.PI + (i / n) * Math.PI), y1 - r + r * Math.sin(Math.PI + (i / n) * Math.PI) * -1]);
  for (let i = 0; i <= n; i++) pts.push([x + r * Math.cos((i / n) * Math.PI), y0 + r - r * Math.sin((i / n) * Math.PI)]);
  return pts;
}
{
  const inset = BODY.wall + CLR;
  const v = SPEC.vents;
  const slots = v.intake_slots_x.map((x) => k.onTop(slotPts(x, v.intake_y[0], v.intake_y[1], v.slot_w), Z0 + FLOOR, P, true)).join("");
  ringSolid("stand", "stand.chassis", dRing(R_OUT, BODY.rear_y, BODY.rear_corner_radius, BODY.wall), Z0, Z0 + FLOOR, { tone: "mid" }, { convex: true, extra: Ln(slots, { tone: "faint" }) });
  for (const [a0, a1] of [[-HALF, -47], [-47, -10], [-10, 10], [10, 47], [47, HALF]]) {
    const n = 16;
    const hidden = [...(a1 < HALF ? [n] : []), ...(a0 > -HALF ? [2 * n + 1] : [])];
    prismNC("stand", "stand.skirt", ZF, sectorRing(R_IN, R_OUT, a0, a1, n), Z0, zh(Z_SKIRT), { tone: "mid", hidden });
  }
  for (const [x, y] of PI_HOLES) cyl("stand", "stand.pi-boss", x, y, SPEC.pi_bosses.d / 2, Z0 + FLOOR, Z0 + PI5.pcb_bottom_z, { tone: "mid" }, { steps: 24, extra: Ln(k.ring(x, y, SPEC.pi_bosses.hole_d / 2, Z0 + PI5.pcb_bottom_z, P, 16), { tone: "lo" }) });
  for (const [x, y] of SPEC.base_screws.foot_to_chassis) cyl("stand", "stand.foot-boss", x, y, SPEC.chassis_boss.d / 2, Z0 + FLOOR, zh(SPEC.chassis_boss.top_z), { tone: "mid" }, { steps: 24 });
  const pc = PCH;
  const halfW = pc.pcb[0] / 2;
  for (const side of [-1, 1]) {
    const xin = pc.centre_x + side * (halfW + CLR);
    const xout = xin + side * SPEC.pichondria_cradle.rail_w;
    boxXYZ("stand", "stand.rail", [Math.min(xin, xout), pc.board_y[0] + 2, Z0 + FLOOR], [Math.max(xin, xout), pc.board_y[1] - 2, Z0 + FLOOR + SPEC.pichondria_cradle.rail_h], { tone: "mid" }, { bevel: 0.3 });
    const xl = pc.centre_x + side * (halfW - SPEC.pichondria_cradle.ledge);
    boxXYZ("stand", "stand.ledge", [Math.min(xin, xl), pc.board_y[0] + 2, Z0 + FLOOR], [Math.max(xin, xl), pc.board_y[1] - 2, Z0 + pc.pcb_bottom_z], { tone: "mid" });
  }
}

// ------------------------------------------------------------------ bench: visor band, tunnels, plates and foot

const WIN = CAMS.window;
function stadium(w, h, r, n = 10) {
  const pts = [];
  const cx = w / 2 - r;
  const cz = h / 2 - r;
  const corners = [[cx, cz, 0], [-cx, cz, 90], [-cx, -cz, 180], [cx, -cz, 270]];
  for (const [ox, oz, start] of corners) for (let i = 0; i <= n; i++) {
    const t = (start + (90 * i) / n) * RAD;
    pts.push([ox + r * Math.cos(t), oz + r * Math.sin(t)]);
  }
  return pts;
}
const windowOn = (yaw, Rr, grow = 0) => stadium(WIN.w + 2 * grow, WIN.h + 2 * grow, WIN.r + grow).map(([u, w]) => camPoint(yaw, Math.sqrt(Rr * Rr - u * u), u, ZL + w));

{
  const outerWins = Object.values(YAWS).map((yaw) => windowOn(yaw, R_OUT));
  const innerWins = Object.values(YAWS).map((yaw) => windowOn(yaw, R_IN));
  const bevels = Object.values(YAWS).map((yaw) => windowOn(yaw, R_OUT, SPEC.front.window_chamfer));
  const clipD = `M-50 -50H${W + 50}V${H + 50}H-50Z` + outerWins.map((pts) => path3(pts, true)).join("");
  const winD = outerWins.map((pts) => path3(pts, true)).join("");
  const walls = outerWins.map(() => []);
  outerWins.forEach((outer, w) => {
    const inner = innerWins[w];
    const n = outer.length;
    const cxw = outer.reduce((s, p) => G.add3(s, p), [0, 0, 0]).map((c) => c / n);
    for (let i = 0; i < n; i++) {
      const a = outer[i];
      const b = outer[(i + 1) % n];
      const c = inner[(i + 1) % n];
      const d = inner[i];
      let nrm = G.unit3(G.cross3(G.sub3(b, a), G.sub3(d, a)));
      const mid = G.mul3(G.add3(a, b), 0.5);
      if (G.dot3(nrm, G.sub3(cxw, mid)) < 0) nrm = G.mul3(nrm, -1);
      if (G.dot3(nrm, V) <= 0.02) continue;
      walls[w].push(`<path class="iso-shade" data-shade="${Math.min(3, G.toneOf(nrm, P))}" d="${path3([a, b, c, d], true)}"/>`);
    }
  });
  back.push(`<defs><clipPath id="tc-win-cut"><path clip-rule="evenodd" d="${clipD}"/></clipPath><clipPath id="tc-win-in"><path d="${winD}"/></clipPath></defs>`);
  const yaws = Object.values(YAWS);
  const holes = yaws.map((yaw) => A.prism(camFrame(yaw), stadium(WIN.w, WIN.h, WIN.r).map(([u, w]) => [u, ZL + w]), 40, R_OUT + 3, { name: "window" }));
  for (const [a0, a1] of [[-HALF, -47], [-47, -10], [-10, 10], [10, 47], [47, HALF]]) {
    const n = 24;
    const hidden = [...(a1 < HALF ? [n] : []), ...(a0 > -HALF ? [2 * n + 1] : [])];
    const mine = yaws.map((yaw, w) => (yaw > a0 && yaw < a1 ? w : -1)).filter((w) => w >= 0);
    const inside = mine.flatMap((w) => walls[w]).join("");
    const rims = mine.map((w) => Ln(path3(outerWins[w], true), { tone: "lo" }) + Ln(path3(bevels[w], true), { tone: "faint" })).join("");
    prismNC("bench", "bench.visor", ZF, sectorRing(R_IN, R_OUT, a0, a1, n), zh(Z_BAND[0]), zh(Z_BAND[1]), {
      tone: "hi",
      cls: "tc-black",
      hidden,
      cut: holes,
      wrap: (svg) => `<g clip-path="url(#tc-win-cut)">${svg}</g>${inside ? `<g clip-path="url(#tc-win-in)">${inside}</g>` : ""}${rims}`,
    });
  }
  for (const yaw of Object.values(YAWS)) {
    const F = camFrame(yaw);
    const thw = CAMS.tunnel_half_w;
    const tw = CAMS.tunnel_wall;
    const sEnd = Math.sqrt(R_IN * R_IN - (thw + tw) ** 2) - 0.05;
    const sFloor = Math.sqrt((R_IN - CLR - 0.1) ** 2 - (thw + tw) ** 2);
    const zt = Z_BAND[1];
    const zf = SPEC.bench_foot.z[1];
    const tag = yaw < 0 ? "L" : "R";
    prism("bench", `bench.tunnel-floor${tag}`, F, rect(-thw - tw, thw + tw, zf, ZL - CAMS.tunnel_half_h), A_PLATE_FRONT, sFloor, { tone: "lo" }, { cls: "tc-black" });
    for (const side of [-1, 1]) {
      const u0 = side < 0 ? -thw - tw : thw;
      prism("bench", `bench.tunnel-wall${tag}${side < 0 ? "a" : "b"}`, F, rect(u0, u0 + tw, ZL - CAMS.tunnel_half_h, zt), A_PLATE_FRONT, sEnd, { tone: "lo" }, { cls: "tc-black" });
    }
    const sw = CAMS.slot_half_w;
    prism("bench", `bench.plate${tag}a`, F, rect(-thw - tw, -sw, zf, zt), A_PLATE_BACK, A_PLATE_FRONT, { tone: "lo" }, { cls: "tc-black" });
    prism("bench", `bench.plate${tag}b`, F, rect(sw, thw + tw, zf, zt), A_PLATE_BACK, A_PLATE_FRONT, { tone: "lo" }, { cls: "tc-black" });
    prism("bench", `bench.plate${tag}c`, F, rect(-sw, sw, zf, ZL - CAMS.slot_bottom_below_axis), A_PLATE_BACK, A_PLATE_FRONT, { tone: "lo" }, { cls: "tc-black" });
    for (const [u, zhole] of [[-10.5, Z_BOARD_TOP - 2], [10.5, Z_BOARD_TOP - 2], [-10.5, Z_BOARD_TOP - 14.5], [10.5, Z_BOARD_TOP - 14.5]]) {
      const SF = G.frameOf(camPoint(yaw, 0, u, zhole), camAxis(yaw), camU(yaw), [0, 0, 1]);
      disc("bench", `bench.standoff${tag}`, SF, A_BOARD_FRONT, A_PLATE_BACK, 2.25, { tone: "lo" }, { cls: "tc-black", steps: 20 });
    }
  }
  const bf = SPEC.bench_foot;
  const yTop = bf.side_limit_until_y;
  const xr = Math.sqrt((R_IN - CLR) ** 2 - yTop * yTop);
  const thTop = Math.atan2(xr, yTop) / RAD;
  const footRing = [[-bf.side_limit_x, bf.min_y], [18, bf.min_y], [18, 16], [bf.side_limit_x, 16], [bf.side_limit_x, yTop], ...arcPts(R_IN - CLR, thTop, -thTop, 40), [-bf.side_limit_x, yTop]];
  ringSolid("bench", "bench.foot", footRing, Z0 + bf.z[0], Z0 + bf.z[1], { tone: "lo" }, { cls: "tc-black" });
  for (const [x, y] of SPEC.base_screws.foot_to_bench) cyl("bench", "bench.boss", x, y, SPEC.bench_boss_d / 2, Z0 + bf.z[1], zh(10), { tone: "lo" }, { steps: 24, cls: "tc-black" });
}

// ------------------------------------------------------------------ cameras and CSI ribbons

const MIPI = Object.fromEntries(["mipi0", "mipi1"].map((n) => {
  const p = PI5.parts[n];
  const x = PI5.pcie_end_x - (p.x[0] + p.x[1]) / 2;
  return [n, { x, y0: PI5.hdmi_edge_y - p.y[1], y1: PI5.hdmi_edge_y - p.y[0], z: Z0 + PI5.pcb_bottom_z + PI5.pcb[2] + p.h }];
}));
const PCB_TOP = Z0 + PI5.pcb_bottom_z + PI5.pcb[2];

for (const [cam, yaw] of Object.entries(YAWS)) {
  const F = camFrame(yaw);
  const LF = lensFrame(yaw);
  const a1 = A_BOARD_FRONT + LENS.holder_h;
  const a2 = a1 + LENS.barrel_len;
  const tag = cam;
  prism("cameras", `cameras.${tag}.board`, F, rect(-CAMS.pcb.w / 2, CAMS.pcb.w / 2, Z_BOARD_BOT, Z_BOARD_TOP), A_BOARD_BACK, A_BOARD_FRONT, { tone: "mid" }, {
    extra: Dots([[-10.5, Z_BOARD_TOP - 2], [10.5, Z_BOARD_TOP - 2]].map(([u, v]) => at(camPoint(yaw, A_BOARD_FRONT, u, v))), { size: 0.5, tone: "mid" }),
  });
  const con = CAMS.pcb.ffc_connector;
  prism("cameras", `cameras.${tag}.ffc-conn`, F, rect(-con.w / 2, con.w / 2, Z_BOARD_BOT, Z_BOARD_BOT + con.h), A_BOARD_BACK - con.t, A_BOARD_BACK, { tone: "lo" });
  prism("cameras", `cameras.${tag}.holder`, F, rect(-LENS.holder / 2, LENS.holder / 2, ZL - LENS.holder / 2, ZL + LENS.holder / 2), A_BOARD_FRONT, a1, { tone: "lo" }, { cls: "tc-black" });
  disc("cameras", `cameras.${tag}.barrel`, LF, a1, a2, LENS.barrel_d / 2, { tone: "lo" }, { cls: "tc-black", extra: Faded(G.ribsOf(LF, a1 + 0.6, a2 - 0.6, LENS.barrel_d / 2, 40, P, { fade: [0.1, 0.55], seams: true }), { tone: "mid" }) });
  const cr = LENS.cap_d / 2;
  const capEnd = a2 + LENS.cap_len;
  const capProfile = [[a2, cr], [a2 + 3.0, cr, 1], [a2 + 4.7, cr - 1.6, 1], [capEnd - 0.5, cr - 4.6, 1], [capEnd, 0]];
  const glass = `<path class="tc-glass" d="${G.circleOf(LF, capEnd - 0.55, 3.8, P)}"/>` + Dots([at(G.pointOf(LF, capEnd - 0.4, 1.6, Math.PI * 0.7))], { size: 0.7, tone: "hi" });
  turned("cameras", `cameras.${tag}.cap`, LF, capProfile, { tone: "hi", lit: true }, { extra: glass });
  const sC = A_BOARD_BACK - con.t / 2;
  const across0 = camU(yaw);
  const m = MIPI[cam === "cam0" ? "mipi0" : "mipi1"];
  const p0 = camPoint(yaw, sC, 0, Z_BOARD_BOT);
  const p1 = camPoint(yaw, sC, 0, Z_BOARD_BOT - 0.8);
  const p2 = camPoint(yaw, sC - 5, 0, Z_BOARD_BOT - 1.0);
  const p3 = [m.x, m.y1 + 15, Z0 + Z_BOARD_BOT - 0.8];
  const p4 = [m.x, PI5.hdmi_edge_y + 2.2, PCB_TOP + 4.0];
  const p5 = [m.x, m.y1 + 1.4, PCB_TOP + 4.0];
  const p6 = [m.x, m.y1, m.z];
  const mid = G.unit3(G.add3(across0, [1, 0, 0]));
  ribbon("cameras", `cameras.${tag}.ffc`, [[p0, p1, across0], [p1, p2, across0], [p2, p3, mid], [p3, p4, [1, 0, 0]], [p4, p5, [1, 0, 0]], [p5, p6, [1, 0, 0]]], 11.5, { tone: "hi" });
}

// ------------------------------------------------------------------ Pichondria and its USB-C lead

const PIW = (xb, yb) => [PI5.pcie_end_x - xb, PI5.hdmi_edge_y - yb];
function boardBox(piece, name, xr, yr, z0, z1, style, opts) {
  const [xa, ya] = PIW(xr[0], yr[0]);
  const [xb, yb] = PIW(xr[1], yr[1]);
  return boxXYZ(piece, name, [Math.min(xa, xb), Math.min(ya, yb), z0], [Math.max(xa, xb), Math.max(ya, yb), z1], style, opts);
}
const PI_USBC = (() => {
  const p = PI5.parts.usb_c;
  return { x: PI5.pcie_end_x - (p.x[0] + p.x[1]) / 2, y: PI5.hdmi_edge_y - p.y[0], z: PCB_TOP + p.h / 2 };
})();
{
  const pc = PCH;
  const halfW = pc.pcb[0] / 2;
  const cx = pc.centre_x;
  const [y0, y1] = pc.board_y;
  const zb = Z0 + pc.pcb_bottom_z;
  const zt = zb + pc.pcb[2];
  const pads = [[cx - 7, y0 + 9], [cx + 3, y0 + 9], [cx - 7, y1 - 13], [cx + 3, y1 - 13]].map(([x, y]) => k.planOutline({ x, y, w: 4.5, d: 4, r: 0.3 }, zt, P, 2)).join("");
  boxXYZ("pichondria", "pichondria.pcb", [cx - halfW, y0, zb], [cx + halfW, y1, zt], { tone: "hi", crease: "lo" }, { cls: "tc-black", extra: Ln(pads, { tone: "mid" }) });
  boxXYZ("pichondria", "pichondria.inductor", [cx - 4.6, -28, zt], [cx + 4.6, -18.8, zt + pc.parts_h], { tone: "mid" }, { r: 1.0, bevel: 0.3 });
  boxXYZ("pichondria", "pichondria.ic", [cx - 8.5, -11, zt], [cx - 3.5, -6, zt + 1.1], { tone: "hi", crease: "lo" }, { cls: "tc-black" });
  for (let i = 0; i < 3; i++) boxXYZ("pichondria", "pichondria.cap", [cx + 1.5 + i * 2.6, -12, zt], [cx + 3.4 + i * 2.6, -7.5, zt + 1.5], { tone: "mid" }, { r: 0.2 });
  const pt = pc.port;
  const inY = [Math.max(y0 - pt.overhang, BODY.rear_y + BODY.wall + 0.1), y0 - pt.overhang + pt.depth];
  const outY = [y1 + pt.overhang - pt.depth, y1 + pt.overhang];
  boxXYZ("pichondria", "pichondria.usb-in", [cx - pt.w / 2, inY[0], zt], [cx + pt.w / 2, inY[1], zt + pt.h], { tone: "mid" }, { r: 1.2, bevel: 0.25 });
  const mouth = stadium(7.6, 2.0, 0.95, 6).map(([u, w]) => [cx + u, outY[1], zt + pt.h / 2 + w]);
  boxXYZ("pichondria", "pichondria.usb-out", [cx - pt.w / 2, outY[0], zt], [cx + pt.w / 2, outY[1], zt + pt.h], { tone: "mid" }, { r: 1.2, bevel: 0.25, extra: Ln(path3(mouth, true), { tone: "lo" }) });
  const zc = zt + pt.h / 2;
  const plugA = [[cx - 5.4, outY[1], zc - 3.1], [cx + 5.4, outY[1] + 6.5, zc + 3.1]];
  boxXYZ("pichondria", "pichondria.plug-a", plugA[0], plugA[1], { tone: "hi" }, { r: 2.6, steps: 4, bevel: 0.3 });
  const plugB = [[PI_USBC.x - 5.4, PI_USBC.y, PI_USBC.z - 3.1], [PI_USBC.x + 5.4, PI_USBC.y + 6.5, PI_USBC.z + 3.1]];
  boxXYZ("pichondria", "pichondria.plug-b", plugB[0], plugB[1], { tone: "hi" }, { r: 2.6, steps: 4, bevel: 0.3 });
  const aTop = [cx + 1, outY[1] + 4.1, plugA[1][2]];
  const bTop = [PI_USBC.x, PI_USBC.y + 3.6, plugB[1][2]];
  cable("pichondria", "pichondria.lead", [aTop, [aTop[0], aTop[1], Z0 + 22], [(aTop[0] + bTop[0]) / 2, (aTop[1] + bTop[1]) / 2, Z0 + 28], [bTop[0], bTop[1], Z0 + 25], bTop], 1.75, { tone: "hi", bend: 4.6, ends: [false, false], maxLength: 10 });
}

// ------------------------------------------------------------------ Raspberry Pi 5 with Active Cooler

{
  const z0 = Z0 + PI5.pcb_bottom_z;
  const plan = { x: PI5.pcie_end_x - PI5.pcb[0], y: PI5.hdmi_edge_y - PI5.pcb[1], w: PI5.pcb[0], d: PI5.pcb[1], r: PI5.corner_r };
  const holeRings = PI_HOLES.map(([x, y]) => k.ring(x, y, 3.1, PCB_TOP, P, 18)).join("");
  slab("pi", "pi.pcb", plan, z0, PCB_TOP, { tone: "mid" }, { steps: 4, bevel: 0.4, extra: Ln(holeRings, { tone: "faint" }) });
  const parts = PI5.parts;
  const face = (pts) => Ln(path3(pts, true), { tone: "lo" });
  const usbc = parts.usb_c;
  {
    const [x, y] = PIW((usbc.x[0] + usbc.x[1]) / 2, usbc.y[0]);
    const mouth = stadium(7.6, 2.0, 0.95, 6).map(([u, w]) => [x + u, y, PCB_TOP + usbc.h / 2 + w]);
    boardBox("pi", "pi.usb-c", usbc.x, usbc.y, PCB_TOP, PCB_TOP + usbc.h, { tone: "hi", crease: "lo" }, { r: 1.2, bevel: 0.25, extra: face(mouth) });
  }
  for (const name of ["hdmi0", "hdmi1"]) {
    const p = parts[name];
    const [x, y] = PIW((p.x[0] + p.x[1]) / 2, p.y[0]);
    const mouth = [[x - 2.6, y, PCB_TOP + 2.2], [x + 2.6, y, PCB_TOP + 2.2], [x + 2.0, y, PCB_TOP + 0.9], [x - 2.0, y, PCB_TOP + 0.9]];
    boardBox("pi", `pi.${name}`, p.x, p.y, PCB_TOP, PCB_TOP + p.h, { tone: "hi", crease: "lo" }, { r: 0.5, bevel: 0.25, extra: face(mouth) });
  }
  boardBox("pi", "pi.ethernet", parts.ethernet.x, parts.ethernet.y, PCB_TOP, PCB_TOP + parts.ethernet.h, { tone: "hi", crease: "lo" }, { r: 0.6, bevel: 0.4 });
  for (const name of ["usb3", "usb2"]) {
    const p = parts[name];
    boardBox("pi", `pi.${name}`, p.x, p.y, PCB_TOP, PCB_TOP + p.h, { tone: "hi", crease: "lo" }, { r: 0.6, bevel: 0.4 });
  }
  for (const name of ["mipi0", "mipi1"]) {
    const p = parts[name];
    const [xa, ya] = PIW(p.x[0], p.y[0]);
    const [xb, yb] = PIW(p.x[1], p.y[1]);
    const latch = k.lineOnTop([Math.min(xa, xb) + 0.8, Math.max(ya, yb) - 0.9], [Math.max(xa, xb) - 0.8, Math.max(ya, yb) - 0.9], PCB_TOP + p.h, P);
    boardBox("pi", `pi.${name}`, p.x, p.y, PCB_TOP, PCB_TOP + p.h, { tone: "hi", crease: "lo" }, { cls: "tc-black", r: 0.3, extra: Ln(latch, { tone: "mid" }) });
  }
  boardBox("pi", "pi.pcie", parts.pcie_fpc.x, parts.pcie_fpc.y, PCB_TOP, PCB_TOP + parts.pcie_fpc.h, { tone: "hi", crease: "lo" }, { r: 0.3 });
  boardBox("pi", "pi.fan-jst", parts.fan_jst.x, parts.fan_jst.y, PCB_TOP, PCB_TOP + parts.fan_jst.h, { tone: "hi", crease: "lo" }, { r: 0.3 });
  boardBox("pi", "pi.gpio-base", parts.gpio.x, parts.gpio.y, PCB_TOP, PCB_TOP + parts.gpio.h, { tone: "hi", crease: "lo" }, { cls: "tc-black", r: 0.4 });
  const ac = SPEC.active_cooler;
  const [cxa, cya] = PIW(ac.board_x[0], ac.board_y[0]);
  const [cxb, cyb] = PIW(ac.board_x[1], ac.board_y[1]);
  const cool = { x: Math.min(cxa, cxb), y: Math.min(cya, cyb), w: Math.abs(cxb - cxa), d: Math.abs(cyb - cya), r: 1.5 };
  const ctop = PCB_TOP + ac.size[2];
  const fanC = [cool.x + 15, cool.y + 15];
  const fanR = 12.2;
  const finLines = [];
  for (let x = fanC[0] + fanR + 2.2; x < cool.x + cool.w - 1.6; x += 2.3) finLines.push(k.lineOnTop([x, cool.y], [x, cool.y + cool.d], ctop, P));
  const FF = G.frameOf([fanC[0], fanC[1], ctop], [0, 0, 1], [1, 0, 0], [0, 1, 0]);
  const blades = G.spokesOf(FF, 0, 4.2, fanR - 0.8, 9, P, { sweep: 0.55 });
  const fan = Ln(k.ring(fanC[0], fanC[1], fanR, ctop, P, 48), { tone: "lo" }) + Ln(k.ring(fanC[0], fanC[1], 4.2, ctop, P, 24), { tone: "lo" }) + `<g data-fan>${Ln(blades, { tone: "lo" })}</g>`;
  slab("pi", "pi.cooler", cool, PCB_TOP, ctop, { tone: "mid" }, { steps: 4, bevel: 0.5, extra: Ln(finLines.join(""), { tone: "faint" }) + fan + Dots([[cool.x + 2.5, cool.y + 2.5], [cool.x + cool.w - 2.5, cool.y + cool.d - 2.5]].map(([x, y]) => at([x, y, ctop])), { size: 0.5 }) });
  for (const [x, y] of PI_HOLES) cyl("pi", "pi.spacer", x, y, 2.5, PCB_TOP, PCB_TOP + HAT.spacer, { tone: "mid" }, { steps: 6 });
}

// ------------------------------------------------------------------ M.2 HAT+ with the 256 GB NVMe SSD

{
  const z0 = PCB_TOP + HAT.spacer;
  const z1 = z0 + HAT.pcb[2];
  const plan = { x: PI5.pcie_end_x - HAT.pcb[0], y: PI5.hdmi_edge_y - HAT.pcb[1] + 0.25, w: HAT.pcb[0], d: HAT.pcb[1], r: 2.5 };
  const holes = PI_HOLES.map(([x, y]) => k.ring(x, y, 3.1, z1, P, 18)).join("");
  const screwDots = Dots(PI_HOLES.map(([x, y]) => at([x, y, z1])), { size: 0.7, tone: "mid" });
  slab("hat", "hat.pcb", plan, z0, z1, { tone: "mid" }, { steps: 4, bevel: 0.4, extra: Ln(holes, { tone: "lo" }) + screwDots });
  const ssd = HAT.ssd;
  const [sxa, sya] = PIW(ssd.board_x[0], ssd.board_y[0]);
  const [sxb, syb] = PIW(ssd.board_x[1], ssd.board_y[1]);
  const sp = { x: Math.min(sxa, sxb), y: Math.min(sya, syb), w: Math.abs(sxb - sxa), d: Math.abs(syb - sya), r: 0.8 };
  const stop = z1 + ssd.size[2];
  const lab = { x: sp.x + 3, y: sp.y + 3, w: sp.w - 9, d: sp.d - 6, r: 0.6 };
  const rules = [16, 11, 13].map((w, i) => k.lineOnTop([lab.x + 2.2, lab.y + 3 + i * 3.2], [lab.x + 2.2 + w, lab.y + 3 + i * 3.2], stop, P)).join("");
  slab("hat", "hat.ssd", sp, z1, stop, { tone: "hi", crease: "lo" }, { steps: 3, bevel: 0.3, extra: Ln(k.planOutline(lab, stop, P, 3), { tone: "faint" }) + Ln(rules, { tone: "lo", free: true }) });
  boardBox("hat", "hat.m2-slot", HAT.m2_connector_board_x, ssd.board_y, z1, z1 + 3.3, { tone: "hi", crease: "lo" }, { cls: "tc-black", r: 0.4 });
  const [mx, my] = PIW(ssd.board_x[1] + 2.3, (ssd.board_y[0] + ssd.board_y[1]) / 2);
  cyl("hat", "hat.m2-screw", mx, my, 2.3, z1, z1 + 1.5, { tone: "mid" }, { steps: 20, extra: Ln(k.lineOnTop([mx - 1.3, my], [mx + 1.3, my], z1 + 1.5, P), { tone: "lo" }) });
  const pcie = HAT.pcie_connector;
  boardBox("hat", "hat.pcie", pcie.board_x, pcie.board_y, z1, z1 + pcie.h, { tone: "hi", crease: "lo" }, { r: 0.3 });
  boardBox("hat", "hat.header", PI5.parts.gpio.x, PI5.parts.gpio.y, PCB_TOP + PI5.parts.gpio.h, z0, { tone: "hi", crease: "lo" }, { cls: "tc-black", r: 0.4 });
  const pins = [];
  const pinTops = [];
  const pinFeet = [];
  for (let i = 0; i < 20; i++) for (const dy of [-1.27, 1.27]) {
    const [x, y] = PIW(32.5 - 9.5 * 2.54 + i * 2.54, 52.5 + dy);
    pins.push(k.segment([x, y, z1], [x, y, z1 + HAT.header_pin_above], P));
    pinTops.push(at([x, y, z1 + HAT.header_pin_above]));
    pinFeet.push(at([x, y, z1]));
  }
  const [hx0, hy0] = PIW(PI5.parts.gpio.x[0], PI5.parts.gpio.y[0]);
  const [hx1, hy1] = PIW(PI5.parts.gpio.x[1], PI5.parts.gpio.y[1]);
  put("hat", "hat.pins", [(hx0 + hx1) / 2, (hy0 + hy1) / 2, z1 + HAT.header_pin_above / 2], Dots(pinFeet, { size: 0.5, tone: "mid" }) + Ln(pins.join(""), { tone: "mid" }) + Dots(pinTops, { size: 0.55, tone: "hi" }), [record(A.box([Math.min(hx0, hx1), Math.min(hy0, hy1) + 1.2, z1], [Math.max(hx0, hx1), Math.max(hy0, hy1) - 1.2, z1 + HAT.header_pin_above], { name: "hat.pins" }))], { bias: 0.1 });
  const leds = HAT.leds_board_xy.map(([xb, yb]) => at([...PIW(xb, yb), z1]));
  put("hat", "hat.leds", [...PIW(2.4, 11.5), z1 + 0.3], `<g class="tc-led">${Dots([leds[0]], { size: 0.95, tone: "hi" })}</g><g class="tc-led tc-act">${Dots([leds[1]], { size: 0.95, tone: "hi", pulse: true })}</g>`, [record(A.box([PI5.pcie_end_x - 3.6, PI5.hdmi_edge_y - 14.6, z1], [PI5.pcie_end_x - 1.2, PI5.hdmi_edge_y - 8.5, z1 + 0.6], { name: "hat.leds" }))], { bias: 0.1 });
  const yc = PI5.hdmi_edge_y - (pcie.board_y[0] + pcie.board_y[1]) / 2;
  const xEnd = PI5.pcie_end_x;
  const q0 = [xEnd - (pcie.board_x[0] + pcie.board_x[1]) / 2, yc, z1 + pcie.h];
  const q1 = [xEnd + 1.2, yc, z1 + pcie.h];
  const q2 = [xEnd + 3.0, yc, z1 - 2.0];
  const q3 = [xEnd + 3.0, yc, PCB_TOP + 3.5];
  const q4 = [xEnd + 1.0, yc, PCB_TOP + PI5.parts.pcie_fpc.h + 0.2];
  const q5 = [xEnd - (PI5.parts.pcie_fpc.x[0] + PI5.parts.pcie_fpc.x[1]) / 2, yc, PCB_TOP + PI5.parts.pcie_fpc.h + 0.2];
  ribbon("hat", "hat.pcie-flex", [[q0, q1, [0, 1, 0]], [q1, q2, [0, 1, 0]], [q2, q3, [0, 1, 0]], [q3, q4, [0, 1, 0]], [q4, q5, [0, 1, 0]]], 9.5, { tone: "mid" });
}

// ------------------------------------------------------------------ cover: C walls with the halo and reveal, brow and roof

function cOutline(r, rear, c, cut) {
  const t0 = 90 - cut;
  const arc = (from, to, m) => Array.from({ length: m + 1 }, (_, i) => {
    const t = (from + ((to - from) * i) / m) * RAD;
    return [r * Math.cos(t), r * Math.sin(t)];
  });
  const corner = (cx, from) => Array.from({ length: 9 }, (_, i) => {
    const t = (from + (90 * i) / 8) * RAD;
    return [cx + c * Math.cos(t), rear + c + c * Math.sin(t)];
  });
  return [...arc(180 - t0, 180, 8), ...corner(-r + c, 180), ...corner(r - c, 270), ...arc(0, t0, 8)];
}
// The visible strips of the C wall's outer face between za and zb (zb = za draws the seam line instead).
function onWall(outer, za, zb) {
  const quads = [];
  const lines = [];
  let run = [];
  for (let i = 0; i < outer.length - 1; i++) {
    const [ax, ay] = outer[i];
    const [bx, by] = outer[i + 1];
    const n = G.unit3([by - ay, -(bx - ax), 0]);
    if (G.dot3(n, V) > 0.02) {
      quads.push(path3([[ax, ay, za], [bx, by, za], [bx, by, zb], [ax, ay, zb]], true));
      if (!run.length) run.push([ax, ay, za]);
      run.push([bx, by, za]);
    } else if (run.length) {
      lines.push(path3(run));
      run = [];
    }
  }
  if (run.length) lines.push(path3(run));
  return { quads: quads.join(""), lines: lines.join("") };
}
{
  const cut = FRONT.visor_half_angle;
  const outer = cOutline(R_OUT, BODY.rear_y, BODY.rear_corner_radius, cut);
  const inner = cOutline(R_IN, BODY.rear_y + BODY.wall, BODY.rear_corner_radius - BODY.wall, cut);
  const hl = FRONT.halo;
  const [h0, h1] = [zh(hl.z - hl.strip_h / 2), zh(hl.z + hl.strip_h / 2)];
  const brows = [A.prism(ZF, sectorRing(R_IN, R_OUT, -cut, cut, 40), zh(Z_BROW), zh(TOP - BODY.roof), { name: "cover.brow-front", owner: "cover" })];
  for (const [tag, a, b] of [["left", 0, 13], ["rear", 13, 22], ["right", 22, outer.length - 1]]) {
    const out = outer.slice(a, b + 1);
    const inn = inner.slice(a, b + 1);
    const poly = [...out, ...[...inn].reverse()];
    const halo = `<path class="tc-halo" d="${onWall(out, h0, h1).quads}"/>` + Ln(onWall(out, h0, h0).lines + onWall(out, h1, h1).lines, { tone: "lo" });
    const reveal = Ln(onWall(out, zh(FRONT.reveal_z[0]), zh(FRONT.reveal_z[0])).lines, { tone: "faint" });
    const hidden = [...(a > 0 ? [poly.length - 1] : []), ...(b < outer.length - 1 ? [out.length - 1] : [])];
    const mid = out[Math.floor(out.length / 2)];
    const rp = SPEC.rear_port;
    const notchTop = PCH.pcb_bottom_z + PCH.pcb[2] + PCH.port.h + rp.clear_above;
    const notch = tag === "rear" ? [A.box([rp.x - rp.notch_w / 2, BODY.rear_y - 1, Z0 - 1], [rp.x + rp.notch_w / 2, BODY.rear_y + BODY.wall + 1, zh(notchTop)], { name: "notch" })] : undefined;
    prismNC("cover", `cover.wall-${tag}`, ZF, poly, Z0, zh(Z_BROW), { tone: "mid", inner: reveal, extra: halo, hidden, cut: notch, ref: [mid[0], mid[1], zh(Z_BROW / 2)] });
    brows.push(A.prism(ZF, poly, zh(Z_BROW), zh(TOP - BODY.roof), { name: `cover.brow-${tag}`, owner: "cover" }));
  }
  const block = dRing(R_OUT, BODY.rear_y, BODY.rear_corner_radius);
  const v = SPEC.vents;
  const vents = v.exhaust_slots_x.map((x) => k.onTop(slotPts(x, v.exhaust_y[0], v.exhaust_y[1], v.slot_w), zh(TOP), P, true)).join("");
  const holes = CAP.posts.map(([x, y]) => k.ring(x, y, 1.7, zh(TOP), P, 14)).join("");
  const roof = A.extruded(block, zh(TOP - BODY.roof), BODY.roof, { name: "cover.roof", owner: "cover" });
  const topSvg = S(k.extrude(block, zh(Z_BROW), TOP - Z_BROW, P, { convex: true, bevel: 1.6 }), { tone: "mid" }) + Ln(vents, { tone: "lo" }) + Ln(holes, { tone: "faint" });
  put("cover", "cover.top", [0, -1, zh((Z_BROW + TOP) / 2)], topSvg, [...brows, roof].map((shape) => record(shape)));
}

// ------------------------------------------------------------------ sun cap

{
  const z0 = zh(TOP + CAP.gap);
  const z1 = z0 + CAP.t;
  const ring = dRing(CAP.front_radius, CAP.rear_y, CAP.rear_corner_radius, 0, 72, CAP.front_centre_y);
  const [lx, ly] = CAP.level.at;
  const level = Ln(k.ring(lx, ly, CAP.level.d / 2, z1, P, 32), { tone: "mid" }) + Ln(k.ring(lx, ly, 3.4, z1, P, 24), { tone: "faint" }) + Dots([at([lx, ly, z1])], { size: 1.3, tone: "hi" });
  const word = k.faceTextSvg(k.topMatrix([0, 30], z1, P, "x"), CAP.wordmark, { size: 4.4, tone: "lo", anchor: "middle" });
  ringSolid("cap", "cap.plate", ring, z0, z1, { tone: "mid" }, { convex: true, bevel: 1.1, extra: level + word });
  for (const [x, y] of CAP.posts) cyl("cap", "cap.post", x, y, CAP.post_d / 2, zh(TOP), z0, { tone: "mid" }, { steps: 24 });
}

// ------------------------------------------------------------------ page

const tSettle = Date.now();
A.settle(R, P);
R.items.sort((a, b) => a.key - b.key);
console.log(`settled ${R.items.length} items in ${((Date.now() - tSettle) / 1000).toFixed(1)} s · scale ${KS.toFixed(3)} px/mm · ${CABLES.length} cables`);
const groups = R.items.map((item, index) => {
  const [mx, my, mz] = item.move;
  return `<g class="it${item.cls ? ` ${item.cls}` : ""}" data-piece="${item.piece}"${item.ride !== item.piece ? ` data-ride="${item.ride}"` : ""} data-k="${item.key.toFixed(2)}" data-m="${mx.toFixed(1)},${my.toFixed(1)},${mz.toFixed(1)}" data-i="${index}"${item.attrs ?? ""}>${item.svg}</g>`;
});
const LABEL = `An isometric drawing of the Skillytics Touchline Cam v2 clamped to a rectangular pole on a test stand. A white D-shaped camera head sits in the Arca-Swiss clamp of a ball head, on a round platform at the end of a white arm. The arm grows out of a saddle that bears on the pole's front face; two threaded rods pass beside the pole to a bar behind it, and two black star knobs on the saddle pull the bar tight. A black visor wraps the front of the head with two lens windows aimed ${TOE} degrees left and right, a thin light line runs round its sides and back, and the plate under the stand marks both cameras' fields. Taken apart, the sun cap and cover lift off to show a Raspberry Pi 5 with its Active Cooler, an M.2 HAT+ with a 256 GB NVMe SSD, two IMX708 camera modules with their ribbon cables, a Pichondria USB-PD to 5 V converter and the black optical bench that holds the cameras, and the clamp's rear bar slides back along its rods.`;
const svg = k.figureSvg({ width: W, height: H, label: LABEL, body: [`<g class="tc-back">${back.join("")}</g>`, `<g class="tc-head">${groups.join("")}</g>`] });
const unit = (vec) => {
  const o = at([0, 0, 0]);
  const p = at(vec);
  return [f2(p[0] - o[0]), f2(p[1] - o[1])];
};
const DATA = {
  V,
  EX: unit([1, 0, 0]),
  EY: unit([0, 1, 0]),
  EZ: unit([0, 0, 1]),
  pieces: Object.fromEntries(Object.entries(PIECES).map(([id, p]) => [id, { name: p.name, say: p.say }])),
  stagger: STAGGER,
  spring: SPRING,
  order: ORDER,
  idle: `assembled · ${COVERAGE}° field · ${OVERLAP}° overlap`,
  apart: `apart · ${ORDER.length} assemblies`,
};
const PARTS = ORDER.map((id, i) => `<button type="button" class="tc-part" data-part="${id}"><span class="tc-num">${String(i + 1).padStart(2, "0")}</span>${PIECES[id].name}</button>`).join("");
const corners = `<div class="iso-plate-corners" aria-hidden="true"><span class="iso-plate-corner" data-corner="fig">Fig 1</span><span class="iso-plate-corner" data-corner="title">Touchline Cam · v2</span><span class="iso-plate-corner" data-corner="hint" data-hint>Hover to take it apart</span><span class="iso-plate-corner" data-corner="readout" data-readout>${DATA.idle}</span></div>`;
const stage = `<div class="tc-stage" tabindex="0" role="slider" aria-label="Touchline Cam v2 on its pole clamp. Hover, or use the arrow keys and the number keys 1 to ${ORDER.length}, to take it apart and pick an assembly; Space toggles, Escape puts it back together." aria-valuemin="0" aria-valuemax="${ORDER.length}" aria-valuenow="0" aria-valuetext="Assembled">${svg}<span class="tc-sr" aria-live="polite" data-live></span></div>`;
const keys = [
  { mark: "lit", label: `Lens caps: two eyes ${BASELINE.toFixed(0)} mm apart, each turned ${TOE}° out` },
  { mark: "flat", label: `Field gauge: ${HFOV}° per camera, ${OVERLAP}° shared in the middle` },
  { mark: "raised", label: "Black parts: optical bench and visor, lens holders, Arca foot, knobs" },
];
const swatch = (mark) => {
  const bodyD = mark === "flat" ? "M2 6.5 8 3.5 14 6.5 8 9.5Z" : "M2 4.5 8 1.5 14 4.5 14 6 8 9 2 6Z";
  return `<svg class="iso-swatch" data-mark="${mark}" viewBox="0 0 16 10" aria-hidden="true"><path d="${bodyD}"/>${mark === "flat" ? "" : `<path class="iso-swatch-crease" d="M2 4.5 8 7.5 14 4.5"/>`}</svg>`;
};
const caption = `Skillytics Touchline Cam v2. A Raspberry Pi 5 with its Active Cooler, an M.2 HAT+ carrying a 256 GB NVMe SSD and two IMX708 cameras (${HFOV}° × ${CAMS.optics.vfov}°, 2.75 mm) live in a ${2 * R_OUT} × ${R_OUT - BODY.rear_y} × ${(TOP + CAP.gap + CAP.t).toFixed(0)} mm PETG head, about ${Math.round(HEAD_G / 5) * 5} g printed. One black optical bench holds both cameras at ±${TOE}°, so together they see ${COVERAGE}° with ${OVERLAP}° of overlap from entrance pupils ${BASELINE.toFixed(0)} mm apart, and the extrinsics cannot drift between matches. The modules drop into open-top tunnels that the cover's roof closes. A Pichondria board turns USB-PD from a ${POWER.bank_wh} Wh bank into 5 V 5 A: about ${BATTERY_H.toFixed(1)} h at ${LOAD_W.toFixed(1)} W, while two ${REC.mbps_each} Mb/s streams fill the SSD at ${GB_PER_H.toFixed(0)} GB an hour (${(REC.ssd_gb / GB_PER_H).toFixed(0)} h). Heat leaves through ${SPEC.vents.exhaust_slots_x.length} roof slots into the shaded gap under the sun cap. The head locks into any Arca-Swiss ball head, which stands ${PM.pan_offset} mm out from the pole on a ${Math.round(CLAMP_G / 5) * 5} g clamp: a saddle on the pole's face, a bar behind it and two M8 rods, for poles ${PM.pole_range.w[0]}–${PM.pole_range.w[1]} mm wide and up to ${PM.pole_range.d[1]} mm deep.`;
const legend = `<figcaption class="iso-legend"><span class="tc-parts">${PARTS}</span><span class="iso-keys">${keys.map((key) => `<span class="iso-key">${swatch(key.mark)}${key.label}</span>`).join("")}</span><span class="iso-caption">${caption}</span></figcaption>`;
const body = `<figure class="iso-figure tc"><div class="iso-plate">${corners}${stage}</div>${legend}</figure>`;
const CSS = readFileSync(join(HERE, "touchline.css"), "utf8");
const LIVE = readFileSync(join(HERE, "live.js"), "utf8").replace("__DATA__", JSON.stringify(DATA));
const page = k.pageHtml({ title: "Touchline Cam v2", theme: THEME, body: `<style>${CSS}</style>${body}`, script: LIVE, width: 760 });
const name = THEME === "light" ? "touchline-cam-light.html" : "touchline-cam.html";
writeFileSync(join(HERE, name), page);
console.log("wrote", name, `${(page.length / 1024).toFixed(0)} KB`);
A.auditOrExit(R, P, {});
