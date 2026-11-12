import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { Sheet } from "../components/Sheet";
import { TagMoments } from "../components/TagMoments";
import { type Claim, useIdentity } from "../data/identity";
import { positionAt, smoothForDisplay } from "../data/load";
import { useMatch } from "../data/match";
import { formatClock, numberWord } from "../data/trust";
import type { ClaimPerson, PlayerReport } from "../data/types";
import { ARRIVE_AT, type Arrival, SETTLED_AT, arrivalGlow, drawArrival } from "../lib/arrival";
import { type TurfGlow, createTurfGlow } from "../lib/turfGlow";
import { loadImage, prepare, useElementSize } from "../lib/canvas";
import { type Prepared, prepareFrame } from "../lib/frame";
import { type Pt, fitRobust } from "../lib/homography";
import { clamp, easeInOutCubic, follow, lerp, smoothstep, useCoarsePointer, useFrame, useReducedMotion } from "../lib/motion";
import { lightPool, vignette } from "../lib/pitch";
import { useRouter } from "../router";

type Phase = "intro" | "explore" | "confirm" | "tags" | "name" | "transform" | "arrived";

const CLAIMABLE = "player";
/** the opening: "We found your game", the frame emerging, the light sweeping across everyone */
const BEATS = { found: 300, people: 2300, you: 5100, explore: 6700 };
const SWEEP_S = 2.6;

function roleNote(person: ClaimPerson): { title: string; body: string } {
  switch (person.role) {
    case "keeper":
      return { title: "A keeper.", body: "Keepers rotated through this game, so we're not building keeper reports yet." };
    case "official":
      return { title: "A match official.", body: "Reports are for the players. Keep looking." };
    case "player_review":
      return {
        title: "We're holding this one.",
        body: "The kit we saw doesn't match the team our system gave this player, so their report waits until a person checks it. If this is you, we'll let you know when it's ready.",
      };
    default:
      return { title: "Not enough of this player.", body: "We didn't see this player clearly enough to build a report." };
  }
}

interface FindProps {
  /** where "See what we found" goes once you've arrived */
  done?: string;
  /** finding yourself in another match: we already know your name */
  knownName?: string;
  opening?: string;
  doneLabel?: string;
}

export function FindYourself({ done = "/", knownName, opening = "We found your game.", doneLabel = "See what we found" }: FindProps = {}) {
  const data = useMatch();
  // in another of your matches, the identity also offers "I wasn't in this one"
  const { setClaim, markAbsent } = useIdentity();
  const { navigate } = useRouter();
  const claim = data.bundle.claim;
  const reduced = useReducedMotion();
  const coarse = useCoarsePointer();

  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const turfRef = useRef<HTMLCanvasElement>(null);
  // undefined until first needed; null when this browser cannot run it
  const turf = useRef<TurfGlow | null | undefined>(undefined);
  const pitchRef = useRef<HTMLCanvasElement>(null);
  const lightLayer = useRef<HTMLCanvasElement | null>(null);
  const size = useElementSize(stageRef);

  const [frame, setFrame] = useState<Prepared | null>(null);
  const [phase, setPhase] = useState<Phase>("intro");
  const [beat, setBeat] = useState(0);
  const [selected, setSelected] = useState<ClaimPerson | null>(null);
  const [listOpen, setListOpen] = useState(false);
  const [name, setName] = useState(knownName ?? "");
  const [arrivedBeat, setArrivedBeat] = useState(0);
  const [exploring, setExploring] = useState(false);

  const pointer = useRef<{ x: number; y: number; inside: boolean }>({ x: 0, y: 0, inside: false });
  const lightPos = useRef<{ x: number; y: number; r: number } | null>(null);
  const pan = useRef({ x: 0, target: 0, ready: false });
  const glow = useRef(new Map<string, number>());
  const sweep = useRef<{ start: number } | null>(null);
  const introStart = useRef(performance.now());
  const arrival = useRef<{ start: number; scene: Arrival } | null>(null);
  const settled = useRef("");
  const pending = useRef<Claim | null>(null);

  const reports = useMemo(() => new Map(data.bundle.players.map((p) => [p.key, p])), [data]);
  const claimable = useMemo(() => claim.people.filter((p) => p.role === CLAIMABLE && reports.has(p.key)), [claim, reports]);

  // The camera picture against the pitch, from everyone's feet at the frame's second.
  // It lets your trail leave from your feet in the real frame and the turf fold flat.
  const fit = useMemo(() => {
    const src: Pt[] = [];
    const dst: Pt[] = [];
    for (const person of claim.people) {
      const tr = data.byKey.get(person.key);
      const at = tr ? positionAt(tr, claim.t, data.hz) : null;
      if (!at) continue;
      const [x0, , x1, y1] = person.box;
      src.push({ x: (x0 + x1) / 2, y: y1 });
      dst.push({ x: at[0], y: at[1] });
    }
    const f = fitRobust(src, dst);
    return f && f.used >= 5 && f.median < 1.5 ? f : null;
  }, [claim, data]);

  useEffect(() => {
    let alive = true;
    loadImage(`${data.base}${claim.image}`).then((img) => alive && setFrame(prepareFrame(img)));
    return () => {
      alive = false;
    };
  }, [data.base, claim.image]);

  // The opening beats. Reduced motion lands straight on the invitation.
  useEffect(() => {
    if (phase !== "intro") return;
    if (reduced) {
      setBeat(4);
      setPhase("explore");
      return;
    }
    const timers = [
      window.setTimeout(() => setBeat(1), BEATS.found),
      window.setTimeout(() => {
        setBeat(2);
        sweep.current = { start: performance.now() };
      }, BEATS.people),
      window.setTimeout(() => setBeat(3), BEATS.you),
      window.setTimeout(() => {
        setBeat(4);
        setPhase("explore");
      }, BEATS.explore),
    ];
    return () => timers.forEach(clearTimeout);
  }, [phase, reduced]);

  const geometry = useCallback(() => {
    if (!frame || size.w === 0) return null;
    const s = Math.max(size.w / frame.w, size.h / frame.h);
    const dispW = frame.w * s;
    const dispH = frame.h * s;
    return { s, dispW, dispH, offY: (size.h - dispH) / 2, panMax: Math.max(0, dispW - size.w), R: clamp(Math.min(size.w, size.h) * (coarse ? 0.3 : 0.23), 84, 230) };
  }, [frame, size.w, size.h, coarse]);

  const toScreen = (person: ClaimPerson, g: NonNullable<ReturnType<typeof geometry>>) => {
    const [x0, y0, x1, y1] = person.box;
    return {
      cx: ((x0 + x1) / 2) * g.s - pan.current.x,
      cy: ((y0 + y1) / 2) * g.s + g.offY,
      foot: { x: ((x0 + x1) / 2) * g.s - pan.current.x, y: y1 * g.s + g.offY },
      w: (x1 - x0) * g.s,
      h: (y1 - y0) * g.s,
      box: [x0 * g.s - pan.current.x, y0 * g.s + g.offY, x1 * g.s - pan.current.x, y1 * g.s + g.offY] as const,
    };
  };

  // A hover needs the light to have found the player; a direct click or tap on a figure is intent enough.
  const nearestFound = (g: NonNullable<ReturnType<typeof geometry>>, x: number, y: number, requireLight = true) => {
    let best: { person: ClaimPerson; d: number } | null = null;
    for (const person of claim.people) {
      const sc = toScreen(person, g);
      const pad = Math.max(22, sc.w * 0.35);
      const inside = x >= sc.box[0] - pad && x <= sc.box[2] + pad && y >= sc.box[1] - pad && y <= sc.box[3] + pad;
      const d = Math.hypot(sc.cx - x, sc.cy - y);
      const lit = (glow.current.get(person.key) ?? 0) > 0.3;
      if (inside && (lit || !requireLight) && (!best || d < best.d)) best = { person, d };
    }
    return best?.person ?? null;
  };

  useFrame(
    (dt, now) => {
      const canvas = canvasRef.current;
      const g = geometry();
      if (!canvas || !g || !frame) return;
      const W = size.w;
      const H = size.h;

      if (!pan.current.ready) {
        const xs = claimable.map((p) => ((p.box[0] + p.box[2]) / 2) * g.s);
        const mean = xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : g.dispW / 2;
        pan.current = { x: clamp(mean - W / 2, 0, g.panMax), target: clamp(mean - W / 2, 0, g.panMax), ready: true };
      }

      // Where should the light be?
      let target = { x: W / 2, y: H * 0.55 };
      let radius = g.R;
      const sweepT = phase === "intro" && sweep.current ? (now - sweep.current.start) / 1000 / SWEEP_S : -1;
      const sweeping = sweepT >= 0 && sweepT <= 1;
      if (sweeping) {
        // the light crosses the frame along the line of players, finding each as it passes
        const line = claim.people.map((p) => toScreen(p, g)).sort((a, b) => a.cx - b.cx);
        const x = lerp(-W * 0.08, W * 1.08, easeInOutCubic(sweepT));
        const after = line.findIndex((p) => p.cx >= x);
        const y =
          !line.length ? H * 0.55
          : after <= 0 ? line[0].cy
          : lerp(line[after - 1].cy, line[after].cy, (x - line[after - 1].cx) / Math.max(1, line[after].cx - line[after - 1].cx));
        target = { x, y: after < 0 && line.length ? line[line.length - 1].cy : y };
        radius = g.R * 0.85;
      } else if (phase === "intro") {
        radius = g.R * (0.55 + 0.08 * Math.sin(now / 900));
      } else if (selected && (phase === "confirm" || phase === "tags" || phase === "name" || phase === "transform")) {
        const sc = toScreen(selected, g);
        target = { x: sc.cx, y: sc.cy };
        radius = Math.max(70, sc.h * 1.25);
      } else if (pointer.current.inside) {
        target = { x: pointer.current.x, y: pointer.current.y };
        // Push the frame when the light nears its edge, like a camera operator following you.
        const edge = W * 0.16;
        if (pointer.current.x < edge) pan.current.target -= (1 - pointer.current.x / edge) * 900 * dt;
        if (pointer.current.x > W - edge) pan.current.target += (1 - (W - pointer.current.x) / edge) * 900 * dt;
        pan.current.target = clamp(pan.current.target, 0, g.panMax);
      }
      if (selected && phase !== "explore") {
        // keep the chosen player framed
        const sc = toScreen(selected, g);
        if (sc.cx < W * 0.25 || sc.cx > W * 0.75) pan.current.target = clamp(pan.current.x + sc.cx - W / 2, 0, g.panMax);
      }
      pan.current.x += (pan.current.target - pan.current.x) * follow(0.1, dt);

      const L = lightPos.current ?? { x: target.x, y: target.y, r: radius * 0.4 };
      const k = follow(sweeping ? 0.3 : phase === "intro" ? 0.05 : 0.11, dt);
      L.x += (target.x - L.x) * k;
      L.y += (target.y - L.y) * k;
      L.r += (radius - L.r) * follow(0.08, dt);
      lightPos.current = L;

      // Who is inside the light?
      for (const person of claim.people) {
        const sc = toScreen(person, g);
        const inside = Math.hypot(sc.cx - L.x, sc.cy - L.y) < L.r * 0.62 && (phase !== "intro" || sweeping);
        const prev = glow.current.get(person.key) ?? 0;
        glow.current.set(person.key, prev + ((inside ? 1 : 0) - prev) * follow(0.12, dt));
      }

      const ctx = prepare(canvas, size);
      if (!ctx) return;
      ctx.fillStyle = "#0b1013";
      ctx.fillRect(0, 0, W, H);
      // "We found your game": the frame rises out of black
      const emerge = phase === "intro" ? smoothstep(0.3, 1.9, (now - introStart.current) / 1000) : 1;
      ctx.globalAlpha = emerge;
      ctx.drawImage(frame.dark, -pan.current.x, g.offY, g.dispW, g.dispH);
      ctx.globalAlpha = 1;

      // The light: the lit frame, masked by a soft disc.
      const layer = lightLayer.current ?? document.createElement("canvas");
      lightLayer.current = layer;
      const lctx = prepare(layer, size);
      if (lctx) {
        lctx.globalCompositeOperation = "source-over";
        lctx.clearRect(0, 0, W, H);
        lctx.drawImage(frame.lit, -pan.current.x, g.offY, g.dispW, g.dispH);
        lctx.globalCompositeOperation = "destination-in";
        const grad = lctx.createRadialGradient(L.x, L.y, 0, L.x, L.y, L.r);
        grad.addColorStop(0, "rgba(0,0,0,1)");
        grad.addColorStop(0.55, "rgba(0,0,0,0.86)");
        grad.addColorStop(1, "rgba(0,0,0,0)");
        lctx.fillStyle = grad;
        lctx.fillRect(0, 0, W, H);
        ctx.globalAlpha = emerge;
        ctx.drawImage(layer, 0, 0, W, H);
        ctx.globalAlpha = 1;
      }
      lightPool(ctx, L.x, L.y, L.r * 1.05, 0.14 * emerge);

      // Pools of light at the feet of everyone the light has found.
      const hover = phase === "explore" && pointer.current.inside && !coarse ? nearestFound(g, pointer.current.x, pointer.current.y) : null;
      for (const person of claim.people) {
        const a = glow.current.get(person.key) ?? 0;
        if (a < 0.02) continue;
        const sc = toScreen(person, g);
        const warm = person.role === CLAIMABLE && reports.has(person.key);
        const rx = Math.max(16, sc.w * 0.95);
        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        ctx.translate(sc.foot.x, sc.foot.y);
        ctx.scale(1, 0.32);
        const pool = ctx.createRadialGradient(0, 0, 0, 0, 0, rx);
        pool.addColorStop(0, warm ? `rgba(215,255,83,${0.45 * a})` : `rgba(232,237,240,${0.2 * a})`);
        pool.addColorStop(1, "rgba(215,255,83,0)");
        ctx.fillStyle = pool;
        ctx.beginPath();
        ctx.arc(0, 0, rx, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        if (selected?.key === person.key || hover?.key === person.key) {
          ctx.save();
          ctx.strokeStyle = `rgba(215,255,83,${0.8 * a})`;
          ctx.lineWidth = 1.5;
          const [bx0, by0, bx1, by1] = sc.box;
          const m = 6;
          ctx.beginPath();
          ctx.ellipse((bx0 + bx1) / 2, (by0 + by1) / 2, (bx1 - bx0) / 2 + m * 2, (by1 - by0) / 2 + m, 0, 0, Math.PI * 2);
          ctx.stroke();
          if (hover?.key === person.key && !selected) {
            const label = warm ? "Is this you?" : "Who's this?";
            ctx.font = "560 12px 'Geist Variable', ui-sans-serif, system-ui, sans-serif";
            const tw = ctx.measureText(label).width;
            const lx = (bx0 + bx1) / 2;
            const ly = by0 - m - 16;
            ctx.globalAlpha = a;
            ctx.fillStyle = "rgba(14,20,24,0.88)";
            ctx.beginPath();
            ctx.roundRect(lx - tw / 2 - 10, ly - 12, tw + 20, 24, 12);
            ctx.fill();
            ctx.fillStyle = warm ? "#D7FF53" : "#E8EDF0";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(label, lx, ly + 0.5);
          }
          ctx.restore();
        }
      }
      vignette(ctx, W, H, 0.7);
    },
    phase !== "arrived" && phase !== "transform" && frame !== null && size.w > 0,
  );

  // The arrival: the frame falls dark around you, your trail leaves your feet, the turf
  // folds flat into the pitch and your whole game lays itself out (lib/arrival.ts).
  const track = selected ? data.byKey.get(selected.key) : null;
  const drawn = useMemo(() => (track ? smoothForDisplay(track, 3) : null), [track]);
  useFrame(
    (_dt, now) => {
      const canvas = pitchRef.current;
      const a = arrival.current;
      if (!canvas || !a || size.w === 0) return;
      const tau = (now - a.start) / 1000;
      // once it has settled, only redraw when the screen changes size
      const key = `${size.w}x${size.h}x${size.dpr}`;
      if (tau > SETTLED_AT + 0.3 && settled.current === key) return;
      const ctx = prepare(canvas, size);
      if (!ctx) return;
      drawArrival(ctx, a.scene, size.w, size.h, tau);
      // your game warms the turf under the trail (a shader layer; absent without WebGL2)
      if (turfRef.current && turf.current === undefined) turf.current = createTurfGlow(turfRef.current);
      if (turf.current) {
        const g = arrivalGlow(a.scene, size.w, size.h, tau);
        turf.current.draw({ ...g, w: size.w, h: size.h, dpr: size.dpr, field: a.scene.field, trail: a.scene.trail, hz: a.scene.hz, id: a.scene.track.key });
      }
      if (tau > SETTLED_AT + 0.3) settled.current = key;
      if (tau >= SETTLED_AT && arrivedBeat < 2) setArrivedBeat(2);
    },
    (phase === "transform" || phase === "arrived") && size.w > 0,
  );

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    pointer.current = { x: e.clientX - rect.left, y: e.clientY - rect.top, inside: true };
    if (phase === "explore" && !exploring) setExploring(true);
    if (phase === "intro" && beat >= 3) {
      sweep.current = null;
      setBeat(4);
      setPhase("explore");
    }
  };

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    pointer.current = { x, y, inside: true };
    sweep.current = null;
    if (!exploring) setExploring(true);
    if (phase !== "explore" && phase !== "intro") return;
    const g = geometry();
    if (!g) return;
    const hit = nearestFound(g, x, y, false);
    if (hit) {
      setBeat(4);
      setSelected(hit);
      setPhase("confirm");
    } else if (phase === "intro") {
      setBeat(4);
      setPhase("explore");
    }
  };

  const onPointerLeave = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "mouse") pointer.current.inside = false;
  };

  // Keyboard: arrows move the light, Enter picks whoever it has found.
  useEffect(() => {
    if (phase !== "explore") return;
    const onKey = (e: KeyboardEvent) => {
      const g = geometry();
      if (!g || !lightPos.current || (e.target as HTMLElement)?.tagName === "INPUT") return;
      const step = 36;
      const p = pointer.current.inside ? pointer.current : { x: lightPos.current.x, y: lightPos.current.y, inside: true };
      const moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
      if (moves[e.key]) {
        e.preventDefault();
        pointer.current = { x: clamp(p.x + moves[e.key][0], 0, size.w), y: clamp(p.y + moves[e.key][1], 0, size.h), inside: true };
      } else if (e.key === "Enter") {
        const hit = nearestFound(g, lightPos.current.x, lightPos.current.y);
        if (hit) {
          setSelected(hit);
          setPhase("confirm");
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [phase, geometry, size.w, size.h]); // eslint-disable-line react-hooks/exhaustive-deps

  const choose = (person: ClaimPerson) => {
    setListOpen(false);
    setSelected(person);
    setPhase("confirm");
  };

  const keepLooking = () => {
    setSelected(null);
    setPhase("explore");
  };

  const confirmName = () => {
    if (!selected) return;
    const g = geometry();
    // The claim commits when the player finishes the arrival, not before: committing early
    // would swap the screen out from under the transform.
    pending.current = {
      matchId: data.bundle.match.id,
      playerKey: selected.key,
      name: name.trim(),
      claimedAt: new Date().toISOString(),
      ...(data.bundle.identity ? { run: data.bundle.identity.run } : {}),
    };
    if (g && frame && track && drawn) {
      arrival.current = {
        // reduced motion lands on the finished picture
        start: performance.now() - (reduced ? (SETTLED_AT + 1) * 1000 : 0),
        scene: {
          frame,
          cam: { s: g.s, offY: g.offY, pan: pan.current.x },
          fit,
          field: data.bundle.match.field,
          track,
          trail: drawn,
          hz: data.hz,
          t0: claim.t,
          duration: data.bundle.match.duration_s,
          box: selected.box,
          lightR: lightPos.current?.r ?? g.R,
        },
      };
    }
    setPhase("transform");
    window.setTimeout(
      () => {
        setPhase("arrived");
        setArrivedBeat(reduced ? 2 : 1);
      },
      reduced ? 0 : ARRIVE_AT * 1000,
    );
  };

  const first = name.trim();
  const people = numberWord(claim.people.length);
  const peopleTitle = people.charAt(0).toUpperCase() + people.slice(1);
  const selectedReport: PlayerReport | null = selected ? (reports.get(selected.key) ?? null) : null;
  // In your main match, "Yes, that's me" leads to a few more moments to tap yourself in, so the
  // next run of the match follows you (components/TagMoments.tsx). Not in your other matches yet.
  const offerTags = knownName === undefined && !!data.bundle.identity?.tag_moments;
  const afterConfirm = () => (knownName !== undefined ? confirmName() : setPhase("name"));
  const kit = selectedReport ? data.bundle.teams[selectedReport.team] : null;

  return (
    <main className={`find phase-${phase} ${exploring ? "is-exploring" : ""}`}>
      <div
        ref={stageRef}
        className="find-stage"
        onPointerMove={onPointerMove}
        onPointerDown={onPointerDown}
        onPointerLeave={onPointerLeave}
        style={{ cursor: phase === "explore" ? "none" : "default" }}
      >
        <canvas
          ref={canvasRef}
          className="find-canvas"
          role="img"
          aria-label={`A dark camera frame from ${data.bundle.match.title}. Move the light to reveal the players in it.`}
        />
        <canvas ref={pitchRef} className="find-pitch" aria-hidden={phase !== "arrived"} role="img" aria-label="Your movement through the match, drawn on the pitch." />
        <canvas ref={turfRef} className="find-glow" aria-hidden="true" />
      </div>

      <div className="find-copy" aria-live="polite">
        {phase === "intro" || phase === "explore" ? (
          <>
            <p className={`find-beat find-beat--big ${beat >= 1 ? "is-on" : ""} ${beat >= 2 ? "is-past" : ""}`}>{opening}</p>
            <p className={`find-beat ${beat >= 2 ? "is-on" : ""} ${beat >= 3 ? "is-past" : ""}`}>{peopleTitle} people were in this frame.</p>
            <p className={`find-beat find-beat--big ${beat >= 3 ? "is-on" : ""}`}>One of them was you.</p>
            <p className={`find-beat find-beat--cue ${beat >= 4 ? "is-on" : ""}`}>
              {coarse ? "Drag the light to find yourself." : "Move the light to find yourself."}
            </p>
          </>
        ) : null}
        {phase === "arrived" && (
          <div className="find-arrived">
            <h1 className={`t-headline find-beat ${arrivedBeat >= 1 ? "is-on" : ""}`}>
              There you are{first ? `, ${first}` : ""}.
            </h1>
            <p className={`t-lede find-beat ${arrivedBeat >= 2 ? "is-on" : ""}`}>
              Every step we saw, kept. Now let's find what it means.
            </p>
            <button
              type="button"
              className={`btn btn-light find-beat ${arrivedBeat >= 2 ? "is-on" : ""}`}
              onClick={() => {
                const next = pending.current;
                if (next) navigate(done, { before: () => setClaim(next) });
              }}
            >
              {doneLabel} <span className="arrow">→</span>
            </button>
          </div>
        )}
      </div>

      <div className="find-burn t-burn" aria-hidden="true">
        <span className="rec" /> {data.bundle.match.venue} · {data.bundle.match.title} · {claim.camera} · {formatClock(claim.t, true)}
      </div>

      {(phase === "explore" || phase === "intro") && (
        <span className="find-list">
          <button type="button" className="btn-text" onClick={() => setListOpen(true)}>
            Can't find yourself? Choose from a list
          </button>
          {markAbsent && (
            <button
              type="button"
              className="btn-text find-absent"
              onClick={() => {
                markAbsent();
                navigate("/", { replace: true });
              }}
            >
              I wasn't in this match
            </button>
          )}
        </span>
      )}

      <Sheet open={phase === "confirm" && !!selected} onClose={keepLooking} label="Is this you?">
        {selected && selectedReport ? (
          <div className="stack" style={{ ["--gap" as string]: "18px" }}>
            <h2 className="t-title">Is this you?</h2>
            <div className="moments">
              {selectedReport.moments.map((m) => (
                <figure key={m.src} className="moment">
                  <img src={`${data.base}${m.src}`} alt={`A player at ${formatClock(m.t)} of the match`} width={200} height={250} />
                  <figcaption className="t-burn">{formatClock(m.t)}</figcaption>
                </figure>
              ))}
            </div>
            <p className="t-small">
              {kit?.kit && <span className={`kit-dot kit-dot--${kit.kit}`} />} {kit?.name} · in view for about {Math.round(selectedReport.coverage.observed_s ?? 0)} of the{" "}
              {data.bundle.match.duration_s} seconds. Three moments the cameras caught of this player.
            </p>
            <div className="row">
              <button type="button" className="btn btn-light" onClick={() => (offerTags ? setPhase("tags") : afterConfirm())}>
                Yes, that's me
              </button>
              <button type="button" className="btn btn-ghost" onClick={keepLooking}>
                Not me
              </button>
            </div>
          </div>
        ) : selected ? (
          <div className="stack">
            <h2 className="t-title">{roleNote(selected).title}</h2>
            <p className="t-body">{roleNote(selected).body}</p>
            <div className="row">
              <button type="button" className="btn btn-ghost" onClick={keepLooking}>
                Keep looking
              </button>
            </div>
          </div>
        ) : null}
      </Sheet>

      <Sheet open={phase === "tags" && !!selected} onClose={afterConfirm} label="Help us follow you">
        {selected && <TagMoments data={data} playerKey={selected.key} onDone={afterConfirm} />}
      </Sheet>

      <Sheet open={phase === "name"} onClose={() => setPhase("confirm")} label="What should we call you?">
        <form
          className="stack"
          onSubmit={(e) => {
            e.preventDefault();
            confirmName();
          }}
        >
          <h2 className="t-title">What should we call you?</h2>
          <label className="field">
            <span className="visually-hidden">First name</span>
            <input value={name} onChange={(e) => setName(e.currentTarget.value)} placeholder="First name" maxLength={24} autoComplete="given-name" />
          </label>
          <p className="t-small">Your name stays on this device.</p>
          <div className="row">
            <button type="submit" className="btn btn-light">
              That's me <span className="arrow">→</span>
            </button>
          </div>
        </form>
      </Sheet>

      <Sheet open={listOpen} onClose={() => setListOpen(false)} label="Choose yourself from a list">
        <div className="stack">
          <h2 className="t-title">Who were you?</h2>
          <p className="t-small">Everyone we can build a report for in this game.</p>
          <ul className="pick-list">
            {claimable.map((person) => {
              const r = reports.get(person.key);
              const team = r ? data.bundle.teams[r.team] : null;
              const m = r?.moments[1] ?? r?.moments[0];
              return (
                <li key={person.key}>
                  <button type="button" onClick={() => choose(person)}>
                    {m && <img src={`${data.base}${m.src}`} alt="" width={56} height={70} />}
                    <span>
                      <strong>
                        {team?.kit && <span className={`kit-dot kit-dot--${team.kit}`} />} {team?.name}
                      </strong>
                      <span className="t-small">In view for about {Math.round(r?.coverage.observed_s ?? 0)} seconds</span>
                    </span>
                    <span className="arrow" aria-hidden="true">→</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      </Sheet>
    </main>
  );
}
