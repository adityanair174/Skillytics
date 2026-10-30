import { useCallback, useEffect, useMemo, useRef } from "react";
import type { Demo } from "../data/edge";
import { H, type Pt, W, angleAt, at, buildScene, waypoints, windowAlpha } from "../lib/drills";
import { useFrame, useInView, useReducedMotion } from "../lib/motion";

// A drill, shown instead of described: the player (blue), the ball, cones, and where the
// player is looking. Loops while on screen; a single explanatory still for reduced motion.

const cone = ([x, y]: Pt) => `M${x},${y - 7} L${x + 6.5},${y + 5} L${x - 6.5},${y + 5} Z`;
const poly = (points: Pt[]) => points.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");

function arrowHead(from: Pt, to: Pt): string {
  const a = Math.atan2(to[1] - from[1], to[0] - from[0]);
  const h = 8;
  return `M${to[0] - h * Math.cos(a - 0.5)},${to[1] - h * Math.sin(a - 0.5)} L${to[0]},${to[1]} L${to[0] - h * Math.cos(a + 0.5)},${to[1] - h * Math.sin(a + 0.5)}`;
}

export function DrillDemo({ demo, label, playing = true, className = "" }: { demo: Demo; label: string; playing?: boolean; className?: string }) {
  const scene = useMemo(() => buildScene(demo), [demo]);
  const svg = useRef<SVGSVGElement>(null);
  const player = useRef<SVGGElement>(null);
  const facing = useRef<SVGPathElement>(null);
  const ball = useRef<SVGCircleElement>(null);
  const flashes = useRef<(SVGGElement | null)[]>([]);
  const arrows = useRef<(SVGGElement | null)[]>([]);
  const cones = useRef<(SVGPathElement | null)[]>([]);
  const trace = useRef<SVGPathElement>(null);
  const feet = useRef<(SVGRectElement | null)[]>([]);
  const inView = useInView(svg, "0px", false);
  const reduced = useReducedMotion();
  const t = useRef(0);

  const paint = useCallback(
    (time: number) => {
      if (scene.player && player.current) {
        const [x, y] = at(scene.player, time);
        player.current.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)})`);
      }
      if (scene.facing && facing.current) facing.current.setAttribute("transform", `rotate(${angleAt(scene.facing, time).toFixed(1)})`);
      if (scene.ball && ball.current) {
        const [x, y] = at(scene.ball, time);
        ball.current.setAttribute("cx", x.toFixed(1));
        ball.current.setAttribute("cy", y.toFixed(1));
      }
      scene.flashes.forEach((f, i) => flashes.current[i]?.setAttribute("opacity", windowAlpha(time, f.t0, f.t1).toFixed(2)));
      scene.arrows.forEach((a, i) => arrows.current[i]?.setAttribute("opacity", windowAlpha(time, a.t0, a.t1).toFixed(2)));
      scene.markers.forEach((_, i) => cones.current[i]?.classList.toggle("is-lit", scene.lit.some((l) => l.marker === i && time >= l.t0 && time <= l.t1)));
      if (scene.special === "rehearse" && trace.current) {
        const p = Math.min(1, Math.max(0, (time - 0.15) / 0.5));
        trace.current.style.strokeDashoffset = String(1 - p);
      }
      if (scene.special === "mastery") {
        const left = Math.round(time * 16) % 2 === 0;
        feet.current[0]?.setAttribute("y", left ? "92" : "98");
        feet.current[1]?.setAttribute("y", left ? "98" : "92");
      }
    },
    [scene],
  );

  useEffect(() => {
    t.current = reduced ? scene.still : 0;
    paint(t.current);
  }, [scene, reduced, paint]);

  useFrame(
    (dt) => {
      t.current = (t.current + dt / scene.dur) % 1;
      paint(t.current);
    },
    playing && inView && !reduced,
  );

  return (
    <svg ref={svg} className={`drill-demo ${className}`} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      <rect className="dd-ground" x={0} y={0} width={W} height={H} rx={16} />
      {scene.wall === "top" && <rect className="dd-wall" x={44} y={4} width={232} height={10} rx={3} />}
      {scene.wall === "left" && <rect className="dd-wall" x={6} y={34} width={10} height={112} rx={3} />}
      {scene.ball && scene.special !== "mastery" && <path className="dd-guide dd-guide--pass" d={poly(waypoints(scene.ball))} />}
      {scene.player && <path className="dd-guide dd-guide--run" d={poly(waypoints(scene.player))} />}
      {scene.markers.map((m, i) => (
        <path
          key={`${m[0]}-${m[1]}`}
          ref={(el) => {
            cones.current[i] = el;
          }}
          className="dd-cone"
          d={cone(m)}
        />
      ))}
      {scene.arrows.map((a, i) => (
        <g
          key={`${a.t0}`}
          ref={(el) => {
            arrows.current[i] = el;
          }}
          className="dd-arrow"
          opacity={0}
        >
          <line x1={a.from[0]} y1={a.from[1]} x2={a.to[0]} y2={a.to[1]} />
          <path d={arrowHead(a.from, a.to)} />
        </g>
      ))}

      {scene.special === "rehearse" && (
        <g>
          <rect className="dd-phone" x={120} y={14} width={80} height={140} rx={14} />
          <rect className="dd-screen" x={127} y={26} width={66} height={116} rx={6} />
          <rect className="dd-mini-pitch" x={132} y={44} width={56} height={80} rx={2} />
          <rect className="dd-mini-band" x={132} y={98} width={56} height={26} />
          <path ref={trace} className="dd-mini-run" d="M150,70 L162,112" pathLength={1} />
          <circle className="dd-mini-you" cx={150} cy={70} r={4.5} />
          <circle className="dd-mini-ball" cx={172} cy={116} r={2.6} />
        </g>
      )}
      {scene.special === "mastery" && (
        <g>
          <rect
            ref={(el) => {
              feet.current[0] = el;
            }}
            className="dd-foot"
            x={128}
            y={96}
            width={13}
            height={26}
            rx={6.5}
          />
          <rect
            ref={(el) => {
              feet.current[1] = el;
            }}
            className="dd-foot"
            x={179}
            y={96}
            width={13}
            height={26}
            rx={6.5}
          />
        </g>
      )}

      {scene.player && (
        <g ref={player}>
          {scene.facing && <path ref={facing} className="dd-facing" d="M0,0 L32,-13 A35,35 0 0 1 32,13 Z" />}
          <circle className="dd-player" r={9} />
        </g>
      )}
      {scene.ball && <circle ref={ball} className="dd-ball" r={4.8} />}
      {scene.flashes.map((f, i) => {
        const w = f.text.length * 6.2 + 22;
        return (
          <g
            key={`${f.t0}-${f.text}`}
            ref={(el) => {
              flashes.current[i] = el;
            }}
            className="dd-flash"
            opacity={0}
            transform={`translate(${Math.min(W - w / 2 - 4, Math.max(w / 2 + 4, f.at[0]))} ${f.at[1]})`}
          >
            <rect x={-w / 2} y={-11} width={w} height={22} rx={11} />
            <text y={4} textAnchor="middle">
              {f.text}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
