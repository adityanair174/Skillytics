import { useEffect, useMemo, useRef, useState } from "react";
import { smoothForDisplay } from "../data/load";
import type { PlayerView } from "../data/match";
import type { CardStyle, PassportDetails } from "../data/passport";
import { type Light, formatSpeed, formatWorkRate, lightOf, movementShown } from "../data/trust";
import type { Field, TeamInfo } from "../data/types";
import { reducedMotionNow, useCoarsePointer, useFrame } from "../lib/motion";

// The Passport card: an identity earned from evidence, not a FIFA rating. The face is the
// player's own (number, position, name); the texture is their real movement from the match;
// the back says how it was made. What goes on it is the player's choice, and only numbers
// that are not withheld can appear at all.

export interface CardStat {
  label: string;
  value: string;
  light: Light;
}

export function cardSignature(view: PlayerView): string {
  if (view.report.metrics.movement_heatmap.status !== "withheld" && view.analysis.present > 0) {
    const [band, share] = (Object.entries(view.analysis.bands) as [string, number][]).reduce((a, b) => (b[1] > a[1] ? b : a));
    if (share >= 0.5) return band === "centre" ? "Through the middle." : band === "far" ? "The far side." : "The near side.";
  }
  if (view.findings.some((f) => f.family === "intensity")) return "One clear burst.";
  return "The story has started.";
}

export function cardStats(view: PlayerView): CardStat[] {
  const stats: CardStat[] = [];
  const wr = formatWorkRate(view.report.metrics.work_rate);
  if (wr) stats.push({ label: "m/min work rate", value: `~${wr.value}`, light: wr.light });
  const sp = formatSpeed(view.report.metrics.sustained_top_speed);
  if (sp) stats.push({ label: "km/h top speed", value: sp.kmh.replace(" km/h", ""), light: sp.light });
  const seen = Math.round(view.report.coverage.observed_s ?? 0);
  stats.push({ label: "seconds seen", value: String(seen), light: lightOf("directional") });
  return stats.slice(0, 3);
}

/** The big mark: the shirt number if the player gave one, else their initial. */
export function cardMark(name: string, details: PassportDetails): string {
  return details.number.trim() || name.trim().charAt(0).toUpperCase() || "?";
}

export function nameLines(name: string): [string, string] {
  const parts = name.trim().split(/\s+/);
  return parts.length > 1 ? [parts[0], parts.slice(1).join(" ")] : [parts[0] ?? "", ""];
}

export interface CardContent {
  mark: string;
  position: string | null;
  name: [string, string];
  signature: string | null;
  foot: string | null;
  matchLine: string;
  stats: CardStat[] | null;
}

/** Everything that goes on the front of the card, after the player's choices. */
export function cardContent(view: PlayerView, name: string, team: TeamInfo, matchLabel: string, matchCount: number, details: PassportDetails): CardContent {
  const { show } = details;
  const where = show.place && details.place.trim() ? details.place.trim() : show.team ? matchLabel : null;
  const foot = [show.team ? team.name : null, where].filter(Boolean).join(" · ") || null;
  return {
    mark: cardMark(name, details),
    position: details.position || null,
    name: nameLines(name),
    signature: show.signature ? cardSignature(view) : null,
    foot,
    matchLine: `Match ${String(matchCount).padStart(2, "0")}`,
    stats: show.numbers ? cardStats(view) : null,
  };
}

const PALETTE: Record<CardStyle, { bg: [string, string]; ink: string; dim: string; mark: string; sig: string; trace: string; chip: string; rule: string; circle: string }> = {
  blue: { bg: ["#2d58f0", "#1d42d4"], ink: "#FFFFFF", dim: "rgba(255,255,255,0.78)", mark: "#D7FF53", sig: "#D7FF53", trace: "255,255,255", chip: "rgba(255,255,255,0.16)", rule: "rgba(255,255,255,0.22)", circle: "rgba(255,255,255,0.07)" },
  night: { bg: ["#18222a", "#0b1013"], ink: "#E8EDF0", dim: "rgba(232,237,240,0.72)", mark: "#D7FF53", sig: "#D7FF53", trace: "215,255,83", chip: "rgba(232,237,240,0.1)", rule: "rgba(232,237,240,0.16)", circle: "rgba(215,255,83,0.05)" },
  paper: { bg: ["#ffffff", "#eef1f6"], ink: "#20242B", dim: "rgba(32,36,43,0.66)", mark: "#254FE8", sig: "#254FE8", trace: "32,36,43", chip: "rgba(32,36,43,0.07)", rule: "rgba(32,36,43,0.14)", circle: "rgba(37,79,232,0.05)" },
};

/** Draws the match as line-work, pitch turned on its side to fill a portrait card. */
function drawTrace(ctx: CanvasRenderingContext2D, w: number, h: number, drawn: { x: Float32Array; y: Float32Array }, speed: Float32Array, field: Field, rgb: string, alpha = 1) {
  const pad = w * 0.08;
  const s = Math.min((w - 2 * pad) / field.width_m, (h - 2 * pad) / field.length_m);
  const ox = (w - field.width_m * s) / 2;
  const oy = (h - field.length_m * s) / 2;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let i = 1; i < drawn.x.length; i++) {
    const x0 = drawn.x[i - 1];
    const x1 = drawn.x[i];
    if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
    const t = Math.min(1, (Number.isFinite(speed[i]) ? speed[i] : 1.5) / 6);
    ctx.strokeStyle = `rgba(${rgb},${(0.1 + 0.32 * t) * alpha})`;
    ctx.lineWidth = Math.max(1, s * (0.08 + 0.1 * t));
    ctx.beginPath();
    ctx.moveTo(ox + drawn.y[i - 1] * s, oy + x0 * s);
    ctx.lineTo(ox + drawn.y[i] * s, oy + x1 * s);
    ctx.stroke();
  }
  ctx.restore();
}

interface Props {
  view: PlayerView;
  name: string;
  team: TeamInfo;
  field: Field;
  matchLabel: string;
  matchCount: number;
  details: PassportDetails;
  illustrative?: boolean;
}

export function PlayerCard({ view, name, team, field, matchLabel, matchCount, details, illustrative = false }: Props) {
  const cardRef = useRef<HTMLDivElement>(null);
  const traceRef = useRef<HTMLCanvasElement>(null);
  const tilt = useRef({ x: 0, y: 0, tx: 0, ty: 0, gx: 50, gy: 30 });
  const [flipped, setFlipped] = useState(false);
  const coarse = useCoarsePointer();
  const drawn = useMemo(() => smoothForDisplay(view.track, 3), [view.track]);
  const content = cardContent(view, name, team, matchLabel, matchCount, details);
  const backStats = cardStats(view);
  const palette = PALETTE[details.style];

  useEffect(() => {
    const canvas = traceRef.current;
    if (!canvas) return;
    const w = 400;
    const h = 560;
    canvas.width = w * 2;
    canvas.height = h * 2;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(2, 2);
    ctx.clearRect(0, 0, w, h);
    if (movementShown(view.report)) drawTrace(ctx, w, h, drawn, view.analysis.speed, field, palette.trace);
  }, [drawn, view.analysis.speed, view.report, field, palette.trace]);

  // Track: the card leans toward the pointer and the light glides across it.
  useFrame(
    (dt) => {
      const el = cardRef.current;
      if (!el) return;
      const t = tilt.current;
      const k = 1 - (1 - 0.12) ** (dt * 60);
      t.x += (t.tx - t.x) * k;
      t.y += (t.ty - t.y) * k;
      el.style.setProperty("--rx", `${t.x.toFixed(2)}deg`);
      el.style.setProperty("--ry", `${t.y.toFixed(2)}deg`);
      el.style.setProperty("--gx", `${t.gx.toFixed(1)}%`);
      el.style.setProperty("--gy", `${t.gy.toFixed(1)}%`);
    },
    !reducedMotionNow(),
  );

  const onMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width;
    const ny = (e.clientY - r.top) / r.height;
    tilt.current.ty = (nx - 0.5) * 14;
    tilt.current.tx = -(ny - 0.5) * 12;
    tilt.current.gx = nx * 100;
    tilt.current.gy = ny * 100;
  };
  const onLeave = () => {
    tilt.current.tx = 0;
    tilt.current.ty = 0;
    tilt.current.gx = 50;
    tilt.current.gy = 30;
  };

  return (
    <div className="card-stage" onPointerMove={coarse ? undefined : onMove} onPointerLeave={onLeave}>
      <div
        ref={cardRef}
        className={`pcard pcard--${details.style} ${flipped ? "is-flipped" : ""}`}
        role="button"
        tabIndex={0}
        aria-pressed={flipped}
        aria-label={`${name}'s Skillytics card. ${flipped ? "Showing how it was made." : "Press to see how it was made."}`}
        onClick={() => setFlipped((f) => !f)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setFlipped((f) => !f);
          }
        }}
      >
        <div className="pcard-face pcard-front">
          <canvas ref={traceRef} className="pcard-trace" aria-hidden="true" />
          <div className="pcard-top">
            <span className="pcard-brand">
              <i aria-hidden="true" />
              skillytics
            </span>
            <span className="pcard-chip">{illustrative ? "Illustrative" : "Estimated"}</span>
          </div>
          <div className="pcard-mark">{content.mark}</div>
          {content.position && <p className="pcard-pos">{content.position}</p>}
          <div className={`pcard-bottom ${content.stats ? "has-stats" : ""}`}>
            <h3 className="pcard-name">
              {content.name[0]}
              {content.name[1] ? <br /> : null}
              {content.name[1]}
              <span className="pcard-stop">.</span>
            </h3>
            {content.signature && <p className="pcard-sig">{content.signature}</p>}
            {content.stats && (
              <div className="pcard-front-stats">
                {content.stats.map((s) => (
                  <span key={s.label}>
                    <strong>{s.value}</strong>
                    {s.label}
                  </span>
                ))}
              </div>
            )}
            <div className="pcard-foot">
              <span>{content.foot ?? "Skillytics player"}</span>
              <span>{content.matchLine}</span>
            </div>
          </div>
          <div className="pcard-glare" aria-hidden="true" />
        </div>
        <div className="pcard-face pcard-back">
          <p className="pcard-back-label">How this card was made</p>
          <p className="pcard-back-title">From {Math.round(view.report.coverage.observed_s ?? 0)} seconds of you we could see clearly.</p>
          <div className="pcard-stats">
            {backStats.map((s) => (
              <div key={s.label}>
                <strong>{s.value}</strong>
                <span>
                  <i className={`pcard-dot pcard-dot--${s.light}`} aria-hidden="true" />
                  {s.label}
                </span>
              </div>
            ))}
          </div>
          <ul>
            <li>The lines are your movement through the match. Brighter is faster.</li>
            <li>Rounded estimates only. Anything we couldn't stand behind isn't here.</li>
            <li>Number and position are yours to choose. We don't assess roles.</li>
          </ul>
          <p className="pcard-back-foot">Private until you send it.</p>
          <div className="pcard-glare" aria-hidden="true" />
        </div>
      </div>
      <p className="card-hint t-small">{coarse ? "Tap" : "Click"} the card to turn it over.</p>
    </div>
  );
}

/** Renders the front of the card, as the player chose it, to a PNG for saving or sending. */
export async function cardImage(props: Omit<Props, "illustrative">): Promise<Blob | null> {
  await document.fonts.ready;
  const W = 1080;
  const H = 1512;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const p = PALETTE[props.details.style];
  const content = cardContent(props.view, props.name, props.team, props.matchLabel, props.matchCount, props.details);

  const bg = ctx.createLinearGradient(0, 0, W * 0.6, H);
  bg.addColorStop(0, p.bg[0]);
  bg.addColorStop(1, p.bg[1]);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = p.circle;
  ctx.beginPath();
  ctx.arc(W * 0.92, H * 0.18, W * 0.62, 0, Math.PI * 2);
  ctx.fill();
  if (movementShown(props.view.report)) drawTrace(ctx, W, H, smoothForDisplay(props.view.track, 3), props.view.analysis.speed, props.field, p.trace, 0.9);

  const left = 84;
  ctx.fillStyle = p.ink;
  ctx.font = "italic 460 50px 'Fraunces Variable', Georgia, serif";
  ctx.fillText("skillytics", left + 34, 132);
  ctx.fillStyle = p.mark;
  ctx.beginPath();
  ctx.arc(left + 10, 118, 10, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = p.dim;
  ctx.font = "600 26px 'Geist Variable', system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("ESTIMATED", W - left, 128);
  ctx.textAlign = "left";

  ctx.fillStyle = p.mark;
  ctx.font = "800 330px 'Geist Variable', system-ui, sans-serif";
  ctx.fillText(content.mark, left - 12, 520);
  if (content.position) {
    ctx.fillStyle = p.dim;
    ctx.font = "600 30px 'Geist Variable', system-ui, sans-serif";
    ctx.fillText(content.position.toUpperCase(), left, 600);
  }

  // Bottom block, built upwards from the footer so optional lines never collide.
  let y = H - 96;
  ctx.fillStyle = p.dim;
  ctx.font = "600 26px 'Geist Variable', system-ui, sans-serif";
  ctx.fillText((content.foot ?? "Skillytics player").toUpperCase(), left, y);
  ctx.textAlign = "right";
  ctx.fillText(`${content.matchLine.toUpperCase()}${content.stats ? " · ROUNDED ESTIMATES" : ""}`, W - left, y);
  ctx.textAlign = "left";
  y -= 54;
  ctx.strokeStyle = p.rule;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(left, y);
  ctx.lineTo(W - left, y);
  ctx.stroke();
  y -= 40;
  if (content.stats) {
    content.stats.forEach((s, i) => {
      const x = left + i * 300;
      ctx.fillStyle = p.ink;
      ctx.font = "400 72px 'Fraunces Variable', Georgia, serif";
      ctx.fillText(s.value, x, y);
      ctx.fillStyle = p.dim;
      ctx.font = "600 20px 'Geist Variable', system-ui, sans-serif";
      ctx.fillText(s.label.toUpperCase(), x, y + 34);
    });
    y -= 120;
  }
  if (content.signature) {
    ctx.fillStyle = p.sig;
    ctx.font = "italic 400 54px 'Fraunces Variable', Georgia, serif";
    ctx.fillText(content.signature, left, y);
    y -= 90;
  }
  ctx.fillStyle = p.ink;
  ctx.font = "440 150px 'Fraunces Variable', Georgia, serif";
  const [first, rest] = content.name;
  if (rest) {
    ctx.fillText(`${rest}.`, left - 6, y);
    y -= 150;
    ctx.fillText(first, left - 6, y);
  } else {
    ctx.fillText(`${first}.`, left - 6, y);
  }
  return new Promise((resolve) => canvas.toBlob((b) => resolve(b), "image/png"));
}
