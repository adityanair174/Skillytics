import { useEffect, useMemo, useRef, useState } from "react";
import type { PlayerView } from "../data/match";
import type { PassportDetails } from "../data/passport";
import { TIERS, TIER_COLOURS, platesFor, tierIndex, tierLine } from "../data/tiers";
import { type Light, formatSpeed, formatWorkRate, lightOf, movementShown } from "../data/trust";
import type { Field, TeamInfo } from "../data/types";
import { heatFor } from "../lib/heat";
import { reducedMotionNow, useCoarsePointer, useFrame } from "../lib/motion";
import { drawRelief, hexRGB, reliefModel } from "../lib/relief";
import { isWholeMatch, spanWords } from "../data/duration";

// The Passport card: the same card as on skillytics.pro, filled with the player's own match.
// Its level (Beginner, Amateur, Rising, Advanced) comes only from matches on camera; its
// picture is where they played, built up as a contour model that grows with every match; the
// number and position are theirs to choose. Numbers are counts of their own record, never
// grades, and the estimated performance numbers only appear if the player turns them on.
// The back says how it was made.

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
  stats.push(
    isWholeMatch(seen)
      ? { label: "minutes seen", value: String(Math.round(seen / 60)), light: lightOf("directional") }
      : { label: "seconds seen", value: String(seen), light: lightOf("directional") },
  );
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

/** Counts from the player's own record: matches on camera, moments they kept, sessions done. */
export interface CardRecord {
  moments: number;
  sessions: number;
}

export interface CardContent {
  mark: string;
  position: string | null;
  name: [string, string];
  /** "ADITYA · NO. 7" */
  idLine: string;
  signature: string | null;
  /** the signature line when it's on, else the level's own words */
  title: string;
  line: string;
  foot: string | null;
  matchLine: string;
  /** estimated performance numbers, only when the player turns them on */
  stats: CardStat[] | null;
  tier: number;
  tierLabel: string;
  plates: number;
  record: { label: string; value: string }[];
}

const two = (n: number) => String(Math.max(0, Math.round(n))).padStart(2, "0");

/** Everything that goes on the front of the card, after the player's choices. */
export function cardContent(view: PlayerView, name: string, team: TeamInfo, matchLabel: string, matchCount: number, details: PassportDetails, record: CardRecord = { moments: 0, sessions: 0 }): CardContent {
  const { show } = details;
  const where = show.place && details.place.trim() ? details.place.trim() : show.team ? matchLabel : null;
  const foot = [show.team ? team.name : null, where].filter(Boolean).join(" · ") || null;
  const matches = Math.max(1, matchCount);
  const tier = tierIndex(matches);
  const signature = show.signature ? cardSignature(view) : null;
  const first = nameLines(name)[0] || name;
  return {
    mark: cardMark(name, details),
    position: details.position || null,
    name: nameLines(name),
    idLine: [first.toUpperCase(), details.number.trim() ? `NO. ${details.number.trim()}` : null].filter(Boolean).join(" · "),
    signature,
    title: signature ?? TIERS[tier].title,
    line: tierLine(matches),
    foot,
    matchLine: `Match ${String(matches).padStart(2, "0")}`,
    stats: show.numbers ? cardStats(view) : null,
    tier,
    tierLabel: TIERS[tier].label,
    plates: platesFor(matches),
    record: [
      { label: "Matches", value: two(matches) },
      { label: "Moments kept", value: two(record.moments) },
      { label: "Sessions", value: two(record.sessions) },
    ],
  };
}

const BARS = [0, 4, 10, 13, 20, 23, 29, 37, 41, 44, 51, 54, 62, 66, 71, 78, 81, 87];

/** The pitch with no plates on it, for a player whose movement is held back. */
const emptyModel = (field: Field) => reliefModel({ nx: 2, ny: 2, cell: 1, data: new Float32Array(4), max: 0 }, field);

interface Props {
  view: PlayerView;
  name: string;
  team: TeamInfo;
  field: Field;
  matchLabel: string;
  matchCount: number;
  details: PassportDetails;
  record?: CardRecord;
  illustrative?: boolean;
}

export function PlayerCard({ view, name, team, field, matchLabel, matchCount, details, record, illustrative = false }: Props) {
  const cardRef = useRef<HTMLDivElement>(null);
  const artRef = useRef<HTMLCanvasElement>(null);
  const tilt = useRef({ x: 0, y: 0, tx: 0, ty: 0, gx: 50, gy: 30 });
  const drawn = useRef({ turn: NaN, grow: NaN, w: 0, h: 0 });
  const box = useRef({ w: 0, h: 0 });
  const grow = useRef(reducedMotionNow() ? 1 : 0);
  const [flipped, setFlipped] = useState(false);
  const coarse = useCoarsePointer();
  const content = cardContent(view, name, team, matchLabel, matchCount, details, record);
  const backStats = cardStats(view);
  const tierId = TIERS[content.tier].id;
  const colours = TIER_COLOURS[tierId];
  const shown = movementShown(view.report);
  const model = useMemo(() => (shown ? reliefModel(heatFor(view.track, field), field) : emptyModel(field)), [shown, view.track, field]);
  const tint = useMemo(() => hexRGB(colours.glow), [colours.glow]);

  // the picture: drawn when its size, the pointer's turn or the rising plates change
  const paint = (force = false) => {
    const canvas = artRef.current;
    if (!canvas) return;
    const { w, h } = box.current;
    if (!w || !h) return;
    const turn = tilt.current.y / 14;
    const d = drawn.current;
    if (!force && d.w === w && d.h === h && Math.abs(d.turn - turn) < 0.002 && Math.abs(d.grow - grow.current) < 0.002) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (d.w !== w || d.h !== h) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawRelief(ctx, w, h, model, shown ? content.plates * grow.current : 0, { tint, pointer: turn, label: shown });
    drawn.current = { turn, grow: grow.current, w, h };
  };

  useEffect(() => {
    const canvas = artRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    box.current = { w: Math.round(rect.width), h: Math.round(rect.height) };
    paint(true);
    if (!("ResizeObserver" in window)) return;
    // the size comes from here, so a frame never has to measure the page
    const observer = new ResizeObserver(([entry]) => {
      box.current = { w: Math.round(entry.contentRect.width), h: Math.round(entry.contentRect.height) };
      paint();
    });
    observer.observe(canvas);
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, content.plates, tint]);

  // Each frame: the card leans toward the pointer, the light glides across it, and on first
  // sight the plates rise into place.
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
      if (grow.current < 1) grow.current = Math.min(1, grow.current + dt / 1.6);
      paint();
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

  const style = {
    "--tier-a": colours.a,
    "--tier-b": colours.b,
    "--tier-accent": colours.accent,
    "--tier-glow": colours.glow,
    "--frame-a": colours.frame[0],
    "--frame-b": colours.frame[1],
    "--frame-c": colours.frame[2],
  } as React.CSSProperties;
  const matchWord = matchCount <= 1 ? "1 match" : `${matchCount} matches`;

  return (
    <div className="card-stage" onPointerMove={coarse ? undefined : onMove} onPointerLeave={onLeave}>
      <div
        ref={cardRef}
        className={`pcard pcard--earned pcard--${tierId} ${flipped ? "is-flipped" : ""}`}
        style={style}
        role="button"
        tabIndex={0}
        aria-pressed={flipped}
        aria-label={`${name}'s Skillytics card, ${content.tierLabel}, ${matchWord}. ${flipped ? "Showing how it was made." : "Press to see how it was made."}`}
        onClick={() => setFlipped((f) => !f)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setFlipped((f) => !f);
          }
        }}
      >
        <div className="pcard-face pcard-front pc-face">
          <div className="pc-top">
            <strong>
              skillytics<sup>®</sup>
            </strong>
            <span>
              <b>{content.tierLabel}</b> · {illustrative ? "Illustrative" : "Estimated"}
            </span>
          </div>
          <div className="pc-art">
            <canvas ref={artRef} aria-hidden="true" />
            <span className="pc-number" aria-hidden="true">
              {content.mark}
            </span>
            {content.position && <span className="pc-pos">{content.position}</span>}
            {content.tier === TIERS.length - 1 && (
              <span className="pc-stamp" aria-hidden="true">
                <b>100+</b>matches
              </span>
            )}
            <span className="pc-truth">{shown ? `Your zones · ${matchWord}` : "Zones held back · not enough seen"}</span>
          </div>
          <div className="pc-id">
            <span className="pc-name">{content.idLine}</span>
            {content.foot && <span>{content.foot}</span>}
          </div>
          <h3 className={`pc-title ${content.signature ? "" : "is-pending"}`}>{content.title}</h3>
          <p className="pc-line">{content.line}</p>
          {content.stats && <p className="pc-numbers">{content.stats.map((s) => `${s.value} ${s.label.split(" ")[0]}`).join(" · ")} · estimates</p>}
          <dl className="pc-stats">
            {content.record.map((r) => (
              <div key={r.label}>
                <dt>{r.label}</dt>
                <dd>{r.value}</dd>
              </div>
            ))}
          </dl>
          <div className="pc-foot">
            <span className="pc-pips" aria-hidden="true">
              {TIERS.map((t, i) => (
                <i key={t.id} className={i <= content.tier ? "is-on" : ""} />
              ))}
            </span>
            <span>Still becoming</span>
            <svg viewBox="0 0 100 18" aria-hidden="true">
              <path d={BARS.map((b) => `M${2 + b} 0v18`).join("")} />
            </svg>
          </div>
          <div className="pcard-glare" aria-hidden="true" />
        </div>
        <div className="pcard-face pcard-back">
          <p className="pcard-back-label">How this card was made</p>
          <p className="pcard-back-title">From {spanWords(view.report.coverage.observed_s ?? 0)} of you we could see clearly.</p>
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
            <li>The picture is where you played, cut like a contour map: the higher the plate, the more of your time was there.</li>
            <li>Your level comes only from matches on camera: Amateur at 10, Rising at 50, Advanced at 100.</li>
            <li>Number and position are yours to choose. We don't assess roles. Rounded estimates only.</li>
          </ul>
          <p className="pcard-back-foot">Private until you send it.</p>
          <div className="pcard-glare" aria-hidden="true" />
        </div>
      </div>
      <p className="card-hint t-small">{coarse ? "Tap" : "Click"} the card to turn it over.</p>
    </div>
  );
}

// ---------- The copy you save or send ----------

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function fitFont(ctx: CanvasRenderingContext2D, text: string, maxWidth: number, size: number, rest: string) {
  let px = size;
  ctx.font = `${rest.replace("{px}", String(px))}`;
  while (ctx.measureText(text).width > maxWidth && px > 20) {
    px -= 2;
    ctx.font = `${rest.replace("{px}", String(px))}`;
  }
}

/** Renders the front of the card, as the player chose it, to a PNG for saving or sending. */
export async function cardImage(props: Omit<Props, "illustrative">): Promise<Blob | null> {
  await document.fonts.ready;
  const W = 1080;
  const H = 1600;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const content = cardContent(props.view, props.name, props.team, props.matchLabel, props.matchCount, props.details, props.record);
  const colours = TIER_COLOURS[TIERS[content.tier].id];
  const display = "'Space Grotesk Variable', 'Space Grotesk', system-ui, sans-serif";
  const mono = "'DM Mono', ui-monospace, monospace";

  // the frame and the face
  ctx.fillStyle = "#0b120d";
  ctx.fillRect(0, 0, W, H);
  const frame = ctx.createLinearGradient(0, 0, W, H);
  frame.addColorStop(0, colours.frame[0]);
  frame.addColorStop(0.42, colours.frame[1]);
  frame.addColorStop(0.78, colours.frame[2]);
  ctx.fillStyle = frame;
  roundRect(ctx, 24, 24, W - 48, H - 48, 60);
  ctx.fill();
  const face = ctx.createLinearGradient(0, 0, W * 0.55, H);
  face.addColorStop(0, colours.a);
  face.addColorStop(0.72, colours.b);
  ctx.fillStyle = face;
  roundRect(ctx, 30, 30, W - 60, H - 60, 54);
  ctx.fill();
  const glow = ctx.createRadialGradient(W * 0.74, H * 0.1, 0, W * 0.74, H * 0.1, W * 0.4);
  glow.addColorStop(0, `${colours.glow}aa`);
  glow.addColorStop(1, `${colours.glow}00`);
  ctx.fillStyle = glow;
  ctx.fillRect(30, 30, W - 60, H * 0.4);

  const left = 84;
  const right = W - 84;
  ctx.fillStyle = "#eeeee5";
  ctx.font = `700 52px ${display}`;
  ctx.fillText("skillytics®", left, 128);
  ctx.textAlign = "right";
  ctx.font = `500 27px ${mono}`;
  ctx.fillStyle = colours.accent;
  ctx.fillText(`${content.tierLabel.toUpperCase()} · ESTIMATED`, right, 124);
  ctx.textAlign = "left";

  // the picture
  const art = { x: 66, y: 168, w: W - 132, h: Math.round((W - 132) / 1.2) };
  const picture = document.createElement("canvas");
  picture.width = art.w;
  picture.height = art.h;
  const pctx = picture.getContext("2d");
  if (pctx) {
    const model = movementShown(props.view.report) ? reliefModel(heatFor(props.view.track, props.field), props.field) : emptyModel(props.field);
    drawRelief(pctx, art.w, art.h, model, movementShown(props.view.report) ? content.plates : 0, { tint: hexRGB(colours.glow), label: movementShown(props.view.report) });
  }
  ctx.save();
  roundRect(ctx, art.x, art.y, art.w, art.h, 36);
  ctx.clip();
  ctx.drawImage(picture, art.x, art.y);
  ctx.restore();
  ctx.save();
  ctx.font = `600 380px ${display}`;
  ctx.lineWidth = 4;
  ctx.strokeStyle = colours.accent;
  ctx.globalAlpha = 0.8;
  ctx.strokeText(content.mark, art.x + 40, art.y + 300);
  ctx.restore();
  ctx.fillStyle = "rgba(238, 238, 229, .82)";
  ctx.font = `500 26px ${mono}`;
  ctx.fillText(movementShown(props.view.report) ? `YOUR ZONES · ${props.matchCount <= 1 ? "1 MATCH" : `${props.matchCount} MATCHES`}` : "ZONES HELD BACK", art.x + 36, art.y + art.h - 36);
  if (content.position) {
    ctx.textAlign = "right";
    ctx.fillText(content.position.toUpperCase(), art.x + art.w - 36, art.y + art.h - 36);
    ctx.textAlign = "left";
  }
  if (content.tier === TIERS.length - 1) {
    // the 100+ stamp, as on the card
    ctx.save();
    ctx.translate(art.x + art.w - 120, art.y + 120);
    ctx.rotate((-14 * Math.PI) / 180);
    ctx.beginPath();
    ctx.arc(0, 0, 84, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(7, 12, 8, .6)";
    ctx.fill();
    ctx.strokeStyle = colours.accent;
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillStyle = colours.accent;
    ctx.font = `600 60px ${display}`;
    ctx.fillText("100+", 0, 12);
    ctx.font = `500 22px ${mono}`;
    ctx.fillText("MATCHES", 0, 46);
    ctx.restore();
  }

  // who, and what the card says
  let y = art.y + art.h + 76;
  ctx.font = `500 33px ${mono}`;
  ctx.fillStyle = colours.accent;
  ctx.fillText(content.idLine, left, y);
  if (content.foot) {
    ctx.textAlign = "right";
    ctx.fillStyle = "#b9c7b0";
    ctx.font = `500 27px ${mono}`;
    ctx.fillText(content.foot.toUpperCase(), right, y);
    ctx.textAlign = "left";
  }
  y += 96;
  fitFont(ctx, content.title, right - left, 84, `600 {px}px ${display}`);
  ctx.fillStyle = content.signature ? "#eeeee5" : "#93a08c";
  ctx.fillText(content.title, left, y);
  y += 58;
  ctx.font = `500 36px 'Geist Variable', system-ui, sans-serif`;
  ctx.fillStyle = "#bac6af";
  ctx.fillText(content.line, left, y);
  if (content.stats) {
    y += 52;
    ctx.font = `500 27px ${mono}`;
    ctx.fillStyle = "#c9d4c0";
    ctx.fillText(`${content.stats.map((s) => `${s.value} ${s.label.split(" ")[0]}`).join(" · ")} · ESTIMATES`.toUpperCase(), left, y);
  }

  // the record, then the foot
  y += 42;
  ctx.strokeStyle = "rgba(255, 255, 255, .14)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(left, y);
  ctx.lineTo(right, y);
  ctx.stroke();
  const column = (right - left) / 3;
  content.record.forEach((r, i) => {
    const x = left + i * column + (i ? 30 : 0);
    if (i) {
      ctx.beginPath();
      ctx.moveTo(left + i * column, y + 24);
      ctx.lineTo(left + i * column, y + 150);
      ctx.stroke();
    }
    ctx.fillStyle = colours.accent;
    ctx.font = `600 90px ${display}`;
    ctx.fillText(r.value, x, y + 104);
    ctx.fillStyle = "#c9d4c0";
    ctx.font = `500 25px ${mono}`;
    ctx.fillText(r.label.toUpperCase(), x, y + 146);
  });
  y += 176;
  ctx.beginPath();
  ctx.moveTo(left, y);
  ctx.lineTo(right, y);
  ctx.stroke();
  y += 64;
  TIERS.forEach((_, i) => {
    ctx.fillStyle = i <= content.tier ? colours.accent : "rgba(255, 255, 255, .16)";
    ctx.fillRect(left + i * 60, y - 12, 48, 8);
  });
  ctx.fillStyle = "#c9d4c0";
  ctx.font = `500 26px ${mono}`;
  ctx.fillText("STILL BECOMING", left + 270, y);
  ctx.fillStyle = "rgba(162, 181, 140, .9)";
  BARS.forEach((b) => ctx.fillRect(right - 180 + b * 1.9, y - 30, 3, 40));
  return new Promise((resolve) => canvas.toBlob((b) => resolve(b), "image/png"));
}
