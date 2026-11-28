import { useMemo, useRef, useState } from "react";
import { computeTerritory } from "../data/game";
import { positionAt } from "../data/load";
import { formatClock, roundTo } from "../data/trust";
import type { MatchData, TeamId } from "../data/types";
import { prepare, useElementSize } from "../lib/canvas";
import { reducedMotionNow, useFrame, useInView } from "../lib/motion";
import { COLORS, drawPitch, fitPitch, kitColor, px, py, vignette, youMark } from "../lib/pitch";

// Team territory from the same positions the rest of the app uses (see data/game.ts).
// Estimated: positions are directional and team labels come from kit + seeds.

export function Territory({ data, focusKey, focusTeam }: { data: MatchData; focusKey: string; focusTeam: TeamId }) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const small = useRef<HTMLCanvasElement | null>(null);
  const size = useElementSize(wrapRef);
  const visible = useInView(wrapRef, "100px");
  const territory = useMemo(() => computeTerritory(data), [data]);
  const clock = useRef({ t: 0, playing: !reducedMotionNow() });
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(!reducedMotionNow());
  const duration = data.bundle.match.duration_s;
  const teams = data.bundle.teams;
  const field = data.bundle.match.field;
  const other: TeamId = focusTeam === "team_a" ? "team_b" : "team_a";
  const mine = kitColor(teams[focusTeam].kit);
  const theirs = kitColor(teams[other].kit);

  const hex = (c: string) => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
  const colA = hex(focusTeam === "team_a" ? mine : theirs);
  const colB = hex(focusTeam === "team_b" ? mine : theirs);

  // A sample plays in real time; a whole match plays as a time-lapse of about a minute and a half.
  const pace = Math.max(1, duration / 90);

  useFrame(
    (dt) => {
      const c = clock.current;
      if (c.playing) {
        c.t += dt * pace;
        if (c.t >= duration) {
          c.t = duration;
          c.playing = false;
          setPlaying(false);
        }
      }
      if (Math.abs(c.t - t) > 0.12 * pace || !c.playing) setT(c.t);
      const canvas = canvasRef.current;
      if (!canvas || size.w === 0) return;
      const ctx = prepare(canvas, size);
      if (!ctx) return;
      const v = fitPitch(size.w, size.h, field, 18);
      ctx.fillStyle = COLORS.dusk;
      ctx.fillRect(0, 0, size.w, size.h);
      drawPitch(ctx, v, field, { grass: 0.5, lines: 0.12 });

      const f = territory.frames;
      const pos = c.t * territory.hz;
      const i0 = Math.min(f.length - 1, Math.floor(pos));
      const i1 = Math.min(f.length - 1, i0 + 1);
      const mix = pos - i0;
      const s = small.current ?? document.createElement("canvas");
      small.current = s;
      s.width = territory.nx;
      s.height = territory.ny;
      const sctx = s.getContext("2d");
      if (!sctx) return;
      const img = sctx.createImageData(territory.nx, territory.ny);
      for (let k = 0; k < f[i0].length; k++) {
        const val = f[i0][k] * (1 - mix) + f[i1][k] * mix;
        const col = val > 0 ? colA : colB;
        const a = Math.min(1, Math.abs(val) * 1.25);
        img.data[k * 4] = col[0];
        img.data[k * 4 + 1] = col[1];
        img.data[k * 4 + 2] = col[2];
        img.data[k * 4 + 3] = Math.round(a * a * 120);
      }
      sctx.putImageData(img, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(s, v.ox, v.oy, v.w, v.h);
      ctx.restore();

      for (const tr of data.tracks) {
        if (!tr.team || tr.key === focusKey) continue;
        const p = positionAt(tr, c.t, data.hz);
        if (!p) continue;
        ctx.fillStyle = tr.team === focusTeam ? mine : "transparent";
        ctx.strokeStyle = tr.team === focusTeam ? mine : theirs;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(px(v, p[0]), py(v, p[1]), Math.max(2.5, v.s * 0.22), 0, Math.PI * 2);
        if (tr.team === focusTeam) ctx.fill();
        else ctx.stroke();
      }
      vignette(ctx, size.w, size.h, 0.45);
      const me = data.byKey.get(focusKey);
      const p = me ? positionAt(me, c.t, data.hz) : null;
      if (p) youMark(ctx, px(v, p[0]), py(v, p[1]), Math.max(3.5, v.s * 0.3));
    },
    visible && size.w > 0,
  );

  const i = Math.min(territory.share.length - 1, Math.floor(t * territory.hz));
  const aShare = territory.share[i];
  const myShare = focusTeam === "team_a" ? aShare : 1 - aShare;
  const toggle = () => {
    const c = clock.current;
    if (!c.playing && c.t >= duration) c.t = 0;
    c.playing = !c.playing;
    setPlaying(c.playing);
  };

  // Momentum ribbon: whose blanket was bigger, second by second.
  const ribbon = useMemo(() => {
    const pts = Array.from(territory.share, (s, k) => {
      const share = focusTeam === "team_a" ? s : 1 - s;
      return `${((k / (territory.share.length - 1)) * 100).toFixed(2)},${(50 - (share - 0.5) * 100).toFixed(2)}`;
    });
    return `M0,50 L${pts.join(" L")} L100,50 Z`;
  }, [territory, focusTeam]);

  return (
    <div className="territory">
      <div ref={wrapRef} className="pitch territory-pitch">
        <canvas ref={canvasRef} role="img" aria-label="Animated team territory: which team's players were closest to each part of the pitch over time." />
      </div>
      <div className="territory-bar">
        <button type="button" className="replay-play" onClick={toggle} aria-label={playing ? "Pause territory" : "Play territory"}>
          {playing ? (
            <svg viewBox="0 0 20 20" aria-hidden="true"><rect x="5" y="4" width="3.4" height="12" rx="1" /><rect x="11.6" y="4" width="3.4" height="12" rx="1" /></svg>
          ) : (
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4.2v11.6a.8.8 0 0 0 1.2.7l9.3-5.8a.8.8 0 0 0 0-1.4L7.2 3.5A.8.8 0 0 0 6 4.2Z" /></svg>
          )}
        </button>
        <svg className="ribbon" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <clipPath id="ribbon-top"><rect x="0" y="0" width="100" height="50" /></clipPath>
            <clipPath id="ribbon-bottom"><rect x="0" y="50" width="100" height="50" /></clipPath>
          </defs>
          <path d={ribbon} fill={mine} opacity="0.55" clipPath="url(#ribbon-top)" />
          <path d={ribbon} fill={theirs} opacity="0.35" clipPath="url(#ribbon-bottom)" />
          <line x1="0" x2="100" y1="50" y2="50" stroke="rgba(232,237,240,0.2)" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
          <line x1={(t / duration) * 100} x2={(t / duration) * 100} y1="0" y2="100" stroke="#E8EDF0" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
        </svg>
        <span className="t-burn">{formatClock(t)}</span>
      </div>
      <p className="t-small territory-read">
        Right now your side holds about <strong>{roundTo(myShare * 100, 5)}%</strong> of the contested pitch. Above the line, your team's ground; below it, theirs.
      </p>
    </div>
  );
}
