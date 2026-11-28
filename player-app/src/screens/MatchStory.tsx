import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LightBadge } from "../components/LightBadge";
import { type PitchHandle, PitchCanvas } from "../components/PitchCanvas";
import { ReplayControls } from "../components/ReplayControls";
import { Reveal } from "../components/Reveal";
import { BallStrip } from "../components/BallStrip";
import { Territory } from "../components/Territory";
import type { Span } from "../data/analysis";
import { edgeTarget } from "../data/edge";
import type { Overlay } from "../data/insights";
import { useMatch, usePlayer } from "../data/match";
import {
  type Display,
  formatClock,
  formatCount,
  formatDistance,
  formatSpeed,
  formatWorkRate,
  formatZones,
  lightOf,
  overallLine,
  personalStatuses,
  movementShown,
  possessionLine,
  possessionStrip,
  withheldReason,
} from "../data/trust";
import type { MetricKey } from "../data/types";
import { useMediaQuery, useReducedMotion } from "../lib/motion";
import { Link } from "../router";
import { halfLabel, isWholeMatch, matchNoun, seenFigure, seenOfWords, spanWords } from "../data/duration";

interface Stage {
  mode: "replay" | "heat";
  window: Span | null;
  overlay: Overlay;
  dim: boolean;
  caption: string | null;
  heat?: Span | null;
}

const FREE: Stage = { mode: "replay", window: null, overlay: { kind: "none" }, dim: false, caption: null };

function Value({ d }: { d: Display }) {
  return (
    <span className="value">
      {d.qualifier && <span className="value-q">{d.qualifier}</span>}
      <span className="num value-n">{d.value}</span>
      {d.unit && <span className="value-u">{d.unit}</span>}
    </span>
  );
}

const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function MatchStory({ matchId }: { matchId: string }) {
  const data = useMatch();
  const view = usePlayer();
  const pitch = useRef<PitchHandle>(null);
  const wide = useMediaQuery("(min-width: 960px)");
  const reduced = useReducedMotion();
  const [active, setActive] = useState(0);
  const [override, setOverride] = useState<Stage | null>(null);
  const [clock, setClock] = useState({ t: 0, playing: false });
  const [speed, setSpeed] = useState(1);
  const [everyone, setEveryone] = useState<boolean | null>(null);
  const [heatPart, setHeatPart] = useState<"all" | "first" | "second">("all");
  const chapterRefs = useRef<(HTMLElement | null)[]>([]);

  const duration = data.bundle.match.duration_s;
  const whole = isWholeMatch(duration);
  const field = data.bundle.match.field;

  const chapters = useMemo(() => {
    if (!view) return [] as { id: string; stage: Stage }[];
    const heatSpan = heatPart === "first" ? { start: 0, end: duration / 2 } : heatPart === "second" ? { start: duration / 2, end: duration } : null;
    const movement = movementShown(view.report);
    return [
      { id: "moment", stage: FREE },
      ...view.findings.map((f, i) => ({
        id: `chapter-${i + 1}`,
        stage: { mode: "replay", window: f.evidence[0], overlay: f.overlay, dim: true, caption: f.evidence[0].label } as Stage,
      })),
      { id: "where", stage: movement ? ({ mode: "heat", window: null, overlay: { kind: "none" }, dim: false, caption: null, heat: heatSpan } as Stage) : FREE },
      {
        id: "next",
        stage: movement
          ? ({ mode: "heat", window: null, overlay: edgeTarget(view.edge, field), dim: false, caption: null, heat: null } as Stage)
          : { ...FREE, overlay: edgeTarget(view.edge, field) },
      },
    ];
  }, [view, heatPart, duration, field]);

  // The chapter crossing the reading line drives the stage.
  useEffect(() => {
    const line = wide ? 0.5 : 0.72;
    let raf = 0;
    const pick = () => {
      raf = 0;
      const y = window.innerHeight * line;
      let best = 0;
      chapterRefs.current.forEach((el, i) => {
        if (el && el.getBoundingClientRect().top < y) best = i;
      });
      setActive((prev) => (prev === best ? prev : best));
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(pick);
    };
    pick();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      cancelAnimationFrame(raf);
    };
  }, [wide, chapters.length]);

  useEffect(() => {
    setOverride(null);
    setEveryone(null);
  }, [active]);

  // Deep links such as #chapter-1 from Today land on that chapter.
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (!id) return;
    const t = window.setTimeout(() => document.getElementById(id)?.scrollIntoView({ block: wide ? "center" : "start" }), 120);
    return () => clearTimeout(t);
  }, [wide]);

  const stage = override ?? chapters[active]?.stage ?? FREE;
  const onTime = useCallback((t: number, playing: boolean) => {
    setClock((prev) => (Math.abs(prev.t - t) < 0.05 && prev.playing === playing ? prev : { t, playing }));
  }, []);

  if (!view || matchId !== data.bundle.match.id) {
    return (
      <main className="page read">
        <h1 className="t-headline">We couldn't find that match.</h1>
        <Link to="/game" className="btn-text">
          Back to your games <span className="arrow">→</span>
        </Link>
      </main>
    );
  }

  const { report, findings, edge } = view;
  // Open on the first moment the cameras saw you, not on an empty warm-up frame.
  const firstSeenIndex = view.track.x.findIndex((v) => Number.isFinite(v));
  const firstSeen = firstSeenIndex > 0 ? firstSeenIndex / data.hz : 0;
  const trust = overallLine(personalStatuses(report));
  const team = data.bundle.teams[report.team];
  const showOthers = everyone ?? !stage.dim;
  const observed = Math.round(report.coverage.observed_s ?? 0);

  const watch = (span: Span, label: string, overlay: Overlay) => {
    setOverride({ mode: "replay", window: { ...span }, overlay, dim: true, caption: label });
    if (!wide) document.querySelector(".story-stage")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };

  const tiles: { key: MetricKey; label: string; render: () => ReactNode | null; light: ReturnType<typeof lightOf> }[] = [
    {
      key: "distance",
      label: "Ground covered",
      light: lightOf(report.metrics.distance.status),
      render: () => {
        const d = formatDistance(report.metrics.distance);
        return d && (
          <>
            <Value d={d} />
            <span className="t-small">
              in the ~{spanWords(observed)} we could see you.{whole ? "" : " Never stretched to a full match."}
            </span>
          </>
        );
      },
    },
    {
      key: "work_rate",
      label: "Work rate",
      light: lightOf(report.metrics.work_rate.status),
      render: () => {
        const d = formatWorkRate(report.metrics.work_rate);
        return d && (
          <>
            <Value d={d} />
            <span className="t-small">metres per minute while you were in view.</span>
          </>
        );
      },
    },
    {
      key: "sustained_top_speed",
      label: "Top speed",
      light: lightOf(report.metrics.sustained_top_speed.status),
      render: () => {
        const d = formatSpeed(report.metrics.sustained_top_speed);
        return d && (
          <>
            <Value d={d} />
            <span className="t-small">{d.kmh} · your best full second, not a one-frame spike.</span>
          </>
        );
      },
    },
    {
      key: "speed_zones",
      label: "Pace mix",
      light: lightOf(report.metrics.speed_zones.status),
      render: () => {
        const z = formatZones(report.metrics.speed_zones);
        return z && (
          <>
            <div className="zones" role="img" aria-label={z.shares.map((s) => `${s.label} about ${s.share}%`).join(", ")}>
              {z.shares.filter((s) => s.share > 0).map((s) => (
                <span key={s.zone} className={`zone zone--${s.zone}`} style={{ flexGrow: s.share }} />
              ))}
            </div>
            <div className="zones-legend">
              {z.shares.map((s) => (
                <span key={s.zone}>
                  <i className={`zone-key zone--${s.zone}`} /> {s.label} ~{s.share}%
                </span>
              ))}
            </div>
          </>
        );
      },
    },
    {
      key: "accel_efforts",
      label: "Strong efforts",
      light: lightOf(report.metrics.accel_efforts.status),
      render: () => {
        const a = formatCount(report.metrics.accel_efforts);
        const d = formatCount(report.metrics.decel_efforts);
        return a && (
          <>
            <span className="value">
              <span className="num value-n">{a.value}</span>
              <span className="value-u">speed-ups</span>
              {d && (
                <>
                  <span className="num value-n value-n--2">{d.value}</span>
                  <span className="value-u">slow-downs</span>
                </>
              )}
            </span>
            <span className="t-small">sharp changes of pace held for at least 0.4 s, in {spanWords(report.metrics.accel_efforts.observed_time_s ?? observed)} of you in view.</span>
          </>
        );
      },
    },
  ];

  const personalDark = tiles.filter((t) => t.light === "dark");
  // Who had more of the ball: the report's call (My Game's ball card), and the same call 5 minutes at a time when
  // the match is long enough for two stretches.
  const ballCall = possessionLine(data.bundle, report.team);
  const strip = possessionStrip(data.bundle, report.team);
  const otherTeam = report.team === "team_a" ? "team_b" : "team_a";
  const ballDark: { key: string; label: string; reason: string }[] = [
    ...(["touches", "passing", "tackles"] as MetricKey[])
      .filter((key) => (report.metrics[key]?.status ?? "withheld") === "withheld")
      .map((key) => ({ key, label: key === "passing" ? "Passing" : key === "tackles" ? "Tackles" : "Touches", reason: withheldReason(key, report, data.bundle) })),
    ballCall
      ? { key: "possession", label: "How much possession", reason: "We show which team had more of the ball, never by how much, until our percentages match what people count by hand." }
      : { key: "possession", label: "Possession", reason: "We can't yet say which team had more of the ball in this match." },
  ];

  return (
    <main className="page story-page">
      <header className="story-head">
        <Reveal>
          <p className="t-label warm">
            {data.bundle.match.occasion} · {data.bundle.match.month}
          </p>
          <h1 className="t-display">{data.bundle.match.title}</h1>
          <p className="t-lede">
            {whole ? `${cap(spanWords(duration))} of your game` : `A ${Math.round(duration)}-second sample of your game`} in the {team.name.toLowerCase()}. Here is what it says about you, and what to do with it.
          </p>
        </Reveal>
        <Reveal delay={1} className="trust-banner">
          <LightBadge light={trust.light} label={trust.title} />
          <p className="t-small">{trust.body}</p>
          <Link to="/how" className="btn-text">
            How sure are we? <span className="arrow">→</span>
          </Link>
        </Reveal>
      </header>

      <section className="story">
        <div className="story-stage">
          <PitchCanvas
            ref={pitch}
            data={data}
            focusKey={report.key}
            mode={stage.mode}
            window={stage.window}
            overlay={stage.overlay}
            others={showOthers ? "all" : "dim"}
            heatRange={stage.heat ?? null}
            focusSpeed={view.analysis.speed}
            speed={speed}
            initialTime={firstSeen}
            autoPlay={!reduced}
            onTime={onTime}
            ariaLabel={`Replay of ${data.bundle.match.title} from above. You are the lit player; your trail shows the last six seconds.`}
          />
          {stage.mode === "replay" ? (
            <ReplayControls
              t={clock.t}
              duration={duration}
              playing={clock.playing}
              speed={speed}
              everyone={showOthers}
              caption={stage.caption}
              onToggle={() => (clock.playing ? pitch.current?.pause() : pitch.current?.play())}
              onSeek={(t) => {
                if (override || stage.window) setOverride({ ...FREE, dim: !showOthers });
                pitch.current?.seek(t);
              }}
              onSpeed={setSpeed}
              onEveryone={setEveryone}
              onRelease={stage.window ? () => setOverride({ ...FREE }) : undefined}
            />
          ) : (
            <div className="stage-legend">
              <span className="heat-key" aria-hidden="true" />
              <span className="t-small">{chapters[active]?.id === "next" ? "Lit: where your next edge wants you to arrive." : "Brighter means more of your time. Estimated from positions."}</span>
            </div>
          )}
        </div>

        <div className="story-chapters">
          <article id="moment" ref={(el) => {
              chapterRefs.current[0] = el;
            }} className={`chapter ${active === 0 ? "is-active" : ""}`}>
            <p className="t-label warm">01 · The moment</p>
            <h2 className="t-finding">Watch it back. The light follows you.</h2>
            <p className="t-body">
              Everyone else stays in the dark. When the cameras lose you, the light waits where they last saw you, so you always know what's real.
            </p>
            <button type="button" className="btn btn-ghost" onClick={() => (clock.playing ? pitch.current?.pause() : pitch.current?.play())}>
              {clock.playing ? "Pause" : `Play your ${spanWords(duration)}`}
            </button>
          </article>

          {findings.map((f, i) => (
            <article key={f.id} id={`chapter-${i + 1}`} ref={(el) => {
              chapterRefs.current[i + 1] = el;
            }} className={`chapter ${active === i + 1 ? "is-active" : ""}`}>
              <p className="t-label warm">
                0{i + 2} · {f.family === "space" ? "What you repeatedly did" : f.family === "pace" ? "How your work was spread" : "When it happened"}
              </p>
              <LightBadge light={f.light} label={f.tag} />
              <h2 className="t-finding">{f.title}</h2>
              <p className="t-body">{f.body}</p>
              <div className="evidence">
                {f.evidence.map((e) => (
                  <button key={e.label} type="button" className="evidence-btn" onClick={() => watch(e, e.label, f.overlay)}>
                    <span className="evidence-play" aria-hidden="true" />
                    {e.label}
                  </button>
                ))}
              </div>
            </article>
          ))}

          <article id="where" ref={(el) => {
              chapterRefs.current[findings.length + 1] = el;
            }} className={`chapter ${active === findings.length + 1 ? "is-active" : ""}`}>
            <p className="t-label warm">0{findings.length + 2} · Where it showed up</p>
            <h2 className="t-finding">Where your game lived.</h2>
            <p className="t-body">
              {lightOf(report.metrics.movement_heatmap.status) === "dark"
                ? withheldReason("movement_heatmap", report, data.bundle)
                : "Every moment we saw you adds a little light. The brightest places are where your football kept coming back to."}
            </p>
            {movementShown(report) && (
              <div className="seg" role="group" aria-label="Which part of the match">
                {(["all", "first", "second"] as const).map((p) => (
                  <button key={p} type="button" aria-pressed={heatPart === p} onClick={() => setHeatPart(p)}>
                    {p === "all" ? `Whole ${matchNoun(duration)}` : halfLabel(duration, p === "first" ? "first" : "last")}
                  </button>
                ))}
              </div>
            )}
          </article>

          <article id="next" ref={(el) => {
              chapterRefs.current[findings.length + 2] = el;
            }} className={`chapter ${active === findings.length + 2 ? "is-active" : ""}`}>
            <p className="t-label warm">0{findings.length + 3} · What to attempt next</p>
            <h2 className="t-finding">{edge.title}</h2>
            <p className="t-body">{edge.why}</p>
            <p className="t-small">
              Match mission: <em>{edge.mission}</em>
            </p>
            <Link to="/train" className="btn btn-light">
              See your development block <span className="arrow">→</span>
            </Link>
          </article>
        </div>
      </section>

      <section className="section">
        <Reveal className="section-head read-left">
          <p className="t-label">The game around you</p>
          <h2 className="t-headline">Who held which ground.</h2>
          <p className="t-body">
            Each team's colour spreads over the parts of the pitch its players were closest to. Teams are the context you played in. You are what we follow.
          </p>
        </Reveal>
        <Reveal>
          <Territory data={data} focusKey={report.key} focusTeam={report.team} />
        </Reveal>
      </section>

      {strip && (
        <section className="section">
          <Reveal className="section-head read-left">
            <p className="t-label">The ball</p>
            <h2 className="t-headline">Who had more of it, five minutes at a time.</h2>
            <p className="t-body">From the touches we saw: which team had more of the ball in each stretch, never by how much. Even means within a few points.</p>
          </Reveal>
          <Reveal>
            <BallStrip segments={strip} mine={data.bundle.teams[report.team]} theirs={data.bundle.teams[otherTeam]} />
          </Reveal>
        </section>
      )}

      <section className="section">
        <details className="numbers">
          <summary>
            <span>
              <span className="t-label">The numbers, if you want them</span>
              <span className="t-title">Rounded, labelled, and only the ones we can stand behind.</span>
            </span>
            <span className="numbers-toggle" aria-hidden="true" />
          </summary>
          <div className="tiles">
            <div className="tile">
              <div className="spread">
                <span className="t-label">In view</span>
              </div>
              <span className="value">
                <span className="num value-n">{seenFigure(observed, duration).value}</span>
                <span className="value-u">
                  of {seenFigure(observed, duration).total} {seenFigure(observed, duration).unit}
                </span>
              </span>
              <span className="t-small">
                About {Math.round(report.coverage.pct ?? 0)}% of the {matchNoun(duration)}, seen by {report.coverage.camera_support === "both" ? "both cameras" : "one camera"}.
              </span>
            </div>
            {tiles.map((tile) => {
              const body = tile.render();
              return (
                <div key={tile.key} className={`tile tile--${tile.light}`}>
                  <div className="spread">
                    <span className="t-label">{tile.label}</span>
                    <LightBadge light={tile.light} />
                  </div>
                  {body ?? <p className="t-small tile-reason">{withheldReason(tile.key, report, data.bundle)}</p>}
                </div>
              );
            })}
          </div>
        </details>
      </section>

      <section className="section">
        <Reveal className="section-head read-left">
          <p className="t-label">Still in the dark</p>
          <h2 className="t-headline">What we're not telling you yet.</h2>
          <p className="t-body">We'd rather show you nothing than a confident-looking guess. Each of these unlocks as the evidence gets good enough.</p>
        </Reveal>
        <ul className="dark-list">
          {[...ballDark, ...personalDark.map((m) => ({ key: m.key, label: m.label, reason: withheldReason(m.key, report, data.bundle) }))].map((m, i) => (
            <Reveal as="li" key={m.key} delay={(Math.min(3, i) as 0 | 1 | 2 | 3)}>
              <span className="dark-mark" aria-hidden="true" />
              <span>
                <strong>{m.label}</strong>
                <span className="t-small">{m.reason}</span>
              </span>
            </Reveal>
          ))}
        </ul>
      </section>

      <section className="section read-left">
        <Reveal className="section-head">
          <p className="t-label">How sure are we?</p>
          <h2 className="t-title">The honest edges of this report.</h2>
        </Reveal>
        <ul className="facts">
          <li>We saw you for about {seenOfWords(observed, duration)}. Gaps stay gaps; we never invent where you were.</li>
          <li>
            {whole
              ? `This covers the whole match the cameras recorded: ${spanWords(duration)}.`
              : `This is a ${Math.round(duration)}-second sample, not a full match, so nothing here is stretched to 60 minutes.`}
          </li>
          <li>
            Team colours come from the kit our cameras saw.
            {data.bundle.trust.players_held_for_review ? " One player's label didn't match their kit, so their report is on hold." : ""}
          </li>
          <li>
            {ballCall ? "We show which team had more of the ball. Your own ball numbers stay dark" : "Ball-based numbers stay dark"}: we tracked the ball for about {Math.round(data.bundle.trust.ball_coverage_pct)}% of the {matchNoun(duration)} but couldn't always tell who touched it.
          </li>
        </ul>
        <Link to="/how" className="btn-text">
          Read how we decide what to show <span className="arrow">→</span>
        </Link>
      </section>
      <p className="t-small story-foot">
        Times shown as {formatClock(0)}–{formatClock(duration)} of the {matchNoun(duration)}.
      </p>
    </main>
  );
}
