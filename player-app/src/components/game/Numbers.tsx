import type { ReactNode } from "react";
import type { Span } from "../../data/analysis";
import { matchNoun, paceBinS, seenFigure, spanWords } from "../../data/duration";
import { lengthsPhrase } from "../../data/game";
import type { PlayerView } from "../../data/match";
import type { MatchMeta } from "../../data/matches";
import { PACE_WORD, paceOf } from "../../data/moments";
import { ZONE_KMH, numbersRead, paceBars, scaleMax } from "../../data/numbers";
import type { Frame } from "../../data/story";
import { useTapProgress } from "../../data/tags";
import {
  type CoverageWait,
  type Light,
  type ZoneShare,
  coverageWaits,
  displayText,
  formatCount,
  formatDistance,
  formatSpeed,
  formatWorkRate,
  formatZones,
  lightOf,
  movementShown,
  numberWord,
  onTheBall,
  possessionLine,
  teamTouchesLine,
  withheldReason,
} from "../../data/trust";
import type { MatchData, MetricKey } from "../../data/types";
import { type SelfCompare, kmhShown } from "../../lib/compare";
import { Link } from "../../router";
import { LightBadge } from "../LightBadge";
import { Reveal } from "../Reveal";
import { PaceStrip } from "./PaceStrip";
import { Ruler } from "./Ruler";
import { WhereCard } from "./WherePlayed";

// Your numbers: a sentence first, then two pictures (where you played, how your pace
// went), then the figures, each on a scale that means something. When you've found
// yourself in another match, every figure shows that match too, and only yourself:
// another player's numbers would mostly measure their age, size and camera time, and
// estimates are never ranked. Held-back numbers stay held back, in one line: the ones waiting
// only on how much of you the cameras saw share one card that says so once.

function Figure({ label, light, children }: { label: string; light: Light | null; children: ReactNode }) {
  return (
    <div className={`mg-figure card ${light === "dark" ? "is-dark" : ""}`}>
      <div className="mg-figure-head">
        <span className="mg-figure-label">{label}</span>
        {light && <LightBadge light={light} />}
      </div>
      {children}
    </div>
  );
}

function Value({ qualifier, value, unit }: { qualifier: string; value: string; unit: string }) {
  return (
    <span className="mg-value">
      {qualifier && <small>{qualifier}</small>}
      <strong>{value}</strong>
      {unit && <span>{unit}</span>}
    </span>
  );
}

/** The other match on one line: what it says first, the number it had after. */
function Versus({ then, verdict }: { then: string; verdict: string }) {
  return (
    <p className="mg-vs">
      <i className="mg-key-then" aria-hidden="true" />
      <span>
        <strong>{verdict}</strong> ({then})
      </span>
    </p>
  );
}

function MixBar({ shares, label, then = false, solo = false }: { shares: ZoneShare[]; label: string; then?: boolean; solo?: boolean }) {
  return (
    <div className={`mg-mix-row ${then ? "is-then" : ""} ${solo ? "mg-mix-row--solo" : ""}`}>
      {!solo && <span className="mg-mix-label">{label}</span>}
      <span className="mg-mix-bar" role="img" aria-label={`${label}: ${shares.map((s) => `${s.label.toLowerCase()} about ${s.share}%`).join(", ")}`}>
        {shares
          .filter((s) => s.share > 0)
          .map((s) => (
            <i key={s.zone} className={`mg-pace--${s.zone}`} style={{ flexGrow: s.share }} />
          ))}
      </span>
    </div>
  );
}

/**
 * One card for every number held back only because the cameras didn't see enough of you: how much
 * they saw, the mark each number needs, and (when this match has moments to tap) a way to help.
 */
function CoverageCard({ pct, waiting, noun, tapsLeft }: { pct: number; waiting: CoverageWait[]; noun: string; tapsLeft: number | null }) {
  const R = 26;
  const C = 2 * Math.PI * R;
  const seen = Math.max(0, Math.min(100, Math.round(pct)));
  const marks = [...new Set(waiting.map((w) => w.gate))];
  const rows = [...waiting].sort((a, b) => a.gate - b.gate);
  return (
    <div className="mg-cover card">
      <div className="mg-cover-head">
        <svg className="mg-cover-ring" viewBox="0 0 64 64" aria-hidden="true">
          <circle className="mg-cover-track" cx="32" cy="32" r={R} />
          <circle className="mg-cover-fill" cx="32" cy="32" r={R} strokeDasharray={`${((seen / 100) * C).toFixed(1)} ${C.toFixed(1)}`} transform="rotate(-90 32 32)" />
          {marks.map((g) => (
            <line key={g} className="mg-cover-mark" x1="32" y1="2" x2="32" y2="12" transform={`rotate(${(g * 3.6).toFixed(1)} 32 32)`} />
          ))}
          <text className="mg-cover-pct" x="32" y="36.5" textAnchor="middle">
            {seen}%
          </text>
        </svg>
        <div className="mg-cover-text">
          <span className="mg-figure-label">Held back for now</span>
          <p className="mg-cover-title">We saw you for {seen}% of the {noun}.</p>
        </div>
      </div>
      <ul className="mg-cover-list">
        {rows.map((w) => (
          <li key={w.key}>
            <span>{w.label}</span>
            <span className="mg-cover-from">from {Math.round(w.gate)}%</span>
          </li>
        ))}
      </ul>
      <p className="mg-figure-note">Each one shows once we've seen enough of you, so we never under-count you.</p>
      {tapsLeft !== null && tapsLeft > 0 && (
        <div className="mg-cover-tap">
          <Link to="/follow" className="btn btn-sm btn-light">
            Help us follow you <span className="arrow">→</span>
          </Link>
          <p className="mg-figure-note">
            Tap yourself in {tapsLeft === 1 ? "one more moment" : `${numberWord(tapsLeft)} more moments`}. When this match is processed again, more of your numbers can show.
          </p>
        </div>
      )}
    </div>
  );
}

export function YourNumbers({
  data,
  view,
  frames,
  compare,
  compareWhen,
  unlock,
  onWatch,
  showRead = true,
}: {
  data: MatchData;
  view: PlayerView;
  frames: Frame[];
  compare: SelfCompare | null;
  compareWhen: string | null;
  unlock: MatchMeta | null;
  onWatch: (span: Span, label: string) => void;
  /** the one-line read at the top; off where Your engine has already said it */
  showRead?: boolean;
}) {
  const { report, analysis, context } = view;
  const m = report.metrics;
  const match = data.bundle.match;
  const duration = match.duration_s;
  const seen = Math.round(report.coverage.observed_s ?? analysis.observedS);
  const read = numbersRead(frames);
  const distance = formatDistance(m.distance);
  const workRate = formatWorkRate(m.work_rate);
  const speed = formatSpeed(m.sustained_top_speed);
  const zones = formatZones(m.speed_zones);
  const accel = formatCount(m.accel_efforts);
  const decel = formatCount(m.decel_efforts);
  const kmh = speed ? kmhShown(speed.value) : null;
  const fastest = speed ? context.fastest : null;
  const bin = paceBinS(duration);
  const strip = movementShown(report) && (zones || speed) ? paceBars(analysis.speed, data.hz, duration, bin) : null;
  const metres = typeof m.distance.value === "number" ? m.distance.value : null;
  const seenShort = seenFigure(seen, duration);
  // The team's share of the ball is about the match, not about you: shown as the report allows it.
  const ball = possessionLine(data.bundle, report.team);
  // Each team's touches, beside it, when the report shows them (always an estimate so far).
  const touches = teamTouchesLine(data.bundle, report.team);
  const ballLight: Light = ball?.light === "soft" || touches?.light === "soft" ? "soft" : "lit";
  // Your own ball numbers: a slot each, dark until each passes its own check.
  const onBall = onTheBall(report);
  const onBallLit = onBall.filter((row) => row.light !== "dark");
  const onBallLight = onBallLit.some((row) => row.light === "lit") ? "lit" : onBallLit.length ? "soft" : "dark";

  // Movement figures held back only because the cameras didn't see enough of you fold into one
  // card; one held back for any other reason keeps its own tile and its own reason.
  const coverage = report.coverage.pct;
  const shown: Partial<Record<MetricKey, boolean>> = {
    sustained_top_speed: !!speed && kmh !== null,
    work_rate: !!workRate,
    distance: !!distance,
    accel_efforts: !!accel && !!decel,
  };
  const waiting = coverageWaits(report, data.bundle, shown);
  const folded = new Set(waiting.map((w) => w.key));
  const tiles = (["sustained_top_speed", "work_rate", "distance", "accel_efforts"] as MetricKey[]).filter((key) => !folded.has(key));
  // With the card on its own row, an odd tile out takes the full width on a phone.
  const wide = waiting.length > 0 && tiles.length % 2 === 1 ? tiles[tiles.length - 1] : null;
  const cell = (key: MetricKey) => (key === wide ? "mg-wide-cell" : "");
  // My Game asks for taps at the top until you answer your first moment; after that, the card
  // offers the ones left, so the page never asks twice.
  const taps = useTapProgress(data, report.key);
  const tapsLeft = taps && taps.answered > 0 ? taps.total - taps.answered : null;

  const held = (key: MetricKey, label: string) => (
    <Figure label={label} light="dark">
      <p className="mg-figure-reason">{withheldReason(key, report, data.bundle)}</p>
    </Figure>
  );

  return (
    <>
      {showRead && read && (
        <Reveal className="mg-read">
          <p className="mg-read-line">
            {read.lead} <em>{read.lit}</em>
          </p>
        </Reveal>
      )}

      {compare && (
        <p className="mg-compare">
          <span className="mg-compare-keys" aria-hidden="true">
            <i className="mg-key-then" />
            <span className="mg-compare-arrow" />
            <i className="mg-key-now" />
          </span>
          <span>
            Next to your <strong>{compare.title}</strong>
            {compareWhen ? `, ${compareWhen.charAt(0).toLowerCase()}${compareWhen.slice(1)}` : ""}. Two games, not a before and after.
          </span>
        </p>
      )}

      <div className="mg-pictures">
        <Reveal>
          <WhereCard data={data} view={view} compare={compare?.where ?? null} />
        </Reveal>
        {strip && (
          <Reveal delay={1}>
            <div className="mg-pace night night-card">
              <div className="mg-card-head">
                <p className="t-label warm">Your pace</p>
                <LightBadge light={zones?.light ?? speed?.light ?? "soft"} />
              </div>
              <PaceStrip
                seconds={strip}
                duration={duration}
                busiest={analysis.busiest}
                fastest={fastest}
                fastestLabel={kmh !== null ? `about ${kmh} km/h` : null}
                label={`Your pace over the ${spanWords(duration)}, one bar ${bin === 1 ? "per second" : `every ${bin} seconds`}: taller is faster, gaps are where the cameras lost you.`}
                onWatch={onWatch}
              />
              {zones && (
                <div className="mg-mix">
                  <p className="mg-mix-title">How you covered {distance ? displayText(distance) : "the ground"}</p>
                  <MixBar shares={zones.shares} label={match.title} solo={!compare?.pace} />
                  {compare?.pace && <MixBar shares={compare.pace.then} label={compare.title} then />}
                  <ul className="mg-mix-legend">
                    {zones.shares.map((s) => (
                      <li key={s.zone} className={s.share === 0 ? "is-zero" : ""}>
                        <i className={`mg-pace--${s.zone}`} aria-hidden="true" />
                        {s.label} <b>{s.share}%</b>
                      </li>
                    ))}
                  </ul>
                  {compare?.pace && (
                    <p className="mg-vs mg-vs--night">
                      <strong>{compare.pace.verdict}</strong>
                    </p>
                  )}
                </div>
              )}
            </div>
          </Reveal>
        )}
      </div>

      <div className="mg-figures">
        {!folded.has("sustained_top_speed") && (
        <Reveal className={cell("sustained_top_speed")}>
          {speed && kmh !== null ? (
            <Figure label="Top speed" light={speed.light}>
              <Value qualifier={speed.qualifier} value={String(kmh)} unit="km/h" />
              <p className="mg-figure-note">
                {PACE_WORD[paceOf(Number(speed.value))]} pace, your best full second.
                {paceOf(Number(speed.value)) !== "sprint" && ` Sprinting starts at about ${Math.round(ZONE_KMH.sprint)} km/h.`}
              </p>
              <Ruler now={kmh} then={compare?.speed?.then ?? null} max={ZONE_KMH.max} zones unit="km/h" label={`Top speed about ${kmh} km/h, on a walk, jog, run, sprint scale${compare?.speed ? `; ${compare.title} about ${compare.speed.then} km/h` : ""}.`} />
              {compare?.speed && <Versus then={`about ${compare.speed.then} km/h`} verdict={compare.speed.verdict} />}
              {fastest !== null && (
                <button type="button" className="btn-text mg-figure-watch" onClick={() => onWatch({ start: Math.max(0, fastest - 3), end: Math.min(duration, fastest + 3) }, "Your fastest second")}>
                  Watch it <span className="arrow">→</span>
                </button>
              )}
            </Figure>
          ) : (
            held("sustained_top_speed", "Top speed")
          )}
        </Reveal>
        )}

        {!folded.has("work_rate") && (
        <Reveal delay={1} className={cell("work_rate")}>
          {workRate ? (
            <Figure label="Work rate" light={workRate.light}>
              <Value qualifier={workRate.qualifier} value={workRate.value} unit="m/min" />
              <p className="mg-figure-note">Metres a minute, while you were in view.</p>
              {compare?.work && (
                <>
                  <Ruler now={compare.work.now} then={compare.work.then} max={scaleMax(compare.work.now, compare.work.then)} unit="m/min" label={`Work rate about ${compare.work.now} metres a minute; ${compare.title} about ${compare.work.then}.`} />
                  <Versus then={`about ${compare.work.then} m/min`} verdict={compare.work.verdict} />
                </>
              )}
            </Figure>
          ) : (
            held("work_rate", "Work rate")
          )}
        </Reveal>
        )}

        {!folded.has("distance") && (
        <Reveal delay={2} className={cell("distance")}>
          {distance ? (
            <Figure label="Ground covered" light={distance.light}>
              <Value qualifier={distance.qualifier} value={distance.value} unit={distance.unit} />
              <p className="mg-figure-note">
                {metres !== null ? `${lengthsPhrase(metres, match.field).replace(/^./, (c) => c.toUpperCase())}, in` : "In"} the {spanWords(seen)} we saw you.
              </p>
            </Figure>
          ) : (
            held("distance", "Ground covered")
          )}
        </Reveal>
        )}

        {!folded.has("accel_efforts") && (
        <Reveal delay={3} className={cell("accel_efforts")}>
          {accel && decel ? (
            <Figure label="Strong efforts" light={lightOf(m.accel_efforts.status)}>
              <span className="mg-value mg-value--pair">
                <span>
                  <strong>{accel.value}</strong>
                  <span>speed-ups</span>
                </span>
                <span>
                  <strong>{decel.value}</strong>
                  <span>slow-downs</span>
                </span>
              </span>
              <p className="mg-figure-note">Sharp changes of pace, either way.</p>
            </Figure>
          ) : (
            held("accel_efforts", "Strong efforts")
          )}
        </Reveal>
        )}

        {waiting.length > 0 && coverage != null && (
          <Reveal className={`mg-cover-cell mg-cover-cell--after-${tiles.length % 4}`}>
            <CoverageCard pct={coverage} waiting={waiting} noun={matchNoun(duration)} tapsLeft={tapsLeft} />
          </Reveal>
        )}
        {(ball || touches) && (
          <Reveal className="mg-ball">
            <Figure label="The ball" light={ballLight}>
              {ball && <p className="mg-ball-call">{ball.title}</p>}
              {touches && (
                <ul className="mg-onball mg-teamtouches">
                  {touches.rows.map((row) => (
                    <li key={row.team}>
                      <span className="mg-onball-label">{row.label}</span>
                      <span className="mg-onball-value">{row.value}</span>
                    </li>
                  ))}
                </ul>
              )}
              {/* with counts beside it, "who had more, not by how much" would read as a contradiction */}
              <p className="mg-figure-note">{touches ? touches.note : ball?.body}</p>
            </Figure>
          </Reveal>
        )}
        {onBallLit.length === 0 ? (
          // All three still dark: one quiet line, not three rows of "Held back".
          <Reveal className="mg-ball">
            <Figure label="You on the ball" light="dark">
              <p className="mg-figure-note">
                Touches, passes and tackles light up once each matches what people count by hand. Until then we can't always tell who touched the ball.{" "}
                <Link to="/how" className="btn-text">
                  How we decide
                </Link>
              </p>
            </Figure>
          </Reveal>
        ) : (
        <Reveal className="mg-ball">
          <Figure label="You on the ball" light={onBallLight}>
            <ul className="mg-onball">
              {onBall.map((row) => (
                <li key={row.key} className={row.light === "dark" ? "is-dark" : ""}>
                  <span className="mg-onball-label">{row.label}</span>
                  <span className="mg-onball-value">{row.value ?? "Held back"}</span>
                </li>
              ))}
            </ul>
            <p className="mg-figure-note">
              {onBallLit.length === onBall.length
                ? "Estimated from the touches we saw, and rounded."
                : "Each lights up once it matches what people count by hand. Until then: we can't always tell who touched the ball."}{" "}
              <Link to="/how" className="btn-text">
                How we decide
              </Link>
            </p>
          </Figure>
        </Reveal>
        )}
      </div>

      {unlock && (
        <Link to={`/find/${unlock.id}`} className="mg-unlock card">
          <span className="mg-compare-keys" aria-hidden="true">
            <i className="mg-key-then" />
            <span className="mg-compare-arrow" />
            <i className="mg-key-now" />
          </span>
          <span className="mg-unlock-text">
            <strong>Is that a lot, for you?</strong>
            <span>Find yourself in {unlock.title} and your numbers here show that game next to this one.</span>
          </span>
          <span className="arrow" aria-hidden="true">
            →
          </span>
        </Link>
      )}

      <ul className="mg-notes">
        <li>
          <LightBadge light="soft" label="" />
          <span>
            Seen {seenShort.value} of {seenShort.total} {seenShort.unit}, by {report.coverage.camera_support === "both" ? "both cameras" : "one camera"}. Estimated numbers are rounded, and gaps stay gaps.
          </span>
        </li>
      </ul>
    </>
  );
}
