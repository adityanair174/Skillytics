import type { ReactNode } from "react";
import type { Span } from "../../data/analysis";
import { lengthsPhrase } from "../../data/game";
import type { PlayerView } from "../../data/match";
import type { MatchMeta } from "../../data/matches";
import { PACE_WORD, paceOf } from "../../data/moments";
import { ZONE_KMH, numbersRead, paceSeconds, scaleMax } from "../../data/numbers";
import type { Frame } from "../../data/story";
import { type Light, type ZoneShare, formatCount, formatDistance, formatSpeed, formatWorkRate, formatZones, lightOf, movementShown, onTheBall, possessionLine, withheldReason } from "../../data/trust";
import type { MatchData, MetricKey } from "../../data/types";
import { type SelfCompare, kmhShown } from "../../lib/compare";
import { Link } from "../../router";
import { LightBadge } from "../LightBadge";
import { Reveal } from "../Reveal";
import { PaceStrip } from "./PaceStrip";
import { BallCard } from "./BallCard";
import { ballCloseness } from "../../data/ballClose";
import { Ruler } from "./Ruler";
import { WhereCard } from "./WherePlayed";

// Your numbers: a sentence first, then two pictures (where you played, how your pace
// went), then the figures, each on a scale that means something. When you've found
// yourself in another match, every figure shows that match too, and only yourself:
// another player's numbers would mostly measure their age, size and camera time, and
// estimates are never ranked. Held-back numbers stay held back, in one line.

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

export function YourNumbers({
  data,
  view,
  frames,
  compare,
  compareWhen,
  unlock,
  onWatch,
}: {
  data: MatchData;
  view: PlayerView;
  frames: Frame[];
  compare: SelfCompare | null;
  compareWhen: string | null;
  unlock: MatchMeta | null;
  onWatch: (span: Span, label: string) => void;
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
  const strip = movementShown(report) && (zones || speed) ? paceSeconds(analysis.speed, data.hz, duration) : null;
  // You and the ball, from positions alone (no touches needed). It is a distance, so it follows the same check
  // as every other measurement of where you were.
  const myTrack = data.byKey.get(report.key) ?? null;
  const nearBall = myTrack && movementShown(report) ? ballCloseness(myTrack, data.ball, data.hz, duration) : null;
  // The team's share of the ball is about the match, not about you: shown as the report allows it.
  const ball = possessionLine(data.bundle, report.team);
  // Your own ball numbers: a slot each, dark until each passes its own check.
  const onBall = onTheBall(report);
  const onBallLit = onBall.filter((row) => row.light !== "dark");
  const onBallLight = onBallLit.some((row) => row.light === "lit") ? "lit" : onBallLit.length ? "soft" : "dark";

  const held = (key: MetricKey, label: string) => (
    <Figure label={label} light="dark">
      <p className="mg-figure-reason">{withheldReason(key, report, data.bundle)}</p>
    </Figure>
  );

  return (
    <>
      {read && (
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
                label={`Your pace over the ${Math.round(duration)} seconds, one bar per second: taller is faster, gaps are where the cameras lost you.`}
                onWatch={onWatch}
              />
              {zones && (
                <div className="mg-mix">
                  <p className="mg-mix-title">How you covered {distance ? `about ${distance.value} m` : "the ground"}</p>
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
        {nearBall && myTrack && (
          <Reveal delay={2}>
            <BallCard close={nearBall} field={match.field} ball={data.ball} track={myTrack} hz={data.hz} id={`${match.id}-${report.key}`} duration={duration} onWatch={onWatch} />
          </Reveal>
        )}
      </div>

      <div className="mg-figures">
        <Reveal>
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

        <Reveal delay={1}>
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

        <Reveal delay={2}>
          {distance ? (
            <Figure label="Ground covered" light={distance.light}>
              <Value qualifier={distance.qualifier} value={distance.value} unit={distance.unit} />
              <p className="mg-figure-note">
                {lengthsPhrase(Number(distance.value), match.field).replace(/^./, (c) => c.toUpperCase())}, in the {seen} s we saw you.
              </p>
            </Figure>
          ) : (
            held("distance", "Ground covered")
          )}
        </Reveal>

        <Reveal delay={3}>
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
        {ball && (
          <Reveal className="mg-ball">
            <Figure label="The ball" light={ball.light}>
              <p className="mg-ball-call">{ball.title}</p>
              <p className="mg-figure-note">{ball.body}</p>
            </Figure>
          </Reveal>
        )}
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
            Seen {seen} of {Math.round(duration)} s, by {report.coverage.camera_support === "both" ? "both cameras" : "one camera"}. Estimated numbers are rounded, and gaps stay gaps.
          </span>
        </li>
      </ul>
    </>
  );
}
