import type { ReactNode } from "react";
import { lengthsPhrase } from "../../data/game";
import type { PlayerView } from "../../data/match";
import { type Display, type Light, formatCount, formatDistance, formatSpeed, formatWorkRate, formatZones, lightOf, withheldReason } from "../../data/trust";
import type { MatchData, MetricKey } from "../../data/types";
import { replayHref } from "../../data/replay";
import { Link } from "../../router";
import { LightBadge } from "../LightBadge";

// The numbers, if you want them: rounded the way the trust contract says, each with its
// light, and every one we can't stand behind shown as held back with the plain reason.

function Value({ d }: { d: Display }) {
  return (
    <span className="nb-value">
      {d.qualifier && <small>{d.qualifier}</small>}
      <strong>{d.value}</strong>
      {d.unit && <span>{d.unit}</span>}
    </span>
  );
}

function Card({ label, light, wide = false, children }: { label: string; light: Light | null; wide?: boolean; children: ReactNode }) {
  return (
    <div className={`nb card ${wide ? "nb--wide" : ""} ${light === "dark" ? "nb--dark" : ""}`}>
      <div className="nb-head">
        <span className="nb-label">{label}</span>
        {light && <LightBadge light={light} />}
      </div>
      {children}
    </div>
  );
}

export function Numbers({ data, view }: { data: MatchData; view: PlayerView }) {
  const { report } = view;
  const m = report.metrics;
  const field = data.bundle.match.field;
  const duration = Math.round(data.bundle.match.duration_s);
  const seen = Math.round(report.coverage.observed_s ?? 0);
  const distance = formatDistance(m.distance);
  const workRate = formatWorkRate(m.work_rate);
  const speed = formatSpeed(m.sustained_top_speed);
  const zones = formatZones(m.speed_zones);
  const accel = formatCount(m.accel_efforts);
  const decel = formatCount(m.decel_efforts);

  const held = (key: MetricKey, label: string) => (
    <Card key={key} label={label} light="dark">
      <p className="nb-reason">{withheldReason(key, report, data.bundle)}</p>
    </Card>
  );

  return (
    <div className="numbers-grid">
      <Card label="In view" light={null}>
        <span className="nb-value">
          <strong>{seen}</strong>
          <span>of {duration} s</span>
        </span>
        <p className="nb-note">{report.coverage.camera_support === "both" ? "Seen by both cameras" : "Seen by one camera"}</p>
      </Card>

      {distance ? (
        <Card label="Ground covered" light={distance.light}>
          <Value d={distance} />
          <p className="nb-note">{lengthsPhrase(Number(distance.value), field).replace(/^./, (c) => c.toUpperCase())}</p>
        </Card>
      ) : (
        held("distance", "Ground covered")
      )}

      {workRate ? (
        <Card label="Work rate" light={workRate.light}>
          <Value d={workRate} />
          <p className="nb-note">While you were in view</p>
        </Card>
      ) : (
        held("work_rate", "Work rate")
      )}

      {speed ? (
        <Card label="Top speed" light={speed.light}>
          <Value d={speed} />
          <p className="nb-note">{speed.kmh} · your best full second</p>
          {view.context.fastest !== null && (
            <Link to={replayHref(data.bundle.match.id, { windows: [{ start: Math.max(0, view.context.fastest - 3), end: view.context.fastest + 3 }], label: "Your fastest second" })} className="btn-text nb-why">
              Show me <span className="arrow">→</span>
            </Link>
          )}
        </Card>
      ) : (
        held("sustained_top_speed", "Top speed")
      )}

      {zones ? (
        <Card label="Your pace mix" light={zones.light} wide>
          <div className="nb-zones" aria-hidden="true">
            {zones.shares
              .filter((z) => z.share > 0)
              .map((z) => (
                <i key={z.zone} className={`nb-zone nb-zone--${z.zone}`} style={{ flexGrow: z.share }} />
              ))}
          </div>
          <ul className="nb-zone-list">
            {zones.shares.map((z) => (
              <li key={z.zone}>
                <i className={`nb-zone nb-zone--${z.zone}`} aria-hidden="true" />
                {z.label} <b>{z.share}%</b>
              </li>
            ))}
          </ul>
        </Card>
      ) : (
        held("speed_zones", "Your pace mix")
      )}

      {accel && decel ? (
        <Card label="Strong efforts" light={lightOf(m.accel_efforts.status)}>
          <span className="nb-pair">
            <span className="nb-value">
              <strong>{accel.value}</strong>
              <span>speed-ups</span>
            </span>
            <span className="nb-value">
              <strong>{decel.value}</strong>
              <span>slow-downs</span>
            </span>
          </span>
          <p className="nb-note">Sharp changes of pace, either way</p>
        </Card>
      ) : (
        held("accel_efforts", "Strong efforts")
      )}

      <Card label="Touches, possession, passing" light="dark" wide>
        <p className="nb-reason">We can see where the ball was, not yet who touched it. These stay held back until we can.</p>
        <Link to="/how" className="btn-text nb-why">
          How we decide <span className="arrow">→</span>
        </Link>
      </Card>
    </div>
  );
}
