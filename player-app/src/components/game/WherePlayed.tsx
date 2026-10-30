import type { PlayerView } from "../../data/match";
import { lightOf, roundTo, withheldReason } from "../../data/trust";
import type { MatchData } from "../../data/types";
import { LightBadge } from "../LightBadge";
import { PitchCanvas } from "../PitchCanvas";

// Where you played: the heat develops like a long exposure, and the shares say it in
// words, across the pitch (touchline to touchline) and along it (end to end).

function Shares({ rows }: { rows: [string, number][] }) {
  return (
    <ul className="shares">
      {rows.map(([label, share]) => {
        const pct = roundTo(share * 100, 5);
        return (
          <li key={label} className={pct === 0 ? "is-zero" : ""}>
            <span className="shares-label">{label}</span>
            <span className="shares-bar" aria-hidden="true">
              <i style={{ width: `${pct}%` }} />
            </span>
            <b>{pct}%</b>
          </li>
        );
      })}
    </ul>
  );
}

export function WherePlayed({ data, view }: { data: MatchData; view: PlayerView }) {
  const { report, analysis, context } = view;
  const light = lightOf(report.metrics.movement_heatmap.status);

  if (light === "dark") {
    return (
      <div className="card card-pad where-held">
        <LightBadge light="dark" />
        <p className="t-small">{withheldReason("movement_heatmap", report, data.bundle)}</p>
      </div>
    );
  }

  const partner = context.partner && context.partner.share >= 0.4 ? context.partner : null;
  const partnerPlayer = partner ? data.bundle.players.find((p) => p.key === partner.key) : null;
  const partnerPhoto = partnerPlayer?.moments[1] ?? partnerPlayer?.moments[0] ?? null;

  return (
    <div className="where">
      <div className="where-map night night-card">
        <PitchCanvas data={data} focusKey={report.key} mode="heat" ariaLabel="Where you spent your time, drawn as light: brighter means longer there." className="where-pitch" />
        <span className="where-edge where-edge--far">Far touchline</span>
        <span className="where-edge where-edge--near">Near touchline · cameras</span>
      </div>
      <div className="where-side card card-pad">
        <div className="where-head">
          <p className="t-label">Across the pitch</p>
          <LightBadge light={light} />
        </div>
        <Shares
          rows={[
            ["Far side", analysis.bands.far],
            ["Middle", analysis.bands.centre],
            ["Near side", analysis.bands.near],
          ]}
        />
        <p className="t-label where-sub">Along the pitch, as the cameras see it</p>
        <Shares
          rows={[
            ["Left end", analysis.thirds.left],
            ["Middle", analysis.thirds.middle],
            ["Right end", analysis.thirds.right],
          ]}
        />
        {partner && (
          <div className="where-partner">
            {partnerPhoto && <img src={`${data.base}${partnerPhoto.src}`} alt="Your nearest teammate" width={44} height={56} />}
            <span>
              <strong>Beside the same teammate</strong>
              <span>about {roundTo(partner.share * 100, 5)}% of the time you were in view</span>
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
