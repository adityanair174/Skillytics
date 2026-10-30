import { useRef } from "react";
import { type Band, bandSpan } from "../../data/analysis";
import type { PlayerView } from "../../data/match";
import { lightOf, roundTo, withheldReason } from "../../data/trust";
import type { MatchData } from "../../data/types";
import { useElementSize } from "../../lib/canvas";
import type { Pair } from "../../lib/compare";
import { fitPitch } from "../../lib/pitch";
import { LightBadge } from "../LightBadge";
import { PitchCanvas } from "../PitchCanvas";

// Where you played: the heat develops like a long exposure, and the numbers sit on the
// pitch itself, one per band from the far touchline to the cameras' side, so the
// percentages and the picture can't be read apart.

const PAD = 22;
const BANDS: [Band, string][] = [
  ["far", "Far side"],
  ["centre", "Middle"],
  ["near", "Near side"],
];
const HEADLINE: Record<Band, string> = { far: "Along the far side", centre: "Through the middle", near: "Along the near side" };

export function WhereCard({ data, view, compare }: { data: MatchData; view: PlayerView; compare: Pair | null }) {
  const { report, analysis, context } = view;
  const field = data.bundle.match.field;
  const light = lightOf(report.metrics.movement_heatmap.status);
  const map = useRef<HTMLDivElement>(null);
  const size = useElementSize(map);

  if (light === "dark") {
    return (
      <div className="mg-where night night-card">
        <div className="mg-card-head">
          <p className="t-label warm">Where you played</p>
          <LightBadge light="dark" />
        </div>
        <p className="t-small mg-held-reason">{withheldReason("movement_heatmap", report, data.bundle)}</p>
      </div>
    );
  }

  const fit = size.w > 0 && size.h > 0 ? fitPitch(size.w, size.h, field, PAD) : null;
  const main = BANDS.reduce((a, b) => (analysis.bands[b[0]] > analysis.bands[a[0]] ? b : a))[0];
  const share = (band: Band) => roundTo(analysis.bands[band] * 100, 5);
  const partner = context.partner && context.partner.share >= 0.4 ? context.partner : null;
  const partnerPlayer = partner ? data.bundle.players.find((p) => p.key === partner.key) : null;
  const partnerPhoto = partnerPlayer?.moments[1] ?? partnerPlayer?.moments[0] ?? null;

  return (
    <div className="mg-where night night-card">
      <div className="mg-card-head">
        <p className="t-label warm">Where you played</p>
        <LightBadge light={light} />
      </div>
      <div ref={map} className="mg-where-map">
        <PitchCanvas data={data} focusKey={report.key} mode="heat" pad={PAD} ariaLabel={`Where you spent your time, drawn as light: ${BANDS.map(([b, l]) => `${l.toLowerCase()} about ${share(b)}%`).join(", ")}.`} />
        {fit && (
          <span className="mg-bands" aria-hidden="true">
            {[1, 2].map((k) => (
              <i key={k} className="mg-band-line" style={{ left: fit.ox, width: fit.w, top: fit.oy + ((field.width_m * k) / 3) * fit.s }} />
            ))}
            {BANDS.map(([band, label]) => {
              const [a, b] = bandSpan(band, field);
              return (
                <span key={band} className={`mg-band ${band === main ? "is-main" : ""} ${share(band) === 0 ? "is-zero" : ""}`} style={{ top: fit.oy + ((a + b) / 2) * fit.s, right: size.w - (fit.ox + fit.w) + 10 }}>
                  <b>{share(band)}%</b>
                  {label}
                </span>
              );
            })}
          </span>
        )}
        <span className="mg-where-edge" aria-hidden="true">
          Cameras this side
        </span>
      </div>
      <div className="mg-card-foot">
        <p className="mg-where-head">
          {HEADLINE[main]}, <span>about {share(main)}% of your time</span>
        </p>
        {compare && (
          <p className="mg-vs">
            <i className="mg-key-then" aria-hidden="true" />
            <span>
              <strong>{compare.verdict}</strong> (about {compare.then}% through the middle)
            </span>
          </p>
        )}
        {partner && (
          <p className="mg-partner">
            {partnerPhoto && <img src={`${data.base}${partnerPhoto.src}`} alt="Your nearest teammate" width={30} height={38} />}
            Beside the same teammate about {roundTo(partner.share * 100, 5)}% of the time
          </p>
        )}
      </div>
    </div>
  );
}
