import { useMemo } from "react";
import { type Band, bandSpan } from "../../data/analysis";
import type { PlayerView } from "../../data/match";
import { lightOf, roundTo, withheldReason } from "../../data/trust";
import type { MatchData } from "../../data/types";
import type { Pair } from "../../lib/compare";
import { heatFor } from "../../lib/heat";
import { LIME, PAPER, rgba, shape } from "../../lib/iso";
import { LEVELS, drawRelief, reliefModel } from "../../lib/relief";
import { IsoCanvas, type Paint } from "../IsoCanvas";
import { LightBadge } from "../LightBadge";

// Where you played: your time on the pitch, cut as a contour model (the same picture as your
// Passport card, here with every plate of this match), rising like a long exposure when it
// comes into view. The bands from the far touchline to the cameras' side lie on the pitch
// with their numbers on them, so the percentages and the picture can't be read apart.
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
  const model = useMemo(() => reliefModel(heatFor(view.track, field), field), [view.track, field]);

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

  const main = BANDS.reduce((a, b) => (analysis.bands[b[0]] > analysis.bands[a[0]] ? b : a))[0];
  const share = (band: Band) => roundTo(analysis.bands[band] * 100, 5);
  const L = field.length_m;
  // the bands on the ground (the main one lit), then their numbers on top, and the cameras' side
  const paint: Paint = (ctx, w, h, t) =>
    drawRelief(ctx, w, h, model, LEVELS.length * (1 - (1 - t) ** 2), {
      tint: LIME,
      ground: (c, view) => {
        const [a, b] = bandSpan(main, field);
        shape(c, view, [[0, a], [L, a], [L, b], [0, b]]);
        c.closePath();
        c.fillStyle = rgba(LIME, 0.07);
        c.fill();
        c.setLineDash([3, 5]);
        c.strokeStyle = rgba(PAPER, 0.24);
        c.lineWidth = 1;
        for (const k of [1, 2]) {
          shape(c, view, [[0, (field.width_m * k) / 3], [L, (field.width_m * k) / 3]]);
          c.stroke();
        }
        c.setLineDash([]);
      },
      over: (c, view) => {
        const size = Math.max(9, w / 34);
        c.font = `500 ${size.toFixed(1)}px "DM Mono", ui-monospace, monospace`;
        c.textAlign = "right";
        for (const [band, label] of BANDS) {
          const [a, b] = bandSpan(band, field);
          const [x, y] = view.at(L - 0.6, (a + b) / 2);
          const text = `${share(band)}% ${label.toUpperCase()}`;
          const wide = c.measureText(text).width;
          c.fillStyle = "rgba(7, 12, 8, .66)";
          c.fillRect(x - wide - 5, y - size + 1, wide + 10, size + 6);
          c.fillStyle = band === main ? rgba(LIME) : rgba(PAPER, share(band) === 0 ? 0.45 : 0.78);
          c.fillText(text, x, y + 3);
        }
        c.textAlign = "center";
        const [fx, fy] = view.at(L / 2, field.width_m + 0.8);
        c.fillStyle = rgba(PAPER, 0.55);
        c.fillText("CAMERAS THIS SIDE", fx, Math.min(h - 6, fy + size + 6));
        c.textAlign = "left";
      },
    });
  const partner = context.partner && context.partner.share >= 0.4 ? context.partner : null;
  const partnerPlayer = partner ? data.bundle.players.find((p) => p.key === partner.key) : null;
  const partnerPhoto = partnerPlayer?.moments[1] ?? partnerPlayer?.moments[0] ?? null;

  return (
    <div className="mg-where night night-card">
      <div className="mg-card-head">
        <p className="t-label warm">Where you played</p>
        <LightBadge light={light} />
      </div>
      <div className="mg-where-map mg-where-model">
        <IsoCanvas paint={paint} label={`Where you spent your time, as a contour model: the higher, the more of your time. ${BANDS.map(([b, l]) => `${l} about ${share(b)}%`).join(", ")}.`} duration={2000} />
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
