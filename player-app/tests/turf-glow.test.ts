import { describe, expect, it } from "vitest";
import { heatToPaint, stampAlpha } from "../src/lib/turfGlow";

describe("the light your game leaves on the turf", () => {
  it("warms the ground the same per second whatever the track's rate", () => {
    expect(stampAlpha(3) * 3).toBeCloseTo(stampAlpha(10) * 10);
    expect(stampAlpha(0)).toBeLessThanOrEqual(0.2);
  });

  it("paints only the new stretch as the trail grows both ways from the found moment", () => {
    expect(heatToPaint(null, 40, 60)).toEqual({ restart: false, spans: [[40, 60]] });
    expect(heatToPaint([40, 60], 30, 75)).toEqual({ restart: false, spans: [[30, 39], [61, 75]] });
    expect(heatToPaint([40, 60], 40, 60)).toEqual({ restart: false, spans: [] });
  });

  it("starts again when the trail shrinks, and shows nothing before the trail begins", () => {
    expect(heatToPaint([30, 75], 45, 60)).toEqual({ restart: true, spans: [[45, 60]] });
    expect(heatToPaint(null, 0, -1)).toEqual({ restart: false, spans: [] });
  });
});
