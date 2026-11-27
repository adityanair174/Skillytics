import { useEffect, useMemo, useState } from "react";
import { useHistory } from "./history";
import { loadBundle } from "./load";
import { useMatch } from "./match";
import type { SeasonMatch } from "./season";
import type { MatchBundle } from "./types";

// Your season's matches: the one open now (already loaded) and every other match you've found
// yourself in, read from their small summary files only. A match that won't load simply isn't
// in the season yet.

export function useSeasonMatches(): SeasonMatch[] {
  const data = useMatch();
  const history = useHistory();
  const current = data.bundle.match.id;
  const others = history.matches.filter((m) => m.id !== current).map((m) => m.id);
  const key = others.join(",");
  const [bundles, setBundles] = useState<Record<string, MatchBundle>>({});

  useEffect(() => {
    let alive = true;
    const ids = key ? key.split(",") : [];
    Promise.all(ids.map((id) => loadBundle(id).then((b) => [id, b] as const).catch(() => null))).then((pairs) => {
      if (alive) setBundles(Object.fromEntries(pairs.filter((p): p is readonly [string, MatchBundle] => p !== null)));
    });
    return () => {
      alive = false;
    };
  }, [key]);

  return useMemo(
    () =>
      history.matches
        .map((m) => {
          const bundle = m.id === current ? data.bundle : bundles[m.id];
          const report = bundle?.players.find((p) => p.key === m.playerKey);
          return report ? { id: m.id, title: m.title, order: m.order, report } : null;
        })
        .filter((m): m is SeasonMatch => m !== null),
    [history.matches, current, data.bundle, bundles],
  );
}
