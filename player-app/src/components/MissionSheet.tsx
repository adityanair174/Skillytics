import { useMemo, useState } from "react";
import { type Session, edgeTarget, sessionMinutes } from "../data/edge";
import type { PlayerView } from "../data/match";
import { buildStory } from "../data/story";
import type { MatchData } from "../data/types";
import { missionImage, saveImage } from "../lib/diagram";
import { Sheet } from "./Sheet";
import { StoryDiagram } from "./story/StoryDiagram";

// Match day in one sheet: the cue, the picture, a five-minute primer, and a card to keep.

export function MissionSheet({
  open,
  onClose,
  data,
  view,
  cue,
  onPrimer,
}: {
  open: boolean;
  onClose: () => void;
  data: MatchData;
  view: PlayerView;
  /** the player's own words for the mission, if they wrote some */
  cue?: string;
  onPrimer: (session: Session) => void;
}) {
  const { edge } = view;
  const [status, setStatus] = useState<string | null>(null);
  const promise = useMemo(() => buildStory(data, view).find((f) => f.kind === "promise"), [data, view]);
  const primer = edge.sessions.find((s) => s.id === "primer");
  const field = data.bundle.match.field;

  const save = async () => {
    setStatus("Making your card…");
    const note = cue ? `In my words: “${cue}”. ${edge.missionNote}` : edge.missionNote;
    const blob = await missionImage({ field, edge, avg: view.analysis.avg, overlay: edgeTarget(edge, field) }, edge.mission, note, data.bundle.match.title);
    setStatus(await saveImage(blob, `skillytics-mission-${data.bundle.match.id}.png`, "My next match mission"));
  };

  return (
    <Sheet open={open} onClose={onClose} label="Your match day mission">
      <div className="mission-sheet">
        <p className="t-label">Match day mission</p>
        <p className="mission-cue">
          {edge.cue[0]} <em>{edge.cue[1]}</em>
        </p>
        {cue && <p className="mission-own">In your words: “{cue}”</p>}
        {promise && (
          <div className="night night-card mission-visual">
            <StoryDiagram frame={promise} data={data} view={view} live />
          </div>
        )}
        <p className="t-small">{edge.missionNote}</p>
        <div className="mission-actions">
          {primer && (
            <button type="button" className="btn btn-cta" onClick={() => onPrimer(primer)}>
              <span className="play-glyph" aria-hidden="true" />
              {sessionMinutes(primer)}-min primer
            </button>
          )}
          <button type="button" className="btn btn-quiet" onClick={save}>
            Save mission card
          </button>
        </div>
        <p className="t-small mission-status" role="status">
          {status ?? "Keep it on your phone for the warm-up."}
        </p>
      </div>
    </Sheet>
  );
}
