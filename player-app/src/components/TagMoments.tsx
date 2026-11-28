import { useEffect, useMemo, useRef, useState } from "react";
import { type Answer, type MatchTags, type TagMomentsDoc, loadTagMoments, sendTags, tagProgress, useTags } from "../data/tags";
import { formatClock, numberWord } from "../data/trust";
import type { MatchData } from "../data/types";

// "Help us follow you": right after "Yes, that's me", one moment from each stretch of the match.
// Each is the camera picture around the player we think is you, everyone outlined and our guess
// lit. Tap yourself (our guess or whoever is really you), or say you're not in it and a back-up
// moment from the same stretch comes up. Your taps name you in the next run of this match.

const FLASH_MS = 420;

export function TagMoments({ data, playerKey, onDone }: { data: MatchData; playerKey: string; onDone: (tagged: number) => void }) {
  const matchId = data.bundle.match.id;
  const run = data.bundle.identity?.run ?? null;
  const [doc, setDoc] = useState<TagMomentsDoc | null | undefined>(undefined);
  const [stored, store] = useTags(matchId);
  const [picked, setPicked] = useState<number | null>(null);
  const sent = useRef(false);

  useEffect(() => {
    let alive = true;
    loadTagMoments(data.base, data.bundle.identity?.tag_moments).then((d) => alive && setDoc(d));
    return () => {
      alive = false;
    };
  }, [data.base, data.bundle.identity?.tag_moments]);

  const slots = useMemo(() => doc?.players[playerKey] ?? [], [doc, playerKey]);
  // Nothing to tap (no bundle moments, or no clear sighting of this player): straight on.
  const skipped = useRef(false);
  useEffect(() => {
    if (doc === undefined || slots.length || skipped.current) return;
    skipped.current = true;
    onDone(0);
  }, [doc, slots.length]); // eslint-disable-line react-hooks/exhaustive-deps
  // Answers about someone else, or about another run's moments, don't carry over.
  const entry: MatchTags =
    stored && stored.playerKey === playerKey && stored.run === run
      ? stored
      : { matchId, playerKey, run, answers: {}, updatedAt: new Date().toISOString(), sentAt: null, player: stored?.player ?? null };
  const progress = tagProgress(slots, entry.answers);
  const moment = progress.current;

  // The store's answer only adds when it took them and your id there; your answers stay as they are.
  const send = (next: MatchTags) => {
    sendTags(next, slots).then((after) => {
      if (after.sentAt) store(after);
    });
  };

  const answer = (value: Answer) => {
    if (!moment) return;
    const next: MatchTags = { ...entry, answers: { ...entry.answers, [moment.id]: value }, updatedAt: new Date().toISOString() };
    store(next);
    if (!tagProgress(slots, next.answers).current && !sent.current) {
      sent.current = true;
      send(next);
    }
  };

  const tap = (index: number) => {
    if (picked !== null) return;
    setPicked(index);
    window.setTimeout(() => {
      setPicked(null);
      answer(index);
    }, FLASH_MS);
  };

  const back = () => {
    const ids = Object.keys(entry.answers);
    if (!ids.length) return;
    const answers = { ...entry.answers };
    delete answers[ids[ids.length - 1]];
    sent.current = false;
    store({ ...entry, answers, updatedAt: new Date().toISOString() });
  };

  const later = () => {
    if (Object.keys(entry.answers).length) send(entry);
    onDone(progress.tagged);
  };

  if (doc === undefined || !slots.length) return <p className="t-small">Finding your moments…</p>;

  if (!moment) {
    return (
      <div className="stack tag-done" style={{ ["--gap" as string]: "16px" }}>
        <h2 className="t-title">{progress.tagged === progress.total ? "That's you, all match." : `That's you in ${numberWord(progress.tagged)} of ${numberWord(progress.total)}.`}</h2>
        <p className="t-small">
          {progress.tagged
            ? "We'll use your taps the next time this match is processed, so your numbers follow you and nobody else."
            : "No taps this time. Your numbers come from the player you picked."}
        </p>
        <div className="row">
          <button type="button" className="btn btn-light" onClick={() => onDone(progress.tagged)}>
            Carry on <span className="arrow">→</span>
          </button>
          <button type="button" className="btn btn-ghost" onClick={back}>
            Back
          </button>
        </div>
      </div>
    );
  }

  const [x0, y0, x1, y1] = moment.crop_xyxy;
  const w = x1 - x0;
  const h = y1 - y0;
  const backups = slots.find((s) => s.slot === moment.slot)?.moments.length ?? 1;
  const tries = slots.find((s) => s.slot === moment.slot)?.moments.findIndex((m) => m.id === moment.id) ?? 0;

  return (
    <div className="stack tag-moments" style={{ ["--gap" as string]: "14px" }}>
      <div className="tag-head">
        <p className="t-label">
          Moment {progress.answered + 1} of {progress.total} · {formatClock(moment.t)}
        </p>
        <h2 className="t-title">{tries === 0 ? "Tap yourself." : "How about here?"}</h2>
      </div>
      <div className="tag-stage" style={{ aspectRatio: `${w} / ${h}` }}>
        <img src={`${data.base}${moment.image}`} alt={`The match at ${formatClock(moment.t)}, everyone outlined`} draggable={false} />
        {moment.people.map((box, i) => (
          <button
            key={`${moment.id}-${i}`}
            type="button"
            className={`tag-person${i === moment.guess ? " is-guess" : ""}${picked === i ? " is-picked" : ""}`}
            style={{
              left: `${((box[0] - x0) / w) * 100}%`,
              top: `${((box[1] - y0) / h) * 100}%`,
              width: `${((box[2] - box[0]) / w) * 100}%`,
              height: `${((box[3] - box[1]) / h) * 100}%`,
            }}
            aria-label={i === moment.guess ? "This is me (the player we picked)" : `This is me (player ${i + 1} in the picture)`}
            onClick={() => tap(i)}
          />
        ))}
      </div>
      <p className="t-small">The lit one is who we think you are. Tap whoever is really you.</p>
      <div className="row">
        <button type="button" className="btn btn-ghost" onClick={() => answer("not_here")} disabled={picked !== null}>
          {tries + 1 < backups ? "I'm not in this one" : "I'm not in this one either"}
        </button>
        {Object.keys(entry.answers).length > 0 && (
          <button type="button" className="btn btn-ghost" onClick={back} disabled={picked !== null}>
            Back
          </button>
        )}
        <button type="button" className="btn btn-ghost tag-later" onClick={later}>
          Later
        </button>
      </div>
      <p className="t-burn tag-privacy">We send which box you tapped and when. Never a photo, and never your name.</p>
    </div>
  );
}
