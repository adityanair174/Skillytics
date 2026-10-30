import { useEffect, useMemo, useRef, useState } from "react";
import { displayName, useIdentity } from "../data/identity";
import { useMatch, usePlayer } from "../data/match";
import { prepare, useElementSize } from "../lib/canvas";
import { type EncodedFilm, encodeFilm } from "../lib/encode";
import { FILM_FONTS, FILM_W, type FilmOptions, buildFilm, drawFilm, prepareFilm } from "../lib/film";
import { useFrame, useReducedMotion } from "../lib/motion";
import { useRouter } from "../router";

// The Match Film: your game as a short vertical video, made to send. What you see here is
// exactly what gets saved: the same frames, drawn again and encoded. It's built from the
// pitch and your story's lines, never the footage, so nobody else's face is in it.
//
// Making it and sending it are two taps: a share sheet only opens straight after a tap,
// and the film takes a few seconds to make.

interface Ready extends EncodedFilm {
  file: File;
  canShare: boolean;
}

function fileSize(bytes: number): string {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

export function Film({ matchId }: { matchId: string }) {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const { navigate } = useRouter();
  const reduced = useReducedMotion();
  const name = displayName(claim);
  const named = name !== "you";
  const [opts, setOpts] = useState<FilmOptions>({ name: named ? name : null, numbers: false, edge: false });
  const [fonts, setFonts] = useState(false);
  const [playing, setPlaying] = useState(!reduced);
  const [t, setT] = useState(0);
  const [busy, setBusy] = useState<number | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [ready, setReady] = useState<Ready | null>(null);
  const abort = useRef<AbortController | null>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrap);
  const tRef = useRef(0);
  const lastSet = useRef(0);

  const model = useMemo(() => (view ? buildFilm(data, view, opts) : null), [data, view, opts]);
  const assets = useMemo(() => (view ? prepareFilm(data, view) : null), [data, view]);

  useEffect(() => {
    let alive = true;
    Promise.all(FILM_FONTS.map((f) => document.fonts.load(f)))
      .catch(() => [])
      .then(() => alive && setFonts(true));
    return () => {
      alive = false;
    };
  }, []);

  // A different cut starts from the top, and any film made from the old one is gone.
  useEffect(() => {
    tRef.current = reduced ? 4 : 0;
    setT(tRef.current);
    setReady(null);
  }, [model, reduced]);

  useEffect(() => () => abort.current?.abort(), []);

  const paint = (time: number) => {
    const c = canvas.current;
    if (!c || !model || !assets || !view || size.w === 0 || !fonts) return;
    const ctx = prepare(c, size);
    if (!ctx) return;
    const k = size.w / FILM_W;
    ctx.scale(k, k);
    drawFilm(ctx, data, view, model, assets, time);
  };

  useFrame(
    (dt, now) => {
      if (!model) return;
      if (playing && busy === null) {
        tRef.current += dt;
        if (tRef.current >= model.duration + 0.8) tRef.current = 0; // loop, with a beat on the end card
      }
      paint(Math.min(tRef.current, model.duration - 0.001));
      if (now - lastSet.current > 120) {
        lastSet.current = now;
        setT(tRef.current);
      }
    },
    fonts && size.w > 0 && !!model,
  );

  if (!view || !model || !assets || matchId !== data.bundle.match.id) {
    return (
      <main className="film">
        <p className="t-small">We couldn't find that match.</p>
      </main>
    );
  }

  const match = data.bundle.match;
  const seconds = Math.round(model.duration);

  const make = async () => {
    const controller = new AbortController();
    abort.current = controller;
    setBusy(0);
    setStatus(null);
    setReady(null);
    try {
      const film = await encodeFilm((ctx, time) => drawFilm(ctx, data, view, model, assets, time), model.duration, (share) => setBusy(share), controller.signal);
      const slug = (opts.name ?? "my-game").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
      const file = new File([film.blob], `skillytics-${slug}-${match.id}.${film.ext}`, { type: film.blob.type });
      const nav = navigator as Navigator & { canShare?: (d: ShareData) => boolean };
      setReady({ ...film, file, canShare: !!nav.share && !!nav.canShare?.({ files: [file] }) });
    } catch (e) {
      setStatus(e instanceof DOMException && e.name === "AbortError" ? "Stopped. Nothing was saved." : e instanceof Error && e.message.startsWith("This browser") ? e.message : "We couldn't make the video on this device.");
    } finally {
      abort.current = null;
      setBusy(null);
    }
  };

  const send = async () => {
    if (!ready) return;
    try {
      await navigator.share({ files: [ready.file], title: "My Skillytics match film" });
      setStatus("Sent. It only went where you chose.");
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) download();
    }
  };

  const download = () => {
    if (!ready) return;
    const url = URL.createObjectURL(ready.file);
    const a = document.createElement("a");
    a.href = url;
    a.download = ready.file.name;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 4000);
    setStatus("Saved to this device.");
  };

  const toggles: { key: "name" | "numbers" | "edge"; label: string; detail: string; on: boolean; disabled?: boolean }[] = [
    { key: "name", label: "Your name", detail: named ? name : "Add it on your Passport", on: opts.name !== null, disabled: !named },
    { key: "numbers", label: "Numbers", detail: "Work rate and top speed, rounded estimates", on: opts.numbers },
    { key: "edge", label: "Your next edge", detail: view.edge.short, on: opts.edge },
  ];
  const flip = (key: "name" | "numbers" | "edge") =>
    setOpts((o) => (key === "name" ? { ...o, name: o.name === null && named ? name : null } : { ...o, [key]: !o[key] }));

  const back = () => (window.history.length > 1 ? window.history.back() : navigate("/game"));
  const scene = model.scenes.find((s) => t >= s.start && t < s.end) ?? model.scenes[model.scenes.length - 1];

  return (
    <main className="film">
      <header className="lr-top">
        <button type="button" className="lr-back" onClick={back} aria-label="Back">
          ←
        </button>
        <span className="lr-title">
          <strong>{match.title}</strong>
          <span>Match film</span>
        </span>
      </header>

      <div className="film-grid">
        <div className="film-stage">
          <div className="film-frame" ref={wrap} onClick={() => busy === null && setPlaying((p) => !p)}>
            <canvas ref={canvas} role="img" aria-label={`Your match film, ${seconds} seconds. Now: ${scene.lead} ${scene.lit}`} />
            {!playing && busy === null && (
              <span className="film-play" aria-hidden="true">
                <span className="play-glyph" />
              </span>
            )}
          </div>
          <div className="film-scenes" aria-hidden="true">
            {model.scenes.map((s) => (
              <i key={s.kind} style={{ flexGrow: s.end - s.start }}>
                <b style={{ transform: `scaleX(${Math.max(0, Math.min(1, (t - s.start) / (s.end - s.start)))})` }} />
              </i>
            ))}
          </div>
        </div>

        <div className="film-top">
          <p className="t-label">Your match film</p>
          <h1 className="film-title">
            {seconds} seconds of your game, <em>made to send.</em>
          </h1>
          <div className="pp-switches film-switches">
            {toggles.map((tg) => (
              <button key={tg.key} type="button" role="switch" aria-checked={tg.on} disabled={tg.disabled || busy !== null} className={`pp-switch ${tg.on ? "is-on" : ""}`} onClick={() => flip(tg.key)}>
                <span className="pp-switch-text">
                  <strong>{tg.label}</strong>
                  <span>{tg.detail}</span>
                </span>
                <span className="pp-switch-track" aria-hidden="true">
                  <i />
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="film-act">
          {busy === null && ready ? (
            <div className="film-ready">
              <span className="film-ready-line">
                Your film is ready <span>· {seconds} s · {fileSize(ready.file.size)}</span>
              </span>
              <span className="row">
                {ready.canShare && (
                  <button type="button" className="btn btn-cta" onClick={send}>
                    Send
                  </button>
                )}
                <button type="button" className={`btn ${ready.canShare ? "btn-ghost" : "btn-cta"}`} onClick={download}>
                  Save to this device
                </button>
              </span>
            </div>
          ) : busy === null ? (
            <button type="button" className="btn btn-cta film-save" onClick={make}>
              Make the video
            </button>
          ) : (
            <div className="film-busy">
              <span className="film-bar" aria-hidden="true">
                <i style={{ transform: `scaleX(${busy})` }} />
              </span>
              <span className="film-busy-row">
                <span role="status">Making your film… {Math.round(busy * 100)}%</span>
                <button type="button" className="btn-text" onClick={() => abort.current?.abort()}>
                  Stop
                </button>
              </span>
            </div>
          )}
          <p className="t-small film-status" role="status">
            {status ?? "Private until you send it."}
          </p>
          <p className="film-privacy">No footage and no photos, so nobody else's face is in it. The other players are dots. Your next edge and numbers stay off unless you add them.</p>
        </div>
      </div>
    </main>
  );
}
