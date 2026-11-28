import { useLayoutEffect, useRef, useState } from "react";
import { useMatch, usePlayer } from "../data/match";
import { useBlockProgress } from "../data/progress";
import { blockIdFor } from "../data/training";
import { useReelWatched, useStoryWatched } from "../data/watched";
import { todayISO } from "../data/plan";
import { useReadGame } from "../data/read";
import { movementShown } from "../data/trust";
import { Link, useRouter } from "../router";

// Three tabs, one question each: what do I do now (Today, training included), what happened
// (Match), who am I becoming (You). The older addresses (/game, /train, /journey, /passport,
// /cut) still work and light the tab they now live under.
const TABS = [
  {
    to: "/",
    label: "Today",
    match: (p: string) => p === "/" || p.startsWith("/train"),
    icon: (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
        <circle cx="10" cy="10" r="3.3" />
        <path d="M10 2.6v1.8M10 15.6v1.8M2.6 10h1.8M15.6 10h1.8M4.8 4.8l1.3 1.3M13.9 13.9l1.3 1.3M4.8 15.2l1.3-1.3M13.9 6.1l1.3-1.3" />
      </svg>
    ),
  },
  {
    to: "/match",
    label: "Match",
    match: (p: string) => p === "/match" || p.startsWith("/game"),
    icon: (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
        <rect x="2.6" y="4.6" width="14.8" height="10.8" rx="1.6" />
        <path d="M10 4.6v10.8" />
        <circle cx="10" cy="10" r="2.1" />
      </svg>
    ),
  },
  {
    to: "/you",
    label: "You",
    match: (p: string) => p.startsWith("/you") || p.startsWith("/journey") || p.startsWith("/passport") || p.startsWith("/cut"),
    icon: (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
        <rect x="3.4" y="2.8" width="13.2" height="14.4" rx="2.2" />
        <circle cx="10" cy="8.4" r="2.3" />
        <path d="M6.6 14c.8-1.5 2-2.2 3.4-2.2s2.6.7 3.4 2.2" />
      </svg>
    ),
  },
];

export function TopBar() {
  return (
    <header className="topbar">
      <Link to="/" className="wordmark" aria-label="Skillytics, Today">
        <i aria-hidden="true" />
        skillytics
      </Link>
      <Link to="/how" className="topbar-link">
        <span className="half-moon" aria-hidden="true" />
        How sure are we?
      </Link>
    </header>
  );
}

const RING = 2 * Math.PI * 14;

/** What each tab is waiting on, so the icons carry state at a glance. */
function useNavState() {
  const data = useMatch();
  const view = usePlayer();
  const matchId = data.bundle.match.id;
  const watched = useStoryWatched(matchId, view?.report.key);
  const reelSeen = useReelWatched(matchId, view?.report.key);
  const { record } = useReadGame(matchId, view?.report.key);
  // today's questions waiting: a dot on Today, once the story's been seen (before that, the story is the thing)
  const readWaiting = watched && !record[todayISO()]?.done;
  const progress = useBlockProgress(blockIdFor(matchId, view));
  const training = view ? view.edge.sessions.filter((s) => s.id !== "primer") : [];
  const done = training.filter((s) => progress.done[s.id]).length;
  const newHighlights = !!view && movementShown(view.report) && !reelSeen;
  return { newStory: !watched || newHighlights, readWaiting, train: training.length ? { done, total: training.length } : null };
}

/** The next route change slides like a pan between tabs: to the right moves forward, to the left moves back. */
let slideTimer: number | undefined;
function slideTowards(step: number) {
  if (step === 0) return;
  const root = document.documentElement;
  root.dataset.navDir = step > 0 ? "forward" : "back";
  window.clearTimeout(slideTimer);
  slideTimer = window.setTimeout(() => delete root.dataset.navDir, 700);
}

export function Nav() {
  const { path } = useRouter();
  const navRef = useRef<HTMLElement>(null);
  const [pool, setPool] = useState<{ x: number; w: number } | null>(null);
  const active = TABS.findIndex((tab) => tab.match(path));
  const state = useNavState();

  useLayoutEffect(() => {
    const nav = navRef.current;
    if (!nav) return;
    const place = () => {
      const link = nav.querySelectorAll("a")[active] as HTMLElement | undefined;
      setPool(link ? { x: link.offsetLeft, w: link.offsetWidth } : null);
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [active]);

  return (
    <nav ref={navRef} className="nav" aria-label="Primary">
      {pool && <span className="nav-pool" style={{ transform: `translateX(${pool.x}px)`, width: pool.w }} aria-hidden="true" />}
      {TABS.map((tab, i) => {
        const dot = (tab.to === "/match" && state.newStory) || (tab.to === "/" && state.readWaiting);
        const ring = tab.to === "/" ? state.train : null;
        return (
          <Link key={tab.to} to={tab.to} aria-current={i === active ? "page" : undefined} onClick={() => slideTowards(i - active)}>
            <span className="nav-icon">
              {tab.icon}
              {ring && ring.done > 0 && (
                <svg className="nav-ring" viewBox="0 0 32 32" aria-hidden="true">
                  <circle className="ring-fill" cx="16" cy="16" r="14" strokeDasharray={RING} strokeDashoffset={RING * (1 - ring.done / ring.total)} />
                </svg>
              )}
              {dot && <span className="nav-dot" aria-hidden="true" />}
            </span>
            {tab.label}
            {dot && <span className="visually-hidden"> (new to watch)</span>}
            {ring && (
              <span className="visually-hidden">
                {" "}
                ({ring.done} of {ring.total} sessions done)
              </span>
            )}
          </Link>
        );
      })}
    </nav>
  );
}

export function Grain() {
  return <div className="grain" aria-hidden="true" />;
}
