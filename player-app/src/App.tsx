import { lazy, Suspense, useEffect, useLayoutEffect, type ReactNode } from "react";
import { Grain, Nav, TopBar } from "./components/Chrome";
import { IdentityProvider, LinkedIdentity, useIdentity } from "./data/identity";
import { MATCHES, matchMeta, yourMatchId } from "./data/matches";
import { MatchProvider, useMatchState } from "./data/match";
import { useTagSync } from "./data/tags";
import { Router, useRouter } from "./router";
import { Cut } from "./screens/Cut";
import { FindYourself } from "./screens/FindYourself";
import { How } from "./screens/How";
import { MatchStory } from "./screens/MatchStory";
import { Match } from "./screens/Match";
import { Story } from "./screens/Story";
import { Replay } from "./screens/Replay";
import { Today } from "./screens/Today";
import { SignedOutBar } from "./components/SignedOutBar";
import { TagMoments } from "./components/TagMoments";
import { Train } from "./screens/Train";
import { You } from "./screens/You";

const DrillGallery = import.meta.env.DEV ? lazy(() => import("./dev/DrillGallery")) : null;
const ProofPreview = import.meta.env.DEV ? lazy(() => import("./dev/ProofPreview")) : null;
const Proof = lazy(() => import("./screens/Proof").then((m) => ({ default: m.Proof })));
// The film carries its own renderer and video encoder; load them only when someone opens it.
const Film = lazy(() => import("./screens/Film").then((m) => ({ default: m.Film })));
const Ghost = lazy(() => import("./screens/Ghost").then((m) => ({ default: m.Ghost })));
// Read the game draws its own pitches and asks its own questions; load it when opened.
const ReadGame = lazy(() => import("./screens/ReadGame").then((m) => ({ default: m.ReadGame })));
// Your highlights carry the follow-cam and the footage players; load them when opened.
const Reel = lazy(() => import("./screens/Reel").then((m) => ({ default: m.Reel })));

const TITLES: Record<string, string> = {
  "/": "Today",
  "/match": "Match",
  "/game": "Match",
  "/train": "Train",
  "/you": "You",
  "/journey": "You",
  "/cut": "The Cut",
  "/passport": "You",
  "/how": "How sure are we?",
  "/find": "Find yourself",
  "/follow": "Help us follow you",
};

function titleFor(path: string): string {
  if (path.startsWith("/game/")) return "Go deeper";
  if (path.startsWith("/story/")) return "Your match story";
  if (path.startsWith("/replay/")) return "Real footage";
  if (path.startsWith("/reel/")) return "Your highlights";
  if (path === "/read") return "Read the game";
  if (path.startsWith("/film/")) return "Match film";
  if (path.startsWith("/ghost")) return "You vs you";
  if (path === "/proof" || path === "/dev/proof") return "The answer";
  return TITLES[path] ?? "Skillytics";
}

function Boot({ children }: { children?: ReactNode }) {
  return (
    <div className="boot" role="status">
      <div className="boot-light" aria-hidden="true" />
      <p className="t-small">{children ?? "Finding your game…"}</p>
    </div>
  );
}

/** One of your other matches, with you as the player you linked there. */
function OtherMatch({ matchId, children }: { matchId: string; children: ReactNode }) {
  return (
    <MatchProvider matchId={matchId}>
      <LinkedIdentity matchId={matchId}>
        <MatchGate>{children}</MatchGate>
      </LinkedIdentity>
    </MatchProvider>
  );
}

function MatchGate({ children }: { children: ReactNode }) {
  const { data, error } = useMatchState();
  if (error) return <Boot>We couldn't load that match. Try refreshing.</Boot>;
  if (!data) return <Boot />;
  return <>{children}</>;
}

function Screen({ path }: { path: string }) {
  if (path === "/") return <Today />;
  if (path === "/match" || path === "/game") return <Match />;
  if (path.startsWith("/game/")) return <MatchStory matchId={path.split("/")[2] ?? ""} />;
  if (path === "/train") return <Train />;
  if (path === "/you" || path === "/journey" || path === "/passport") return <You />;
  if (path === "/cut") return <Cut />;
  if (path === "/how") return <How />;
  if (DrillGallery && path === "/dev/drills")
    return (
      <Suspense fallback={null}>
        <DrillGallery />
      </Suspense>
    );
  return <Today />;
}

/** Day app, night match: the match itself (finding yourself, the story, the replay) is lit at night. */
function useNightMode(night: boolean) {
  useLayoutEffect(() => {
    const root = document.documentElement;
    if (night) root.dataset.mode = "night";
    else delete root.dataset.mode;
    // The browser's bar (and an installed app's status bar) follows along: dusk at night, paper by day.
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", night ? "#0E1418" : "#F7F8FA");
  }, [night]);
}

function Shell() {
  const { data, error } = useMatchState();
  const { path, navigate } = useRouter();
  const { claim } = useIdentity();
  useTagSync(data);

  useEffect(() => {
    document.title = `${titleFor(path)} · Skillytics`;
  }, [path]);

  const claimed = !!data && !!claim && claim.matchId === data.bundle.match.id && data.bundle.players.some((p) => p.key === claim.playerKey);
  const finding = !!data && (path === "/find" || (!claimed && path !== "/how"));
  useNightMode(finding || path.startsWith("/story/") || path.startsWith("/game/") || path.startsWith("/replay/") || path.startsWith("/reel/") || path === "/read" || path.startsWith("/film/") || path.startsWith("/ghost") || path.startsWith("/find/") || path === "/follow" || path === "/proof" || path === "/dev/proof");

  if (error) return <Boot>We couldn't load your match. Try refreshing.</Boot>;
  if (!data) return <Boot />;

  if (finding) {
    return (
      <>
        <FindYourself />
        <Grain />
      </>
    );
  }

  // Finding yourself in another of your matches: a later one leads to its answer, an earlier
  // one to You vs you. (/ghost/find/<id> is the older address for the same thing.)
  if (path.startsWith("/find/") || path.startsWith("/ghost/find/")) {
    const id = path.split("/").pop() ?? "";
    const meta = matchMeta(id);
    if (!meta || id === claim?.matchId) return <Boot>We couldn't find that match.</Boot>;
    const later = meta.order > (matchMeta(claim?.matchId ?? "")?.order ?? 0);
    return (
      <OtherMatch matchId={id}>
        <FindYourself
          done={later ? "/proof" : "/ghost"}
          knownName={claim?.name ?? ""}
          opening={later ? "We found your next game." : "We found your other game."}
          doneLabel={later ? "See what we found" : "Put the two of you together"}
        />
        <Grain />
      </OtherMatch>
    );
  }

  // The moments to tap yourself in, for when you chose "Later" after finding yourself.
  if (path === "/follow" && claim) {
    return (
      <main className="follow-page">
        <TagMoments data={data} playerKey={claim.playerKey} onDone={() => navigate("/game")} />
      </main>
    );
  }

  if (path === "/proof" || (ProofPreview && path === "/dev/proof")) {
    const Answer = path === "/proof" || !ProofPreview ? Proof : ProofPreview;
    return (
      <Suspense fallback={<Boot />}>
        <Answer />
      </Suspense>
    );
  }

  if (path === "/ghost") {
    return (
      <Suspense fallback={<Boot />}>
        <Ghost />
      </Suspense>
    );
  }

  if (path.startsWith("/replay/")) {
    const id = path.split("/")[2] ?? "";
    if (id !== data.bundle.match.id && MATCHES.some((m) => m.id === id)) {
      return (
        <OtherMatch matchId={id}>
          <Replay matchId={id} />
        </OtherMatch>
      );
    }
    return <Replay matchId={id} />;
  }

  if (path === "/read") {
    return (
      <Suspense fallback={<Boot>Finding today's moments…</Boot>}>
        <ReadGame />
        <Grain />
      </Suspense>
    );
  }

  if (path.startsWith("/reel/")) {
    return (
      <Suspense fallback={<Boot>Finding your moments…</Boot>}>
        <Reel matchId={path.split("/")[2] ?? ""} />
      </Suspense>
    );
  }

  if (path.startsWith("/film/")) {
    return (
      <Suspense fallback={<Boot>Setting up your film…</Boot>}>
        <Film matchId={path.split("/")[2] ?? ""} />
      </Suspense>
    );
  }

  if (path.startsWith("/story/")) {
    return (
      <>
        <Story matchId={path.split("/")[2] ?? ""} />
        <Grain />
      </>
    );
  }

  return (
    <>
      <TopBar />
      <Screen path={path} />
      <Nav />
      {path.startsWith("/game/") && <Grain />}
    </>
  );
}

/** Your match: the one you found yourself in, or before that the one your link named, else the newest. */
function YourMatch({ children }: { children: ReactNode }) {
  const { claim } = useIdentity();
  return <MatchProvider matchId={yourMatchId(claim)}>{children}</MatchProvider>;
}

export function App() {
  return (
    <Router>
      <IdentityProvider>
        <YourMatch>
          <Shell />
        </YourMatch>
      </IdentityProvider>
      <SignedOutBar />
    </Router>
  );
}
