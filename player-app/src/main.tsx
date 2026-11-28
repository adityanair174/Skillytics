import "@fontsource-variable/fraunces/full.css";
import "@fontsource-variable/fraunces/full-italic.css";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
// the Passport card uses the website card's type
import "@fontsource-variable/space-grotesk";
import "@fontsource/dm-mono/400.css";
import "@fontsource/dm-mono/500.css";
import "./styles/app.css";
import "./styles/night.css";
import "./styles/story.css";
import "./styles/reel.css";
import "./styles/read.css";
import "./styles/day.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { loadCatalog, rememberEntry } from "./data/matches";
import { pullProgress } from "./data/sync";

// The list of matches comes first: a match the cloud published since the last deploy is in it.
// So does your progress from your sign-in, merged with this device's before any screen reads it.
rememberEntry(window.location.search);
void Promise.allSettled([loadCatalog(), pullProgress()]).finally(() =>
  createRoot(document.getElementById("root") as HTMLElement).render(
    <StrictMode>
      <App />
    </StrictMode>,
  ),
);
