# Cloudflare launch — 4 October 2026

Worktree: `.claude/worktrees/site-app-launch`, branch `feature/site-app-launch`.
Continue the prepared launch without modifying the main checkout's ongoing work.

## Requested setup

- Public V6 website at `https://skillytics.pro`, hosted on Cloudflare Pages.
- Private player app at `https://app.skillytics.pro`, with an explicit email allowlist.
- User confirmed `nairaditya281994@gmail.com` for enquiries and the initial app login.

## DNS before migration

GoDaddy nameservers: `ns23.domaincontrol.com`, `ns24.domaincontrol.com`.
Cloudflare assigned nameservers: `dayana.ns.cloudflare.com`, `will.ns.cloudflare.com`.
GoDaddy DNSSEC is off (the UI offers **Turn On DNSSEC**).

| Type | Name | Value | TTL |
|---|---|---|---|
| A | @ | 31.43.160.6 | 1 hour |
| A | @ | 31.43.161.6 | 1 hour |
| CNAME | www | sites.framer.app | 1 hour |
| CNAME | _domainconnect | _domainconnect.gd.domaincontrol.com | 1 hour |
| TXT | _dmarc | v=DMARC1; p=quarantine; adkim=r; aspf=r; rua=mailto:dmarc_rua@onsecureserver.net; | 1 hour |

NS and SOA records are managed by the DNS provider. No MX records are present.
Cloudflare has imported all five non-NS/SOA records. Keep the TXT record.

## Initial checks

- Website: `npm test` — 9 tests pass.
- Wrangler 4.147.0 is installed but not authenticated.
- App Access configuration is blank and fails closed.
- The launch worktree has no `player-app/public/data/`; match data exists only in
  the main checkout. Do not publish that data until the deployment scope is confirmed.

## Progress

- GoDaddy identity verification completed by the user. The GoDaddy Nameservers
  screen now confirms `dayana.ns.cloudflare.com` and `will.ns.cloudflare.com`.
- User approved Wrangler OAuth for `account:read`, `user:read`, `pages:write`,
  and background access. Login succeeded; no credentials are stored in this repo.
- Created `skillytics-site` using `wrangler pages project create skillytics-site
  --production-branch main --force`. The force flag prevents Wrangler 4.147.0's
  automatic attempt to turn a new Pages project into Workers hosting. Future
  deploys use the existing project and do not need that flag.
- Published the public homepage: `https://8fdb7f2b.skillytics-site.pages.dev`.
  Production alias: `https://skillytics-site.pages.dev` (HTTP 200, checked in Chrome).
- Enquiry dialog now prepares a mailto draft to the confirmed Gmail address;
  checked with synthetic name/city without sending mail. Website tests: 9 passed;
  `npm run build:site` and `git diff --check` passed.
- Registered `www.skillytics.pro` as a Pages custom domain (pending validation).
  Changed Cloudflare's `www` CNAME to `skillytics-site.pages.dev`, proxied, Auto TTL.
- Registered `app.skillytics.pro` on the app Pages project (pending validation).
  Added its CNAME to `skillytics-app.pages.dev`, proxied, Auto TTL.
- Created `skillytics-app` and deployed its **locked shell without match data**:
  `https://a2581a89.skillytics-app.pages.dev`.
  The production alias returns HTTP 403 for `/` and `/data/game4/match.json`.
  Blank Access variables deliberately keep every request locked.
- App validation: all 254 tests pass, TypeScript check and production build pass.
- Zero Trust Free is active. Team domain: `nameless-brook-47cf.cloudflareaccess.com`.
- Created the self-hosted Access application **Skillytics player app** for
  `app.skillytics.pro` and `skillytics-app.pages.dev`.
- Created the allow rule **Skillytics invited players**, with
  `nairaditya281994@gmail.com` as the only included email. Application ID:
  `125251ba-a224-4fea-8f03-6c1965053846`; the AUD tag is stored in
  `player-app/wrangler.toml`.
- Attached the apex custom domain `skillytics.pro` to `skillytics-site`; the apex now
  returns HTTP 200. The `www.skillytics.pro` Pages custom-domain association was
  reinitialized and is still completing validation.
- Deployed the active Cloudflare Redirect Rule **Redirect www to apex**. It matches
  `https://www.skillytics.pro/*`, returns a 301 to
  `https://skillytics.pro/${1}`, and preserves query strings. Live checks at
  08:17 UTC returned HTTP 200 for the apex and HTTP 301 for `www`, with the
  expected `Location: https://skillytics.pro/` header.
- Redeployed the locked player shell with the Access team and AUD values at
  `https://91c9e16b.skillytics-app.pages.dev`.
- Anonymous checks now return Cloudflare Access sign-in redirects for the custom app
  host and a locked 403 for the direct Pages deployment; no match data was uploaded.
- The Access sign-in page currently offers the Cloudflare identity provider created
  during Zero Trust activation. The email allowlist still limits the app to the
  confirmed address; one-time PIN is not enabled while that provider is present.

## Outstanding verification

- Some public resolvers still return GoDaddy's old nameservers and Framer's old
  `www` CNAME while others already return Cloudflare; wait for DNS caches to expire.
- Verify that `www.skillytics.pro` becomes active in Pages after propagation; the
  edge redirect already keeps the alias usable while validation completes.
- Decide when the approved match bundle should be copied into this clean worktree and
  uploaded. The current deployment intentionally contains no private match data.
- Recheck the Access sign-in flow in a browser using the approved Gmail address.

## Files changed by this session

- `website/index.html`: enquiry dialog explains sending an email instead of a demo.
- `website/src/main.js`: generate an encoded email draft from the supplied name/city.
- `website/README.md` and `docs/launch/skillytics-pro.md`: document that enquiry flow.
- This launch record: DNS backup, deployed addresses, checks and remaining steps.

The existing launch worktree's other uncommitted changes came from the prior session.
No commit or push was requested or performed. No Framer subscription was changed.

Final checks: public site HTTPS 200; `www` HTTPS 301 redirects to the apex; `/login`
returns 302 to `https://app.skillytics.pro/`; the app's deployment-specific data URL
returns 403.
The homepage was also visually verified in Chrome.

## Update, later on 4 October

- Signing in worked, but the app said "We couldn't load your match": both app
  deployments above were uploaded from this worktree, which had no
  `player-app/public/data/`. The match data was copied in from the main checkout
  (gitignored) and the user deployed it with `npm run deploy`: deployment `d2fa04a0`.
  The app loads after sign-in.
- Anonymous checks after that deploy: `app.skillytics.pro`, its data and
  `skillytics-app.pages.dev` all redirect to the Access sign-in.
- Still open: the sign-in page offers only the **Cloudflare** identity provider
  (`data-idp="Cloudflare"`), so invited players would need a Cloudflare account. Add
  **One-time PIN** (Zero Trust → Settings → Authentication) and select it on the
  application before inviting anyone.

## Update: website polish and sign-in, 4 October evening

- Website polish deployed from `feature/website-polish` (PR #9, stacked on #8):
  deployment `022ae07d`. Live checks: `/`, `/privacy`, `/og-image.png`, `/robots.txt`,
  `/sitemap.xml` and `/brand/skillytics-mark.png` return 200. `www` returns 301 and
  `/login` returns 302 to the app.
- The user turned on **One-time PIN** for the app (Instant Auth, OTP only) and branded
  the Access login page with the values in the runbook. Anonymous checks: the sign-in
  page opens straight on an email box with the Skillytics logo, header, footer and ink
  background, and no "Cloudflare" provider. `app.skillytics.pro`, its data and
  `skillytics-app.pages.dev` still redirect to the sign-in.

## Update: V7 becomes the homepage, 4 October night

- Deployed V7 "Your game stays" from `feature/website-v7` (commit 7a665b8):
  deployment `82ed45cb`. V6 is kept on the shelf as
  `website/versions/v6-your-next-chapter/`.
- Live checks: `/`, `/privacy`, `/data/territory_hero.json`,
  `/data/player_portrait.json`, `/og-image.png` and `/brand/skillytics-mark.png` return
  200; `www` returns 301; `/login` returns 302 to the app. The page title is "Skillytics
  — How good can you still become?" and there is no noindex. In the browser the replay
  and the player card draw, with no console errors.
- To roll back: in Workers & Pages → skillytics-site → Deployments, roll back to the
  previous production deployment (`022ae07d`, V6 with the polish pass), or redeploy from
  `feature/website-polish`.

## Update: iPhone fixes, 4 October night

- Deployed `efbb220` (with `cc15e37`): deployment `0adf4dd8`. It came from testing V7 on an
  iPhone:
  - Arrows are drawn, because ↗, ↘ and ✳ showed as emoji.
  - The join section leads with its line in bold.
  - The card shows the player's zones filling in as you scroll, with no track and a
    single 7.
  - Phone scrolling is lighter: no frosted header, hero text blur, blend layers or
    canvas glows on touch screens. The hero background is 1x and capped at 30 fps.
  - The hero's plain line and the note under the join button are gone.
- Live checks: `/`, `/privacy` and both data files return 200. The new markup is
  served with no emoji-prone characters, and there are no console errors.
- Rollback targets: `82ed45cb` (first V7) and `022ae07d` (V6 with the polish pass).

## Update: V8 becomes the homepage, 5 October

- V8 "Find yourself in the game" was promoted to the root page and deployed from
  uncommitted files first: deployments `0c3a95f3`, `ec371d3b` and `8b4c7580` (Cloudflare
  lists their source as `8c30adb`, the last commit before them).
- After the user's review, a round of fixes was deployed as `d0a38fe3`:
  - smoother path lines
  - the next-match moment drawn on the same pitch
  - a dusk band and a textured surface for the card
  Everything was then committed on `feature/website-v8` (`06b0e0e`, `bcde031`) and opened
  as PR #11, stacked on #10. V7 is kept on the shelf as
  `website/versions/v7-your-game-stays/`.
- Live checks:
  - These return 200: `/`, `/privacy`, both data files, `/og-image.png`,
    `/brand/skillytics-mark.png`, `/robots.txt` and `/sitemap.xml`.
  - `www` returns 301, and `/login` returns 302 to the app.
  - The title is unchanged, there is no noindex and there are no console errors.
  - `/versions/` falls back to the homepage, so the shelf is not published.
- Rollback targets:
  - `8b4c7580`: V8 before this round
  - `0adf4dd8`: V7 with the iPhone fixes
  - `82ed45cb`: the first V7
  - `022ae07d`: V6 with the polish pass

## Update: particle football entrance, 5 October

- Pushed `ce1a542` on `feature/website-v8`, then ran `npm run deploy` from
  `website/`. Cloudflare Pages production deployment:
  `https://bc90ccde.skillytics-site.pages.dev` (project `skillytics-site`, production
  branch `main`). The custom domain `https://skillytics.pro/` serves this build.
- The entrance assembles ivory/lime particles into a rotating 32-panel football,
  then fades into the V8 hero. Skip/Escape, reduced-motion and direct-anchor bypasses,
  and an independent fail-open timeout preserve access to the page.
- Validation: 63 website tests passed, the production build succeeded, JS syntax
  and whitespace checks passed, and the focused code review completed with no
  findings. Desktop/phone previews were checked before release.
- Live-domain browser verification confirmed the football formation and hero
  handoff, no console errors, automatic removal of the modal and scroll lock, and
  immediate Skip. The live bundle is `/assets/index-C2GeNWoa.js`, matching the built
  artifact. The consumer app and preserved website versions were not deployed.

## Update: connected copy and shorter card transition, 5 October

- Pushed `4f564a6` on `feature/website-v8`, then ran `npm run deploy` from
  `website/`. Production deployment:
  `https://2878ec6f.skillytics-site.pages.dev` (project `skillytics-site`, branch
  `main`). Verified the updated markup and `/assets/index-DEqOzW3r.js` on
  `https://skillytics.pro/`.
- The hero keeps one voice and connects the past-potential question to still
  playing today. Match copy now explains the visible player dots, movement path,
  suggested run and return pass. The pass-and-run scene remains explicitly
  labelled as an illustrated example.
- Shortened the dusk transition from `clamp(150px, 28vh, 300px)` to
  `clamp(24px, 4vh, 48px)`. At the same 720px browser height, the live gap changed
  from 201.6px to 28.8px. The card's progression and animation timing are preserved.
- Validation: all 63 website tests passed; `npm run build:site` and
  `git diff --check` passed. Checked the match copy and player-example button at
  1440×900 and 390×844, with no phone horizontal overflow. Live-domain inspection
  confirmed the revised hero, all six match headlines, the shorter gap and no
  console errors.
- Rollback target: `bc90ccde` (particle football entrance before this copy pass).

## Update: approved five-part hero and match copy, 6 October

- Pushed `2d725db` on `feature/website-v8`, then ran `npm run deploy` from
  `website/`. Cloudflare Pages production deployment:
  `https://a98a4f4e.skillytics-site.pages.dev` (project `skillytics-site`, production
  branch `main`). Verified the requested copy on `https://skillytics.pro/` and the
  live bundle `/assets/index-CWkBRs12.js`, matching the production build.
- Published the five hero lines reviewed locally, including “So, stop wondering
  about who you could've been” and “Find out how good you can become.” The hero
  readout now has five steps, and the final thought stays accessible with reduced
  motion.
- Published the six supplied match-step headlines and descriptions. Removed both
  bottom captions and their runtime updates/styles. The example-player button is
  retained, and the FAQ still explains the real data and illustrative sequence.
- Validation: all 63 website tests passed; `node --check website/src/find.js`,
  `node --check website/src/modules/story.js`, `npm run build:site` (through the
  deploy script) and `git diff --check` passed. Desktop and phone layouts and the
  example control were checked locally before approval. Live-domain inspection
  confirmed all five hero lines, all six steps, zero caption elements and no
  console errors.
- Rollback target: `2878ec6f` (previous hero and match copy). The consumer app was
  not deployed.

## Update: stadium navigation and football microinteractions, 6 October

- Pushed `bd7cdc4` on `feature/website-v8`, then ran `npm run deploy` from
  `website/`. Production deployment: `https://75cac136.skillytics-site.pages.dev`
  (Cloudflare Pages project `skillytics-site`, production branch `main`). Verified
  `https://skillytics.pro/` serves `/assets/index-CjzynA3J.js` and the approved build.
- The stadium menu opens its gates and unrolls four navigation tickets from the
  actual entrance on desktop and phones. The refined shallow fold, 70ms spacing,
  session-limited invitation pulses, keyboard access and reduced-motion support
  are included. Removed the decorative pitch panel and menu tagline.
- Buttons kick the restored visible 23px football: a brief wind-up, spinning
  flight and one soft bounce, then a fade. Decorative feedback never delays the
  action, stays visible inside dialogs, and cleans up after completion.
- Validation: all 65 website tests passed; JS syntax checks, `git diff --check`
  and the production build passed. Live browser verification confirmed the
  deployed bundle, all four menu links, 23px click feedback, invitation stopping
  after first opening, Escape dismissal and the enquiry dialog. The menu fits
  390×844 with no horizontal overflow; desktop was checked at 1210×853. No
  browser console errors were reported.
- Rollback target: `a98a4f4e` (approved hero and match-copy release). The consumer
  app was not deployed.

## Update: match-day opening and card contour model, 13 October

- Pushed `d214c49` (PR #14) and `de4972e` (PR #15, stacked on #14) on
  `feature/website-card-relief`, then ran `npm run deploy` from `website/` on a clean
  tree at `de4972e`. Production deployment: `https://75ebea7c.skillytics-site.pages.dev`
  (Cloudflare Pages project `skillytics-site`, production branch `main`). Verified
  `https://skillytics.pro/` serves `/assets/index-CBAbBwWN.js`, matching the build.
- The match story opens on an isometric drawing of the pitch on match day: turf, both
  goals, the camera mast at the halfway line and the real pilot-match players, playing
  on their own until the visitor scrolls. Play lights the two cameras and shows what
  each films; Your match raises the camera to overhead, landing exactly on the existing
  match view, so choosing a player and every step after it are unchanged. The FAQ
  names the pitch-and-camera drawing as an illustration.
- The card's picture is a contour model of the same real zones, rising a plate at a
  time from Beginner to Advanced; the top plate is lit and marked "Most time here".
  The shelved V7 page keeps the flat map.
- Validation: all 78 website tests passed and the production build passed (through
  the deploy script). Headless Chrome on the live domain at 1440×900 and 390×844
  showed the opening, the cameras step, the rise, the choose-a-player beat and the card
  at Amateur and Advanced, with no console errors.
- Rollback target: `75cac136` (stadium menu and football interaction release). The
  consumer app was not deployed.

## Update: next-game ending, upright pitch in Chrome and first-visit guidance, 24 October

- Pushed `744b580` (PR #16) and `5a9b3cd` (PR #28, stacked on #16) on
  `feature/website-mobile-first-visit`, then ran `npm run deploy` from `website/` on a clean
  tree at `5a9b3cd`. Production deployment: `https://eeca91c2.skillytics-site.pages.dev`
  (Cloudflare Pages project `skillytics-site`, production branch `main`). Verified
  `https://skillytics.pro/` serves `/assets/index-D8nu7yMF.js`, matching the build.
- Next game (06): the camera comes back down to match day, the cameras film again
  ("Filming · next game") and the pass, the run and the ball back play out with the players
  standing on the pitch.
- Chrome on iPhone: its two toolbars left a phone's match-view box wider than tall, which laid
  the pitch on its side. A phone held upright now always stands it upright, with tighter step
  words below 720px of height. Smoother scrolling: the header's scroll handler runs once per
  frame and only on change, unchanged scene frames are not redrawn, and touch screens get the
  card's blur and glow held still and solid panels over the match.
- First visit on a phone: "Swipe up to begin" on the hero, a six-step bar along the bottom of
  the match story, pulsing rings while nobody is chosen, and a Join button in the header once
  the hero's own button has scrolled away.
- Validation: all 81 website tests passed and the production build passed (through the deploy
  script). Headless Chrome on the live domain at 390×660 (Chrome-like phone height) and
  1440×900 showed the swipe cue, the upright pitch, the step bar, the pulse, the next-game
  ending and the header Join, with no console errors.
- Rollback target: `75ebea7c` (match-day opening and card model release). The consumer app
  was not deployed.

## Update: My Game redesign, 7 October

- Deployed from `feature/my-game-redesign` at `609e104` (PR #12, stacked on #8):
  deployment `55b83ef2`, replacing `d2fa04a0` (built from `794e672`). It also ships
  `ed387b1` (find yourself in another match, and a match list), which had been
  committed on `feature/player-app` but never pushed or deployed, and which the new My
  Game needs.
- `npm run deploy` ran in the user's terminal and the user typed `deploy` at the
  consent prompt. Only 6 files were new (the code); the other 93, the match data and
  re-encoded clips, were already uploaded unchanged.
- The lock check ran seconds after the upload, and the deployment's own address
  answered 404 (not live yet; nothing served). Re-run a few minutes later, all six
  addresses were locked: `app.skillytics.pro` and `skillytics-app.pages.dev` (with
  their data) at the Access sign-in, and `55b83ef2.skillytics-app.pages.dev` (with its
  data) at the app's locked page (403).
- Roll back: Workers & Pages → `skillytics-app` → Deployments → `d2fa04a0` → Rollback.

## Update: the Passport as the skillytics.pro card (app), 25 October

- Deployed `1328904` (PR #30, stacked on #12) from `feature/passport-card` on a clean
  tree. Production deployment `70347dcb` (project `skillytics-app`, branch `main`).
- The Passport is now the website's card filled with the player's own match: a level
  (Beginner, Amateur at 10, Rising at 50, Advanced at 100) and its colours from matches
  on camera only, their zones as a contour model that grows with every match, their
  number or initial, their signature line, and counts from their record (matches,
  moments kept, sessions). The Blue/Night/Paper picker is gone. Save or send draws the
  same design. Space Grotesk and DM Mono are bundled for the card's type.
- `npm run deploy` ran in the user's terminal and the user typed `deploy` at the
  consent prompt. 17 files were new (the code and fonts); the other 93, the match data
  and re-encoded clips, were already uploaded.
- The lock check passed first time: `app.skillytics.pro` and `skillytics-app.pages.dev`
  (with their data) at the Access sign-in, and `70347dcb.skillytics-app.pages.dev` (with
  its data) at the app's locked page.
- Validation before the deploy: 301 app tests, `tsc` and the production build passed;
  the card, its back and the saved image were checked at 390×844 at 1, 12, 60 and 120
  matches (the later levels via the dev-only preview, absent from the build).
- Roll back: Workers & Pages → `skillytics-app` → Deployments → `55b83ef2` → Rollback.

## Update: where you played and the match-day plan on the 3D pitch (app), 25 October

- Deployed `7bf1b24` (PR #31, stacked on #30) from `feature/app-3d-pitch` on a clean
  tree. Production deployment `79786346` (project `skillytics-app`, branch `main`).
- My Game's "Where you played" is the player's zones as a contour model (every plate of
  the match, rising when it comes into view), with the far / middle / near bands and
  their percentages on the pitch and "Cameras this side" along the near edge.
- The match-day plan (Today's match-day card, Train's Match day card, the mission sheet)
  is drawn on the 3D pitch: the cameras switching on, the strip the edge is about lit on
  the ground, the player at their average position and a dashed run into the strip.
  The saved mission card image is still the flat diagram.
- `npm run deploy` ran in the user's terminal and the user typed `deploy` at the consent
  prompt. 6 files were new; the other 104 were already uploaded.
- The lock check passed first time: `app.skillytics.pro` and `skillytics-app.pages.dev`
  (with their data) at the Access sign-in, and `79786346.skillytics-app.pages.dev` (with
  its data) at the app's locked page.
- Validation before the deploy: 305 app tests, `tsc` and the production build passed; My
  Game, Train, Today's match-day card, the mission sheet and the Passport were checked
  at 390×844 with no console errors.
- Roll back: Workers & Pages → `skillytics-app` → Deployments → `70347dcb` → Rollback.

## Update: the saved mission card on the 3D pitch (app), 25 October

- Deployed `85709b4` (PR #32, stacked on #31) from `feature/mission-card-3d` on a clean
  tree. Production deployment `5188431e` (project `skillytics-app`, branch `main`).
- "Save mission card" now draws the same match-day plan as the app on the 3D pitch,
  finished (cameras on, strip lit, run drawn), with a steeper camera to fill the tall
  card and the player drawn larger than life. The plan's lines scale with the picture.
- `npm run deploy` ran in the user's terminal and the user typed `deploy` at the consent
  prompt. 5 files were new; the other 105 were already uploaded.
- The lock check passed first time: `app.skillytics.pro` and `skillytics-app.pages.dev`
  (with their data) at the Access sign-in, and `5188431e.skillytics-app.pages.dev` (with
  its data) at the app's locked page.
- Validation before the deploy: 305 app tests and the production build passed; the
  saved card was generated through the sheet in headless Chrome with no console errors.
- Roll back: Workers & Pages → `skillytics-app` → Deployments → `79786346` → Rollback.
