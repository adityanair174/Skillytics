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
