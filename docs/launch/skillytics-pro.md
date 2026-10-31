# Launching skillytics.pro

Two sites, both on Cloudflare (free plans):

| Address | What | Built from | Who can open it |
|---|---|---|---|
| `skillytics.pro` | The public website | `website/` | Everyone |
| `app.skillytics.pro` | The player app (PR #7) | `player-app/` | Only the email addresses on your list |

**How a player gets in:** skillytics.pro → **Log in** (or `skillytics.pro/login`) →
app.skillytics.pro → Cloudflare asks for their email → a 6-digit code arrives →
they're in. Only listed addresses get a code. There's no password and no sign-up
form: you add someone's email and that's their sign-up. A sign-in lasts as long as
the session duration you set (a month is a good start).

> **Before you invite anyone:** the app contains frames, crops and footage of real
> (youth) players, and everyone on the list sees everyone in those games. Get venue,
> player and guardian consent first. The list limits who sees it; it doesn't replace
> consent.

## One-time setup (about an hour)

### 1. Move the domain's DNS to Cloudflare

skillytics.pro's DNS is at GoDaddy today (nameservers `ns23/ns24.domaincontrol.com`),
pointing at Framer.

1. Create a Cloudflare account, **Add a domain** → `skillytics.pro` → Free plan.
2. Cloudflare copies the existing DNS records. **Delete Framer's**: the `A` records for
   `skillytics.pro` (31.43.160.6, 31.43.161.6) and any `www` record pointing to Framer.
   **Keep** any `MX` and `TXT` records: they're email.
3. In GoDaddy: My Products → skillytics.pro → DNS → **Nameservers** → Change →
   *I'll use my own nameservers* → enter the two Cloudflare gave you. Minutes to a few
   hours to take effect.
4. Optional but recommended: Cloudflare **Email Routing** → forward
   `hello@skillytics.pro` to your inbox, so the domain has a working contact address.

### 2. Let your Mac deploy

```bash
cd website
npx wrangler login
```

### 3. Public website

```bash
cd website
npx wrangler pages project create skillytics-site --production-branch main
npm run deploy
```

Then in the dashboard: **Workers & Pages** → skillytics-site → **Custom domains** →
add `skillytics.pro` and `www.skillytics.pro`. Send www to the bare domain with
**Rules → Redirect Rules** → template *Redirect from WWW to root*.

`npm run deploy` publishes the homepage (V6) only; the `versions/` design shelf stays
local. Its early-access form prepares an email draft to `nairaditya281994@gmail.com`.
Visitors must send that email themselves; the site explains this before submission.

### 4. The app's project

```bash
cd player-app
npx wrangler pages project create skillytics-app --production-branch main
```

Note the `*.pages.dev` address it prints. It's `skillytics-app.pages.dev` unless that
name was taken, in which case use the one it gives you everywhere below. Then
**Custom domains** → add `app.skillytics.pro`. Nothing is uploaded yet.

### 5. The lock: Cloudflare Access

1. Open **Zero Trust**, pick a team name (for example `skillytics`, giving
   `https://skillytics.cloudflareaccess.com`), choose the Free plan (up to 50 users).
2. **Integrations → Identity providers** (older dashboards: **Settings →
   Authentication → Login methods**): add *One-time PIN* if it isn't listed, and
   select it on the application below. The sign-in page should offer the email code:
   if it only says "Cloudflare", players would need a Cloudflare account.
3. **Access → Applications → Add an application → Self-hosted**:
   - Name: *Skillytics app*; session duration: 1 month.
   - Public hostnames: `app.skillytics.pro`, `skillytics-app.pages.dev` and
     `*.skillytics-app.pages.dev` (the last covers each deployment's own address).
   - Login methods: turn off *Accept all available identity providers*, tick only
     **One-time PIN**, and turn on **Instant Auth**, so players land straight on the
     email box instead of a choice of providers.
   - Branding: see *The sign-in page* below.
4. Policy: **Allow**, *Include* → **Emails** → the people you're inviting (start with
   your own). Never use *Everyone*: with one-time PINs that would let anyone with an
   email address in.
5. Copy the application's **Application Audience (AUD) Tag**, then fill both values
   into `player-app/wrangler.toml` and commit:

   ```toml
   ACCESS_TEAM_DOMAIN = "https://skillytics.cloudflareaccess.com"
   ACCESS_AUD = "<the 64-character AUD tag>"
   ```

If the dashboard won't take the pages.dev hostnames in that application, use the
project's own switch instead: Workers & Pages → skillytics-app → Settings → **Enable
access policy**, then follow Cloudflare's *Enable Access on your pages.dev domain*
steps (linked below) and give it the same email policy. With two applications, put
both AUD tags in `ACCESS_AUD`, separated by a comma.

#### The sign-in page

**Reusable components → Custom pages → Access login page → Manage** (older
dashboards: Settings → Custom pages). It applies to every Access application, and
the preview updates as you type.

| Field | Value |
|---|---|
| Organization name | Skillytics |
| Logo | `https://skillytics.pro/brand/skillytics-mark.png` (served by the website) |
| Header text | Sign in to see your matches |
| Footer text | Invited pilot players only · skillytics.pro/privacy |
| Background colour | `#080b09` (the site's ink) |

The code itself comes from `noreply@notify.cloudflare.com` and can't be branded. Tell
players to check spam the first time. Each code works once, for 10 minutes, and asking
again cancels the previous one. The page always says a code was sent, even to an
address that isn't invited, so it never reveals who's on the list.

### 6. Deploy the app

```bash
cd player-app
npm run export:game4 && npm run export:replay   # only if public/data/ is empty
npm run deploy
```

It builds, shrinks any replay clip that's over Cloudflare's 25 MiB file limit,
asks you to type `deploy` to confirm the consent question, uploads, then checks from
outside that nothing opens without signing in. If that check ever says **OPEN**, it
prints how to close it.

### 7. Try it

1. In a private window: skillytics.pro → **Log in** → your email → code → the app.
2. Try an address that isn't on the list: no code arrives.
3. Open `https://skillytics-app.pages.dev`: you should get the sign-in or the locked page.

### 8. Turn Framer off

Once skillytics.pro shows the new site, cancel the Framer plan.

## Day to day

| To | Do |
|---|---|
| Invite a player | Zero Trust → Access → Applications → Skillytics player app → Policies → *Skillytics invited players* → add their email |
| Remove a player | Delete their email from the policy, then revoke their session under Zero Trust → Users |
| Update the website | `cd website && npm run deploy` |
| Update the app | `cd player-app && npm run deploy` (always from your Mac: `public/data/` isn't in git) |
| Check the lock | `cd player-app && npm run check:lock -- https://skillytics-app.pages.dev` |
| Use players' tags | see [Player tags](#player-tags): `player_tags seeds`, then `refinish` or a local finish, then export and deploy |

## Player tags

After "Yes, that's me", players tap themselves in a few moments of the match, one per
stretch of it (`src/components/TagMoments.tsx`). The answers stay on the phone and go to
`/api/tags/<match>` (`edge/tags.ts`), which keeps one file per player per match in an R2
bucket: the camera, frame and box of each tap, under a salted hash of the player's email.
No photo, name or email is stored. The pipeline turns a match's files into identity seeds
and runs the match's finish again, so each tagged player's numbers are theirs.

Until the bucket and the salt exist, `/api/tags` answers 503 and the answers wait on the
phone; the app sends them again on the next visit.

**One-time setup**

1. `cd player-app && npx wrangler r2 bucket create skillytics-player-tags`
2. Uncomment the `[[r2_buckets]]` block in `player-app/wrangler.toml`.
3. `openssl rand -hex 32`, then `npx wrangler pages secret put TAGS_SALT --project-name skillytics-app`
   with that value. Keep it: the same email has to give the same player id in every match.
4. `npm run deploy`.
5. To read the tags from your Mac: R2 → Manage API tokens → a token with Object Read on this
   bucket, saved as a profile `r2` in `~/.aws/credentials`.

**Once per match**, when tagging closes (say 48 hours after the match, or once half the
roster has tagged). `<match>` is the app's match id (its `public/data/<match>/` folder).

```bash
python -m product_pipeline.player_tags seeds \
  --tags s3://skillytics-player-tags/tags/<match>/ \
  --endpoint-url https://<account-id>.r2.cloudflarestorage.com --profile r2 \
  --duration-s <match seconds> --out seeds.json
```

It prints who tagged, boxes two players both tagged (dropped from both) and players with
few tags or tags within one half. Then either send the live match's finish job again with
the seeds (prints the job; `--send` uploads the seeds and sends it, CPU only, outputs next to
the first finish's under `<job id>_tags_<stamp>`):

```bash
python -m product_pipeline.player_tags refinish --match s3://<data bucket>/matches/<ground>/<match id> --seeds seeds.json
```

or run the finish on your Mac: `run_game ... --reuse-detections-from <bundle> --identity-seeds seeds.json`.
Then export the app bundle from the new outputs and deploy. A run renumbers everyone: tagged
players follow their tags to their new key, and anyone who didn't tag finds themselves again.

## How the lock works

- **Cloudflare Access** stands in front of every app address: no code, no page.
- **`player-app/functions/_middleware.ts`** runs before every file is served, including
  the data. It checks the signed token Access attaches (`edge/access.ts`) and answers
  anything without a valid one with a locked page (403). It fails closed: until
  `ACCESS_TEAM_DOMAIN` and `ACCESS_AUD` are filled in, everything is locked. It also
  keeps the app out of search engines.
- **Video byte ranges** (`edge/ranges.ts`): Cloudflare Pages answers range requests with
  the whole file, and Safari won't play a video without real ranges, so the middleware
  cuts them. It reads the footage in 1 MiB blocks (24 reads for a 24 MB clip rather than
  thousands of small chunks) to stay well inside the free plan's 10 ms CPU limit per
  request.
- The middleware is a Pages Function: 100,000 requests a day on the free plan, and each
  file counts. That's plenty for a pilot. Keeping Access on the pages.dev hostnames too
  means those addresses never rely on the function alone.

## Limits and gotchas

- **25 MiB per file.** The replay clips can be bigger. `npm run deploy` re-encodes the
  copies in `dist/` to fit (`public/` is untouched), keeping every frame and the
  keyframe spacing, and checks the frame count matches.
- **20,000 files per deployment.** The app has about 160.
- **wrangler warns about `public/_redirects`** ("infinite loop … ignored"). That's
  expected: Pages serves `index.html` for unknown paths by itself.
- **A session can expire while the app is open.** Reloading signs the player in again.
- **"We couldn't load your match" after signing in** means the upload had no
  `public/data/`. A fresh checkout or worktree starts without it: export it, or copy it
  from the checkout that has it, and deploy with `npm run deploy`, which refuses to
  upload without it.
- **The lock check can run before the new deployment is live.** Straight after an
  upload its own address (`<id>.skillytics-app.pages.dev`) may answer 404, which the
  check reports as OPEN although nothing was served. Run
  `npm run check:lock -- https://<id>.skillytics-app.pages.dev https://skillytics-app.pages.dev`
  a minute later: it should answer with the app's locked page (403).

## References

- [Cloudflare Pages limits](https://developers.cloudflare.com/pages/platform/limits/)
- [Validating Access tokens](https://developers.cloudflare.com/cloudflare-one/identity/authorization-cookie/validating-json/)
- [Enable Access on your pages.dev domain](https://developers.cloudflare.com/pages/platform/known-issues/#enable-access-on-your-pagesdev-domain)
- [Pages serving behaviour (range requests, SPA)](https://developers.cloudflare.com/pages/configuration/serving-pages/)
- [Pages configuration in wrangler.toml](https://developers.cloudflare.com/pages/functions/wrangler-configuration/)
