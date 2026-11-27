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
| Use players' tags | see [Player tags](#player-tags): `player_tags seeds`, then `refinish` (the re-run publishes itself) or a local finish and `product-app-publish` |
| Show a new match | Nothing, once [Matches without a deploy](#matches-without-a-deploy) is set up: the finish publishes it. Send its players `https://app.skillytics.pro/?match=<match>` |
| Take a match out | `product-app-publish unpublish --store ssm:/skillytics/app-store --match <match>` |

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
A re-run in the cloud puts the match in the app again by itself (next section); after a run on your
Mac, publish it with `product-app-publish publish --outputs ...`. A run renumbers everyone: tagged
players follow their tags to their new key, and anyone who didn't tag finds themselves again.

## Progress across devices

A player's progress (who they are in their matches, their card's details and goal, their week,
sessions and practice log, Read the game, the moments they kept, what they've watched) is kept
with their sign-in, so a new phone, or Safari after it clears a site's storage, picks up where
they left off. The app merges this device's copy with `/api/progress` before it first draws and
sends changes a moment after they happen (`src/data/sync.ts`); `edge/progress.ts` keeps one file
per player, `progress/<player id>.json`, in the **player-tags bucket** (the same salted hash of
the email as the tags, no email stored). Unlike the tag files it holds what the player typed: the
name on their card and their practice notes.

No setup beyond the tags': the bucket and `TAGS_SALT` already serve it. Without them
`/api/progress` answers 503 and everything stays on the phone, as before. On You, "Forget this
device" clears the phone and signs it out of Access (`/cdn-cgi/access/logout`), since the next
visit would otherwise bring the progress back; "Delete my saved progress" removes the file too.
Two phones that both change something between visits are merged: things that only grow (days
read, sessions, the log, what's been watched) are combined, things a player changes (their card,
the moments they kept, their plan, who they are) take the newer phone's version.

## Matches without a deploy

When a match's finish succeeds in the cloud, the finish builds the match's bundle and writes it
to an R2 bucket the app reads (`product_pipeline/app_publish.py`). The app's list
(`/api/matches`, `edge/store.ts`) shows it straight away, after the matches the app ships
with, and a player who opens the app without having found themselves starts in the newest one. Share
`https://app.skillytics.pro/?match=<match>` to send a match's players to their own match.
`<match>` is the app's match id: the ground and the Pi's match id in lowercase, e.g.
`prokick-2026-11-15-19-02-11-a1b2c3`, the same id the tag store files their taps under.

- **Only with consent.** A ground publishes only when its registry entry says so, with who agreed
  and when (`product_pipeline/calibration/grounds/<ground>.yaml`):

  ```yaml
  app:
    publish: true
    consent: "Pro Kick management + players' guardians, forms signed 2026-11-08"
  ```

  Then publish the ground again (`product-ground-ingest publish-ground ...`, or `1_setup.sh` step 4).
  Without it, the finish skips publishing and its `job_status.json` says why.
- **What is published:** the same statuses as the report. Withheld stays withheld, directional stays
  directional; the cloud never assumes anything. The bundle is the one `export_match_bundle.py`
  makes, plus the app footage the slices encoded.
- **Where:** `matches/<match>/runs/<run>/` (a new run never writes over an earlier one) and, written
  last, `catalog/<match>.json`, which puts the match in the list.
- **If it fails**, the finish still succeeds (its outputs are in S3), and `job_status.json` →
  `detail.app` has the error. Publish again from S3 on any machine with the data bucket's access:

  ```bash
  product-app-publish publish --store ssm:/skillytics/app-store --from-s3 s3://<data bucket>/matches/<ground>/<match id>
  ```

- **Taking a match out** (consent withdrawn, a bad run): `product-app-publish unpublish --store
  ssm:/skillytics/app-store --match <match>` removes it from the list; add `--delete-files` to
  delete its files too. `product-app-publish list --store ...` shows what is published.

**One-time setup** (about 15 minutes; then no deploy per match)

1. `cd player-app && npx wrangler r2 bucket create skillytics-app-matches`
2. Uncomment the `MATCHES` `[[r2_buckets]]` block in `player-app/wrangler.toml`, then `npm run deploy`
   (type `deploy`) once.
3. R2 → Manage API tokens → Create: **Object Read & Write**, applied to `skillytics-app-matches`
   only. Note the Access Key ID, the Secret Access Key and the S3 endpoint
   (`https://<account-id>.r2.cloudflarestorage.com`).
4. Put them in AWS, in the pipeline's region, as one SecureString (the finish reads it; it never
   travels in a job):

   ```bash
   aws ssm put-parameter --region ap-south-1 --type SecureString --name /skillytics/app-store \
     --value '{"endpoint_url": "https://<account-id>.r2.cloudflarestorage.com", "bucket": "skillytics-app-matches", "access_key_id": "<id>", "secret_access_key": "<secret>"}'
   ```

5. `deploy/aws/pilot/1_setup.sh`: the stack update lets the machines read that one parameter
   (`ssm:GetParameter`, `AppStoreParameter`), and step 3 uploads the code with the publish step.
6. Record consent in the ground's registry entry (above) and publish the ground.

**Try it on your Mac** without R2: publish a run into a folder and run the app on it.

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.app_publish publish \
  --store dir:player-app/.store --outputs <run outputs> --footage <outputs>/replay \
  --left-video <left.mp4> --right-video <right.mp4> --ground <ground> --match <Pi match id> --venue "Pro Kick"
cd player-app && npm run dev   # serves /api/matches and /store/ from player-app/.store
```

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
