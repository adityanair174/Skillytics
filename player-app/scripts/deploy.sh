#!/usr/bin/env bash
# Build the player app and put it on Cloudflare Pages at app.skillytics.pro.
#
# public/data/ (frames, crops and footage of real players) is gitignored, so the app deploys
# from this machine rather than from git. Nothing uploaded is readable without signing in:
# Cloudflare Access fronts the addresses and functions/_middleware.ts refuses any request
# without its token. One-time setup: docs/launch/skillytics-pro.md.
#
#   npm run deploy             build, fit Pages' limits, confirm, upload, check the lock
#   npm run deploy -- --yes    the same without the confirmation
set -euo pipefail
cd "$(dirname "$0")/.."

project=skillytics-app
limit=$((25 * 1024 * 1024))   # Cloudflare Pages takes files up to 25 MiB
target=$((23 * 1024 * 1024))  # replay clips over that are re-encoded to about this size

die() { echo "deploy: $*" >&2; exit 1; }
bytes() { wc -c < "$1" | tr -d ' '; }
frames() { ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$1"; }

grep -Eq '^ACCESS_TEAM_DOMAIN *= *"[^"]+"' wrangler.toml && grep -Eq '^ACCESS_AUD *= *"[^"]+"' wrangler.toml ||
  die "fill in ACCESS_TEAM_DOMAIN and ACCESS_AUD in wrangler.toml first (docs/launch/skillytics-pro.md, step 5); without them every page is locked"
[[ -f public/data/game4/match.json ]] || die "public/data/ has no match in it; run npm run export:game4 and npm run export:replay first"

npm run build

# The replay clips can be over the limit. Re-encode their copies in dist/ (public/ stays as
# exported) at the bitrate that fits, keeping export_replay.py's other settings and every
# frame: the app plays the footage on the match clock.
fit_clip() {
  local clip=$1 work fps gop seconds rate x264
  work=$(mktemp -d)
  fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$clip")
  gop=$(awk -F/ '{ printf "%d", $1 / $2 / 2 }' <<< "$fps")
  seconds=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$clip")
  rate=$(awk -v bytes="$target" -v s="$seconds" 'BEGIN { printf "%d", bytes * 8 / s }')
  x264=(-c:v libx264 -preset medium -b:v "$rate" -g "$gop" -keyint_min "$gop" -sc_threshold 0 -pix_fmt yuv420p -an -passlogfile "$work/pass")
  # -nostdin: inside the file loop below, stdin is the file list, which ffmpeg would read as keystrokes.
  ffmpeg -nostdin -y -loglevel error -i "$clip" "${x264[@]}" -pass 1 -f null /dev/null
  ffmpeg -nostdin -y -loglevel error -i "$clip" "${x264[@]}" -pass 2 -movflags +faststart "$work/fit.mp4"
  [[ $(frames "$work/fit.mp4") == $(frames "$clip") ]] || die "${clip#dist/}: re-encoding changed the number of frames"
  (( $(bytes "$work/fit.mp4") <= limit )) || die "${clip#dist/}: still over 25 MiB after re-encoding"
  mv "$work/fit.mp4" "$clip"
  rm -rf "$work"
}

while IFS= read -r -d '' file; do
  size=$(bytes "$file")
  (( size > limit )) || continue
  case $file in
    *.mp4)
      command -v ffmpeg > /dev/null || die "ffmpeg is needed to fit ${file#dist/} under 25 MiB"
      echo "fitting ${file#dist/} ($((size / 1048576)) MiB) under 25 MiB ..."
      fit_clip "$file"
      ;;
    *) die "${file#dist/} is $((size / 1048576)) MiB; Cloudflare Pages takes files up to 25 MiB" ;;
  esac
done < <(find dist -type f -print0)

count=$(find dist -type f | wc -l | tr -d ' ')
(( count <= 20000 )) || die "dist/ has $count files; Cloudflare Pages takes up to 20,000"

if [[ ${1:-} != --yes ]]; then
  cat << EOF

This uploads the app with frames, crops and footage of real players ($(du -sh dist | cut -f1 | tr -d ' ')).
Only people on the Access list can open it, but they will see everyone in these games,
so the venue, the players and their guardians need to have agreed.
EOF
  read -r -p 'Type "deploy" to upload: ' answer || true
  [[ ${answer:-} == deploy ]] || die "stopped; nothing was uploaded"
fi

record=$(mktemp)
WRANGLER_OUTPUT_FILE_PATH=$record npx wrangler pages deploy dist --project-name "$project" --branch main --commit-dirty=true
# https://<id>.<project subdomain>.pages.dev; the subdomain differs from the name if that was taken.
deployment=$(sed -n -E 's/.*"type":"pages-deploy-detailed".*"url":"([^"]+)".*/\1/p' "$record" | head -n 1)
rm -f "$record"
[[ -n $deployment ]] || die "uploaded, but wrangler didn't say where; check the lock with npm run check:lock -- <the pages.dev address>"
bash scripts/check_lock.sh "$deployment" "https://${deployment#https://*.}"
