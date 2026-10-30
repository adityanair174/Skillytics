#!/usr/bin/env bash
# Checks from outside, without signing in, that the deployed player app shows nothing: every
# address has to answer with the Cloudflare Access sign-in or the app's locked page (403).
# app.skillytics.pro is always checked; pass the project's pages.dev addresses too.
#
#   npm run check:lock -- https://skillytics-app.pages.dev
set -uo pipefail

open=0

probe() {
  local url=$1 answer
  answer=$(curl -s -o /dev/null --max-time 15 -w '%{http_code} %{redirect_url}' "$url")
  case $answer in
    "403 "*) echo "  locked     $url (the app's locked page)" ;;
    30[1237]\ https://*.cloudflareaccess.com/*) echo "  locked     $url (Cloudflare Access sign-in)" ;;
    "000 "*) echo "  no answer  $url (not set up yet, or still propagating)" ;;
    *) echo "  OPEN       $url answered \"$answer\" without a sign-in"; open=1 ;;
  esac
}

echo "checking the lock without signing in ..."
for origin in https://app.skillytics.pro "$@"; do
  probe "${origin%/}/"
  probe "${origin%/}/data/game4/match.json"
done

if (( open )); then
  cat >&2 << EOF

Something answered without a sign-in. Close it now: add that address to the Access
application (Zero Trust > Access > Applications), or take the app down entirely with
  npx wrangler pages project delete skillytics-app
then see docs/launch/skillytics-pro.md.
EOF
  exit 1
fi
