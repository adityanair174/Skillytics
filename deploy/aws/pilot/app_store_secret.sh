#!/usr/bin/env bash
# Saves the R2 token the cloud finish uses to publish finished matches into the player app, as one
# encrypted SSM parameter (/skillytics/app-store; docs/launch/skillytics-pro.md, "Matches without a
# deploy"). It asks for the three values Cloudflare shows once after "Create Account API token" (the
# endpoint first, and it says straight away if that looks wrong): the secret isn't echoed, and none of
# them lands in your shell history or on a command line. It checks the token can write to the bucket
# before saving. Run it again to replace the token.
#
#   bash deploy/aws/pilot/app_store_secret.sh
#
# DRY_RUN=1 checks the values' shape and prints what it would save, with the secret hidden.
set -euo pipefail
source "$(dirname "$0")/env.sh"
NAME=/skillytics/app-store
APP_BUCKET=skillytics-app-matches

read -r -p "S3 endpoint (https://<account id>.r2.cloudflarestorage.com): " endpoint
# Take the endpoint in any form the dashboard shows it: the bucket's own S3 API address (with
# /skillytics-app-matches on the end), a trailing slash, spaces or upper case. Never a bare 32-character
# value: the account ID and the Access Key ID look alike, and taking one for the other is easy.
endpoint=$(printf '%s' "$endpoint" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')
if [[ $endpoint =~ ^[0-9a-f]{32}$ ]]; then
  echo "That's a bare 32-character code, which is easy to mix up with the Access Key ID." >&2
  echo "Paste the whole endpoint: https://<account id>.r2.cloudflarestorage.com. Nothing was saved." >&2
  exit 1
fi
[[ $endpoint == https://* ]] || endpoint="https://$endpoint"
endpoint=${endpoint%%\?*}
host=${endpoint#https://}
host=${host%%/*}
endpoint="https://$host"
if [[ ! $host =~ ^[0-9a-f]{32}\.([a-z]+\.)?r2\.cloudflarestorage\.com$ ]]; then
  echo "That doesn't look like an R2 endpoint (${#host} characters before any path)." >&2
  echo "It should be https://<32-character account id>.r2.cloudflarestorage.com, as shown after the token is" >&2
  echo "created, or on the bucket's Settings page under S3 API. Nothing was saved." >&2
  exit 1
fi
echo "Endpoint: $endpoint"
read -r -p "Access Key ID: " key_id
read -r -s -p "Secret Access Key (hidden as you paste): " secret
echo
key_id=$(printf '%s' "$key_id" | tr -d '[:space:]')
secret=$(printf '%s' "$secret" | tr -d '[:space:]')
if [[ ! $key_id =~ ^[A-Za-z0-9]+$ || ! $secret =~ ^[A-Za-z0-9]+$ ]]; then
  echo "Both keys are letters and digits only: check for a missing, extra or cut-off character." >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
chmod 700 "$tmp"
# printf is a shell builtin, so the values never show in the process list.
printf '{"endpoint_url": "%s", "bucket": "%s", "access_key_id": "%s", "secret_access_key": "%s"}' \
  "$endpoint" "$APP_BUCKET" "$key_id" "$secret" >"$tmp/value.json"

if [[ ${DRY_RUN:-} == 1 ]]; then
  echo "Would save to $NAME in $AWS_REGION:"
  sed "s/\"secret_access_key\": \"[A-Za-z0-9]*\"/\"secret_access_key\": \"<hidden, ${#secret} characters>\"/" "$tmp/value.json"
  echo
  exit 0
fi

# Check the token against the bucket with its own throwaway credentials file and an empty config,
# so nothing from your usual AWS profile gets mixed in.
printf '[r2]\naws_access_key_id = %s\naws_secret_access_key = %s\n' "$key_id" "$secret" >"$tmp/credentials"
: >"$tmp/config"
printf 'ok\n' >"$tmp/probe"
probe="_skillytics_token_check_$(date +%s)"
r2() {
  env -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY -u AWS_SESSION_TOKEN \
    AWS_SHARED_CREDENTIALS_FILE="$tmp/credentials" AWS_CONFIG_FILE="$tmp/config" AWS_PROFILE=r2 \
    AWS_REGION=auto AWS_DEFAULT_REGION=auto \
    AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required \
    aws s3api "$@" --endpoint-url "$endpoint" >/dev/null
}
echo "Checking the token can write to $APP_BUCKET..."
if ! r2 put-object --bucket "$APP_BUCKET" --key "$probe" --body "$tmp/probe"; then
  echo "Cloudflare refused that token for $APP_BUCKET. Check it is an Account API token with Object Read & Write" >&2
  echo "on this bucket, and that each value was copied whole. Nothing was saved." >&2
  exit 1
fi
r2 delete-object --bucket "$APP_BUCKET" --key "$probe" || echo "(couldn't remove the check file $probe; it's harmless)"

# file:// keeps the value off the command line too.
aws ssm put-parameter --region "$AWS_REGION" --type SecureString --name "$NAME" --value "file://$tmp/value.json" --overwrite >/dev/null
echo "Saved (name, type, version, when):"
aws ssm get-parameter --region "$AWS_REGION" --name "$NAME" --query 'Parameter.[Name,Type,Version,LastModifiedDate]' --output text
echo "The finish can read it once 1_setup.sh has updated the stack."
