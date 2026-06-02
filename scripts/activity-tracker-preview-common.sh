#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$HOME/Dev/Skillytics/apps/activity-tracker"
DIST_DIR="$APP_DIR/dist"
PORT="8088"
URL_FILE="/tmp/activity-tracker-preview-url.txt"
HTTP_LOG="/tmp/activity-tracker-http.log"
NODE_VERSION="20.19.4"

load_node_env() {
  if [ -s "$HOME/.nvm/nvm.sh" ]; then
    # shellcheck source=/dev/null
    . "$HOME/.nvm/nvm.sh"
    if nvm ls "$NODE_VERSION" >/dev/null 2>&1; then
      nvm use "$NODE_VERSION" >/dev/null 2>&1 || true
    fi
  fi
}

cd_app() {
  cd "$APP_DIR"
}

ensure_dependencies() {
  cd_app
  if [ ! -d node_modules ]; then
    echo "Installing dependencies..."
    npm install
    return
  fi

  if [ ! -f node_modules/.package-lock.json ] || [ package-lock.json -nt node_modules/.package-lock.json ]; then
    echo "Installing dependencies..."
    npm install
    return
  fi

  if ! npm ls --depth=0 >/dev/null 2>&1; then
    echo "Installing dependencies..."
    npm install
  fi
}

build_web() {
  cd_app
  npm run build:web
}

server_pids() {
  lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true
}

server_running() {
  [ -n "$(server_pids)" ]
}

stop_server() {
  local pids
  pids="$(server_pids)"
  if [ -n "$pids" ]; then
    echo "$pids" | xargs -r kill
    sleep 1
    pids="$(server_pids)"
    if [ -n "$pids" ]; then
      echo "$pids" | xargs -r kill -9
    fi
    echo "Stopped server on :$PORT"
  else
    echo "No server on :$PORT"
  fi
}

ensure_server() {
  if server_running; then
    echo "Server ready on :$PORT"
    return
  fi

  if [ ! -d "$DIST_DIR" ]; then
    echo "Missing dist/. Run build first." >&2
    return 1
  fi

  (
    cd "$DIST_DIR"
    nohup python3 -m http.server "$PORT" >"$HTTP_LOG" 2>&1 &
    echo $! > /tmp/activity-tracker-http.pid
  )

  sleep 1
  if server_running; then
    echo "Started server on :$PORT"
  else
    echo "Failed to start server on :$PORT" >&2
    return 1
  fi
}

tunnel_pids() {
  ps -eo pid=,args= | awk '/localtunnel|(^|[[:space:]])lt([[:space:]]|$)/ && /--port[ =]8088/ {print $1}'
}

tunnel_running() {
  [ -n "$(tunnel_pids)" ]
}

stop_tunnel() {
  local pids
  pids="$(tunnel_pids)"
  if [ -n "$pids" ]; then
    echo "$pids" | xargs -r kill
    sleep 1
    pids="$(tunnel_pids)"
    if [ -n "$pids" ]; then
      echo "$pids" | xargs -r kill -9
    fi
    echo "Stopped localtunnel on :$PORT"
  else
    echo "No localtunnel on :$PORT"
  fi
}

last_url() {
  if [ -f "$URL_FILE" ]; then
    tr -d '\r' < "$URL_FILE"
  fi
}

print_status() {
  local spids tpids url
  spids="$(server_pids | paste -sd, -)"
  tpids="$(tunnel_pids | paste -sd, -)"
  url="$(last_url || true)"

  if [ -n "$spids" ]; then
    echo "server: up (pid: $spids, http://localhost:$PORT)"
  else
    echo "server: down"
  fi

  if [ -n "$tpids" ]; then
    echo "tunnel: up (pid: $tpids)"
  else
    echo "tunnel: down"
  fi

  if [ -n "$url" ]; then
    echo "url: $url"
  else
    echo "url: unavailable"
  fi
}

run_localtunnel_foreground() {
  local cmd=(npx --yes localtunnel --port "$PORT")
  echo "Starting localtunnel on :$PORT"

  set -o pipefail
  "${cmd[@]}" 2>&1 | while IFS= read -r line; do
    printf '%s\n' "$line"
    local found
    found="$(printf '%s\n' "$line" | grep -Eo 'https://[[:alnum:].-]+\.loca\.lt' || true)"
    if [ -n "$found" ]; then
      printf '%s\n' "$found" > "$URL_FILE"
      echo "PUBLIC URL: $found"
    fi
  done
}
