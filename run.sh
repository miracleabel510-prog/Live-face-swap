#!/usr/bin/env bash
# Live Face Swap: serves the app on this computer and opens it in your browser.
# Usage: ./run.sh            (uses port 8765)
#        ./run.sh 8800       (pick another port)
cd "$(dirname "$0")" || exit 1
PORT="${1:-8765}"
URL="http://localhost:$PORT/"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is needed. Install it with: sudo apt install python3"; exit 1
fi

python3 -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null' EXIT INT TERM
sleep 1
if ! kill -0 "$SERVER" 2>/dev/null; then
  echo "Port $PORT is busy. Try another one, e.g. ./run.sh 8800"; exit 1
fi

echo "Live Face Swap is running at $URL"
echo "Leave this window open. Press Ctrl+C to stop."

for b in firefox firefox-esr chromium chromium-browser google-chrome xdg-open; do
  if command -v "$b" >/dev/null 2>&1; then
    if [ "$(id -u)" = "0" ] && [[ "$b" == chrom* || "$b" == google-chrome ]]; then
      "$b" --no-sandbox "$URL" >/dev/null 2>&1 &
    else
      "$b" "$URL" >/dev/null 2>&1 &
    fi
    break
  fi
done

wait "$SERVER"
