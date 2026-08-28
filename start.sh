#!/bin/bash
# Bring up ChuChu: the server (models stay warm) and the tunnel on its fixed domain.
#
#   ./start.sh          run in the foreground, Ctrl-C stops both
#   ./start.sh --quiet  no log tail
#
# Two couplings that will bite if they drift apart:
#   * DOMAIN is reserved to the ngrok account whose authtoken is in
#     ~/Library/Application Support/ngrok/ngrok.yml — currently thrivikram52@gmail.com.
#     Re-authing the CLI for another account breaks the tunnel with ERR_NGROK_320.
#   * ACCESS_TOKEN must be set or the auth gate silently turns OFF and the server
#     is wide open to anyone who finds the URL.
set -euo pipefail
cd "$(dirname "$0")"

DOMAIN=overdrawn-province-emu.ngrok-free.dev
TOKEN=$(cat .jugnu-token)

cleanup() { echo; echo "stopping…"; kill ${SERVER_PID:-} ${NGROK_PID:-} 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo "starting server (loads whisper + llm + tts, ~1 min)…"
ACCESS_TOKEN="$TOKEN" .venv/bin/python -m server.main > /tmp/jugnuweb.log 2>&1 &
SERVER_PID=$!

until curl -s -m 2 -o /dev/null "localhost:8080/?k=$TOKEN"; do
  kill -0 $SERVER_PID 2>/dev/null || { echo "server died — see /tmp/jugnuweb.log"; exit 1; }
  sleep 3
done
echo "server ready"

ngrok http 8080 --url="$DOMAIN" --log stdout > /tmp/ngrok.log 2>&1 &
NGROK_PID=$!
sleep 8

# Prove it from the outside, not just locally: a tunnel that started is not the
# same as a tunnel that works. Retried, because a previous agent holding the
# reserved domain takes a few seconds to let go — restart too quickly and the
# domain answers 404 from ngrok itself while the new agent waits its turn.
for attempt in 1 2 3; do
  code=$(curl -s -m 12 -o /dev/null -w '%{http_code}' \
         -H 'ngrok-skip-browser-warning: 1' "https://$DOMAIN/?k=$TOKEN")
  [ "$code" = "200" ] && break
  echo "tunnel not serving yet (HTTP $code), retrying…"
  sleep 8
done
if [ "$code" != "200" ]; then
  echo "tunnel not serving (HTTP $code) — see /tmp/ngrok.log"; exit 1
fi

cat <<EOF

  ChuChu is up.

  Phone:  https://$DOMAIN/?k=$TOKEN
  Mac:    http://localhost:8080/?k=$TOKEN

  Ctrl-C to stop.
EOF

[ "${1:-}" = "--quiet" ] || tail -f /tmp/jugnuweb.log | grep --line-buffered -viE "GET |Progress|it/s"
wait
