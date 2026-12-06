#!/bin/zsh
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v vercel >/dev/null && [[ -s "$HOME/.nvm/nvm.sh" ]]; then
  source "$HOME/.nvm/nvm.sh"
fi
command -v vercel >/dev/null || { print -u2 'Для публикации нужен Vercel CLI.'; exit 1; }
../'Открыть урок.command' --no-open
bridge=local.sam.public-demo.bridge
tunnel=local.sam.public-demo.tunnel
runtime="$PWD/.runtime"
mkdir -p "$runtime"
start_service() {
  local label=$1 logfile=$2
  shift 2
  if /bin/launchctl print "gui/$UID/$label" >/dev/null 2>&1; then
    /bin/launchctl kickstart "gui/$UID/$label"
  else
    /bin/launchctl submit -l "$label" -o "$logfile" -e "$logfile" -- "$@"
  fi
}
start_service "$bridge" "$runtime/bridge.log" "${PWD:h}/.venv311/bin/python" "$PWD/bridge.py"
cloudflared=$(command -v cloudflared || print -r -- "$runtime/cloudflared")
[[ -x "$cloudflared" ]] || { print -u2 'Для подключения установи cloudflared.'; exit 1; }
start_service "$tunnel" "$runtime/tunnel.log" "$cloudflared" tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8877
logfile=$(/bin/launchctl print "gui/$UID/$tunnel" | sed -n 's/^[[:space:]]*stderr path = //p')
for attempt in {1..40}; do
  url=$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$logfile" 2>/dev/null | tail -1)
  if [[ -n "$url" ]] && curl -fsS --max-time 3 "$url/health" 2>/dev/null | grep -q '"online": true'; then
    python3 publish.py "$url"
    exit 0
  fi
  sleep 2
done
print -u2 'Не удалось соединиться с Mac. Попробуй ещё раз, когда интернет будет доступен.'
exit 1
