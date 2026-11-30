#!/bin/zsh
set -eu
cd -- "${0:A:h}"
url='http://127.0.0.1:8765/'
label=local.sam.ielts.lesson.8765
log="${TMPDIR:-/tmp}/sam-ielts-8765.log"
if [[ -x .venv/bin/python ]]; then
  python=.venv/bin/python
elif [[ -x .venv311/bin/python ]]; then
  python=.venv311/bin/python
else
  python=$(command -v python3)
fi

ready() {
  "$python" -c '
import json, sys
from urllib.request import ProxyHandler, build_opener
with build_opener(ProxyHandler({})).open(sys.argv[1], timeout=1) as response:
    data = json.load(response)
    sys.exit(0 if "teacherLines" in data and "learnerLines" in data else 1)
' "${url}api/status" 2>/dev/null
}

# Reuse the user's Ollama service when it is already running. Otherwise
# start a loopback-only instance that survives closing the lesson Terminal.
ollama_bin=$(command -v ollama || true)
if [[ -z $ollama_bin && -x /opt/homebrew/bin/ollama ]]; then
  ollama_bin=/opt/homebrew/bin/ollama
fi
if [[ -n $ollama_bin ]] && ! /usr/bin/curl --noproxy '*' -fsS --max-time 1 \
    http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  ollama_label=local.sam.ielts.ollama
  ollama_log="${TMPDIR:-/tmp}/sam-ielts-ollama.log"
  if /bin/launchctl print "gui/$UID/$ollama_label" >/dev/null 2>&1; then
    /bin/launchctl kickstart "gui/$UID/$ollama_label" || true
  else
    /bin/launchctl submit -l "$ollama_label" -o "$ollama_log" -e "$ollama_log" -- \
      /usr/bin/env OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 "$ollama_bin" serve || true
  fi
fi

if ! ready; then
  # A submitted job belongs to this login session and outlives the Terminal window.
  if ! /bin/launchctl print "gui/$UID/$label" >/dev/null 2>&1 &&
     ! /usr/sbin/lsof -nP -iTCP:8765 -sTCP:LISTEN -t >/dev/null; then
    /bin/launchctl submit -l "$label" -o "$log" -e "$log" -- \
      /usr/bin/env -C "$PWD" "PATH=$PATH" "${python:a}" "$PWD/server.py" ||
      /bin/launchctl print "gui/$UID/$label" >/dev/null
  fi

  for attempt in {1..40}; do
    ready && break
    sleep 0.25
  done
  if ! ready; then
    print -u2 "Сэм не ответил на порту 8765. Журнал запуска: $log"
    exit 1
  fi
fi

if [[ ${1:-} != --no-open ]]; then
  open "${url}#ielts"
fi
