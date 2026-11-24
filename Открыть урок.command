#!/bin/zsh
set -eu
cd -- "${0:A:h}"
url='http://127.0.0.1:8765/'
if [[ -x .venv311/bin/python ]] && .venv311/bin/python -c 'import importlib.util; raise SystemExit(importlib.util.find_spec("f5_tts") is None)' ; then
  python=.venv311/bin/python
elif [[ -x .venv/bin/python ]]; then
  python=.venv/bin/python
else
  python=python3
fi
if "$python" -c 'from urllib.request import urlopen; import json; d=json.load(urlopen("http://127.0.0.1:8765/api/status",timeout=1)); assert "teacherLines" in d and "learnerLines" in d' 2>/dev/null; then
  open "$url"
else
  exec "$python" server.py --open
fi
