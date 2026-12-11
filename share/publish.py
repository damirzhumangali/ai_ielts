"""Publish the public assets and point the allowlisted routes at a running demo tunnel."""
from pathlib import Path
import json
import re
import subprocess
import shutil
import sys

root = Path(__file__).resolve().parent / "public"
if len(sys.argv) != 2 or not re.fullmatch(r"https://[a-z0-9]+(?:-[a-z0-9]+)*\.trycloudflare\.com", sys.argv[1]):
    raise SystemExit("Usage: publish.py https://NAME.trycloudflare.com")
# Publish the same client the local lesson server serves.
source = root.parents[1] / "static"
assets = root / "static"
assets.mkdir(exist_ok=True)
for asset in source.iterdir():
    if asset.suffix in (".css", ".js", ".wav"):
        shutil.copyfile(asset, assets / asset.name)
page = (source / "lesson.html").read_text().replace('<html lang="ru">', '<html lang="ru" data-guest>')
page = page.replace('href="/voice-credits"', 'href="/voice-credits.txt"')
samples = """<details><summary>Примеры голоса</summary>
  <p>Русский</p><audio controls preload="none" src="/audio/ru.wav" aria-label="Русский голос Сэма"></audio>
  <p>English</p><audio controls preload="none" src="/audio/en.wav" aria-label="English voice sample"></audio>
</details>"""
page = page.replace('<details id="sam-profile-panel">', samples + '<details id="sam-profile-panel">')
(root / "index.html").write_text(page)
base = source.parent
credits = [base / "notices/tatoeba-teacher.txt", base / "data/ielts_teacher_recordings.tsv", base / "models/ru_teacher_voice.tsv"]
(root / "voice-credits.txt").write_bytes(b"\n".join(p.read_bytes() for p in credits if p.is_file()))
endpoints = {
    "chat": "chat", "voice": "voice", "listen": "listen", "health": "health",
    "english/native-upgrade": "native-upgrade",
    "coach": "room", "coach/stream": "chat/stream", "coach/voice": "voice", "coach/listen": "listen",
    "coach/listen/language": "language", "coach/voice/prepare": "voice/prepare", "coach/listen/prepare": "prepare",
    "coach/pronunciation/drill": "pronunciation/drill",
}
for action in ("open", "turn", "dispute", "progress"):
    endpoints["lesson/" + action] = "lesson/" + action
routes = [{"source": f"/api/{route}", "destination": f"{sys.argv[1]}/{target}"}
          for route, target in endpoints.items()]
(root / "vercel.json").write_text(json.dumps({
    "framework": None, "rewrites": routes,
    "headers": [{"source": "/(.*)", "headers": [
        {"key": "X-Content-Type-Options", "value": "nosniff"},
        {"key": "Referrer-Policy", "value": "no-referrer"},
        {"key": "Permissions-Policy", "value": "microphone=(self), camera=(), geolocation=()"}
    ]}]
}, indent=2) + "\n")
if __name__ == "__main__" and not (root / ".vercel/project.json").is_file():
    raise SystemExit("Link the public folder to the demo Vercel project first.")
subprocess.run(["vercel", "--prod", "--yes"], cwd=root, check=True)
