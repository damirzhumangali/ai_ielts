"""Fetch the university's IELTS samples for local research and replay them in Chrome."""
import argparse
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urljoin
from urllib.request import urlopen

from evaluate_ielts_first_pass import ROOT, pcm_hash


class AnswerText(HTMLParser):
    def __init__(self, page, audio):
        super().__init__()
        self.page = page
        self.audio = audio
        self.speaker = None
        self.in_label = False
        self.fragments = []
        self.answer = None

    def handle_starttag(self, tag, attrs):
        if tag == "b":
            self.in_label = True
        if tag == "source" and self.speaker == "S":
            if urljoin(self.page, dict(attrs).get("src", "")) == self.audio:
                self.answer = " ".join("".join(self.fragments).strip().removeprefix(":").split())

    def handle_endtag(self, tag):
        if tag == "b":
            self.in_label = False
        if tag == "audio":
            self.speaker = None

    def handle_data(self, data):
        if self.in_label and data.strip() in {"S", "E"}:
            self.speaker = data.strip()
            self.fragments = []
        elif self.speaker == "S":
            self.fragments.append(data)


def prepare(row, directory):
    with urlopen(row["transcript_url"], timeout=45) as response:
        page = response.read().decode("utf-8-sig")
    parser = AnswerText(row["transcript_url"], row["audio_url"])
    parser.feed(page)
    if not parser.answer or sha256(parser.answer.encode()).hexdigest() != row["reference_sha256"]:
        raise ValueError(f"Published transcript changed for {row['key']}")
    target = directory / (row["key"] + ".wav")
    if not target.exists() or pcm_hash(target) != row["pcm_sha256"]:
        with TemporaryDirectory(dir=directory) as temporary:
            mp3 = Path(temporary) / "source.mp3"
            with urlopen(row["audio_url"], timeout=60) as response:
                mp3.write_bytes(response.read())
            if sha256(mp3.read_bytes()).hexdigest() != row["source_mp3_sha256"]:
                raise ValueError(f"Published audio changed for {row['key']}")
            try:
                from imageio_ffmpeg import get_ffmpeg_exe
                ffmpeg = get_ffmpeg_exe()
            except ImportError:
                ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("Install the project's audio tools or FFmpeg")
            wav = Path(temporary) / "answer.wav"
            subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(mp3), "-ac", "1",
                            "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
            if pcm_hash(wav) != row["pcm_sha256"]:
                raise ValueError(f"Decoded audio changed for {row['key']}")
            wav.replace(target)
    return dict(row, reference=parser.answer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "data/ielts_learner_answers_chrome.json")
    parser.add_argument("--url", default="http://127.0.0.1:8765/#ielts")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    args.audio_dir.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.report.read_text())["recordings"]
    with TemporaryDirectory() as temporary:
        private_report = Path(temporary) / "verified-references.json"
        private_report.write_text(json.dumps({"recordings": [prepare(row, args.audio_dir) for row in rows]}))
        subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_ielts_first_pass.py"),
                        str(args.audio_dir), str(args.results_dir), "--report", str(private_report),
                        "--url", args.url, "--jobs", str(args.jobs)], check=True)


if __name__ == "__main__":
    main()
