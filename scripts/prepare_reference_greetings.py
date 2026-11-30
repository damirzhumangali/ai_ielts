"""Render fixed openings and IELTS prompts in the selected local F5 reference voice."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import local_voice_clone
import native_lines
import ielts_practice
import coach_banter
import server


def main():
    # Ask the UI's splitter for the exact requests made when the microphone starts.
    # Read all openings before initializing the inference libraries.
    lines = [server.start_coach(language, coach_style=style)["voiceText"]
             for language in ("en", "ru") for style in ("standard", "edgy")]
    # Keep the emphatic endings in their own reference voice so a cold model
    # cannot interrupt the comic timing. Keep personalized replies out of this pack.
    angry_lines = []
    for language, pitches in zip(("ru", "en"), coach_banter._BUSINESS_PITCHES):
        for pitch in pitches:
            setup, twist, ending = [native_lines.coach_wording(line) if language == "en" else line for line in pitch]
            lines.extend((setup, twist))
            if local_voice_clone.ANGRY_REFERENCE.is_file():
                angry_lines.append(ending)
    with native_lines.IELTS_CREDITS.open(encoding="utf-8") as source:
        lines.extend(row["text"] for row in csv.DictReader(source, delimiter="\t"))
    for topic in ielts_practice.CARDS:
        for language in ("en", "ru"):
            _, _, questions = ielts_practice._card({"topic": topic}, language)
            lines.extend(native_lines.coach_wording(q) if language == "en" else q for q in questions)
    lines.extend(native_lines.coach_wording(q) for q in ielts_practice._ELABORATE.values())
    cues = [(line, "neutral") for line in lines] + [(line, "angry") for line in angry_lines]
    if local_voice_clone.ANGRY_REFERENCE.is_file():
        cues.extend((line, tone) for tone, line in coach_banter.SOPRANOS_READING)
    split = subprocess.run(
        ["node", "-e", "const v=require('./static/voice-turn.js');"
         "process.stdout.write(JSON.stringify(JSON.parse(require('fs').readFileSync(0,'utf8'))"
         ".flatMap(([line,tone])=>v.referenceVoiceParts(line,tone).map(part=>[part,tone]))));"],
        input=json.dumps(cues), cwd=ROOT, text=True, capture_output=True, check=True)
    parts = dict.fromkeys(map(tuple, json.loads(split.stdout)))
    local_voice_clone.GREETINGS.mkdir(parents=True, exist_ok=True)
    for part, tone in parts:
        path = local_voice_clone.greeting_path(part, tone)
        if path.is_file():
            continue
        audio = local_voice_clone._render(part, steps=12, tone=tone)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(audio)
        temp.replace(path)
        print(f"{part} ({len(audio)} bytes)", flush=True)
        # Consecutive questions use different tensor shapes. Return unused
        # Metal buffers between offline renders on shared-memory Macs.
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
