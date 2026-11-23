"""Score a frozen set of human questions with the free-talk recognizer and its browser send policy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def words(text):
    return ["okay" if word == "ok" else word
            for word in re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.casefold().replace("’", "'"))]


def word_errors(reference, observed):
    row = list(range(len(observed) + 1))
    for index, expected in enumerate(reference, 1):
        following = [index]
        for position, word in enumerate(observed, 1):
            following.append(min(following[-1] + 1, row[position] + 1,
                                 row[position - 1] + (word != expected)))
        row = following
    return row[-1]


def wav_for(entry, cache, download, learner_root=None):
    if learner_root is not None:
        speaker = int(entry["speaker"])
        utterance = int(entry["audio_id"])
        path = learner_root / "WAVE" / f"SPEAKER{speaker:04d}" / f"{utterance:09d}.WAV"
        data = path.read_bytes()
        if sha256(data).hexdigest() != entry["wav_sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        return data
    audio_id = int(entry["audio_id"])
    source = cache / f"{audio_id}.mp3"
    if not source.is_file():
        if not download:
            raise SystemExit(f"Original audio missing: {source}. Use --download to fetch the licensed source.")
        urls = [f"https://tatoeba.org/en/audio/download/{audio_id}",
                f"https://audio.tatoeba.org/sentences/eng/{int(entry['sentence_id'])}.mp3"]
        errors = []
        for url in urls:
            try:
                with urlopen(url, timeout=30) as response:
                    original = response.read()
            except OSError as exc:
                errors.append(str(exc))
                continue
            # A sentence can have multiple readers. The mirror is usable only
            # when it serves the same bytes as the selected reader's recording.
            if sha256(original).hexdigest() == entry["mp3_sha256"]:
                with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                    tmp.write(original)
                Path(tmp.name).replace(source)
                break
            errors.append(f"Unexpected source checksum at {url}")
        else:
            raise ValueError(f"Could not fetch the selected reading {audio_id}: {', '.join(errors)}")
    elif sha256(source.read_bytes()).hexdigest() != entry["mp3_sha256"]:
        raise ValueError(f"Source checksum mismatch: {source}")
    # Always render from the verified original. Re-encoding a different reading
    # under the same file name would make a paired comparison meaningless.
    with TemporaryDirectory() as scratch:
        target = Path(scratch) / "reading.wav"
        subprocess.run(["mpg123", "-q", "-m", "-r", "16000", "--no-gapless",
                        "-w", str(target), str(source)], check=True)
        return target.read_bytes()


def send_actions(runtime, hypotheses):
    script = """
const {readFileSync} = require('node:fs');
const {talkAction} = require(process.argv[1]);
const proposals = JSON.parse(readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(proposals.map(p => talkAction('pause', p, false))));
"""
    result = subprocess.run(["node", "-e", script, str(runtime / "static/voice-turn.js")],
                            input=json.dumps(hypotheses), text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def summarize(rows):
    errors = sum(r["word_errors"] for r in rows)
    word_count = sum(r["reference_words"] for r in rows)
    return {"recordings": len(rows), "exact": sum(r["exact"] for r in rows),
            "correct_without_confirmation": sum(r["exact"] and r["action"] == "send" for r in rows),
            "wrong_without_confirmation": sum(not r["exact"] and r["action"] == "send" for r in rows),
            "read_back": sum(r["action"] == "confirm" for r in rows),
            "open_clarification": sum(r["action"] == "clarify" for r in rows),
            "repeat": sum(r["action"] == "repeat" for r in rows),
            "word_errors": errors, "reference_words": word_count,
            "wer": round(errors / word_count, 4) if word_count else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=ROOT, help="Project checkout to score")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/free_speech_holdout.json")
    parser.add_argument("--section", choices=("recordings", "statement_controls", "learner_questions",
                                              "short_personal_questions"), default="recordings",
                        help="Select volunteers, statements, SpeechOcean learners, or short personal questions")
    parser.add_argument("--reserve", action="store_true", help="Score the additional selection frozen for the final build")
    parser.add_argument("--audio-dir", type=Path, help="Local cache of public Tatoeba audio")
    parser.add_argument("--speechocean-root", type=Path, help="Extracted official speechocean762 corpus for learner questions")
    parser.add_argument("--download", action="store_true", help="Download verified original MP3s missing in the cache")
    parser.add_argument("--output", type=Path, help="Save metrics and one first-pass hypothesis per recording")
    parser.add_argument("--question-index", type=Path,
                        help="Use the same question index to label both sides of a paired comparison")
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    sys.path.insert(0, str(runtime))
    import conversation
    import talk_recognition

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.reserve and args.section == "short_personal_questions":
        parser.error("The short-personal series already uses fresh prompts. Select it without --reserve.")
    entries = (manifest["reserve"] if args.reserve else manifest)[args.section]
    if args.section == "learner_questions":
        if args.speechocean_root is None:
            parser.error("Provide --speechocean-root for the learner question series.")
    elif args.audio_dir is None:
        parser.error("Provide --audio-dir for the Tatoeba series.")
    else:
        args.audio_dir.mkdir(exist_ok=True, parents=True)
    examples = conversation.speech_examples({})
    catalog = {tuple(words(s)) for s in talk_recognition.voice_phrases(examples, ())}
    index_path = args.question_index or runtime / "models/question_index.npz"
    if args.question_index is not None and not index_path.is_file():
        parser.error(f"Missing question index: {index_path}")
    indexed_questions = set()
    if index_path.exists():
        import numpy as np
        with np.load(index_path, allow_pickle=False) as data:
            indexed_questions = {tuple(words(s)) for s in data["texts"].tobytes().decode().splitlines()}
    hypotheses, recognition_seconds = [], []
    for entry in entries:
        wav = wav_for(entry, args.audio_dir, args.download,
                      args.speechocean_root if args.section == "learner_questions" else None)
        start = perf_counter()
        hypotheses.append(talk_recognition.recognize(wav, examples, (), awaiting=""))
        recognition_seconds.append(round(perf_counter() - start, 3))
    actions = send_actions(runtime, hypotheses)
    rows = []
    for entry, heard, action, duration in zip(entries, hypotheses, actions, recognition_seconds, strict=True):
        reference = words(entry["reference"])
        observed = words(heard.get("text", ""))
        dialogue = conversation.turn(heard["text"]) if reference == observed else None
        rows.append({"audio_id": entry["audio_id"], "speaker": entry["speaker"], "reference": entry["reference"],
                     "transcript": heard.get("text", ""), "action": action, "exact": reference == observed,
                     "confidence": heard.get("confidence"), "engine_requested_confirmation": bool(heard.get("confirm")),
                     "recognition_source": heard.get("source"), "recognition_seconds": duration,
                     "dialogue_understood": dialogue["understood"] if dialogue else None,
                     "dialogue_answer": dialogue["text"] if dialogue else None,
                     "baseline_catalog": entry["baseline_catalog"], "current_catalog": tuple(reference) in catalog,
                     "indexed_question": tuple(reference) in indexed_questions,
                     "in_baseline_text_sources": entry["in_baseline_text_sources"],
                     "word_errors": word_errors(reference, observed), "reference_words": len(reference)})
    result = {"all": summarize(rows),
              "outside_baseline_catalog": summarize([r for r in rows if not r["baseline_catalog"]]),
              "outside_current_catalog": summarize([r for r in rows if not r["current_catalog"]]),
              "outside_catalog_and_index": summarize([r for r in rows if not r["current_catalog"] and not r["indexed_question"]]),
              "outside_baseline_text_sources": summarize([r for r in rows if r["in_baseline_text_sources"] is False]),
              "speakers": {speaker: summarize([r for r in rows if r["speaker"] == speaker])
                           for speaker in sorted({r["speaker"] for r in rows})}}
    print(json.dumps(result, indent=2))
    if args.output:
        result["recordings"] = rows
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
