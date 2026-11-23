"""Score recorded questions with the offline recognizer and the browser's actual send policy."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def words(text):
    return re.findall(r"[а-яa-z0-9]+", text.casefold().replace("ё", "е"))


def question_core(text):
    """Remove only address words; preserve subjects, negation, quantities and objects."""
    tokens = words(text)
    while len(tokens) > 1 and tokens[0] in {"слушай", "слушайте", "скажи", "скажите", "подскажи",
                                            "подскажите", "пожалуйста", "а"}:
        tokens = tokens[1:]
    return tokens


def word_errors(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        previous, row = row, [i]
        for j, hyp in enumerate(hypothesis, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (ref != hyp)))
    return row[-1]


def score(cases, directory, recognizer, client):
    outputs, timings = [], []
    for case in cases:
        wav = (directory / (case["id"] + ".wav")).read_bytes()
        if sha256(wav).hexdigest() != case["sha256_pcm_file"]:
            raise ValueError(f"Audio has changed for {case['id']}")
        started = time.perf_counter()
        outputs.append(recognizer(wav))
        timings.append(round(1000 * (time.perf_counter() - started), 1))
    # A proposed transcript can still be read back for confirmation by the UI.
    js = ("const policy=require(process.argv[1]); const fs=require('node:fs');"
          "console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map("
          "x=>policy.talkAction('pause',x,false))));")
    decisions = subprocess.run(["node", "-e", js, str(client.resolve())],
                               input=json.dumps(outputs), text=True, capture_output=True, check=True)
    rows, groups = [], {}
    for case, output, ms, action in zip(cases, outputs, timings, json.loads(decisions.stdout), strict=True):
        reference = words(case["reference"])
        hypothesis = words(output.get("text", ""))
        row = {"id":case["id"], "action":action, "hypothesis":output.get("text", ""),
               "confidence":output.get("confidence"), "reason":output.get("reason"), "decode_ms":ms}
        group = groups.setdefault(case["group"], Counter())
        group["segments"] += 1
        group[action] += 1
        if reference:
            row["errors"] = word_errors(reference, hypothesis)
            row["exact"] = reference == hypothesis
            group["words"] += len(reference)
            group["word_errors"] += row["errors"]
            group["direct_exact"] += row["exact"] and action == "send"
            group["direct_inexact"] += not row["exact"] and action == "send"
            row["same_question_after_removing_openers"] = (
                question_core(case["reference"]) == question_core(output.get("text", "")))
            group["direct_same_question"] += row["same_question_after_removing_openers"] and action == "send"
        rows.append(row)
    for g in groups.values():
        if g["words"]:
            g["wer"] = round(g["word_errors"] / g["words"], 4)
    return {"groups":groups, "results":rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Case list or evaluation report with a 'cases' array")
    parser.add_argument("wav_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recognizer", type=Path, default=ROOT / "russian_voice.py")
    parser.add_argument("--model", type=Path, help="Optional bundled baseline model override")
    parser.add_argument("--client", type=Path, default=ROOT / "static" / "voice-turn.js")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sam-ru-eval-") as storage:
        os.environ["VOICE_DATA_DIR"] = storage
        spec = importlib.util.spec_from_file_location("audited_recognizer", args.recognizer)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        if args.model:
            module.MODEL = args.model
        manifest = json.loads(args.manifest.read_text())
        cases = manifest["cases"] if isinstance(manifest, dict) else manifest
        data = score(cases, args.wav_directory, module.recognize, args.client)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(data["groups"], ensure_ascii=False))


if __name__ == "__main__":
    main()
