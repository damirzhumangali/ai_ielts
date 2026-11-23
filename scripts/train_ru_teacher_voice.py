"""Align a single Tatoeba speaker's training takes and fit a Russian diphone voice.

Pass WAV directories produced by scripts/prepare_ru_training_audio.py. The spelling
and sound sequence constrain a forced Viterbi path through the project's acoustic
network. All rendering is local and uses contiguous fragments of this speaker.
"""
import argparse
import csv
from pathlib import Path
import re
import sys
import tempfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ru_teacher_voice
import ru_word_acoustic as acoustic
import starter
import starter_tts


def align(audio, words):
    observed, _ = acoustic.observations(audio)
    frames = acoustic.emissions(observed, acoustic._model())
    graph = acoustic.trellis([{w: k + 1} for k, w in enumerate(words)] + [{}], {len(words)})
    score, transcript, nodes = acoustic.search(frames, graph, backtrace=True, return_nodes=True, word_cost=0.)
    if transcript != words or score < -1e7:
        return []
    symbols = ["pau"] * len(graph.labels)
    for i in graph.beginnings:
        rich = ru_teacher_voice.word_phones(graph.word_at[i])
        if [x[0] for x in rich] != [acoustic.LABELS[j] for j in graph.labels[i:i + len(rich)]]:
            raise ValueError("Alignment and synthesis phoneme alphabets disagree")
        symbols[i:i + len(rich)] = [s + str(flag) for s, flag in rich]
    boundaries = np.r_[0, np.flatnonzero(nodes[1:] != nodes[:-1]) + 1, len(nodes)]
    result = []
    for a, b in zip(boundaries, boundaries[1:]):
        end = min(len(audio), max(0, (b * 160) - 80)) if b < len(nodes) else len(audio)
        if not result or end > result[-1][0]:
            result.append((end, symbols[nodes[a]]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ru_teacher_voice.MODEL)
    args = parser.parse_args()
    sources = {}
    available = {p.name: p for directory in args.directories for p in directory.glob("*.wav")}
    for manifest in sorted((ROOT / "data").glob("ru_training_audio*.tsv")):
        with manifest.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["speaker"] == "Inego" and row["split"] == "train" and row["path"] in available:
                    sources[row["audio_id"]] = row
    if not sources:
        parser.error("No attributed training WAVs for Inego were found in the directories")
    credited = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work / "lab").mkdir()
        (work / "wav").mkdir()
        for audio_id, row in sorted(sources.items(), key=lambda item: int(item[0])):
            words = re.findall(r"[а-яё]+", row["text"].lower())
            if not words or re.search(r"[a-z\d]", row["text"], re.I):
                continue
            raw = starter.read_wav(available[row["path"]].read_bytes(), max_seconds=45)
            audio = starter.prepare_mic(raw)
            if audio is None:
                continue
            segments = align(audio, words)
            if len(segments) < 4:
                continue
            name = "arctic_" + audio_id.zfill(8)
            (work / "lab" / (name + ".lab")).write_text(
                "".join(f"{end / 16000:.7f} 0 {symbol}\n" for end, symbol in segments))
            with wave.open(str(work / "wav" / (name + ".wav")), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                out.writeframes(np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
            credited.append(row)
        bank, files, bounds = starter_tts._read_corpus(work, holdout=False)
        ctx = bank["ctx"]
        bank["detail"] = np.asarray([[int(s[-1]) if s[-1].isdigit() else 0 for s in pair]
                                     for pair in ctx[:,3:5]], dtype="u1")
        bank["ctx"] = np.char.rstrip(ctx, "012")
        starter_tts._save_bank(args.output, bank, files, bounds, np.arange(len(ctx)))
    cols = ("audio_id", "sentence_id", "speaker", "text_author")
    with args.output.with_suffix(".tsv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, cols, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(credited)
    print(f"Russian teacher voice: {len(credited)} utterances, {len(ctx)} diphones")


if __name__ == "__main__":
    main()
