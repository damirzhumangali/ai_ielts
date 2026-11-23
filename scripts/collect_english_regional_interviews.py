"""Prepare speaker-disjoint CORAAL interview observations on the same scale as Sam's training data."""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import english_spelling
import starter

BASE = "https://lingtools.uoregon.edu/coraal/explorer/files/"
PARTS = ("ATL", "DTA", "PRV", "VLD", "LES")


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def fetch(url, byte_limit):
    req = Request(
        url,
        headers={
            "Range": f"bytes=0-{byte_limit - 1}",
            "User-Agent": "Sam local IELTS research",
        },
    )
    for attempt in range(3):
        try:
            with urlopen(req, timeout=25) as response:
                return response.read(byte_limit)
        except OSError:
            if attempt == 2:
                raise


def prepare(job):
    record, role, args, blocked = job
    speaker = record.rsplit("_", 1)[0]
    doc = fetch(BASE + "TXTs/" + record + ".txt", 750000)
    lines = list(
        csv.DictReader(
            io.StringIO(doc.decode("utf-8-sig", errors="replace")), delimiter="\t"
        )
    )
    data = fetch(BASE + "MP3s/" + record + ".mp3", args.audio_mib * 1024 * 1024)
    decode = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-t",
            str(args.seconds),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=True,
    )
    pcm = np.frombuffer(decode.stdout, dtype="<i2")
    with np.load(args.scale) as scale:
        low, step = scale["low"], scale["step"]
    foreign = sorted(
        (float(r["StTime"]), float(r["EnTime"]))
        for r in lines
        if r["Spkr"] != speaker and not r["Content"].lstrip().startswith("(")
    )
    sections = []
    complete_previous_line = False
    gap_limit, span_limit, word_target = (1.3, 18, 52) if args.developed else (.32, 11, 16)
    for r in lines:
        t, u = float(r["StTime"]), float(r["EnTime"])
        if r["Spkr"] != speaker or t < args.after_seconds or u * 16000 > len(pcm) or u - t < 0.2:
            complete_previous_line = False
            continue
        s = r["Content"].strip()
        if (
            not s
            or re.search(r"[/\[\]{}()<>0-9]", s)
            or any(a < u - 0.05 and b > t + 0.05 for a, b in foreign)
        ):
            complete_previous_line = False
            continue
        txt = english_spelling.normalize(s)
        if not txt:
            complete_previous_line = False
            continue
        if (
            sections
            and (complete_previous_line or not args.developed)
            and 0.0 <= t - sections[-1][1] <= gap_limit
            and u - sections[-1][0] < span_limit
            and len(sections[-1][2].split()) < word_target
        ):
            sections[-1] = (sections[-1][0], u, sections[-1][2] + " " + txt)
        else:
            sections.append((t, u, txt))
        complete_previous_line = True
    chosen = []
    packed = []
    offset = 0
    taken = set()
    for t, u, txt in sections:
        n = len(txt.split())
        min_words, max_words, max_seconds = (12, 70, 18) if args.developed else (3, 50, 14)
        if not (min_words <= n <= max_words and 0.8 <= u - t <= max_seconds and 1.1 <= n / (u - t) <= 5.8):
            continue
        if sha(txt) in blocked or txt in taken:
            continue
        take = pcm[int(t * 16000) : int(u * 16000) + 1]
        sound = starter.prepare_mic(np.pad(take.astype("f") / 32768.0, (800, 800)))
        if sound is None:
            continue
        obs = english_spelling.observations(sound)
        packed.append(np.clip(np.rint((obs - low) / step), 0, 255).astype("uint8"))
        chosen.append(
            {
                "key": f"regional-{record}-{round(t * 1000)}",
                "group": "regional",
                "speaker": speaker,
                "split": role,
                "text": txt,
                "source": record,
                "begin": t,
                "end": u,
                "segment_pcm_sha256": sha(take.tobytes()),
                "path": str(args.out / (record + ".q8.npy")),
                "offset": offset,
                "length": len(obs),
            }
        )
        offset += len(obs)
        taken.add(txt)
    if chosen:
        temporary = args.out / (record + ".partial.npy")
        np.save(temporary, np.concatenate(packed))
        temporary.replace(args.out / (record + ".q8.npy"))
    return chosen, {
        "record": record,
        "speaker": speaker,
        "split": role,
        "count": len(chosen),
        "transcript_sha256": sha(doc),
        "prefix_mp3_sha256": sha(data),
        "prefix_bytes": len(data),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--scale", type=Path, default=ROOT / "corpus/ami-conversations/scale.npz"
    )
    ap.add_argument("--exclude", type=Path, nargs="*", default=[])
    ap.add_argument("--developed", action="store_true", help="Keep continuous longer turns of at least twelve words")
    ap.add_argument("--after-seconds", type=float, default=0, help="Earliest time in the source interview")
    ap.add_argument("--audio-mib", type=int, default=10, choices=range(1, 65), metavar="1..64")
    ap.add_argument("--seconds", type=int, default=880)
    ap.add_argument("--per-city", type=int, default=6)
    ap.add_argument(
        "--resume", action="store_true", help="Recover any incomplete sources"
    )
    ap.add_argument(
        "--only", nargs="+", help="Prepare specified speakers from the fixed selection"
    )
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    blocked = {h for p in args.exclude for h in p.read_text().split()}
    ids = sorted(
        set(
            re.findall(r"([A-Z]{3}_se\d_ag\d_[mf]_\d\d_1)\.txt", args.index.read_text())
        )
    )
    jobs = []
    for city in PARTS:
        records = sorted(
            (s for s in ids if s.startswith(city + "_")),
            key=lambda x: sha("sam-interview-v6-split/" + x),
        )
        for i, name in enumerate(records[: args.per_city]):
            jobs.append((name, "dev" if i == 0 else "train", args, blocked))
    jobs.sort(key=lambda j: sha("sam-interview-v6-order/" + j[0]))
    (args.out / "protocol.json").write_text(
        json.dumps([(j[0], j[1]) for j in jobs], indent=2)
    )
    appending = args.resume or bool(args.only)
    if appending:
        prior = args.out / "sources.jsonl"
        done = (
            {json.loads(line)["record"] for line in prior.read_text().splitlines()}
            if prior.is_file()
            else set()
        )
        for role in ("train", "dev"):
            manifest = args.out / (role + ".jsonl")
            if manifest.is_file():
                clean = manifest.with_suffix(".partial")
                with manifest.open() as src, clean.open("w") as out:
                    for line in src:
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if row["source"] in done:
                            out.write(line)
                clean.replace(manifest)
        jobs = [
            job
            for job in jobs
            if (not args.only or job[0] in args.only) and job[0] not in done
        ]
    fields = {
        name: (args.out / (name + ".jsonl")).open("a" if appending else "w")
        for name in ("train", "dev", "sources")
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {pool.submit(prepare, job): job[0] for job in jobs}
        for task in as_completed(tasks):
            name = tasks[task]
            try:
                rows, credit = task.result()
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as err:
                print(name, type(err).__name__, str(err)[:130], flush=True)
                continue
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=fields[row["split"]])
            fields[credit["split"]].flush()
            print(
                json.dumps(credit, separators=(",", ":")),
                file=fields["sources"],
                flush=True,
            )
            print(name, credit["split"], len(rows), flush=True)
    for f in fields.values():
        f.close()


if __name__ == "__main__":
    main()
