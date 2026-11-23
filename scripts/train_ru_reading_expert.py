"""Prepare and rebuild the local Russian four-block reading expert from our dialogue acoustic model."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ru_word_acoustic
import starter
from scripts import prepare_ru_commonvoice as cv
from scripts import prepare_ru_fleurs as fleurs
from scripts.augment_ru_training import microphone_variant

ROSTER = ROOT / "data/ru_expert_recordings.json.gz"
BASE = ROOT / "models/ru_letters_dialogue.npz"
BASE_SHA = "e0f45c33a889547a0356eb5ebba6d5fccdd00d35b69a1ddb58879f14c39fdb34"
FLEURS_SHA = "1966e34c17d612317f03916fb45159c793947de77e1988fe76b3b53cf6c40b44"
INDEX_SHA = "a18a051553daba44130d323ff8c7387dcde64ce855ade317c53209c0922885dc"
# Final bytes of each of the four Russian training shards, following the earlier checked ranges.
TAILS = (
    (1122, 7129088, "48c1f80e0e7bd250b934c15d717ab94702f2750cdd179f26f7dfc6859395d8b3"),
    (1122, 7374848, "cbfbf85d6620650c37c8a5593b269353c0a63ec5f34e37811b5d17f4b8ef0d7e"),
    (1122, 5644288, "c34768f7d1afd14bbcf361e920154038cf765904c50c4daf3dadeee760cfb0c5"),
    (128, 22536192, "ae101da007205545e90d9f5a93a1ad09a07080dd6b60ef2017611dea4f8dd3d5"),
)
RANGES = {
    "cv": ("sam-ru-c/cv", 0, 128),
    "cv-extra": ("sam-ru-c/cv-extra", 576, 176),
    "cv-more-middle": ("sam-ru-D/cv-more-middle", 128, 448),
    "cv-more-tail": ("sam-ru-D/cv-more-tail", 752, 370),
}


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_file(directory, name, url, checksum, byte_range=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if not path.is_file():
        partial = path.with_suffix(".part")
        command = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2"]
        if byte_range:
            start, size = byte_range
            command += ["--range", f"{start}-{start + size - 1}", "--max-filesize", str(size)]
        subprocess.run([*command, "-o", str(partial), url], check=True)
        if sha256(partial) != checksum:
            raise ValueError(f"Unexpected checksum for {url}")
        partial.replace(path)
    elif sha256(path) != checksum:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def source_rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return {Path(r["path"]).name: ((path.parent / r["path"]).resolve(), r["text"],
                                       r.get("speaker", ""), r.get("seconds", ""))
                for r in csv.DictReader(f, delimiter="\t")}


def observe(signal, key, folder, *, room=False):
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(("additional-ruspeech-" + key).encode()).digest()[:8], "little"))
    sample = microphone_variant(signal, rng) if room else signal
    clean = starter.prepare_mic(sample)
    if clean is None:
        raise ValueError(f"Empty recording {key}")
    features = ru_word_acoustic.observations(clean, warp=rng.uniform(.93, 1.07) if room else 1.)[0][::2]
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (key + (".room.npy" if room else ".npy"))
    np.save(path, features.astype(np.float16), allow_pickle=False)
    return path.resolve(), f"{len(sample)/16000:.3f}"


def cv_archives(directory, previous):
    for i, (mib, length, checksum) in enumerate(TAILS):
        start = mib * 1024**2
        url = f"{cv.URL}/train-{i:05}.tar?offset={start}&length={length}"
        yield get_file(directory, f"tail-{i}.tar", url, checksum, (start, length))
    for prior, start, length in RANGES.values():
        for i, checksum in enumerate(cv.SLICE_SHA256[(start, length)]):
            suffix = f"{start}-{length}" if start else "prefix"
            name = f"train-{i:05}.{suffix}.tar"
            existing = previous / prior / name
            if existing.exists():
                if sha256(existing) != checksum:
                    raise ValueError(f"Unexpected checksum for {existing}")
                yield existing
            else:
                yield cv.fetch(directory, i, length, start)


def cv_features(work, previous, roster):
    mpg = shutil.which("mpg123")
    if not mpg:
        raise RuntimeError("Rebuilding the recorded Common Voice features requires mpg123.")
    groups = {name: {} for name in ("new-cv", "new-cv-mics")}
    needed = {key.split(".")[0] for name in groups for key, _ in roster[name]["rows"]}
    room_ids = {key.split(".")[0] for key, _ in roster["new-cv-mics"]["rows"]}
    for archive in cv_archives(work/"downloads", previous):
        for key, text, _, mp3 in cv.records(archive, sys.maxsize, sys.maxsize, set()):
            if key not in needed:
                continue
            raw = subprocess.run([mpg, "-q", "-s", "-m", "-r", "16000", "-e", "s16", "-"],
                                 input=mp3, capture_output=True, check=True).stdout
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.
            for name in ("new-cv", "new-cv-mics") if key in room_ids else ("new-cv",):
                path, seconds = observe(x, key, work/name/"features", room=name.endswith("-mics"))
                groups[name][path.name] = (path, text, "", seconds)
            needed.remove(key)
        if not needed:
            break
    if needed:
        raise ValueError(f"Missing {len(needed)} expected Common Voice recordings")
    return groups


def float_wav(data):
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Unexpected FLEURS container")
    offset, fmt = 12, None
    while offset + 8 <= len(data):
        tag, size = data[offset:offset + 4], int.from_bytes(data[offset + 4:offset + 8], "little")
        chunk = data[offset + 8:offset + 8 + size]
        if tag == b"fmt ":
            fmt = tuple(int.from_bytes(chunk[i:j], "little") for i, j in ((0, 2), (2, 4), (4, 8), (14, 16)))
        if tag == b"data" and fmt == (3, 1, 16000, 32) and len(chunk) == size:
            return np.frombuffer(chunk, dtype="<f4")
        offset += 8 + size + size % 2
    raise ValueError("Expected mono 16 kHz float32 FLEURS audio")


def fleurs_features(work, roster):
    downloads = work/"downloads"
    index = get_file(downloads, "fleurs-train.tsv", fleurs.ROOT + "/train.tsv", INDEX_SHA)
    recordings = get_file(downloads, "fleurs-train.tar.gz", fleurs.ROOT + "/audio/train.tar.gz", FLEURS_SHA)
    needed = {Path(name).stem for name, _ in roster["fleurs-train"]["rows"]}
    with index.open(encoding="utf8", newline="") as f:
        metadata = {Path(r[1]).stem: r[2] for r in csv.reader(f, delimiter="\t")}
    rows = {}
    with tarfile.open(recordings, "r|gz") as archive:
        for member in archive:
            name = Path(member.name)
            if not member.isfile() or name.suffix != ".wav" or name.stem not in needed:
                continue
            path, seconds = observe(float_wav(archive.extractfile(member).read()), name.stem,
                                    work/"fleurs-train/features")
            rows[path.name] = (path, metadata[name.stem], "", seconds)
            needed.remove(name.stem)
    if needed:
        raise ValueError(f"Missing {len(needed)} expected FLEURS recordings")
    return rows


def write_group(work, group, source):
    rows = []
    digest = hashlib.sha256()
    for name, flags in group["rows"]:
        path, text, speaker, seconds = source[name]
        if flags & 2 and "?" not in text:
            text += "?"
        if bool(flags & 2) != ("?" in text):
            raise ValueError(f"Different question marking for {name}")
        normalized = " ".join(re.findall(r"[а-яa-z0-9]+", text.casefold().replace("ё", "е")))
        digest.update(f"{name}\t{flags}\t{normalized}\n".encode())
        rows.append((str(path), text, speaker, "dev" if flags & 1 else "train", seconds))
    if digest.hexdigest() != group["transcript_sha256"]:
        raise ValueError(f"Different source transcripts for {group['group']}")
    folder = work/"manifests"/group["group"]
    folder.mkdir(parents=True, exist_ok=True)
    cv.write_tsv(folder/"manifest.tsv", rows)


def prepare(args, roster):
    sources = {}
    for entry in args.manifest:
        name, sep, file = entry.partition("=")
        if not sep or name not in roster:
            raise ValueError("Specify a known group as GROUP=manifest.tsv")
        sources[name] = source_rows(Path(file))
    if "new-cv" not in sources or "new-cv-mics" not in sources:
        rebuilt = cv_features(args.work, args.prior_root, roster)
        for name, recordings in rebuilt.items():
            sources.setdefault(name, recordings)
    if "fleurs-train" not in sources:
        sources["fleurs-train"] = fleurs_features(args.work, roster)
    for name, group in roster.items():
        if name not in sources:
            if name in RANGES:
                folder = args.prior_root / RANGES[name][0]
                source = folder / ("manifest.tsv" if name == "cv" else "manifest-0-1-2.tsv")
            else:
                source = args.prior_root / "sam-ru-E/piece-final/selection" / name / "manifest.tsv"
            sources[name] = source_rows(source)
        write_group(args.work, group, sources[name])


def blend(base, fitted, output):
    with np.load(base, allow_pickle=False) as old, np.load(fitted, allow_pickle=False) as new:
        mixed = {}
        for name in new.files:
            value = new[name]
            if value.dtype.kind != "f" or name in ("mean", "scale"):
                mixed[name] = value
            elif name in old:
                mixed[name] = ((1 - .7) * old[name].astype("f") + .7 * value.astype("f")).astype(value.dtype)
            elif name.startswith(("context.3.output.", "context.3.contract.")):
                # The new block is an identity when both residual branches are zero.
                mixed[name] = (.7 * value.astype("f")).astype(value.dtype)
            else:
                mixed[name] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.npz")
    np.savez_compressed(partial, **mixed)
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("prepare")
    extract.add_argument("work", type=Path)
    extract.add_argument("--prior-root", type=Path, default=Path("/tmp"))
    extract.add_argument("--manifest", action="append", default=[], help="Use prepared GROUP=path inputs")
    fit = commands.add_parser("fit")
    fit.add_argument("work", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    combine = commands.add_parser("blend")
    combine.add_argument("fitted", type=Path)
    combine.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command != "prepare" and sha256(BASE) != BASE_SHA:
        raise ValueError("This training recipe requires the published three-block dialogue model.")
    if args.command == "blend":
        return blend(BASE, args.fitted, args.output)
    roster = {r["group"]: r for r in json.loads(gzip.decompress(ROSTER.read_bytes()))}
    if args.command == "prepare":
        return prepare(args, roster)
    manifest_args = itertools.chain.from_iterable(
        ("--manifest", str(args.work/"manifests"/group/"manifest.tsv")) for group in roster)
    fitted = args.work/"fitted.npz"
    subprocess.run([sys.executable, str(ROOT/"scripts/train_ru_letters.py"), *manifest_args,
                    "--work", str(args.work/"checkpoints"), "--output", str(args.work/"best-character.npz"),
                    "--export-last", str(fitted), "--initialize", str(BASE), "--context-layers", "4",
                    "--batch", "32", "--frames-per-batch", "5400", "--width", "160", "--lr", ".0011",
                    "--question-replay", "2", "--phone-loss", ".38", "--piece-loss", ".42", "--seed", "1307",
                    "--ema", "--device", args.device, "--steps", "4400", "--stop-after", "3850",
                    "--evaluate", "550", "--dev-limit", "64", "--reading-expert"], check=True)
    blend(BASE, fitted, args.output)


if __name__ == "__main__":
    main()
