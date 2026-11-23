"""Build the tutor's offline glossary from Princeton's wn3.1.dict.tar.gz."""
import argparse
import gzip
import hashlib
from pathlib import Path
import re
import tarfile


ROOT = Path(__file__).resolve().parents[1]
SHA256 = "3f7d8be8ef6ecc7167d39b10d66954ec734280b5bdcd57f7d9eafe429d11c22a"
PART = {"1": "noun", "2": "verb", "3": "adj", "4": "adv", "5": "adj"}


def build(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected Princeton's WordNet 3.1 dictionary archive.")
    senses, glosses, license_lines = {}, {}, []
    with tarfile.open(source, "r:gz") as archive:
        for row in archive.extractfile("dict/index.sense"):
            key, offset, sense, frequency = row.decode("ascii").split()
            word, part = key.split("%")
            word = word.replace("_", " ")
            if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,3}", word):
                continue
            rank = (int(frequency), -int(sense), -int(part[0]))
            if word not in senses or rank > senses[word][0]:
                senses[word] = rank, PART[part[0]], offset
        for part in set(PART.values()):
            for row in archive.extractfile("dict/data." + part):
                line = row.decode("utf-8").rstrip()
                if line.startswith(" "):
                    if part == "noun":
                        license_lines.append(re.sub(r"^\s*\d+ ?", "", line))
                    continue
                offset = line.split(" ", 1)[0]
                gloss = line.partition(" | ")[2].split('; "', 1)[0].strip().rstrip(".")
                if 0 < len(gloss) <= 295:
                    glosses[part, offset] = gloss
    entries = [f"{word}\t{gloss}\n" for word, (_, part, offset) in sorted(senses.items())
               if (gloss := glosses.get((part, offset)))]
    (ROOT / "data/english_glossary.tsv.gz").write_bytes(gzip.compress("".join(entries).encode(), mtime=0))
    (ROOT / "notices/WordNet-3.1-LICENSE.txt").write_text("\n".join(license_lines) + "\n")
    print(f"{len(entries)} entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    build(parser.parse_args().archive)
