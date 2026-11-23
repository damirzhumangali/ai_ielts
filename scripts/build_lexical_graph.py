"""Build the tutor's local sense graph from the official Princeton WordNet 3.1 archive."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile

from build_english_glossary import ROOT, SHA256


GRAPH = ROOT / "data" / "lexical_graph.json.gz"
WORD = re.compile(r"[A-Za-z]+(?:[ '-][A-Za-z]+){0,5}")
PARTS = ("noun", "verb", "adj", "adv")
POS = {"n": "noun", "v": "verb", "a": "adj", "s": "adj", "r": "adv"}


def build(source, target):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the official Princeton WordNet 3.1 dictionary archive.")
    nodes, indexes, pending, exceptions, glosses = [], {}, [], {}, []
    with tarfile.open(source, "r:gz") as files:
        for part in PARTS:
            with files.extractfile("dict/data." + part) as rows:
                for raw in rows:
                    if raw.startswith(b" "):
                        continue
                    body, _, gloss = raw.decode().partition(" | ")
                    fields = body.split()
                    offset, lexfile, _, count = fields[:4]
                    count = int(count, 16)
                    lemmas = []
                    for i in range(4, 4 + 2 * count, 2):
                        word = re.sub(r"\((?:p|a|ip)\)$", "", fields[i]).replace("_", " ")
                        lemmas.append(word if WORD.fullmatch(word) else "")
                    i = 4 + 2 * count
                    pointer_count = int(fields[i])
                    links = []
                    for j in range(i + 1, i + 1 + pointer_count * 4, 4):
                        kind, dest, dest_pos, ends = fields[j:j+4]
                        if kind in {"@", "@i", "%p", "!", "&", "#m"}:
                            links.append((kind, (POS[dest_pos], dest), ends))
                    indexes[part, offset] = len(nodes)
                    # Mildly marked or archaic senses remain searchable, but are not
                    # volunteered as vocabulary examples in a beginner's lesson.
                    marked = bool(re.search(r"\b(?:vulgar|offensive|derogatory|obscene|archaic|slur)\b", gloss, re.I))
                    nodes.append([part, int(lexfile), lemmas, [0] * count, [], [], [], int(marked)])
                    definition = gloss.split('; "', 1)[0].strip().rstrip(".")
                    glosses.append(definition if part == "noun" and len(definition) <= 255 else "")
                    pending.append(links)
            with files.extractfile("dict/" + part + ".exc") as rows:
                for raw in rows:
                    bits = raw.decode().lower().replace("_", " ").split()
                    if len(bits) > 1:
                        exceptions.setdefault(part, {})[bits[0]] = bits[1:]
        # The sense order and annotated frequency belong to the specific lemma,
        # not to every synonym that happens to occur in the same synset.
        sense_parts = {"1": "noun", "2": "verb", "3": "adj", "4": "adv", "5": "adj"}
        with files.extractfile("dict/index.sense") as rows:
            for raw in rows:
                key, offset, rank, frequency = raw.decode().split()
                lemma, sense = key.rsplit("%", 1)
                node = nodes[indexes[sense_parts[sense[0]], offset]]
                lemma = lemma.replace("_", " ").lower()
                for i, name in enumerate(node[2]):
                    if name.lower() == lemma:
                        node[3][i] = (int(frequency) + 1) * 1000 - min(int(rank), 999)
                        break
    similar, memberships = {}, {}
    for source_index, (node, links) in enumerate(zip(nodes, pending)):
        for kind, dest, ends in links:
            idx = indexes[dest]
            if kind in ("@", "@i"):
                node[4].append(idx)
            elif kind == "%p":
                node[5].append(idx)
            elif kind == "!":
                left, right = int(ends[:2], 16) - 1, int(ends[2:], 16) - 1
                if 0 <= left < len(node[2]) and 0 <= right < len(nodes[idx][2]):
                    node[6].append([left, idx, right])
            elif kind == "&":
                similar.setdefault(source_index, []).append(idx)
            elif kind == "#m":
                memberships.setdefault(source_index, []).append(idx)
    payload = json.dumps({"nodes": nodes, "exceptions": exceptions, "similar": similar,
                          "memberships": memberships, "glosses": glosses}, separators=(",", ":")).encode()
    target.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f"Built {len(nodes):,} senses in {target.stat().st_size:,} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=GRAPH)
    args = parser.parse_args()
    build(args.archive, args.output)
