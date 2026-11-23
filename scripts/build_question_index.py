"""Compile pronunciations of questions from the tutor's licensed English text corpora."""
import argparse
from array import array
import bz2
from functools import lru_cache
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pronunciation
import starter
import talk_language_examples


def questions(source, owner=None):
    with bz2.open(source, "rt", encoding="utf8") as rows:
        for row in rows:
            fields = row.rstrip("\n").split("\t")
            if fields[1] != "eng" or (owner and fields[3] != owner):
                continue
            text = fields[2].strip().replace("’", "'")
            if re.fullmatch(r"[a-zA-Z][a-zA-Z ',?-]*\?", text) and 2 <= len(text.split()) <= 14:
                yield text, int(fields[0])


def build(cc0, attributed, output):
    labels = starter._model()["labels"].tolist()
    phone_id = {label: index for index, label in enumerate(labels)}
    lexicon = pronunciation._dictionary()
    @lru_cache(maxsize=None)
    def spelling(word):
        if word in lexicon or word in starter.LEXICON:
            return bytes(phone_id[p] for p in starter.phones(word))
        return b""

    # A second pronunciation covers common reductions at conversational speed.
    weak = {w: bytes(phone_id[p] for p in phones.split()) for w, phones in
            {"you":"y ax", "your":"y er", "to":"t ax", "for":"f er", "are":"er",
             "can":"k ax n", "do":"d ax", "would":"w ax d", "of":"ax v", "and":"ax n"}.items()}
    entries, texts, sentence_ids, seen = [], [], [], set()
    original = ((text, 0) for text in talk_language_examples.training_examples() if text.endswith("?"))
    for collection in (questions(cc0), questions(attributed, "CK"), original):
        for text, source_id in collection:
            words = tuple(re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower()))
            if words in seen:
                continue
            phones = [spelling(word) for word in words]
            if not all(phones):
                continue
            seen.add(words)
            idx = len(texts)
            texts.append(text)
            sentence_ids.append(source_id)
            entries.append((b"".join(phones), idx))
            reduced = b"".join(weak.get(w, p) for w, p in zip(words, phones))
            if reduced != entries[-1][0]:
                entries.append((reduced, idx))

    # Sorted phone strings share a prefix stack. No Python object per trie node.
    parents, labels_by_node, terminals, text_ids = array("i", [0]), bytearray([0]), array("i"), array("i")
    previous, stack = b"", [0]
    for phones, idx in sorted(entries):
        common = 0
        while common < min(len(phones), len(previous)) and previous[common] == phones[common]:
            common += 1
        del stack[common + 1:]
        for phone in phones[common:]:
            parents.append(stack[-1])
            labels_by_node.append(phone)
            stack.append(len(parents) - 1)
        terminals.append(stack[-1])
        text_ids.append(idx)
        previous = phones

    np.savez_compressed(output, parent=np.asarray(parents, dtype="i4"), phone=np.frombuffer(labels_by_node, dtype="u1"),
                        terminal=np.asarray(terminals, dtype="i4"), text_id=np.asarray(text_ids, dtype="i4"),
                        texts=np.frombuffer("\n".join(texts).encode(), dtype="u1"), sentence_ids=np.asarray(sentence_ids, dtype="i4"),
                        labels=labels)
    print(f"{len(texts)} questions, {len(parents)} phonetic prefixes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cc0", type=Path)
    parser.add_argument("attributed", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "models/question_index.npz")
    args = parser.parse_args()
    build(args.cc0, args.attributed, args.output)
