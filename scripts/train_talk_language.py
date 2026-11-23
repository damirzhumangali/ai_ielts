"""Train the local word decoder from licensed English texts and the tutor's training split."""
import argparse
import bz2
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pronunciation
import talk_language_examples

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)*")


def sentences(path, owner=None):
    with bz2.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3 or fields[1] != "eng":
                continue
            if owner is not None:
                if len(fields) < 4 or fields[3] != owner:
                    continue
                # Emphasize questions for a talking tutor and sample statements
                # by stable sentence ID, independent of wording or evaluation.
                if not fields[2].endswith("?") and int(fields[0]) % 5:
                    continue
            yield fields[2]


def tutor_texts():
    data = json.loads((ROOT / "data/conversation_intents.json").read_text())
    yield from (text for rows in data["train"].values() for text in rows if text.isascii())
    for filename in ("dialogs.json", "cafe_dialogs.json"):
        corpus = json.loads((ROOT / "data" / filename).read_text())
        training = corpus["train"]
        groups = training.values() if isinstance(training, dict) else (f["lines"] for f in training)
        for group in groups:
            yield from group


def train(path, detailed, dest, size):
    phrases = [TOKEN.findall(text.lower().replace("’", "'")) for text in sentences(path)]
    cc0_count = len(phrases)
    phrases.extend(TOKEN.findall(text.lower().replace("’", "'")) for text in sentences(detailed, owner="CK"))
    tutor = [TOKEN.findall(text.lower().replace("’", "'")) for text in tutor_texts()]
    composed = [TOKEN.findall(text.lower().replace("’", "'")) for text in talk_language_examples.training_examples()]
    counts = Counter(word for sent in phrases for word in sent)
    lexicon = pronunciation._dictionary()
    words = {word for sent in [*tutor, *composed] for word in sent if word in lexicon or word in pronunciation.LOCAL_NAMES}
    for word, _ in counts.most_common():
        if word in lexicon:
            words.add(word)
        if len(words) >= size:
            break
    words = ["<boundary>", *sorted(words)]
    ids = {word: i for i, word in enumerate(words)}
    unigram, bigram, trigram, fourgram = Counter(), Counter(), Counter(), Counter()
    for groups, weight in ((phrases, 1), (tutor, 3), (composed, 2)):
        for sent in groups:
            tokens = [0, 0, *(ids.get(w, -1) for w in sent), 0]
            for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
                if c >= 0:
                    unigram[c] += weight
                if min(b, c) >= 0:
                    bigram[b, c] += weight
                if min(a, b, c) >= 0:
                    trigram[a, b, c] += weight
            for gram in zip(tokens, tokens[1:], tokens[2:], tokens[3:]):
                if min(gram) >= 0:
                    fourgram[gram] += weight
    model = {"format":1, "source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
             "ck_export_sha256":hashlib.sha256(detailed.read_bytes()).hexdigest(),
             "source_sentences":cc0_count, "ck_sentences":len(phrases)-cc0_count,
             "tutor_sentences":len(tutor), "composed_sentences":len(composed), "words":words,
             "uni":[unigram[i] for i in range(len(words))],
             "bi":[[*key, n] for key, n in sorted(bigram.items()) if n >= 2],
             "tri":[[*key, n] for key, n in sorted(trigram.items()) if n >= 3],
             "four":[[*key, n] for key, n in sorted(fourgram.items()) if n >= 2]}
    dest.write_bytes(gzip.compress(json.dumps(model, separators=(",", ":")).encode(), mtime=0))
    print(cc0_count, "CC0 sentences,", len(phrases)-cc0_count, "CK sentences,",
          len(tutor), "training examples,", len(words)-1, "words")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="eng_sentences_CC0.tsv.bz2")
    cli.add_argument("detailed", type=Path, help="eng_sentences_detailed.tsv.bz2")
    cli.add_argument("--output", type=Path, default=ROOT/"models/talk_words.json.gz")
    cli.add_argument("--words", type=int, default=5000)
    args = cli.parse_args()
    train(args.source, args.detailed, args.output, args.words)
