"""Train the tutor's word n-grams for learner answers on written English statements."""
import argparse
import bz2
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pronunciation

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)*")
PERSONAL = frozenset("i i'm i've i'd i'll my we we're we've we'd we'll our".split())
# Named contributors permit attribution of all of the input, including counts.
AUTHORS = set('CK Amastan CH CT sundown Nuel rul Hybrid shekitten DJ_Saidez AlanF_US Ergulis CC carlosalberto OsoHombre Aghanim anzart CM mailohilohi Agestur Cangarejo CF Miktsoanit Eccles17 Igider ddnktr'.split())


def rows(path):
    with bz2.open(path, 'rt', encoding='utf-8') as f:
        yield from csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)


def canonical(text):
    return ' '.join(TOKEN.findall(text.lower().replace('’', "'")))


def train(detailed, audio, dest, size, exclusions=None):
    exclusions = exclusions or set()
    excluded_hash_matches = 0
    recorded = {r[0] for r in rows(audio) if r}
    withheld = {canonical(r[2]) for r in rows(detailed) if r[0] in recorded}
    del recorded
    texts = {}
    authors = Counter()
    counts = Counter()
    for row in rows(detailed):
        if len(row) < 4 or row[3] not in AUTHORS or not row[2].endswith(('.', '!')) or not row[2].isascii():
            continue
        sent = canonical(row[2])
        fingerprint = hashlib.sha256(("sam-ielts-v2-blind/" + sent).encode()).hexdigest()
        if fingerprint in exclusions:
            excluded_hash_matches += 1
            continue
        if sent in texts or sent in withheld:
            continue
        words = sent.split()
        if not 2 <= len(words) <= 32:
            continue
        weight = 3 if words[0] in PERSONAL else 1
        texts[sent] = weight
        counts.update({w: n * weight for w, n in Counter(words).items()})
        authors[row[3]] += 1
    lexicon = pronunciation._dictionary()
    vocab = [w for w, _ in counts.most_common() if w in lexicon][:size]
    words = ['<boundary>', *sorted(vocab)]
    ids = {w: n for n, w in enumerate(words)}
    uni, bi, tri, four = (Counter() for _ in range(4))
    for sent, weight in texts.items():
        tokens = [0, 0, *(ids.get(w,-1) for w in sent.split()), 0]
        for a,b,c in zip(tokens,tokens[1:],tokens[2:]):
            if c >= 0:
                uni[c] += weight
            if min(b, c) >= 0:
                bi[b,c] += weight
            if min(a, b, c) >= 0:
                tri[a,b,c] += weight
        for seq in zip(tokens,tokens[1:],tokens[2:],tokens[3:]):
            if min(seq) >= 0:
                four[seq] += weight
    model = {'format': 1, 'detailed_sha256':hashlib.sha256(detailed.read_bytes()).hexdigest(),
             'audio_index_sha256':hashlib.sha256(audio.read_bytes()).hexdigest(), 'authors':authors,
             'excluded_hash_matches':excluded_hash_matches,'excluded_recorded_texts':len(withheld), 'unique_training_texts':len(texts), 'words':words,
             'uni':[uni[i] for i in range(len(words))]}
    for key, counter, minimum in [('bi',bi,3),('tri',tri,4),('four',four,5)]:
        model[key] = [[*seq,n] for seq,n in sorted(counter.items()) if n >= minimum]
    dest.write_bytes(gzip.compress(json.dumps(model, separators=(',',':')).encode(),mtime=0))
    print(len(texts), len(withheld), len(words), dest.stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('detailed', type=Path)
    parser.add_argument('audio_index', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'models/english_statement_words.json.gz')
    parser.add_argument('--words', type=int, default=7000)
    parser.add_argument('--excluded-text-hashes',type=Path)
    args=parser.parse_args()
    excluded = set(args.excluded_text_hashes.read_text().splitlines()) if args.excluded_text_hashes else set()
    train(args.detailed,args.audio_index,args.output,args.words,excluded)
