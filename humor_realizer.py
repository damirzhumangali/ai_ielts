"""Generate a short bilingual quip from two grounded, syntactically typed arguments.

Fit role-conditioned token distributions to unpaired utterance fragments.
Each training line has just one argument. A reply is decoded from a sampled
perspective and two independent, slot-constrained token walks. The model never
has a complete response to retrieve.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

import numpy as np

from conversation import _vary


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'humor_realizer.tsv'
MODEL = ROOT / 'models' / 'humor_realizer.npz'
SLOTS = {'credit': ('extra', 'star'), 'promotion': ('worker', 'job'),
         'review': ('promise', 'delivery'), 'price': ('cost', 'prize'),
         'title': ('billing', 'footnote'), 'admission': ('venue', 'fee'),
         'loop': ('goal', 'prerequisite'), 'backfire': ('rule', 'violation'),
         'honour': ('winner', 'award'),
         'riff': ('anchor', 'twist'), 'consequence': ('anchor', 'twist'),
         'exchange': ('anchor', 'twist')}
_START, _STOP = '<s>', '</s>'
_ORDER = 4
_FORM = re.compile(r'\{([a-z_]+)\|([^{}|]+)\}')
_TOKEN = re.compile(r"#[a-z_]+|@[ab]|[^\W_]+(?:[’'-][^\W_]+)*|[^\s\w]", re.UNICODE)


def fit(corpus=DATA, output=MODEL):
    """Store token transition counts; the runtime does not need the TSV."""
    counts, forms, words, groups = Counter(), Counter(), {_START, _STOP}, set()
    def record(match):
        token = '#' + match[1]
        forms[token, match[2]] += 1
        return token
    for line in corpus.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        lang, kind, angle, part, fragment = line.split('\t')
        tokens = _TOKEN.findall(_FORM.sub(record, fragment))
        marker = {'lead': '@a', 'turn': '@b'}[part]
        if lang not in ('en', 'ru') or kind not in SLOTS or tokens.count(marker) != 1:
            raise ValueError(f'Invalid training fragment in {kind}/{part}')
        # Leads can stop mid-sentence. Train these separately from complete
        # sentences, so an interrogative beginning keeps its matching turn.
        ending = tokens[-1] if tokens[-1] in {'.', '!', '?', ',', '—'} else 'open'
        if part == 'turn' and ending not in {'.', '!', '?'}:
            raise ValueError(f'Missing final punctuation in {kind}/{part}')
        group = f'{lang}/{kind}/{angle}/{part}/{ending}'
        groups.add(group)
        words.update(tokens)
        # A pair of quotation marks around a source slot gives little
        # grammatical information. Retain the verb/preposition preceding it.
        sequence = [_START] * _ORDER + tokens + [_STOP]
        counts.update((group, tuple(sequence[i-_ORDER:i]), sequence[i])
                      for i in range(_ORDER, len(sequence)))
    groups, words = sorted(groups), sorted(words)
    gix = {name: i for i, name in enumerate(groups)}
    wix = {word: i for i, word in enumerate(words)}
    rows = [(gix[group], *(wix[word] for word in history), wix[nxt], n)
            for (group, history, nxt), n in sorted(counts.items())]
    with NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as temp:
        np.savez_compressed(temp, words=np.array(words), groups=np.array(groups),
                            form_keys=np.array(sorted(forms)), form_freq=np.array([forms[k] for k in sorted(forms)]),
                            transitions=np.array(rows, dtype=np.int32))
    Path(temp.name).replace(output)
    return len(groups), len(words), len(rows)


@lru_cache(maxsize=1)
def _load():
    if not MODEL.is_file():
        return None
    tables = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    angles = defaultdict(set)
    forms = defaultdict(list)
    with np.load(MODEL, allow_pickle=False) as model:
        words = model['words'].tolist()
        groups = [tuple(name.split('/')) for name in model['groups'].tolist()]
        for (tag, surface), n in zip(model['form_keys'].tolist(), model['form_freq'].tolist()):
            forms[tag].append((surface, n))
        for group_idx, *history, nxt, count in model['transitions']:
            group = groups[group_idx]
            tables[group[:4]][group[4]][tuple(words[i] for i in history)].append((words[nxt], int(count)))
            angles[group[:2]].add(group[2])
    return tables, {key: sorted(values) for key, values in angles.items()}, forms


def _walk(modes, marker, rng):
    # A question and an assertion may end with exactly the same source
    # noun phrase; do not cross over from one intonation contour to the other.
    ending = rng.choice(sorted(modes))
    table = modes[ending]
    for _ in range(12):
        words = [_START] * _ORDER
        for _ in range(38):
            transitions = table[tuple(words[-_ORDER:])]
            token = rng.choices([t for t, _ in transitions], [n for _, n in transitions])[0]
            if token == _STOP:
                if words.count(marker) == 1:
                    return words[_ORDER:]
                break
            if token == marker and marker in words:
                break
            words.append(token)
    return None


def _detokenize(tokens, slot, value, forms, rng):
    # Restore spacing before inserting the source span: curly apostrophes,
    # hyphens and proper names inside the learner's own words must survive.
    segments = []
    for token in tokens:
        if token.startswith('#'):
            choices = forms[token]
            token = rng.choices([t for t, _ in choices], [n for _, n in choices])[0]
        segments.append(token)
    phrase = ' '.join(segments)
    phrase = re.sub(r'\s+([,.:;!?»”])', r'\1', phrase)
    phrase = re.sub(r'([«“])\s+', r'\1', phrase)
    return phrase.replace(slot, value)


def render(language, kind, slots, memory):
    """Realize the planner's grounded move, or abstain on ill-formed roles.

    Values should be short learner-grounded noun phrases or concise activity
    labels. For admission, venue is locative and fee a direct object. Riffs
    take a topic noun phrase and an inferred alternate identity, both in
    citation form. Consequences take that topic and an imagined action as
    an infinitive (bare infinitive in English).
    """
    if language not in ('en', 'ru') or kind not in SLOTS:
        return None
    values = [slots.get(key) for key in SLOTS[kind]]
    if any(not isinstance(value, str) for value in values):
        return None
    values = [' '.join(value.split()).strip(' .,:;!?«»“”"') for value in values]
    if any(not value or len(value) > 90 or len(value.split()) > 11 or
           re.search(r'[.!?;@]', value) for value in values) or values[0].casefold() == values[1].casefold():
        return None
    if kind in ('riff', 'consequence') and (
        len(values[0].split()) > 5 or len(values[1].split()) > 7
        or re.search(r'[,«»“”":]', ' '.join(values))
    ):
        return None
    model = _load()
    if model is None:
        return None
    tables, angles, forms = model
    available = list(angles.get((language, kind), ()))
    if kind == 'exchange':
        # The bonus is something the speaker received. In the other reading
        # the second slot is a hypothetical means of carrying the next load.
        available = [angle for angle in available if angle == slots.get('domain')]
    if kind == 'consequence':
        domain = slots.get('domain')
        delivery = 'payback' if domain == 'break_even' else domain
        generic = {'next', 'escalate'}
        if delivery in available and delivery not in generic:
            available = [delivery]
        else:
            available = [angle for angle in available if angle in generic]
    if not available:
        return None

    # Seed ordering from the two roles. Selection across revisits belongs to
    # chat memory rather than a global PRNG shared with other conversations.
    seed = hashlib.sha256('\n'.join([language, kind, *values]).encode()).digest()
    rng = random.Random(seed)
    rng.shuffle(available)
    options = []
    for i in range(8):
        angle = available[i % len(available)]
        lead = _walk(tables[language, kind, angle, 'lead'], '@a', rng)
        turn = _walk(tables[language, kind, angle, 'turn'], '@b', rng)
        if lead and turn:
            first = _detokenize(lead, '@a', values[0], forms, rng)
            second = _detokenize(turn, '@b', values[1], forms, rng)
            if first.endswith(('.', '!', '?')):
                second = second[:1].upper() + second[1:]
            options.append(first + ' ' + second)
    if not options:
        return None
    # If two sampled deliveries express the same move, prefer one that can
    # be spoken in a breath. A second quoted label rarely improves the joke.
    options.sort(key=lambda line: (sum(line.count(mark) for mark in '“«'), len(line.split()) // 6))
    if memory is None:
        return options[0]
    return _vary(memory, *options, key='humor surface ' + language + ' ' + kind)


if __name__ == '__main__':
    print('Trained %d contexts, %d tokens, %d transitions.' % fit())
