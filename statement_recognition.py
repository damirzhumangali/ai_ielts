"""Open-word English statement decoding for an IELTS learner's spoken turn."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

import multispeaker_acoustic
import question_verifier as verifier
import starter
import word_dictation as words


MODEL = Path(__file__).resolve().parent / 'models' / 'english_statement_words.json.gz'


@lru_cache(maxsize=1)
def _languages():
    result = []
    for path in (words.MODEL, MODEL):
        vocab, gram, *_ = words._graph() if path == words.MODEL else words._graph(path)
        result.append((gram, {word:i for i,word in enumerate(vocab)}))
    return result


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous = row
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j]+1, row[-1]+1, previous[j-1]+(x!=y)))
    return row[-1]


def _crossovers(paths):
    # Compose two independent open readings at an identical spoken anchor. In
    # particular, an uncertain verb in one path need not lose a clear ending.
    alternatives = Counter()
    for left in paths:
        for right in paths:
            if left == right:
                continue
            for i in range(1,len(left)):
                for j in range(max(0,i-1), min(len(right)-1,i+2)):
                    if left[i] != right[j]:
                        continue
                    path = left[:i+1] + right[j+1:]
                    if len(path) >= 3 and path not in (left,right):
                        alternatives[path] += 1
    return [path for path,count in alternatives.most_common(20) if count >= 2]


def _gather(original, old, new):
    paths = [tuple(top[0][0]) for top in new.values() if top]
    paths.extend(tuple(top[0]) for top in old.values() if top)
    candidates = dict.fromkeys(paths)
    for readings in new.values():
        for path,cost in readings[1:]:
            candidates[tuple(path)] = None
    for path in _crossovers(paths):
        candidates[path] = None
    candidates[verifier.wording(original.get('text',''))] = None
    candidates.pop((),None)
    return list(candidates), paths


def matrices(original, old, new, primary, secondary, independent=None):
    candidates, paths = _gather(original, old, new)
    labels = words._acoustic_model()['labels'].tolist()
    forms = [' '.join(path) for path in candidates]
    costs_a = verifier.alignment_costs(primary, forms, labels)
    costs_b = verifier.alignment_costs(secondary, forms, labels)
    costs_c = (verifier.alignment_costs(independent, forms, labels) if independent is not None
               else costs_b)
    languages = _languages()
    features = []
    main_paths = {tuple(entry[0][0]) for entry in new.values() if entry}
    for path, ac_a, ac_b, ac_c in zip(candidates, costs_a, costs_b, costs_c):
        distance = np.array([_distance(path, other) / max(len(path),len(other)) for other in paths])
        data = [ac_a, ac_b, *(verifier._prior(path,lm,ids)/len(primary) for lm,ids in languages),
                float(np.mean(distance)), float(np.mean(distance == 0)), float(np.mean(distance <= .25)),
                float(path in main_paths), float(path==verifier.wording(original.get('text',''))),
                len(path) / len(primary) * 35.]
        for search in (old,new):
            keys = list(search)
            best = [entry[0] if search is old else entry[0][0] for entry in search.values()]
            matches = {name for name,reading in zip(keys,best) if tuple(reading)==path}
            data.extend((len(matches)/max(1,len(keys)), float(any(k.endswith('r') for k in matches)),
                         float(any(k.endswith('f') for k in matches)),
                         float(any(k.startswith('a') for k in matches)),float(any(k.startswith('b') for k in matches))))
        extra = [arr[0][0] for name,arr in new.items() if name.startswith('c') and arr]
        extra_agreement = sum(tuple(reading)==path for reading in extra)
        data.extend((ac_c, extra_agreement/2))
        features.append(data)
    return candidates, np.asarray(features,'f')


# Reduced function words often produce a plausible but meaning-changing word
# path (person, tense, negation or quantity). Score their acoustic alternatives.
_ALTERNATIVES = (
    (('i',),('we',),('they',),('he',),('she',)),
    (('my',),('your',),('our',),('their',),('his',),('her',)),
    (('the',),('a',),('that',),('this',)),
    (('can',),("can't",)), (('will',),("won't",)),
    (('did',),("didn't",)), (('do',),("don't",)), (('does',),("doesn't",)),
    (('has',),('had',),('have',)), (('was',),('is',),('were',),('are',)),
    (('want','to'),('wanted','to'),('went','to'),("won't",)),
    (('would',),("wouldn't",)), (('could',),("couldn't",)),
    (('of',),('with',)), (('in',),('on',),('at',)),
    (('and',),('an',)), (('there',),("they're",),('their',)),
    (('to',),('two',),('too',)),
)


def rivals(path):
    index = _languages()[1][1]
    variants = set()
    for i, word in enumerate(path):
        for group in _ALTERNATIVES:
            for pattern in group:
                if path[i:i+len(pattern)] == pattern:
                    variants.update(path[:i] + replacement + path[i+len(pattern):] for replacement in group if replacement!=pattern)
        # Productive inflections supply real alternatives without a list of complete answers.
        stems = {word,word.rstrip('s'),word.removesuffix('ed'),word.removesuffix('d')}
        if word.endswith('ies'):
            stems.add(word[:-3]+'y')
        related = set()
        for stem in stems:
            related.update((stem,stem+'s',stem+'es',stem+'d',stem+'ed',stem+'ing',stem.removesuffix('e')+'ing'))
        variants.update(path[:i]+(other,)+path[i+1:] for other in related if other != word and other in index)
        if word in {'the','a','to','that','of','and','very','really','not'}:
            variants.add(path[:i]+path[i+1:])
        if word in {'do','did','was','were','is','are','have','will','could','should','would','am'}:
            variants.add(path[:i+1]+('not',)+path[i+1:])
    if path[:1] in [('i',),('he',),('she',),('we',),('they',)] and len(path)>1:
        stem = path[1].removesuffix('s')
        if stem in index and stem+'s' in index:
            for subject in ('i','he','she','we','they'):
                variants.add((subject,stem+'s' if subject in ('he','she') else stem,*path[2:]))
    variants.discard(path)
    return [p for p in sorted(variants) if p]


def contrast_features(path, primary, secondary, extra):
    comparisons = [path,*rivals(path)]
    if len(comparisons) < 2:
        return np.zeros(8)
    forms = [' '.join(p) for p in comparisons]
    labels = words._acoustic_model()['labels'].tolist()
    arrays = [verifier.alignment_costs(frames, forms, labels) for frames in (primary,secondary,extra)]
    ratios = [np.sort((cost[1:]-cost[0])*len(frames)/7.) for frames,cost in zip((primary,secondary,extra),arrays)]
    lm,ids = _languages()[1]
    lang = np.array([verifier._prior(p,lm,ids) for p in comparisons])
    mixed = .20*arrays[0]+.35*arrays[1]+.45*arrays[2]
    scores = mixed*len(primary)/7 + .32*lang
    close = np.sort(scores[1:] - scores[0])
    return np.array([r[0] for r in ratios] + [np.mean(r[:3]) for r in ratios]
                    + [close[0], np.mean(close[:3])]).clip(-4., 4.)


@lru_cache(maxsize=1)
def policy():
    path = MODEL.with_name('english_statement_policy.npz')
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        result = dict(saved)
    shapes = {'rank': (23,), 'center': (23,), 'scale': (23,), 'gate': (24,), 'auto': ()}
    if any(name not in result or result[name].shape != shape for name, shape in shapes.items()):
        return None
    return result


def _proposals(raw, name, reverse, graph):
    result = words._search(raw[::-1] if reverse else raw, lm_weight=5.3, reverse=reverse, graph=graph, alternatives=3)
    return name, [(path[::-1] if reverse else path, cost) for path,cost in result]


def readings(sound, evidence):
    """Unconstrained speech and word-language hypotheses, with full-utterance acoustic frames."""
    import english_phone_model as independent_phone
    spectrum = starter._spectrum(sound)
    main = words._acoustic_model()
    silence = main['labels'].tolist().index('pau')
    primary = words._acoustic_frames(spectrum, main)
    secondary = multispeaker_acoustic.scores(spectrum)
    third = independent_phone.scores(spectrum)
    a,b,m,c = [verifier._speech_frames(frames, silence) for frames in
               (primary,secondary,.30*primary+.70*secondary,third)]
    if min(map(len,(a,b,m,c))) < 15:
        return None
    old = {'af':evidence.get('forward'), 'ar':evidence.get('reverse')}
    if not old['af']:
        old['af'] = words._search(a, with_cost=True)
    if not old['ar']:
        reverse, cost = words._search(a[::-1], with_cost=True, reverse=True)
        old['ar'] = (reverse[::-1], cost)
    old['bf'] = words._search(b, with_cost=True)
    forward_graph = words._graph(MODEL)
    reverse_graph = words._reverse_graph(MODEL)
    new = dict((_proposals(b,'bf',False,forward_graph), _proposals(m,'mr',True,reverse_graph),
                _proposals(c,'cf',False,forward_graph), _proposals(c,'cr',True,reverse_graph)))
    return old, new, (a,b,c)


def confidence_features(features, score, row, contrast):
    values = features[row]
    order = np.sort(score)
    margin = min(4., order[-1]-order[-2]) if len(score)>1 else 0.
    pairwise = [contrast[:3].min(), contrast[1:3].mean(), contrast[3:6].mean(), contrast[6:8].mean()]
    return np.r_[values[:7],values[9],margin,min(values[10],values[15]),values[11]*values[12],
                 values[16]*values[17],values[13]*values[19],values[20:22],pairwise]


def decision_features(chosen, matrices, scores, best, frames, letters, scorer):
    contrast = contrast_features(chosen, *frames)
    alternatives = rivals(chosen)
    chosen_cost = matrices[best, -1]
    if alternatives:
        difference = np.sort((scorer(alternatives) - chosen_cost) * len(letters) / 3)
        weakest = float(difference[0])
        mean_near = float(difference[:3].mean())
    else:
        weakest = mean_near = 1.
    other = np.delete(matrices[:, -1], best)
    margin = (other.min() - chosen_cost) * len(letters) / 3 if len(other) else 0.
    gate_features = np.r_[confidence_features(matrices, scores, best, contrast),
                          np.clip([weakest, mean_near], -4, 4), chosen_cost, np.clip(margin, -4, 4)]
    phonetic_margin = contrast[1:3].mean()
    # A short fragment and a word path favored only by its language prior both
    # need a read-back. The character margin is log odds divided by three.
    supported = (len(chosen) >= 4 and phonetic_margin >= 0 and margin >= np.log(3.) / 3.
                 and (weakest > -1.6 or phonetic_margin > 1.))
    return gate_features, supported


def review(sound, original, evidence):
    """Score a learner's statement, returning a read-back when the whole answer is uncertain."""
    import english_phone_model as independent_phone
    import english_spelling
    if (original.get('firstPass') or original.get('reason') == 'silence' or original.get('source') == 'personal'
            or original.get('text') and not original.get('confirm') and original.get('confidence',0) >= .94
            or len(sound) < 8000 or len(sound) > 16*16000 or not independent_phone.available()
            or not english_spelling.MODEL.is_file()):
        return original
    model = policy()
    if model is None:
        return original
    observation = readings(sound, evidence)
    if observation is None:
        return original
    old, new, (a,b,c) = observation
    candidates, x = matrices(original, old, new, a,b,c)
    if not candidates:
        return original
    # Compute the grapheme network only once. Its CTC paths and alphabet are
    # independent of both word language models and the three phone searches.
    spelling_input = english_spelling.observations(sound)
    evidence["englishObservations"] = spelling_input
    letters = english_spelling.log_probabilities(spelling_input, english_spelling.model())
    def spelling(paths):
        return english_spelling.sequence_costs(letters, [' '.join(path) for path in paths])
    spelling_evidence = np.minimum(spelling(candidates), 5.)
    x = np.column_stack((x, spelling_evidence))
    scores = x @ model['rank']
    best = int(scores.argmax())
    chosen = candidates[best]
    if not words.asks_question(chosen) and 3 <= len(chosen) <= 60:
        gate_x, supported = decision_features(chosen, x, scores, best, (a,b,c), letters, spelling)
        probability = 1/(1 + np.exp(-np.clip(((gate_x-model['center'])/model['scale']) @ model['gate'][:-1]
                                             + model['gate'][-1],-40,40)))
        if probability >= model['auto'] and supported:
            return {'text':words._display(chosen), 'source':'english-statement','confidence':round(float(probability),3),
                    'firstPass':True, 'confirm':False}
    else:
        probability = 0.

    import english_answer_lattice
    extended = english_answer_lattice.answer(sound,candidates,x,(a,b,c),letters,observations=spelling_input)
    if extended and extended['firstPass']:
        return extended
    if words.asks_question(chosen) or not 3 <= len(chosen) <= 60:
        return original
    if original.get('text','').endswith('?') or original.get('source') not in (None,'dictation','english-statement'):
        return original
    if extended and (extended['confidence'] >= .25 or extended.get('partialExcerpt')
                     or extended.get('source') == 'spoken-readback'):
        return extended
    if max(x[best,1], x[best,20]) >= 1.8:
        return original
    return {'text':words._display(chosen), 'source':'english-statement','confidence':round(float(probability),3),
            'firstPass':False, 'confirm':True}
