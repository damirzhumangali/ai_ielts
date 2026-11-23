"""Build a practice sentence from the learner's own words by changing English syntax."""
import re
from lexical_reasoning import verb_lemma


# Operators and inflections, not examples of full questions or answers.
AUX = {'am', 'is', 'are', 'was', 'were', 'can', 'could', 'will', 'would', 'should', 'must', 'may', 'might', 'have', 'has', 'had'}
NEGATIVE = {'am': 'am not', 'is': "isn't", 'are': "aren't", 'was': "wasn't", 'were': "weren't",
            'can': "can't", 'could': "couldn't", 'will': "won't", 'would': "wouldn't", 'should': "shouldn't",
            'must': "mustn't", 'may':'may not', 'might':'might not', 'have': "haven't", 'has': "hasn't", 'had': "hadn't"}
CONTRACTIONS = {"i'm": 'I am', "you're": 'you are', "we're": 'we are', "they're": 'they are', "i'll": 'I will', "we'll": 'we will'}
VERBS = set('add answer ask bake bring buy call carry catch change check clean close come cook copy do drink drive eat enjoy explain finish fly forget get give go have hear help keep know learn leave lend let like listen live look love make meet move need open order pass pay pick play put read repeat reserve ride run say see sell send show sing sit sleep speak spend start stay stop study swim take talk teach tell thank think travel try turn understand use visit wait walk want wash watch wear win work write'.split())
PAST = dict(zip('brought bought came caught did drank drove ate flew forgot gave got had heard held kept knew left lent lost made met paid ran rode said sang sat saw sent slept sold spoke spent swam took taught thought told understood went won wore wrote'.split(),
                'bring buy come catch do drink drive eat fly forget give get have hear hold keep know leave lend lose make meet pay run ride say sing sit see send sleep sell speak spend swim take teach think tell understand go win wear write'.split()))
PRONOUNS = {'i', 'you', 'he', 'she', 'it', 'they', 'we'}


def verb_form(form):
    if form in PAST:
        return PAST[form], 'past'
    if form.endswith(('ed','s')):
        choices = [form[:-3] + 'y'] if form.endswith(('ied', 'ies')) else []
        choices.append(form[:-1])
        if form.endswith(('ed', 'es')):
            choices.append(form[:-2])
        if len(form) > 4 and form.endswith('ed') and form[-3] == form[-4]:
            choices.append(form[:-3])
        for candidate in choices:
            if candidate in VERBS or (len(candidate) > 2 and verb_lemma(candidate)):
                return candidate, 'past' if form.endswith('ed') else 'third'
    if form in VERBS or verb_lemma(form):
        return form, 'base'
    return None


def _embedded(prompt):
    # Delimit the learner's sentence so words in the instruction never become
    # part of the answer. Inner apostrophes in contractions remain intact.
    quoted = re.fullmatch(r'''(.{1,150}?)\s*(["“'‘])(.{1,190})["”'’]\s*([^"“”]{0,65})''', prompt)
    if quoted:
        return quoted[1] + ' ' + quoted[4], quoted[3]
    if ':' in prompt:
        instruction, content = prompt.split(':', 1)
        return instruction, content
    return None


def _instruction(text):
    text = ' '.join(text.lower().strip(' ,:?.!').split())
    if not re.match(r'^(?:how (?:can|do|would) i|(?:could|can|would) you|please |make\b|turn\b|change\b|rewrite\b|rephrase\b|ask\b|form\b|what\b|put\b)', text):
        return None
    if re.search(r'\b(?:politely|politer|polite|courteously)\b', text):
        return 'polite'
    if re.search(r'\b(?:negative|negate)\b', text):
        return 'negative'
    if re.search(r'\b(?:into a question|as a question|question form|yes.no question|a question from)\b', text):
        return 'question'
    return None


def _request(phrase, speaker):
    if speaker == 'I':
        return (f'Could I {phrase}, please?', f'May I {phrase}?')
    return (f'Could you please {phrase}?', f'Would you {phrase}, please?', f'Could you {phrase}, please?')


def _situation(prompt):
    """Build a request from its addressee and an arbitrary action or object."""
    text = prompt.strip().rstrip('?.!').replace('’', "'")
    instruction = re.match(
        r"^(?:(?:how (?:can|do|could|would|should) i|(?:what(?:'s| is) )?(?:a |the )?(?:good|polite|natural) way to)"
        r" (?:politely )?ask|help me (?:politely )?ask)\s+", text, re.I)
    if not instruction:
        return None
    target = re.sub(r"\s+(?:politely|in english)$", "", text[instruction.end():], flags=re.I)
    # An optional addressee belongs to the situation, not the spoken request.
    target = re.sub(r"^(?:(?:the|a|an|my) [a-z][a-z '-]{0,32}?|someone) (?=for |to |where |if )",
                    "", target, count=1, flags=re.I)
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 '\-]{1,120}", target) or len(target.split()) > 22:
        return None
    obj = re.fullmatch(r'for (.+)', target, re.I)
    if obj:
        item = obj[1]
        directions = re.fullmatch(r"(?:directions|the way) to (.+)", item, re.I)
        if directions:
            place = directions[1]
            return (f'How do I get to {place}?', f'Could you tell me how to get to {place}?')
        return _request('have ' + item, 'I')
    if target.lower().startswith('to '):
        action = target[3:]
        if not verb_lemma(action.split()[0].lower()):
            return None
        # With an explicit person, that person is generally being asked to act.
        recipient = re.search(r"\bask (?:(?:the|a|an|my) [a-z][a-z '-]{0,32}?|someone) to\b", text, re.I)
        return _request(action, 'you' if recipient else 'I')
    place = re.fullmatch(r'where (.+?) (is|are)', target, re.I)
    if place:
        return (f'Where {place[2]} {place[1]}?', f'Could you tell me where {place[1]} {place[2]}?')
    return None


def variants(prompt):
    pair = _embedded(prompt.strip())
    if not pair:
        return _situation(prompt)
    instruction, sentence = pair
    mode = _instruction(instruction)
    sentence = sentence.strip(' \t.,?!').replace('’', "'")
    if not mode or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 '\-]*", sentence) or len(sentence.split()) > 19:
        return None
    words = sentence.split()
    low = words[0].lower()
    if mode == 'polite':
        if low == 'please' and len(words) > 1:
            words = words[1:]
            low = words[0].lower()
        if not verb_lemma(low) or low in {'be', 'thank', 'have'}:
            return None
        words[0] = low
        if len(words) > 1 and words[-1].lower() == 'please':
            words.pop()
        phrase = ' '.join(words)
        return _request(phrase, 'you')
    if low in CONTRACTIONS:
        words = CONTRACTIONS[low].split() + words[1:]
    # Keep do-support to simple affirmative clauses, without changing existing
    # negation, quoted speech, conditionals, or compound verb phrases.
    if len(words) < 2 or any(w.lower() in {'not','never','if','and','but','or','that'} or "n't" in w for w in words):
        return None
    determiners = {'a','an','the','my','your','her','his','our','their','this','these','those'}
    start = 2 if words[0].lower() in determiners else 1
    if start == 2:
        # In "the orange box contains paint", box and paint can also be verbs.
        # Prefer finite morphology after the noun phrase over a bare homograph.
        positions = sorted(range(start, min(7,len(words))), key=lambda i: not (
            words[i].lower() in AUX or words[i].lower() in PAST or words[i].lower().endswith(('s','ed'))))
    else:
        positions = [1]
    index = next((i for i in positions if words[i].lower() in AUX or verb_form(words[i].lower())), None)
    if index is None:
        return None
    subject = ' '.join(words[:index]); verb = words[index].lower(); rest = words[index+1:]
    if subject.lower() in PRONOUNS:
        subject = 'I' if subject.lower()=='i' else subject.lower()
    elif words[0].lower() in determiners:
        subject = subject[:1].lower() + subject[1:]
    elif not (index == 1 and words[0][0].isupper()):
        return None
    auxiliary = verb in AUX and (verb not in {'have','has','had'} or (rest and (
        rest[0].lower().endswith(('ed','en')) or rest[0].lower() in {'been','gone','done','seen','met','read','left','written','bought','made','taken'})))
    if auxiliary:
        helper, tail = verb, rest
    else:
        resolved = verb_form(verb) if verb != 'has' else ('have','third')
        if not resolved:
            return None
        base, tense = resolved
        helper = {'base':'do','third':'does','past':'did'}[tense]
        tail = [base, *rest]
    if mode == 'question':
        return (' '.join([helper.capitalize(), subject, *tail])+'?',)
    short = NEGATIVE.get(helper, {'do':"don't",'does':"doesn't",'did':"didn't"}.get(helper))
    initial = subject[0].upper()+subject[1:]
    return tuple(dict.fromkeys((' '.join([initial, short, *tail])+'.', ' '.join([initial, helper, 'not', *tail])+'.')))
