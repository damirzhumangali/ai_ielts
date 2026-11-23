from net import *
import segments
import english_conversational_ctc as early
from evidence import verify_all
from joint import joint_candidates

import english_word_segments as word_segments

word_segments.MODEL = Path(__file__).resolve().parent / "english_word_segments_ami.npz"
word_segments.model.cache_clear()
import ctcsegments
from distance import error
from decoder import *
from multiprocessing import Pool
import argparse, hashlib, os
from itertools import groupby
import english_spoken_readback as old


def clip_logp(a):
    y = a - a.max(1, keepdims=True)
    return y - np.log(np.exp(y).sum(1, keepdims=True))


def init(model, grammar_path, quick):
    global \
        net, \
        tok, \
        means, \
        scales, \
        chars, \
        bpes, \
        phones, \
        fast, \
        base, \
        shortlist, \
        known, \
        previous_w, \
        previous_vocab, \
        previous_lex, \
        previous_ph, \
        previous_gate
    torch.set_num_threads(1)
    conf = json.loads((model.parent / "tokenizer.json").read_text())
    tok = BPE(merges=conf["merges"])
    net = Network(len(tok.labels), conf["width"], conf["layers"])
    with np.load(model, allow_pickle=False) as d:
        net.load_state_dict({k: torch.tensor(d[k]) for k in net.state_dict()})
        means = d["obs_mean"]
        scales = d["obs_scale"]
    net.eval()
    base = json.load(gzip.open(grammar_path, "rt"))
    chars = Lex(base, "char", tok)
    bpes = Lex(base, "bpe", tok, transitions=chars.gram)
    phones = Lex(base, "phones", tok, transitions=chars.gram)
    shortlist = segments.Shortlist(chars)
    fast = quick
    previous_w, previous_ph, previous_lex, previous_vocab, previous_gate = (
        early.models()
    )


def sims(a, b):
    return 1 - error(a, b) / max(1, len(a), len(b))


def collapsed(f):
    return [k for k, g in groupby(f.argmax(1)) if k]


def run(o):
    o = np.asarray(o, dtype="f")
    n = len(o)
    with torch.inference_mode():
        ch, bp, ph, lm, memory = net(
            torch.tensor((o - means) / scales)[None], torch.tensor([n])
        )
        cf, bf, pf = [x[0].log_softmax(-1).numpy() for x in (ch, bp, ph)]
    # Original project acoustic readers supply independent acoustic agreement.
    orig = sp.log_probabilities(o, old.models()[0])
    orig_c = sp.log_probabilities(o, sp.model())
    mix_p = 0.64 * pf + 0.36 * orig
    mix_c = 0.82 * cf + 0.18 * orig_c
    copt = pc.decode(mix_c, chars, width=54, alpha=0.61, bonus=1.8)
    bopt = bpe_decode(bf, bpes, width=46, alpha=0.74, bonus=1.85)
    popt = pc.decode(mix_p, phones, width=42, alpha=0.65, bonus=1.55)
    lattice = segments.decode(
        (mix_c, bf, mix_p), (copt, bopt, popt), tok, chars, shortlist
    )
    cross = joint_candidates(bf, net, tok, memory)
    wordseg = [(t, v) for v, t in ctcsegments.decode(ctcsegments.prep(o))]
    prevframes = early.log_probabilities(o, previous_ph)
    prevopts = pc.decode(
        0.60 * prevframes + 0.40 * orig, phones, width=42, alpha=0.67, bonus=1.6
    )
    prior_word = early.log_probabilities(o, previous_w)
    directopts = pc.decode(prior_word, previous_lex, width=36, alpha=0.58, bonus=1.3)
    candidates = list(
        dict.fromkeys(
            [
                t
                for group in (
                    copt[:7],
                    bopt[:7],
                    popt[:5],
                    lattice[:8],
                    cross[:9],
                    wordseg[:9],
                    prevopts[:6],
                    directopts[:4],
                )
                for t, s in group
            ]
        )
    )
    gr = "".join(sp.ALPHABET[k] for k in collapsed(cf)).strip()
    grb = tok.decode(collapsed(bf))
    for text in [gr, grb]:
        t = sp.normalize(text)
        if t and len(t.split()) <= 35 and t not in candidates:
            candidates.append(t)
    candidates = [t for t in candidates if t and "unk" not in t.split()]
    if not candidates:
        return
    wc = [w.split() for w in candidates]
    ct = sp.sequence_costs(cf, candidates)
    bseq = [tok.encode(t) for t in candidates]
    bc = sp.ctc_costs(bf, bseq)
    pp = pc.sequence_costs(pf, candidates)
    oo = pc.sequence_costs(orig, candidates)
    cc = sp.sequence_costs(orig_c, candidates)
    # Scores from the neural text decoder are conditional on the complete audio.
    N = len(tok.labels)
    m = max(map(len, bseq)) + 1
    inp = np.zeros((len(bseq), m), "i8")
    labs = np.full_like(inp, -100)
    for j, s in enumerate(bseq):
        inp[j, : len(s) + 1] = [N, *s]
        labs[j, : len(s) + 1] = [*s, N + 1]
    with torch.inference_mode():
        logits = net.score(
            memory.expand(len(bseq), -1, -1),
            torch.ones((len(bseq), n), dtype=torch.bool),
            torch.tensor(inp),
        )
        losses = F.cross_entropy(
            logits.transpose(1, 2), torch.tensor(labs), reduction="none"
        )
        att = (losses.sum(-1) / torch.tensor([len(s) + 1 for s in bseq])).numpy()
    scores = [dict(z) for z in (copt, bopt, popt)]
    top = [z[0][0] if z else "" for z in (copt, bopt, popt)]
    x = []
    for j, t in enumerate(candidates):
        words = wc[j]
        x.append(
            [
                *[-min(5, float(v[j])) for v in [ct, bc, pp, oo, cc, att]],
                *[
                    (-0.45 if t not in d else max(-0.45, (d[t] - max(d.values())) / n))
                    for d in scores
                ],
                *[sims(words, z.split()) for z in top],
                sims(t, gr),
                sims(words, grb.split()),
                *[(t == z) * 1.0 for z in top],
                len(words) * 10 / n,
                len(t) / n,
                sims(words, lattice[0][0].split()) if lattice else 0,
                int(bool(lattice) and t == lattice[0][0]),
                dict(lattice).get(t, (lattice[0][1] if lattice else 0) - 0.45 * n) / n
                - (lattice[0][1] / n if lattice else 0),
                *[
                    sims(words, search[0][0].split()) if search else 0
                    for search in [cross, wordseg]
                ],
                *[
                    1.0 * bool(search and t == search[0][0])
                    for search in [cross, wordseg]
                ],
                *[
                    (
                        dict(search).get(t, (search[0][1] if search else 0) - 0.45 * n)
                        - (search[0][1] if search else 0)
                    )
                    / n
                    for search in [cross, wordseg]
                ],
                losses[j, : len(bseq[j]) + 1].max().item(),
                np.quantile(losses[j, : len(bseq[j]) + 1].numpy(), 0.8),
            ]
        )

    ev = np.column_stack(
        [
            verify_all(f, candidates, mode, tok)
            for f, mode in zip((mix_c, bf, mix_p), ("char", "bpe", "phones"))
        ]
    )
    av = np.asarray(x)
    extra = []
    for t in candidates:
        wc = t.split()
        extra.append(
            [sims(wc, z[0][0].split()) if z else 0 for z in (prevopts, directopts)]
            + [float(z and t == z[0][0]) if z else 0 for z in (prevopts, directopts)]
        )
    x = np.column_stack([av, ev, np.asarray(extra)]).tolist()
    result = dict(
        paths=candidates,
        x=x,
        n=n,
        greedy=[gr, grb],
        opts=top
        + [
            search[0][0] if search else ""
            for search in [lattice, cross, wordseg, prevopts, directopts]
        ],
    )

    if getattr(net, "local_frames", None) is not None:
        result["_localFrames"] = net.local_frames
    return result
