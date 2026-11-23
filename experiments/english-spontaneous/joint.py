"""Open BPE prefix search using both conditional text probabilities and all CTC alignments."""

import numpy as np, torch


def joint_candidates(frames, net, tok, memory, beam=6, alpha=0.75):
    tcount, labels = frames.shape
    blank = frames[:, 0]
    zero = -1e12
    empty_n = np.full(tcount, zero)
    empty_b = np.cumsum(blank, dtype=np.float64)
    # label tuple, acoustic nonblank and blank alphas, sum of attention log probabilities
    hyps = [((), empty_n, empty_b, 0.0)]
    ends = {}
    bos = labels
    eos = labels + 1
    maximum = min(100, max(5, round(tcount * 0.4) + 3))
    for step in range(maximum):
        inputs = torch.tensor([[bos, *s] for s, _, _, _ in hyps], dtype=torch.long)
        with torch.inference_mode():
            att = (
                net.score(
                    memory.expand(len(hyps), -1, -1),
                    torch.ones((len(hyps), tcount), dtype=torch.bool),
                    inputs,
                )[:, -1]
                .log_softmax(-1)
                .numpy()
            )
        menus = []
        for j, (seq, rn, rb, lp_att) in enumerate(hyps):
            if seq:
                total_end = np.logaddexp(rn[-1], rb[-1])
                score = (
                    alpha * total_end
                    + (1 - alpha) * (lp_att + att[j, eos])
                    + 0.14 * len(seq)
                )
                form = tok.decode(seq)
                if form:
                    ends[form] = max(score, ends.get(form, zero))
            # Focus new symbol probability on the frame on which the prefix is first completed.
            previous = np.r_[0.0 if not seq else zero, np.logaddexp(rn[:-1], rb[:-1])]
            prefix = np.logaddexp.reduce(previous[:, None] + frames, axis=0)
            if seq:
                last = seq[-1]
                prefix[last] = np.logaddexp.reduce(
                    np.r_[zero, rb[:-1]] + frames[:, last]
                )
            score = (
                alpha * prefix
                + (1 - alpha) * (lp_att + att[j, :labels])
                + 0.14 * (len(seq) + 1)
            )
            score[0] = zero
            chosen = np.argpartition(score, -beam)[-beam:]
            for k in chosen:
                menus.append((score[k], j, int(k), prefix[k]))
        if not menus:
            break
        order = sorted(menus, reverse=True)[:beam]
        # Adding a token cannot make a CTC prefix or attention path more probable.
        if ends and step > 2 and max(ends.values()) > order[0][0] + 1.0:
            break
        pnext = []
        for _, j, label, _ in order:
            seq, pn, pb, score = hyps[j]
            phi = np.logaddexp(pn, pb) if not seq or seq[-1] != label else pb
            parents = np.r_[0.0 if not seq else zero, phi[:-1]]
            Nr = np.empty(tcount)
            Br = np.empty(tcount)
            nold = bold = zero
            for i, (p, c, bl) in enumerate(zip(parents, frames[:, label], blank)):
                n, b = np.logaddexp(nold, p) + c, np.logaddexp(nold, bold) + bl
                Nr[i] = n
                Br[i] = b
                nold = n
                bold = b
            pnext.append((seq + (label,), Nr, Br, score + att[j, label]))
        hyps = pnext
    return sorted(ends.items(), key=lambda kv: kv[1], reverse=True)[:12]
