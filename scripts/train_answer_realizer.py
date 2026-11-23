"""Train a two-word-context neural surface language model from local corpus counts."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/talk_words.json.gz"
OUTPUT = ROOT / "models/answer_words.npz"
# Keep function words and relation heads distinct even when they are less
# frequent than names or other open-class words. Everything else shares a class.
GRAMMATICAL = """
a an the one some two of is are am be been have has had do does did don't
doesn't isn't aren't not both also as in on at by and or before after than
part component includes include contains contain classified considered described
situated located found meaning dictionary means mean same similar opposite close
examples example include capital city equivalent equal equals uses used currency
use come comes follows follow precedes precede have has share shares border
borders bordered greater less larger smaller taller shorter older younger heavier
lighter held up made indeed among between which with it yes no previously
""".split()


def observations(source):
    with gzip.open(source, "rt", encoding="utf8") as fp:
        data = json.load(fp)
    words, counts = data["words"], data["uni"]
    common = sorted(range(1, len(words)), key=lambda i: -counts[i])[:128]
    vocabulary = ["<boundary>", "<content>", *sorted(set(GRAMMATICAL) | {words[i] for i in common})]
    ids = {word: i for i, word in enumerate(vocabulary)}
    mapped = np.array([ids.get(word, 1) for word in words])
    mapped[0] = 0
    # Retaining entire source contexts for validation (before class mapping)
    # prevents an observed target for a context from reappearing in training.
    hist = [{}, {}]
    for a, b, c, n in data["tri"]:
        split = int((a * 1009 + b * 9173 + 53) % 19 == 0)
        ctx = int(mapped[a]), int(mapped[b])
        if ctx not in hist[split]:
            hist[split][ctx] = np.zeros(len(vocabulary), dtype="f")
        hist[split][ctx][mapped[c]] += n
    sets = [(np.asarray(list(group), dtype="i4"), np.stack(list(group.values()))) for group in hist]
    return vocabulary, sets


def train(source, output):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(331)
    torch.use_deterministic_algorithms(True)
    words, ((x, y), (vx, vy)) = observations(source)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(len(words), 20)
            self.hidden = nn.Linear(40, 48)
            self.decoder = nn.Linear(48, len(words))

        def forward(self, context):
            e = self.embedding(context).flatten(1)
            return self.decoder(torch.tanh(self.hidden(e)))

    net = Model()
    optim = torch.optim.AdamW(net.parameters(), lr=.009)
    x, y, vx, vy = (torch.as_tensor(v) for v in (x, y, vx, vy))
    # Downweight very frequent collapsed contexts. Retain the natural relative
    # frequency of each next word within its context.
    targets = y / y.sum(1, keepdim=True)
    weight = torch.sqrt(y.sum(1) / y.sum(1).mean())
    for epoch in range(36):
        if epoch in (17, 27):
            optim.param_groups[0]["lr"] *= .4
        for i in torch.randperm(len(x)).split(192):
            logp = net(x[i]).log_softmax(-1)
            loss = -(targets[i] * logp).sum(1).mul(weight[i]).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    with torch.no_grad():
        baseline = y.sum(0) + 1
        unigram = -((baseline / baseline.sum()).log() * vy).sum() / vy.sum()
        held = -(net(vx).log_softmax(-1) * vy).sum() / vy.sum()
        print(f"{len(words)} word classes; {len(x)} training contexts; {int(vy.sum())} held-out transitions.")
        print(f"Held-out mean negative log likelihood: unigram {unigram:.3f}, neural {held:.3f}.")
        values = dict(vocabulary=np.asarray(words), embedding=net.embedding.weight.numpy(),
                      hidden=net.hidden.weight.numpy().T, bias=net.hidden.bias.numpy(),
                      output=net.decoder.weight.numpy().T, intercept=net.decoder.bias.numpy())
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    train(args.counts, args.output)
