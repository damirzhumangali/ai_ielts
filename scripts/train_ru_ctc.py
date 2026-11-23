"""Train the second Russian acoustic network using utterance-level CTC and frame supervision."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ru_word_acoustic as acoustic
from scripts.train_ru_word_acoustic import align, load_data


class TemporalPhones(nn.Module):
    """Dilated temporal convolutions with separate phone and CTC heads."""
    def __init__(self, features, width=80):
        super().__init__()
        self.input = nn.Linear(features, width)
        self.blocks = nn.ModuleList(nn.Linear(3 * width, width) for _ in range(4))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.blocks)
        self.frame = nn.Linear(width, len(acoustic.LABELS))
        self.ctc = nn.Linear(width, len(acoustic.LABELS))

    def forward(self, features):
        values = F.relu(self.input(features))
        for i, (layer, norm) in enumerate(zip(self.blocks, self.norms)):
            dilation = 2 ** i
            padded = F.pad(values, (0, 0, dilation, dilation))
            window = torch.cat((padded[:, :-2*dilation], values, padded[:, 2*dilation:]), dim=-1)
            residual = F.dropout(F.gelu(layer(window)), .12, self.training)
            values = norm(values + residual)
        return self.frame(values), self.ctc(values)


def prepare_rows(opts):
    with np.load(opts.teacher, allow_pickle=False) as archive:
        teacher = {key:archive[key].astype("f") for key in archive.files}
    rows = []
    for words, _, original, alternate, _, _ in load_data(opts):
        target = np.array([phone for word in words for phone in acoustic.phones(word)], dtype="int64")
        alignment = align(acoustic.emissions(original, teacher), words)
        if len(target) and alignment is not None and len(original) >= 5:
            rows.append((original[::2].copy(), alternate[::2].copy(), alignment[::2].astype("int64"), target))
    return rows


def batch_tensors(rows, mean, scale, rng):
    inputs, frame_targets, transcripts = [], [], []
    for original, alternate, alignment, phones in rows:
        features = original if rng.random() < .5 else alternate
        if rng.random() < .55:
            indices = np.arange(0, len(features), rng.uniform(.83, 1.18)).astype(int)
            features, alignment = features[indices], alignment[indices]
        inputs.append(torch.from_numpy((features - mean) / scale))
        frame_targets.append(torch.from_numpy(alignment))
        transcripts.append(torch.from_numpy(phones))
    pad = nn.utils.rnn.pad_sequence
    return (pad(inputs, batch_first=True), pad(frame_targets, batch_first=True, padding_value=-100),
            torch.cat(transcripts), torch.tensor(list(map(len, inputs))), torch.tensor(list(map(len, transcripts))))


def train(opts):
    rng = np.random.default_rng(733)
    torch.manual_seed(733)
    torch.set_num_threads(3)
    rows = prepare_rows(opts)
    print(f"Training on {len(rows)} utterances", flush=True)
    sample = np.concatenate([row[0][::5] for row in rows])
    mean, scale = sample.mean(axis=0), np.maximum(sample.std(axis=0), .05)
    model = TemporalPhones(len(mean))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
    by_length = sorted(range(len(rows)), key=lambda i:len(rows[i][0]))
    for epoch in range(16):
        batches = []
        for offset in range(0, len(rows), 80):
            group = rng.permutation(by_length[offset:offset+80])
            batches.extend(group[j:j+16] for j in range(0, len(group), 16))
        rng.shuffle(batches)
        loss_sum = 0.
        for group in batches:
            x, targets, transcript, lengths, target_lengths = batch_tensors([rows[j] for j in group], mean, scale, rng)
            frame, ctc = model(x + torch.randn_like(x) * .06)
            frame_loss = F.cross_entropy(frame.flatten(0, 1), targets.flatten(), ignore_index=-100)
            sequence_loss = F.ctc_loss(ctc.log_softmax(-1).transpose(0, 1), transcript, lengths, target_lengths,
                                       blank=0, zero_infinity=True)
            loss = frame_loss + min(.65, .12 + epoch * .1) * sequence_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4)
            optimizer.step()
            loss_sum += float(loss.detach())
        if epoch == 10:
            for group in optimizer.param_groups:
                group["lr"] *= .5
        print(epoch + 1, round(loss_sum / len(batches), 3), flush=True)
    # The frame head bootstraps training. Runtime decoding needs only the CTC head.
    weights = {k:v.detach().numpy().astype("float16") for k,v in model.state_dict().items()
               if not k.startswith("frame.")}
    temp = opts.output.with_suffix(".pending.npz")
    np.savez_compressed(temp, mean=mean, std=scale, **weights)
    temp.replace(opts.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, default=acoustic.MODEL.with_name("ru_ctc.npz"))
    train(parser.parse_args())
