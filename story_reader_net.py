"""Small randomly initialized question and story encoder with an extractive answer head."""
import math

import torch
from torch import nn

from story_reader_features import QUESTION_FEATURES, TOKEN_FEATURES
from story_reader_contrast import CONTRAST_FEATURES
from story_event_data import ROLES, STAGES


def decoding_scores(scores, readings):
    """Keep compound numerals intact in answers to questions about amounts.

    Training still scores all the fragments, including explicit hard negatives.
    """
    numeric = [QUESTION_FEATURES.index(name) for name in ("money", "quantity", "duration", "age")]
    edges = [13 + CONTRAST_FEATURES.index(name) for name in ("split_number_left", "split_number_right")]
    masked = scores.clone()
    for index, reading in enumerate(readings):
        if reading.question[numeric].any():
            cut = torch.from_numpy(reading.context[:, edges].any(axis=1))
            if not cut.all():
                masked[index, :len(cut)].masked_fill_(cut, -1.e4)
        # If the ranker selects an amount from an unambiguous expectation /
        # payment pair, decode the member bound to the stage in the question.
        # Preserve the model's abstention margin and ignore unrelated spans.
        if len(reading.numeric_pairs) == 1:
            wanted, other = reading.numeric_pairs[0]
            if masked[index].argmax().item() == other:
                masked[index, wanted] = masked[index, other]
                masked[index, other] = -1.e4
    return masked


def batch(readings):
    b = len(readings)
    length = max(len(r.pieces) for r in readings)
    count = max(len(r.spans) for r in readings)
    pieces = torch.zeros(b, length, 12, dtype=torch.long)
    tags = torch.zeros(b, length, len(TOKEN_FEATURES) + 4)
    question = torch.zeros(b, len(QUESTION_FEATURES))
    qmask = torch.zeros(b, length, dtype=torch.bool)
    spans = torch.zeros(b, count, 6, dtype=torch.long)
    context = torch.zeros(b, count, readings[0].context.shape[1])
    valid = torch.zeros(b, count, dtype=torch.bool)
    for i, r in enumerate(readings):
        n, k = len(r.pieces), len(r.spans)
        pieces[i, :n] = torch.from_numpy(r.pieces)
        tags[i, :n] = torch.from_numpy(r.tags)
        question[i] = torch.from_numpy(r.question)
        qmask[i, :r.question_size] = True
        spans[i, :k] = torch.from_numpy(r.spans)
        context[i, :k] = torch.from_numpy(r.context)
        valid[i, :k] = True
    return pieces, tags, question, qmask, spans, context, valid


class SpanReader(nn.Module):
    def __init__(self, vocabulary, hidden=48):
        super().__init__()
        tag_dim = len(TOKEN_FEATURES) + 4
        q_dim = len(QUESTION_FEATURES)
        self.pieces = nn.Embedding(vocabulary, hidden, padding_idx=0)
        self.tags = nn.Linear(tag_dim, hidden)
        self.encoder = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=hidden*2,
                                                  dropout=.18, batch_first=True)
        positions = torch.arange(256).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, hidden, 2) * (-math.log(10000.) / hidden))
        position = torch.zeros(256, hidden)
        position[:, ::2] = (positions * frequency).sin()
        position[:, 1::2] = (positions * frequency).cos()
        self.register_buffer("position", position)
        self.query = nn.Linear(q_dim + hidden, hidden)
        span_dim = 13 + len(CONTRAST_FEATURES) + 5 * tag_dim
        self.candidate = nn.Linear(span_dim + 3 * hidden, hidden)
        self.score = nn.Linear(hidden, 1)
        self.unknown = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.span_types = nn.Linear(span_dim, q_dim)
        self.story_types = nn.Linear(tag_dim, q_dim)
        self.span_question = nn.Linear(q_dim, hidden)
        self.roles = nn.Linear(hidden, len(ROLES))
        self.stages = nn.Linear(hidden, len(STAGES))
        self.ask_role = nn.Linear(hidden + q_dim, len(ROLES))
        self.ask_stage = nn.Linear(hidden + q_dim, len(STAGES))
        self.event_word = nn.Linear(hidden + tag_dim, hidden)

    def forward(self, pieces, tags, question, qmask, spans, context, valid, *, supervise=False):
        words = self.pieces(pieces).sum(2) / pieces.ne(0).sum(2, keepdim=True).clamp_min(1).sqrt()
        # Mask whole lexical embeddings while training. Surface and relation
        # features remain available for an unfamiliar name or object at test time.
        if self.training:
            keep = torch.rand_like(words[:, :, :1]) >= .25
            words = words * keep / .75
        length = pieces.ne(0).any(2)
        words = self.encoder(words + self.tags(tags) + .2 * self.position[:words.size(1)],
                             src_key_padding_mask=~length)
        qwords = (words * qmask.unsqueeze(-1)).sum(1) / qmask.sum(1, keepdim=True)
        query = self.query(torch.cat((qwords, question), dim=-1)).tanh()

        idx = torch.arange(pieces.size(0))[:, None]
        left, right, prev, following, window_left, window_right = spans.unbind(dim=2)
        raw = torch.cat((tags, words), dim=-1)
        anchors = (self.event_word(raw).tanh() * query[:, None]).sum(-1)
        anchors = anchors.masked_fill(qmask | ~length, -1.e4)
        anchor_mass = nn.functional.pad(anchors.softmax(1).cumsum(1), (1, 0))
        local = (anchor_mass[idx, window_right + 1] - anchor_mass[idx, window_left]).clamp_min(1.e-6)
        density = local / (window_right - window_left + 1)
        cumulative = nn.functional.pad(raw.cumsum(1), (0, 0, 1, 0))
        averages = (cumulative[idx, right + 1] - cumulative[idx, left]) / (right - left + 1).unsqueeze(-1)
        values = torch.cat((context, raw[idx, left], raw[idx, right], averages,
                            tags[idx, prev], tags[idx, following]), dim=-1)
        encoded = self.candidate(values)
        candidate = (encoded + self.span_question(question)[:, None]).tanh()
        slots = encoded.tanh()
        roles, stages = self.roles(slots), self.stages(slots)
        request = torch.cat((qwords, question), dim=-1)
        ask_role, ask_stage = self.ask_role(request), self.ask_stage(request)
        types = torch.cat((context, tags[idx, left], tags[idx, right], averages[:, :, :tags.size(-1)],
                           tags[idx, prev], tags[idx, following]), dim=-1)
        scores = (self.score(candidate).squeeze(-1) + (candidate * query[:, None]).sum(-1)
                  + (self.span_types(types) * question[:, None]).sum(-1)
                  + (roles * ask_role.softmax(-1)[:, None]).sum(-1)
                  + .5 * (stages * ask_stage.softmax(-1)[:, None]).sum(-1)
                  + .65 * (density * (length & ~qmask).sum(1, keepdim=True)).clamp_min(1.e-5).log())
        scores = scores.masked_fill(~valid, -1.e4)
        strongest = candidate[idx[:, 0], scores.argmax(1)]
        available_types = tags.masked_fill(qmask.unsqueeze(-1), 0).amax(1)
        null = (self.unknown(torch.cat((query, strongest), dim=1)).squeeze(-1)
                + (self.story_types(available_types) * question).sum(-1))
        if supervise:
            return scores, null, ask_role, ask_stage, roles, stages, valid, anchors
        return scores, null
