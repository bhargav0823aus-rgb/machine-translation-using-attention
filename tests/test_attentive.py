import math
from itertools import product

import pytest
import torch

from attentive.bleu import bleu
from attentive.data import END, START, Vocab, pad, split
from attentive.model import GRU, Attention, Translator, translate


def test_bleu_by_hand():
    ref = "the cat sat on the mat".split()
    assert bleu([ref], [ref]) == pytest.approx(100)
    guess = "the cat sat on a mat".split()  # 5 of 6 words, 3 of 5 pairs, 2 of 4 triples, 1 of 3 fours
    assert bleu([guess], [ref]) == pytest.approx(100 * (5 / 6 * 3 / 5 * 2 / 4 * 1 / 3) ** 0.25)
    assert bleu(["the the the the the".split()], [ref]) == 0
    assert bleu(["the cat sat on".split()], [ref]) == pytest.approx(100 * math.exp(1 - 6 / 4))  # all right, but too short


def test_attention_shares():
    torch.manual_seed(0)
    a, notes = Attention(6, 5, 4), torch.randn(2, 3, 6)
    real = torch.tensor([[True, True, True], [True, False, False]])
    mixed, share = a(torch.randn(2, 5), notes, a.from_reader(notes), real)
    assert torch.allclose(share.sum(1), torch.ones(2)) and share[1].tolist() == [1, 0, 0]  # never looks at filler
    assert torch.allclose(mixed[1], notes[1, 0]) and mixed.shape == (2, 6)


def test_gru_matches_pytorch():
    torch.manual_seed(0)
    mine, other = GRU(4, 5), torch.nn.GRUCell(4, 5)
    with torch.no_grad():
        other.weight_ih.copy_(mine.x.w.T), other.weight_hh.copy_(mine.h.T), other.bias_ih.copy_(mine.x.b), other.bias_hh.zero_()
    x, h = torch.randn(3, 4), torch.randn(3, 5)
    assert torch.allclose(mine(x, h), other(x, h), atol=1e-6)


@pytest.mark.parametrize("attention", [True, False])
def test_filler_changes_nothing(attention):
    torch.manual_seed(0)
    model = Translator(12, 12, 16, 8, attention).eval()
    short, tgt = [5, 6, END], torch.tensor([[START, 7, 8]])
    alone = model(pad([short]), tgt)
    padded = model(pad([short, [4, 5, 6, 7, 8, 9, END]]), tgt.expand(2, -1))[:1]
    assert torch.allclose(alone, padded, atol=1e-5)


def test_beam_search_finds_the_best_sentence():
    """With enough beams it must agree with trying every possible sentence of up to three words."""
    torch.manual_seed(3)
    model, src = Translator(8, 7, 12, 6).eval(), torch.tensor([4, 5, END])
    source, begin = model.read(src.view(1, -1))

    def average(words):
        thought, before, total = begin, START, 0.0
        for w in words:
            scores, thought, _ = model.step(torch.tensor([before]), thought, source)
            total, before = total + scores.log_softmax(1)[0, w].item(), w
        return total / len(words)

    with torch.no_grad():
        every = [list(p) + [END] for n in range(3) for p in product([i for i in range(7) if i != END], repeat=n)]
        best = max(every, key=average)
        assert average(translate(model, src, beams=300, longest=3)[0]) >= average(best) - 1e-5


def test_learns_to_copy_backwards():
    torch.manual_seed(0)
    model, step = Translator(10, 10, 64, 32, drop=0.0), None
    step = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(250):
        src = torch.randint(4, 10, (64, 5))
        tgt = torch.cat((torch.full((64, 1), START), src.flip(1), torch.full((64, 1), END)), 1)
        loss = torch.nn.functional.cross_entropy(model(src, tgt).flatten(0, 1), tgt[:, 1:].flatten())
        step.zero_grad()
        loss.backward()
        step.step()
    words, looks = translate(model, torch.tensor([4, 9, 6, 5, 8]))
    assert words == [8, 5, 6, 9, 4, END] and looks[0].argmax() == 4  # it looks at the last word first


def test_words():
    v = Vocab([split("Ein Hund. Ein Mann."), split("ein Hund")])
    assert v.words(v.number(split("Ein Hund schläft."))) == ["ein", "hund", "<rare>", "."]
