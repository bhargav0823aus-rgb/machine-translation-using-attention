"""Read a German sentence, then write it in English one word at a time.

Without attention, the whole German sentence has to fit into one fixed list of numbers.
With attention, the writer can look back at every German word, and decides where to look before writing each word.

PyTorch supplies tensors and gradients. The memory cell, the attention and the search are written out here.
"""
import torch
from torch import nn

from .data import END, FILL, START


class Table(nn.Module):
    """A plain table of learned numbers to multiply by."""

    def __init__(self, n_in, n_out, bias=True):
        super().__init__()
        self.w = nn.Parameter(torch.empty(n_in, n_out).uniform_(-1, 1) * (6 / (n_in + n_out)) ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_out)) if bias else None

    def forward(self, x):
        return x @ self.w if self.b is None else x @ self.w + self.b


class GRU(nn.Module):
    """A memory cell with gates. I explain it step by step in rnn-gru-and-lstm-from-scratch."""

    def __init__(self, n_in, size):
        super().__init__()
        self.size, self.x, self.h = size, Table(n_in, 3 * size), nn.Parameter(torch.cat([nn.init.orthogonal_(torch.empty(size, size)) for _ in range(3)], 1))

    def forward(self, x, h):
        (x1, x2, x3), (h1, h2, h3) = self.x(x).chunk(3, -1), (h @ self.h).chunk(3, -1)
        reset, keep = torch.sigmoid(x1 + h1), torch.sigmoid(x2 + h2)
        return keep * h + (1 - keep) * torch.tanh(x3 + reset * h3)


class Attention(nn.Module):
    """Score every German word against what the writer is thinking, turn the scores into shares, and mix the words by share."""

    def __init__(self, reader, writer, size):
        super().__init__()
        self.from_reader, self.from_writer, self.score = Table(reader, size), Table(writer, size, bias=False), Table(size, 1, bias=False)

    def forward(self, thought, notes, ready, real):
        """notes: (sentences, German words, reader). ready: from_reader(notes), worked out once. real: False for filler."""
        scores = self.score(torch.tanh(ready + self.from_writer(thought)[:, None])).squeeze(2)
        share = scores.masked_fill(~real, -1e9).softmax(1)
        return (share[..., None] * notes).sum(1), share


class Translator(nn.Module):
    def __init__(self, german, english, size=512, numbers=256, attention=True, drop=0.4):
        super().__init__()
        half = size // 2
        # Starting these ten times smaller made learning several times slower: the words were too quiet to be heard.
        self.german, self.english = (nn.Parameter(torch.randn(n, numbers)) for n in (german, english))
        self.forwards, self.backwards = GRU(numbers, half), GRU(numbers, half)
        self.begin, self.writer = Table(size, size), GRU(numbers + size, size)
        self.attention = Attention(size, size, half) if attention else None
        self.mix, self.out, self.drop = Table(2 * size + numbers, numbers), Table(numbers, english), nn.Dropout(drop)

    def read(self, src):
        """Read the German sentence in both directions. Each word's note knows what came before it and what comes after."""
        x, real = self.drop(self.german[src]), src != FILL
        notes = []
        for cell, steps in ((self.forwards, range(src.shape[1])), (self.backwards, range(src.shape[1] - 1, -1, -1))):
            h, out = x.new_zeros(len(src), cell.size), [None] * src.shape[1]
            for t in steps:
                h = torch.where(real[:, t:t + 1], cell(x[:, t], h), h)  # filler leaves the memory unchanged
                out[t] = h
            notes.append(torch.stack(out, 1))
            last = h if len(notes) == 1 else torch.cat((last, h), 1)
        notes = torch.cat(notes, 2)
        ready = self.attention.from_reader(notes) if self.attention else None
        return {"notes": notes, "ready": ready, "real": real, "summary": last}, torch.tanh(self.begin(last))

    def step(self, word, thought, source):
        """Write one word. Returns scores for every English word, the new thought, and where it looked."""
        x = self.drop(self.english[word])
        seen, share = self.attention(thought, source["notes"], source["ready"], source["real"]) if self.attention else (source["summary"], None)
        thought = self.writer(torch.cat((x, seen), 1), thought)
        return self.out(self.drop(torch.tanh(self.mix(torch.cat((thought, seen, x), 1))))), thought, share

    def forward(self, src, tgt):
        """While learning, the writer is always given the correct previous word."""
        source, thought = self.read(src)
        out = []
        for t in range(tgt.shape[1] - 1):
            scores, thought, _ = self.step(tgt[:, t], thought, source)
            out.append(scores)
        return torch.stack(out, 1)


@torch.no_grad()
def translate(model, src, beams=5, longest=50):
    """Beam search: keep the best few unfinished sentences at every step, not only the single best one.

    src: one sentence. Returns the word numbers, and where the model looked for each word.
    """
    model.eval()
    source, thought = model.read(src.view(1, -1))
    source, thought = {k: None if v is None else v.expand(beams, *v.shape[1:]) for k, v in source.items()}, thought.expand(beams, -1)
    words, scores = torch.full((beams, 1), START, device=src.device), torch.full((beams,), -1e9, device=src.device)
    scores[0] = 0.0  # all beams start the same, so only the first one counts
    looks, done = torch.zeros(beams, 0, src.numel(), device=src.device), []
    for n in range(1, longest + 1):
        out, thought, share = model.step(words[:, -1], thought, source)
        total = scores[:, None] + out.log_softmax(1)
        scores, best = total.flatten().topk(beams)
        beam, word = best // out.shape[1], best % out.shape[1]
        words, thought = torch.cat((words[beam], word[:, None]), 1), thought[beam]
        if share is not None:
            looks = torch.cat((looks[beam], share[beam][:, None]), 1)
        for b in (word == END).nonzero().flatten().tolist():
            done.append((scores[b].item() / n, words[b, 1:].tolist(), looks[b]))  # average per word, or short ones would always win
            scores[b] = -1e9
        if len(done) >= beams:
            break
    if not done:
        done.append((0, words[0, 1:].tolist(), looks[0]))
    return max(done, key=lambda r: r[0])[1:]
