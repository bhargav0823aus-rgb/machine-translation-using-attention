import json
import os
import re
from collections import Counter
from pathlib import Path

import torch

DATA = Path(os.environ.get("DATA_DIR", "data"))
FILL, RARE, START, END = 0, 1, 2, 3


def split(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def load(name):
    rows = [json.loads(line) for line in (DATA / f"multi30k_{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    return [split(r["de"]) for r in rows], [split(r["en"]) for r in rows]


class Vocab:
    def __init__(self, texts, at_least=2):
        self.names = ["", "<rare>", "<start>", "<end>"] + [w for w, c in Counter(w for t in texts for w in t).most_common() if c >= at_least]
        self.index = {w: i for i, w in enumerate(self.names)}

    def __len__(self):
        return len(self.names)

    def number(self, words):
        return [self.index.get(w, RARE) for w in words] + [END]

    def words(self, ids):
        out = []
        for i in ids:
            if i == END:
                break
            out.append(self.names[i])
        return out


def pad(rows, device="cpu"):
    width = max(map(len, rows))
    return torch.tensor([r + [FILL] * (width - len(r)) for r in rows], device=device)
