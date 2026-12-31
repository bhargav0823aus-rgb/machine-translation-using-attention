"""Train one translator, with or without attention, and score it."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from .bleu import bleu
from .data import FILL, START, Vocab, load, pad
from .model import Translator, translate


def batches(pairs, size, rng=None):
    """Sentences of similar length go together, which wastes less time on filler."""
    order = sorted(range(len(pairs)), key=lambda i: (len(pairs[i][0]) + (rng.random() * 3 if rng else 0), len(pairs[i][1])))
    out = [order[i:i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(out)
    return out


def cost(model, pairs, pick, device, smooth=0.0):
    src, tgt = pad([pairs[i][0] for i in pick], device), pad([[START] + pairs[i][1] for i in pick], device)
    scores = model(src, tgt)
    return torch.nn.functional.cross_entropy(scores.flatten(0, 1), tgt[:, 1:].flatten(), ignore_index=FILL, label_smoothing=smooth)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--rounds", type=int, default=12)
    a = p.parse_args()
    name = "without" if a.no_attention else "with"
    torch.manual_seed(0)
    device, rng = "cuda" if torch.cuda.is_available() else "cpu", random.Random(0)
    text = {s: load(s) for s in ("train", "val", "test")}
    german, english = Vocab(text["train"][0]), Vocab(text["train"][1])
    data = {s: [(german.number(d), english.number(e)) for d, e in zip(*t)] for s, t in text.items()}
    model = Translator(len(german), len(english), attention=not a.no_attention).to(device)
    step, start, best, history = torch.optim.Adam(model.parameters(), 2e-3), time.time(), (1e9, None, 0), []
    updates = a.rounds * (len(data["train"]) // 256 + 1)
    plan = torch.optim.lr_scheduler.LambdaLR(step, lambda t: min((t + 1) / 100, 0.05 + 0.95 * (1 + math.cos(math.pi * t / updates)) / 2))
    for r in range(1, a.rounds + 1):
        model.train()
        total, groups = 0.0, batches(data["train"], 256, rng)
        for pick in groups:
            loss = cost(model, data["train"], pick, device, smooth=0.1)
            step.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            step.step()
            plan.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            check = [cost(model, data["val"], pick, device).item() for pick in batches(data["val"], 128)]
        history.append([r, round(total / len(groups), 3), round(sum(check) / len(check), 3)])
        print(name, "attention", history[-1], f"{time.time() - start:.0f}s", flush=True)
        if history[-1][2] < best[0]:
            best = (history[-1][2], {k: v.clone() for k, v in model.state_dict().items()}, r)
    model.load_state_dict(best[1])
    seconds = round(time.time() - start)
    out = {}
    for beams in (1, 5):
        out[beams] = [english.words(translate(model, torch.tensor(d, device=device), beams)[0]) for d, _ in data["test"]]
    references = text["test"][1]
    groups = {"up to 9": (0, 9), "10 to 12": (10, 12), "13 to 16": (13, 16), "over 16": (17, 999)}
    by_length = {}
    for g, (low, high) in groups.items():
        pick = [i for i, d in enumerate(text["test"][0]) if low <= len(d) <= high]
        by_length[g] = {"sentences": len(pick), "bleu": round(bleu([out[5][i] for i in pick], [references[i] for i in pick]), 2)}
    draws = random.Random(0)
    scores = sorted(bleu([out[5][i] for i in pick], [references[i] for i in pick]) for pick in (draws.choices(range(len(references)), k=len(references)) for _ in range(300)))
    report = {"attention": not a.no_attention, "train": len(data["train"]), "german_words": len(german), "english_words": len(english),
              "numbers_learned": sum(q.numel() for q in model.parameters()), "seconds": seconds, "history": history, "best_round": best[2],
              "bleu_greedy": round(bleu(out[1], references), 2), "bleu_beam5": round(bleu(out[5], references), 2),
              "bleu_beam5_95ci": [round(scores[7], 2), round(scores[292], 2)], "by_german_length": by_length}
    Path("results").mkdir(exist_ok=True), Path("artifacts").mkdir(exist_ok=True)
    Path(f"results/{name}_attention.json").write_text(json.dumps(report, indent=2))
    Path(f"artifacts/{name}.json").write_text(json.dumps([" ".join(t) for t in out[5]], ensure_ascii=False), encoding="utf-8")
    torch.save({"state": model.state_dict(), "german": german.names, "english": english.names}, f"artifacts/{name}.pt")
    print({k: v for k, v in report.items() if k != "history"})


if __name__ == "__main__":
    main()
