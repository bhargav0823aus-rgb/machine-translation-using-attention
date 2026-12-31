"""Show where the model looks while it translates, and how sentence length changes the result. Run train first."""
import json
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import END, RARE, load  # noqa: E402
from .model import Translator, translate  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def ready(name):
    saved = torch.load(f"artifacts/{name}.pt", map_location="cpu")
    model = Translator(len(saved["german"]), len(saved["english"]), attention=name == "with")
    model.load_state_dict(saved["state"])
    return model.eval(), {w: i for i, w in enumerate(saved["german"])}, saved["english"]


def show(ax, model, german, english, words):
    ids, looks = translate(model, torch.tensor([german.get(w, RARE) for w in words] + [END]))
    out = [english[i] if i != END else "(end)" for i in ids]
    ax.imshow(looks.numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(words) + 1), words + ["(end)"], rotation=40, ha="left")
    ax.set_yticks(range(len(out)), out)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return " ".join(out[:-1])


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    model, german, english = ready("with")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, text in zip(axes, ("ein mann , der in einem park gitarre spielt .", "zwei kinder haben im garten mit einem ball gespielt .")):
        print(text, "->", show(ax, model, german, english, text.split()))
    fig.tight_layout()
    fig.savefig("results/looking.png")

    runs = {n: json.loads(Path(f"results/{n}_attention.json").read_text()) for n in ("without", "with")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), width_ratios=[1, 1.25])
    for n, colour in (("without", GREY), ("with", BLUE)):
        h = runs[n]["history"]
        a.plot([x[0] for x in h], [x[2] for x in h], marker="o", color=colour, label=f"{n} attention")
    a.set(xlabel="Round", ylabel="Loss on held-back sentences", title="Learning")
    a.legend(frameon=False)
    groups = list(runs["with"]["by_german_length"])
    for i, (n, colour) in enumerate((("without", GREY), ("with", BLUE))):
        bars = b.bar([x + (i - 0.5) * 0.38 for x in range(len(groups))], [runs[n]["by_german_length"][g]["bleu"] for g in groups], 0.36, color=colour, label=f"{n} attention")
        b.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    b.set_xticks(range(len(groups)), [f"{g} words\n({runs['with']['by_german_length'][g]['sentences']} sentences)" for g in groups])
    b.set(ylabel="BLEU (higher is better)", title="Attention helps most on longer sentences", ylim=(0, 47))
    b.legend(frameon=False, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig("results/scores.png")

    test, mine, other = load("test"), *(json.loads(Path(f"artifacts/{n}.json").read_text(encoding="utf-8")) for n in ("with", "without"))
    for i in range(0, 1000, 71):
        print(f"\nDE   {' '.join(test[0][i])}\nREF  {' '.join(test[1][i])}\nWITH {mine[i]}\nNONE {other[i]}")


if __name__ == "__main__":
    main()
