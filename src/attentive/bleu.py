"""BLEU: how many of the translation's words, pairs, triples and fours also appear in the reference?"""
import math
from collections import Counter


def ngrams(words, n):
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def bleu(translations, references, longest=4):
    """One score for the whole set, from 0 to 100."""
    right, made = [0] * longest, [0] * longest
    for t, r in zip(translations, references):
        for n in range(longest):
            a, b = ngrams(t, n + 1), ngrams(r, n + 1)
            right[n] += sum((a & b).values())  # "the the the" cannot score three times if the reference has one "the"
            made[n] += sum(a.values())
    if min(right) == 0:
        return 0.0
    length, wanted = sum(map(len, translations)), sum(map(len, references))
    too_short = min(1.0, math.exp(1 - wanted / length))  # otherwise, writing only the safest words would pay off
    return 100 * too_short * math.exp(sum(math.log(a / b) for a, b in zip(right, made)) / longest)
