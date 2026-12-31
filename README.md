# Translate With Attention

<!-- series -->
*Project 16 of 20 in my NLP from scratch series. Previous: [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters) · next: [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature)*
<!-- /series -->

To translate a sentence, you look back at it. Before writing each English word, you check the German word it comes from. **Attention** gives a computer the same ability, and it is the idea that modern language models are built on.

This project builds a German to English translator from scratch, twice: once with attention, and once without. The difference is large.

![How it works](images/how-it-works.png)

*The percentages in this diagram are an illustration. The real ones are below.*

## Watching it look

Each row is an English word that the model wrote. The darker a square, the more it looked at that German word while writing.

![Where the model looks](results/looking.png)

Nobody told it which words belong together. Look at the first example. German puts the verb at the end: *gitarre spielt* is "guitar plays". When the model writes *playing*, it jumps to the end of the sentence, then comes back for *guitar*, then goes back further for *park*.

**The map also explains mistakes.** In the second example, *gespielt* means "played", but the model wrote *posing*. At that moment it was looking at *haben* ("have"), and hardly at *gespielt*.

## How the code works

Everything is in [model.py](src/attentive/model.py).

### 1. Read the German

A memory cell reads the sentence from left to right, and a second one from right to left. Each word gets a **note** that knows what came before it and what comes after.

### 2. Decide where to look

```python
scores = self.score(torch.tanh(ready + self.from_writer(thought)[:, None])).squeeze(2)
share = scores.masked_fill(~real, -1e9).softmax(1)
return (share[..., None] * notes).sum(1), share
```

In words: score every German note against what the writer is thinking. Turn the scores into shares that add up to 100%. Mix the notes by their shares.

**Without attention**, all of this is replaced by one fixed summary of the whole sentence. The writer gets the same list of numbers for every word, whether the sentence has 5 words or 25.

### 3. Write the English

The writer combines the mix with the word it wrote last, and scores all 5,898 English words. **Beam search** then keeps the best five unfinished sentences at every step. The word that looks best now can lead to a poor sentence.

### 4. Score the result

[bleu.py](src/attentive/bleu.py) counts how many words, pairs, triples and fours also appear in a human translation. For example:

| | Words | Pairs | Triples | Fours |
|---|---|---|---|---|
| Human: *the cat sat on the mat* | | | | |
| Model: *the cat sat on a mat* | 5 of 6 | 3 of 5 | 2 of 4 | 1 of 3 |

Combined, that is a BLEU of 53.7. One wrong word costs a lot, because it breaks every group it is part of.

## Results

Trained on 29,000 pairs of sentences that describe photos, and tested on 1,000 new ones. Both models had the same training.

![Results](results/scores.png)

| Model | BLEU, best word each time | BLEU, beam search | 95% interval |
|---|---|---|---|
| Without attention | 21.7 | 22.7 | 21.6 to 23.8 |
| **With attention** | 33.1 | **34.7** | 33.3 to 36.4 |

The gap is smallest on short sentences (8 points) and largest on those with 13 to 16 words (15 points). One fixed summary can hold a short sentence, but not a long one.

Some real translations:

| German | With attention | Without |
|---|---|---|
| eine familie spaziert durch einen park . | a family is walking through a park . ✓ | a family is walking through a park . ✓ |
| ein kleines mädchen läuft entlang einer küste . | a little girl runs along a shore . ✓ | a little girl walking down the **street** . |
| zwei typen und eine frau lächeln . | two guys and a woman smiling . ✓ | two **women** and a woman are smiling . |

## Where it goes wrong

- **Rare words.** Any word seen only once in training becomes `<rare>`. *Schwämmen und wassereimern* (sponges and buckets) came out as "`<rare>` and `<rare>`". Splitting words into pieces fixes this, as I show in [three-ways-to-split-words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words).
- **It guesses what is common.** *Der etwas anstarrt* ("who is staring at something") became "is **cooking** something". The sentence is fluent and wrong.
- **It only knows photo captions.** It has never seen a question, a joke or a news story.

**The most useful bug.** My first version scored 24.9, even with attention. The word vectors started ten times too small, so the words were too quiet to be heard and learning was very slow. After two rounds, the loss was 4.56 with the small start and 2.87 with the larger one, with nothing else changed.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 32 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                           # needs no data
python download.py                         # 5 MB
python -m attentive.train                  # about 6 minutes on a laptop GPU
python -m attentive.train --no-attention
python -m attentive.plots
```

One test teaches a small model to copy a sentence backwards, and checks that it looks at the **last** word first.

## Limits

- One random seed for each model.
- BLEU depends on how words are split and on capital letters. I use lower case and my own word splitting, so compare my two models with each other and not with published scores.

## Credits

- Bahdanau, Cho and Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2014), who had this idea first
- Papineni et al., *BLEU* (2002)
- Elliott et al., *Multi30K* (2016), from the [bentrevett/multi30k](https://huggingface.co/datasets/bentrevett/multi30k) copy

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. **Translate With Attention**: seq2seq with attention, BLEU (you are here)

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
