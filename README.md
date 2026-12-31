# Machine Translation Using Attention

To translate a sentence, you look back at it. Before writing each English word, you check the German word it comes from. **Attention** gives a computer the same ability, and it is the idea that modern language models are built on.

This project builds a German to English translator from scratch, twice: once with attention, and once without. The difference is large.

![How it works](images/how-it-works.png)

*The percentages in this diagram are an illustration. The real ones are below.*

## Why this idea mattered so much

People have tried to translate with computers since the 1950s. First with dictionaries and grammar rules written by hand, then from the 1990s on with statistics about millions of translated sentences. In 2014 several teams showed that a neural network can do the whole job alone. It reads the sentence, turns it into a list of numbers, and writes the translation from that list.

There was one weakness. Every sentence had to fit into the same fixed list, whether it had 5 words or 50. In the same year, Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio had the idea of letting the writer look back at the original at every step. They called it attention. Two years later, Google Translate worked this way.

In 2017 a paper with the title *Attention Is All You Need* went one step further. It threw out the memory cells and kept only the attention. The result was the transformer, on which today's language models are built. So this project shows the step just before that.

### The words used on this page

| Term | Meaning |
|---|---|
| Reader (encoder) | the part that reads the German sentence |
| Writer (decoder) | the part that writes the English one, word by word |
| Note | what the reader remembers about one German word in its sentence |
| Share | how much attention one German word gets, in percent |
| BLEU | the usual score for translations, from 0 to 100 |

## Watching it look

Each row is an English word that the model wrote. The darker a square, the more it looked at that German word while writing.

![Where the model looks](results/looking.png)

Nobody told it which words belong together. Look at the first example. German puts the verb at the end: *gitarre spielt* is "guitar plays". When the model writes *playing*, it jumps to the end of the sentence, then comes back for *guitar*, then goes back further for *park*.

**The map also explains mistakes.** In the second example, *gespielt* means "played", but the model wrote *posing*. At that moment it was looking at *haben* ("have"), and hardly at *gespielt*.

### Attention with numbers

Suppose the German sentence has three words. The writer scores each of their notes, and gets 2.0, 0.5 and 0.1.

1. **Scores become shares.** Take *e* to the power of each score, and divide by the total. That gives 73%, 16% and 11%. They always add up to 100%.
2. **The notes are mixed by their shares.** If the notes were (1, 0), (0, 1) and (1, 1), the mix is 0.73 × (1, 0) + 0.16 × (0, 1) + 0.11 × (1, 1) = **(0.84, 0.27)**.

So the writer mostly gets the first note, with a little of the others. Nothing here is a hard decision. Every step is a smooth calculation, and that is why the network can learn where to look from its mistakes.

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

**How large is this part?** The attention adds 262,656 numbers to a model with 8.4 million, which is 3%. Training takes about a quarter longer. For that, the score rises from 22.7 to 34.7.

### 3. Write the English

The writer combines the mix with the word it wrote last, and scores all 5,898 English words. **Beam search** then keeps the best five unfinished sentences at every step. The word that looks best now can lead to a poor sentence.

![Beam search finds the better sentence](images/beam.png)

**Why not always take the best word?** In the picture, *a* looks better than *the* as a first word. But after *a*, no word fits really well. The path that begins with *the* ends with a higher chance: 0.4 × 0.9 = 0.36, against 0.5 × 0.4 = 0.20. Whoever decides too early never finds it. Beam search keeps several paths open and compares them later.

**How does it learn?** During training, the writer is always given the *correct* previous word, even if it would have chosen another one. This is called teacher forcing. Otherwise one early mistake would spoil the rest of the sentence, and there would be little to learn from it. In real use, nobody corrects the writer, so it has to live with its own choices.

### 4. Score the result

[bleu.py](src/attentive/bleu.py) counts how many words, pairs, triples and fours also appear in a human translation. For example:

| | Words | Pairs | Triples | Fours |
|---|---|---|---|---|
| Human: *the cat sat on the mat* | | | | |
| Model: *the cat sat on a mat* | 5 of 6 | 3 of 5 | 2 of 4 | 1 of 3 |

Combined, that is a BLEU of 53.7. One wrong word costs a lot, because it breaks every group it is part of.

The four numbers are multiplied, and the fourth root is taken: (5/6 × 3/5 × 2/4 × 1/3) ^ (1/4) = 0.537.

**Can you cheat?** Two rules prevent the obvious tricks. A word only counts as often as it appears in the human translation, so *the the the the* does not help. And a translation that is too short loses points. Writing only *the cat* would be fully correct, but it has 2 words in place of 6, so its score is multiplied by 0.14.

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

### Short and long sentences

| German words | Sentences | With attention | Without | Gap |
|---|---|---|---|---|
| up to 9 | 270 | 33.6 | 26.0 | 7.6 |
| 10 to 12 | 323 | 36.2 | 24.6 | 11.6 |
| 13 to 16 | 273 | 37.2 | 22.0 | 15.2 |
| over 16 | 134 | 29.9 | 18.1 | 11.8 |

Without attention, the score falls with every step in length. With attention, it even rises up to 16 words. Very long sentences are hard for both, partly because there are few of them in the training data.

## Where it goes wrong

- **Rare words.** Any word seen only once in training becomes `<rare>`. *Schwämmen und wassereimern* (sponges and buckets) came out as "`<rare>` and `<rare>`". Splitting words into pieces fixes this, as I show in [tokenisation-using-bpe-wordpiece-and-unigram](https://github.com/bhargav0823aus-rgb/tokenisation-using-bpe-wordpiece-and-unigram).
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

## Questions you might ask

**Is this the same attention as in ChatGPT?** The principle is the same: score, turn into shares, mix. In a transformer, every word looks at the other words of its own text, not only a writer at a foreign sentence. This happens many times in a row and in several ways at once. The names have changed too. What is called *thought*, *ready* and *notes* here is called query, key and value there.

**Why does the reader go in both directions?** German often reveals the important word at the end. In *er hat ihn gestern im Park gesehen*, only the last word says that somebody was *seen*. Reading from both sides gives every note a chance to know what is still to come.

**Is a BLEU of 34.7 good?** For short and similar sentences like these, it is decent. A person would not reach 100 either, because there are many correct translations and only one is in the key. BLEU is useful for comparing two systems on the same sentences, and not much more.

**What would come next?** Splitting rare words into pieces, so that nothing comes out as `<rare>`. After that, a small transformer trained on the same sentences, to see what the memory cells still contribute.

## Limits

- One random seed for each model.
- BLEU depends on how words are split and on capital letters. I use lower case and my own word splitting, so compare my two models with each other and not with published scores.

## Credits

- Bahdanau, Cho and Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2014), who had this idea first
- Papineni et al., *BLEU* (2002)
- Elliott et al., *Multi30K* (2016), from the [bentrevett/multi30k](https://huggingface.co/datasets/bentrevett/multi30k) copy
