# Code map: Machine Translation Using Attention

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [data.py](../src/attentive/data.py) | Prepares the sentence pairs. | nothing else here |
| [model.py](../src/attentive/model.py) | The translator. | [data.py](#datapy) |
| [bleu.py](../src/attentive/bleu.py) | Scores translations. | nothing else here |
| [train.py](../src/attentive/train.py) | Trains one translator and scores it. | [bleu.py](#bleupy), [data.py](#datapy), [model.py](#modelpy) |
| [plots.py](../src/attentive/plots.py) | Draws where the model looks, and the results. | [data.py](#datapy), [model.py](#modelpy) |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## data.py

Prepares the sentence pairs.

Words that appear only once in the training text are replaced by `<rare>`. The marks `<start>` and `<end>` tell the writer when to begin, and let it decide when to stop.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`split()`](../src/attentive/data.py#L13) | Cuts a sentence into lower-case words and punctuation<br>*Takes* `text` | Both languages are treated in the same way | `load` |
| [`load()`](../src/attentive/data.py#L17) | Reads one part of the data<br>*Takes* `name` | Training, validation or test | `main` in plots.py, `main` in train.py, `ready` in plots.py |
| [`class Vocab`](../src/attentive/data.py#L22) | Gives every word a number | One for German and one for English | `main` in train.py |
| [`.__init__()`](../src/attentive/data.py#L23) | Counts the words and keeps those seen at least twice<br>*Takes* `texts`, `at_least=2` | Words seen only once cannot be learned well | runs when you create one |
| [`.__len__()`](../src/attentive/data.py#L27) | Says how many words there are | The model needs to know this | runs for `len(x)` |
| [`.number()`](../src/attentive/data.py#L30) | Turns words into numbers and adds an end mark<br>*Takes* `words` | The model must also learn when to stop | `main` in train.py |
| [`.words()`](../src/attentive/data.py#L33) | Turns numbers back into words<br>*Takes* `ids` | Stops at the end mark | `main` in train.py |
| [`pad()`](../src/attentive/data.py#L42) | Fills short sentences up to the same length<br>*Takes* `rows`, `device='cpu'` | A table needs rows of equal length | `cost` in train.py |

## model.py

The translator.

A `Translator` is used in two steps. `read` goes through the German sentence once and returns the notes. `step` writes a single word, and is called again and again. During training, `forward` does this for the whole sentence with the correct words. In real use, `translate` does it with the words that the model has chosen itself.

With `attention=False`, the notes are ignored and `step` always gets the same summary. Everything else stays as it is.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Table`](../src/attentive/model.py#L14) | Multiplies by a table of learned numbers | The basic building block | `Attention.__init__`, `GRU.__init__`, `Translator.__init__` |
| [`.__init__()`](../src/attentive/model.py#L17) | Fills it with small random numbers<br>*Takes* `n_in`, `n_out`, `bias=True` | Learning needs a starting point | runs when you create one |
| [`.forward()`](../src/attentive/model.py#L22) | Multiplies the input by the table and adds the shift<br>*Takes* `x` | Attention, the memory cells and the output are all built from this step | runs when you call the object, as in `x(...)` |
| [`class GRU`](../src/attentive/model.py#L26) | A memory cell with gates | Reads and writes sentences one word at a time | `Translator.__init__` |
| [`.__init__()`](../src/attentive/model.py#L29) | Creates one table for new words and one for the memory<br>*Takes* `n_in`, `size` | The memory table starts as a rotation, which helps it remember | runs when you create one |
| [`.forward()`](../src/attentive/model.py#L33) | Takes in one word and updates the memory<br>*Takes* `x`, `h` | The gates decide what to keep | runs when you call the object, as in `x(...)` |
| [`class Attention`](../src/attentive/model.py#L39) | Decides which German words matter right now | The heart of this project | `Translator.__init__` |
| [`.__init__()`](../src/attentive/model.py#L42) | Creates three small tables<br>*Takes* `reader`, `writer`, `size` | They turn notes and thoughts into scores | runs when you create one |
| [`.forward()`](../src/attentive/model.py#L46) | Scores every German word and mixes them by share<br>*Takes* `thought`, `notes`, `ready`, `real` | Also returns the shares, for the pictures | runs when you call the object, as in `x(...)` |
| [`class Translator`](../src/attentive/model.py#L53) | The whole model: reader, attention and writer | Can be built without attention, for comparison | `main` in train.py, `ready` in plots.py |
| [`.__init__()`](../src/attentive/model.py#L54) | Creates the word vectors, the reader, the attention and the writer<br>*Takes* `german`, `english`, `size=512`, `numbers=256`, `attention=True`, `drop=0.4` | The word vectors must not start too small, or learning is very slow | runs when you create one |
| [`.read()`](../src/attentive/model.py#L64) | Reads the German sentence in both directions<br>*Takes* `src` | Each word's note then knows its whole surroundings | `.forward()`, `translate` |
| [`.step()`](../src/attentive/model.py#L79) | Looks at the German, then scores every English word for one position<br>*Takes* `word`, `thought`, `source` | Training and translating share this step, so they cannot drift apart | `.forward()`, `translate` |
| [`.forward()`](../src/attentive/model.py#L86) | Runs through a whole sentence with the right answers given<br>*Takes* `src`, `tgt` | This is how it learns | runs when you call the object, as in `x(...)` |
| [`translate()`](../src/attentive/model.py#L97) | Writes a translation with beam search<br>*Takes* `model`, `src`, `beams=5`, `longest=50` | Keeps the best five unfinished sentences at every step | `main` in train.py, `show` in plots.py |

## bleu.py

Scores translations.

The counts are added up over all sentences first, and the score is calculated once at the end. A score for a single sentence would often be zero, because short sentences rarely have four correct words in a row.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`ngrams()`](../src/attentive/bleu.py#L6) | Lists every group of n words in a row<br>*Takes* `words`, `n` | The basis of the score | `bleu` |
| [`bleu()`](../src/attentive/bleu.py#L10) | Compares translations with human ones and gives one number<br>*Takes* `translations`, `references`, `longest=4` | From 0 to 100, higher is better | `main` in train.py |

## train.py

Trains one translator and scores it.

After each round, the model is checked on sentences that were kept aside, and the best version is used for the test. The correct answers are softened a little (`smooth=0.1`), so that the model does not become too sure of itself.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`batches()`](../src/attentive/train.py#L16) | Puts sentences of similar length together<br>*Takes* `pairs`, `size`, `rng=None` | Wastes less time on filler | `main` |
| [`cost()`](../src/attentive/train.py#L25) | Measures how surprised the model is by the right translation<br>*Takes* `model`, `pairs`, `pick`, `device`, `smooth=0.0` | This is what training reduces | `main` |
| [`main()`](../src/attentive/train.py#L31) | Trains, translates the test sentences and scores them | --no-attention trains the other version | you, from the command line |

## plots.py

Draws where the model looks, and the results.

The attention maps need the trained models from `artifacts/`. Each row of a map is one step of the writer, and its shares add up to 100%.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`ready()`](../src/attentive/plots.py#L19) | Loads a trained translator and both word lists<br>*Takes* `name` | The pictures and examples come from the saved model, with no new training | `main` |
| [`show()`](../src/attentive/plots.py#L26) | Draws the attention map of one sentence<br>*Takes* `ax`, `model`, `german`, `english`, `words` | Makes attention visible | `main` |
| [`main()`](../src/attentive/plots.py#L38) | Draws both pictures and prints some translations | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L14) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_attentive.py](../tests/test_attentive.py)**

- Bleu by hand
- Attention shares
- Gru matches pytorch
- Filler changes nothing
- Beam search finds the best sentence
- Learns to copy backwards
- Words
