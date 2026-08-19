# Autocomplete Engine

A hybrid word-autocomplete system that combines three models:

1. **Trie** (C++) — prefix matches with per-word frequency counts.
2. **Bigram model** (C++) — words observed after the previous word.
3. **Character LSTM** (PyTorch) — character-level plausibility conditioned on
   the latest 100 typed characters.

`AutocompleteEngine` is the public facade. It loads the model and its persisted
character vocabulary, builds the Trie and Bigram data once, parses typed text,
and returns one ranked suggestion list:

```python
from engine import AutocompleteEngine

engine = AutocompleteEngine()
suggestions = engine.suggest("mr dar", n=5)
```

All three models use Jane Austen's *Pride and Prejudice* from Project Gutenberg.

## How ranking works

For each call to `suggest(text, n=5)`, the engine:

1. Separates the immediately previous word from the unfinished current prefix.
2. Collects up to `candidate_limit=50` candidates from the Trie and Bigram
   model.
3. Removes a candidate exactly equal to the typed prefix because accepting it
   would add no characters.
4. Scores each remaining full candidate under all available models.
5. Filters candidates that would repeat an earlier three-word sequence in the
   recent context.
6. Returns the best `n` `(word, score)` tuples.

The internal candidate limit and returned result count are intentionally
separate. A broad candidate pool gives the hybrid ranker more words to compare
before the public API truncates the display list.

### Component scores

- **Trie:** `log(count(word) / total)` over the candidate set. A candidate
  missing from the Trie receives a smoothed fallback.
- **Bigram:** `log(count(previous → word) / total matching followers)`. Capping
  the candidate dictionary does not cap this denominator. An exact-prefix
  no-op candidate is not returned, but its observed count remains real
  probability mass in the denominator.
- **LSTM:** mean per-character log probability for only the untyped suffix. For
  typed prefix `"pre"` and candidate `"prejudice"`, the full word remains the
  score key while the LSTM scores `"judice"` after the existing context. The
  mean avoids automatically penalizing longer candidates merely for containing
  more characters. The latest 100 context characters are encoded once per
  suggestion call, and the resulting hidden state is reused across candidate
  suffixes so latency does not grow with the full session history.

User-entered context characters absent from the trained vocabulary are replaced
one-for-one with spaces before LSTM scoring. Corpus-derived candidate suffixes
remain strict because they must match the model's persisted vocabulary.

### Weights

With an empty prefix, the engine is predicting a new word and uses:

```text
Trie: 0.0    Bigram: 0.8    LSTM: 0.2
```

As a prefix grows, Trie weight increases to a maximum of `0.8`; the remaining
weight is split between Bigram and LSTM. If Bigram provides no useful comparison
because the previous word is unseen or no follower matches the prefix, its
weight redistributes across Trie and LSTM.

The weighted sum is a ranking score, not a calibrated probability.

## Architecture

```text
                         models/char_vocab.json
                         models/char_lstm.pt
                                  |
data/corpus.txt                  LSTM
     |                            |
     +--> C++ Trie -----+         |
     +--> C++ Bigram ---+--> AutocompleteEngine.suggest(text, n)
                                   |
                            ranked (word, score) tuples
                                   |
                                demo.py
```

The Trie and Bigram model define the candidate universe. The LSTM does not
generate words; it re-ranks candidates already known to those sources.

## Project structure

```text
.
├── engine.py                 # Public AutocompleteEngine facade and CharLSTM
├── ranker.py                 # Trie, Bigram, LSTM, and hybrid scoring
├── demo.py                   # Live curses terminal consumer
├── check_engine.py           # Assertion-based engine/ranker regression suite
├── check_demo.py             # Terminal-free demo integration suite
├── test_ranker.py            # Exploratory ranker scenarios and score output
├── save_vocab.py             # Safe vocabulary restore/verification utility
├── benchmarks/
│   └── bench_latency.py      # Public-facade per-keystroke benchmark
├── notebooks/
│   └── train_lstm.py         # Training and paired artifact persistence
├── models/
│   ├── char_lstm.pt          # Trained state dict
│   └── char_vocab.json       # Character-to-ID mapping paired with the model
├── src/                      # C++ Trie, Bigram, bindings, and native tests
├── data/
│   └── corpus.txt
├── setup.py
└── requirements.txt
```

## Setup

Requires Python 3.9+ and a C++17 compiler. The known-good development
environment is framework Python 3.13.7 on macOS.

Run these commands from the repository root with the same interpreter:

```bash
python3 -m pip install -r requirements.txt
python3 setup.py build_ext --inplace
```

The build produces a platform- and Python-version-specific
`autocomplete_cpp` extension beside the Python modules. Compiled binaries are
not committed.

Equivalent direct macOS build command:

```bash
clang++ -O3 -Wall -shared -std=c++17 \
  $(python3 -m pybind11 --includes) \
  src/trie.cpp src/bigram.cpp src/bindings.cpp \
  -undefined dynamic_lookup \
  -o "autocomplete_cpp$(python3-config --extension-suffix)"
```

## Running

```bash
# Live wrapping demo; use UP/DOWN to select, ENTER to accept, and ESC to quit
python3 demo.py

# Assertion-based behavioral validation
python3 check_engine.py
python3 check_demo.py

# Exploratory score output
python3 test_ranker.py

# Per-keystroke public-facade latency
python3 benchmarks/bench_latency.py
```

The demo uses Python's `curses`. On Windows, run it under WSL or install
`windows-curses`.

## Model and vocabulary artifacts

`models/char_lstm.pt` stores learned tensors but not the meaning of each
character ID. `models/char_vocab.json` stores that semantic mapping. Matching
tensor shapes are not enough: the two files must come from the same training
run.

The included pretrained pair lets the demo run immediately after building the
C++ extension.

### Retraining

```bash
python3 notebooks/train_lstm.py
```

The training script reconstructs the current architecture and writes the state
dict and vocabulary together after every epoch. When resuming, it refuses to
load a checkpoint whose saved vocabulary differs from the corpus-derived
mapping.

`python3 save_vocab.py` can restore a missing vocabulary file or verify the
existing one. It refuses to overwrite an existing mapping with different IDs;
changed corpora require a fresh paired training run.

## Data and licensing

- Project code is released under the [MIT License](LICENSE).
- `data/corpus.txt` is *Pride and Prejudice* by Jane Austen, obtained from
  [Project Gutenberg](https://www.gutenberg.org/). The work is in the public
  domain in the United States; the original Project Gutenberg header and
  license remain in the file. If redistributing the corpus outside the US,
  check local copyright law and the trademark terms in the retained license.
