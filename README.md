# Autocomplete Engine

A hybrid word-autocomplete system that blends three independent models into a
single ranking:

1. **Trie** (C++) — prefix matching with per-word frequency counts.
2. **Bigram model** (C++) — "what word usually follows the previous word?"
3. **Character-level LSTM** (PyTorch) — learned character transition patterns,
   scoring how plausible a candidate word is given the characters typed so far.

A hybrid ranker ([`ranker.py`](ranker.py)) normalizes each model's output into
log-probabilities, blends them with prefix-length-dependent weights, and returns
a single ranked candidate list. A live terminal demo ([`demo.py`](demo.py))
shows suggestions update as you type.

All models are trained/built from a single corpus: Jane Austen's *Pride and
Prejudice* (public domain, via Project Gutenberg).

## How it works

The ranker gathers candidate words from the Trie (by prefix) and the Bigram
model (by previous word), then scores every candidate under all three models:

- **Trie score** — `log(count(word) / total)` over the candidate set.
- **Bigram score** — `log(count(prev → word) / total followers of prev)`.
- **LSTM score** — sum of per-character log-probabilities for the candidate's
  characters, conditioned on everything typed so far.

The three log-probabilities are combined in a weighted sum. The weights shift
with how much prefix has been typed (`compute_weights`): with little or no
prefix, the Bigram and LSTM dominate; as the prefix grows, the Trie's exact
prefix match is trusted more. Words missing from a given model fall back to a
smoothed `1 / (total + 1)` probability, and the blend re-normalizes when the
Bigram model has no information about the previous word.

### Architecture

```text
data/corpus.txt
  |---> C++ Trie -------- candidates + counts ----\
  |---> C++ Bigram ------ candidates + counts -----+---> ranker.py ---> demo.py
  `---> train_lstm.py ---> char_lstm.pt ---> scores only /
```

The Trie and Bigram define the candidate universe. The LSTM never generates
words; it only re-ranks known candidates before the final suggestions are
displayed.

## Project structure

```
.
├── ranker.py            # Hybrid ranker — combines all three models
├── demo.py              # Live terminal autocomplete demo (curses)
├── test_ranker.py       # Ranker test cases / sanity checks
├── setup.py             # Builds the C++ extension (autocomplete_cpp)
├── requirements.txt
├── src/                 # C++ sources
│   ├── trie.cpp / trie.h
│   ├── bigram.cpp / bigram.h
│   ├── bindings.cpp     # pybind11 bindings -> autocomplete_cpp module
│   ├── tokenizer.cpp    # standalone tokenizer demo
│   ├── trie_test.cpp    # standalone C++ test programs
│   └── bigram_test.cpp
├── notebooks/
│   └── train_lstm.py    # Trains the character-level LSTM
├── models/
│   └── char_lstm.pt     # Trained LSTM weights (committed for convenience)
└── data/
    └── corpus.txt       # Pride and Prejudice (Project Gutenberg)
```

## Setup

Requires Python 3.9+ and a C++17 compiler (clang or g++). The known-good
development environment is framework Python 3.13.7 on macOS.

Run every command below from the repository root. The current scripts resolve
`data/` and `models/` relative to the working directory.

```bash
# Install dependencies using the same interpreter used for the build
python3 -m pip install -r requirements.txt

# Build the C++ extension (Trie + Bigram) in place
python3 setup.py build_ext --inplace
```

The build compiles `src/trie.cpp`, `src/bigram.cpp`, and `src/bindings.cpp` into
an `autocomplete_cpp` module next to the Python files. The compiled binary is
platform- and Python-version-specific, so it is **not** committed.

The equivalent direct macOS build command is:

```bash
clang++ -O3 -Wall -shared -std=c++17 \
  $(python3 -m pybind11 --includes) \
  src/trie.cpp src/bigram.cpp src/bindings.cpp \
  -undefined dynamic_lookup \
  -o "autocomplete_cpp$(python3-config --extension-suffix)"
```

## Running

```bash
# Live demo — type and watch suggestions update (press ESC to quit)
python3 demo.py

# Run the ranker test cases
python3 test_ranker.py

# Measure per-keystroke ranking latency (simulates real typing, k=50)
python3 benchmarks/bench_latency.py
```

> The demo uses Python's `curses`, which works on macOS and Linux. On Windows,
> run it under WSL or install `windows-curses`.

The pre-trained LSTM weights (`models/char_lstm.pt`) are included, so the demo
runs immediately after the build step above.

## Retraining the LSTM (optional)

```bash
python3 notebooks/train_lstm.py
```

This reads `data/corpus.txt`, trains the character-level LSTM, and overwrites
`models/char_lstm.pt`. The architecture (`CharLSTM`) must match the copy used in
`demo.py` / `test_ranker.py` for the saved weights to load.

## Data & licensing

- **Project code** is released under the [MIT License](LICENSE).
- **`data/corpus.txt`** is *Pride and Prejudice* by Jane Austen, obtained from
  [Project Gutenberg](https://www.gutenberg.org/). The work is in the public
  domain in the United States; the original Project Gutenberg header and license
  are retained in the file. If you redistribute the corpus outside the US, check
  your local copyright laws, and note that the "Project Gutenberg" trademark
  carries its own terms (see the license text inside the file).
