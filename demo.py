import curses
import time
import torch
import torch.nn as nn
import math

import autocomplete_cpp
from ranker import build_trie, build_bigrams, rank_candidates, top_n, tokenize

CORPUS_PATH = "data/corpus.txt"

# --- CharLSTM architecture, copied from notebooks/train_lstm.py ---
# (must match exactly what the saved state_dict was trained with)
class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embed_size=64, hidden_size=256, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden

# --- Rebuild char_to_idx from the corpus, exactly as training did ---
text = open(CORPUS_PATH, 'r', encoding='utf-8').read()
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}

# --- Reconstruct the model architecture, then load trained weights ---
model = CharLSTM(vocab_size)
model.load_state_dict(torch.load('models/char_lstm.pt'))
model.eval()

# --- Build Trie and Bigrams from the real corpus ---
trie = build_trie(CORPUS_PATH)
bigrams = build_bigrams(CORPUS_PATH)


# --- Demo render loop ---
def run_demo(stdscr):
    curses.curs_set(1)
    stdscr.nodelay(False)

    typed = ""        # everything typed so far, raw, as it appears on screen
    last_scores = {}  # cache from the most recent rank_candidates call

    while True:
        stdscr.clear()
        height, width = stdscr.getmaxyx()

        # NEW this session: only show the tail end of what's typed, so a
        # long/runaway line (e.g. a stuck key) can never wrap past row 0
        # and collide with the suggestion rows below it.
        display_text = f"Type: {typed}"
        if len(display_text) > width - 1:
            display_text = display_text[-(width - 1):]
        stdscr.addstr(0, 0, display_text)

        # tokenize() lowercases and strips punctuation, same as the corpus
        # was processed with — keeps the demo consistent with how the
        # Trie/Bigram/LSTM were all built and trained.
        words_so_far = tokenize(typed)

        # tokenize() drops empty/punctuation-only tokens entirely, so unlike
        # the old typed.split(" "), the last "word" here only exists once
        # an actual letter has been typed for it.
        if typed.endswith(" ") or typed == "":
            current_word_prefix = ""
            previous_word = words_so_far[-1] if words_so_far else ""
        else:
            current_word_prefix = words_so_far[-1] if words_so_far else ""
            previous_word = words_so_far[-2] if len(words_so_far) > 1 else ""

        # Previously: `if current_word_prefix:` skipped suggestions entirely
        # when empty. Now: also try when there's a previous_word to lean on,
        # even with no prefix typed yet — covers "just hit space, no letters
        # typed for the next word yet." The empty-prefix Trie-vs-Bigram
        # priority logic itself lives in ranker.py's get_candidates, not here.
        if current_word_prefix or previous_word:
            # Only re-run the full ranker when the prefix actually changed
            # since the last keystroke (e.g. not on a redundant repaint).
            # This doesn't change the per-keystroke cost when typing
            # forward — it still re-ranks on every new character — but
            # avoids paying it again for repeated/no-op key events.
            cache_key = (previous_word, typed, current_word_prefix)
            if cache_key != run_demo.last_key:
                # NEW this session: time the actual rank_candidates call,
                # so "feels slow" can be checked against real numbers
                # instead of guessed at.
                start = time.time()
                last_scores = rank_candidates(previous_word, typed, current_word_prefix,
                                               trie, bigrams, model, char_to_idx, k=50)
                elapsed = time.time() - start
                run_demo.last_key = cache_key
                run_demo.last_elapsed = elapsed

            suggestions = top_n(last_scores, n=5)
            for i, (word, score) in enumerate(suggestions):
                stdscr.addstr(2 + i, 2, f"{word}  ({score:.2f})")

            # NEW this session: show timing for the most recent actual
            # rank_candidates call. Row 8 assumes suggestions (rows 2-6 for
            # n=5) never reach that far — true now, but would need to move
            # if n is ever increased.
            if hasattr(run_demo, "last_elapsed"):
                stdscr.addstr(8, 2, f"[last rank_candidates: {run_demo.last_elapsed*1000:.0f}ms]")
        else:
            run_demo.last_key = None

        stdscr.refresh()

        ch = stdscr.getch()
        if ch == 27:  # ESC to quit
            break
        elif ch in (curses.KEY_BACKSPACE, 127, 8):
            typed = typed[:-1]
        elif ch == ord(' '):
            typed += ' '
        elif 32 <= ch <= 126:
            typed += chr(ch)


run_demo.last_key = None

if __name__ == "__main__":
    curses.wrapper(run_demo)