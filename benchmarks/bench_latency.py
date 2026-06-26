import os, sys, time, statistics

# Allow running from anywhere: put the repo root (parent of benchmarks/) on the
# import path and resolve data/model paths relative to it, not the cwd.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
from ranker import build_trie, build_bigrams, rank_candidates, tokenize

CORPUS_PATH = os.path.join(ROOT, "data/corpus.txt")
MODEL_PATH = os.path.join(ROOT, "models/char_lstm.pt")

class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embed_size=64, hidden_size=256, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    def forward(self, x, hidden=None):
        x = self.embedding(x); out, hidden = self.lstm(x, hidden); return self.fc(out), hidden

text = open(CORPUS_PATH, encoding='utf-8').read()
chars = sorted(list(set(text)))
char_to_idx = {ch: i for i, ch in enumerate(chars)}
model = CharLSTM(len(chars)); model.load_state_dict(torch.load(MODEL_PATH)); model.eval()
trie = build_trie(CORPUS_PATH); bigrams = build_bigrams(CORPUS_PATH)

# Simulate typing realistic sentences character-by-character, exactly like demo.py:
# each keystroke triggers one rank_candidates call with k=50.
sentences = [
    "mr darcy was very proud",
    "elizabeth could not help",
    "she was the most beautiful",
    "it is a truth universally",
]

def call(typed):
    words = tokenize(typed)
    if typed.endswith(" ") or typed == "":
        prefix = ""; prev = words[-1] if words else ""
    else:
        prefix = words[-1] if words else ""; prev = words[-2] if len(words) > 1 else ""
    if prefix or prev:
        rank_candidates(prev, typed, prefix, trie, bigrams, model, char_to_idx, k=50)

# warm up (first calls include lazy init / caching)
for _ in range(5):
    call("mr darcy was very pr")

timings = []
for s in sentences:
    typed = ""
    for ch in s:
        typed += ch
        t0 = time.perf_counter()
        call(typed)
        timings.append((time.perf_counter() - t0) * 1000)

timings.sort()
print(f"keystrokes measured: {len(timings)}")
print(f"min:    {timings[0]:.1f} ms")
print(f"median: {statistics.median(timings):.1f} ms")
print(f"mean:   {statistics.mean(timings):.1f} ms")
print(f"p95:    {timings[int(len(timings)*0.95)]:.1f} ms")
print(f"max:    {timings[-1]:.1f} ms")
