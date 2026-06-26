import torch
import torch.nn as nn
import math

import autocomplete_cpp
from ranker import build_trie, build_bigrams, rank_candidates, top_n, get_bigram_scores

CORPUS_PATH = "data/corpus.txt"

# --- CharLSTM architecture, copied from notebooks/train_lstm.py ---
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

# --- Test 1: clean case ---
previous_word = "mr"
previous_chars = "mr darcy was very pr"
current_word_prefix = "pr"

scores = rank_candidates(previous_word, previous_chars, current_word_prefix,
                          trie, bigrams, model, char_to_idx, k=50)

print(f"Candidates for prefix '{current_word_prefix}' after '{previous_word}':")
for word, score in top_n(scores, n=10):
    print(f"  {word}: {score:.4f}")

# --- Test 2: edge case — previous_word never seen in corpus (total == 0) ---
print("\n--- Edge case: previous_word never seen in corpus ---")
previous_word_unseen = "qzxw"
previous_chars_edge = "the qzxw pr"
current_word_prefix = "pr"

scores_edge = rank_candidates(previous_word_unseen, previous_chars_edge, current_word_prefix,
                               trie, bigrams, model, char_to_idx, k=50)

print(f"Candidates for prefix '{current_word_prefix}' after unseen word '{previous_word_unseen}':")
for word, score in top_n(scores_edge, n=10):
    print(f"  {word}: {score:.4f}")

# --- Test 3: edge case — Trie topK truncation, word pulled in via Bigram ---
print("\n--- Edge case: Trie topK truncation, word pulled in via Bigram ---")
previous_word_common = "of"
previous_chars_edge2 = "it was the talk of th"
current_word_prefix_edge2 = "th"

scores_edge2 = rank_candidates(previous_word_common, previous_chars_edge2, current_word_prefix_edge2,
                                trie, bigrams, model, char_to_idx, k=5)

print(f"Candidates for prefix '{current_word_prefix_edge2}' after '{previous_word_common}' (k=5):")
for word, score in top_n(scores_edge2, n=15):
    print(f"  {word}: {score:.4f}")

for w in ["thorough", "though", "the"]:
    print(f"{w}: count = {trie.getCount(w)}")

# --- Test 4: edge case — Bigram has data for previous_word, but a candidate word never followed it ---
print("\n--- Edge case: Bigram has data for previous_word, but a candidate word never followed it ---")
previous_word_3 = "very"
previous_chars_edge3 = "she was very pr"
current_word_prefix_edge3 = "pr"

scores_edge3 = rank_candidates(previous_word_3, previous_chars_edge3, current_word_prefix_edge3,
                                trie, bigrams, model, char_to_idx, k=50)

print(f"Candidates for prefix '{current_word_prefix_edge3}' after '{previous_word_3}':")
for word, score in top_n(scores_edge3, n=10):
    print(f"  {word}: {score:.4f}")

bigram_counts_3 = bigrams["very"] if "very" in bigrams else {}
print(f"\nbigram_total for 'very': {sum(bigram_counts_3.values())}")
print(f"distinct words following 'very': {len(bigram_counts_3)}")
for w in ["proud", "pretty", "present"]:
    print(f"  '{w}' count following 'very': {bigram_counts_3.get(w, 0)}")

# --- Test 5: edge case — Bigram cap engages with close-count candidates (not one dominant winner) ---
print("\n--- Edge case: Bigram cap with closely-competing candidates ---")
previous_word_5 = "and"
previous_chars_edge5 = "she stayed with her sister and a"
current_word_prefix_edge5 = "a"

scores_edge5 = rank_candidates(previous_word_5, previous_chars_edge5, current_word_prefix_edge5,
                                trie, bigrams, model, char_to_idx, k=50)

print(f"Candidates for prefix '{current_word_prefix_edge5}' after '{previous_word_5}' (k=50):")
for word, score in top_n(scores_edge5, n=10):
    print(f"  {word}: {score:.4f}")

bigram_counts_5 = get_bigram_scores(previous_word_5, current_word_prefix_edge5, bigrams)
print(f"\ntotal filtered candidates: {len(bigram_counts_5)}, true total: {sum(bigram_counts_5.values())}")
for w in ["as", "a", "after", "at", "all", "aunt"]:
    print(f"  '{w}' count following 'and': {bigram_counts_5.get(w, 0)}")