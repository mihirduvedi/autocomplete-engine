import json
from pathlib import Path

import torch
import torch.nn as nn

from ranker import (
    build_bigrams,
    build_trie,
    rank_candidates,
    tokenize,
    top_n,
)


NO_REPEAT_NGRAM_SIZE = 3
RECENT_TEXT_WINDOW = 2000


def filter_repeating_candidates(
    text,
    current_word_prefix,
    ranked_candidates,
    ngram_size=NO_REPEAT_NGRAM_SIZE,
):
    words = tokenize(text[-RECENT_TEXT_WINDOW:])

    if current_word_prefix and words:
        completed_words = words[:-1]
    else:
        completed_words = words

    history_length = ngram_size - 1
    if len(completed_words) < history_length:
        return ranked_candidates

    recent_history = completed_words[-history_length:]
    existing_ngrams = {
        tuple(completed_words[start:start + ngram_size])
        for start in range(len(completed_words) - ngram_size + 1)
    }
    return [
        (word, score)
        for word, score in ranked_candidates
        if tuple(recent_history + [word]) not in existing_ngrams
    ]


class CharLSTM(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_size=64,
        hidden_size=256,
        num_layers=2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(
            embed_size,
            hidden_size,
            num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden


class AutocompleteEngine:
    def __init__(
        self,
        corpus_path="data/corpus.txt",
        model_path="models/char_lstm.pt",
        vocab_path="models/char_vocab.json",
        candidate_limit=50,
    ):
        if candidate_limit <= 0:
            raise ValueError("candidate_limit must be positive")

        project_root = Path(__file__).resolve().parent

        self.corpus_path = (project_root / corpus_path).resolve()
        self.model_path = (project_root / model_path).resolve()
        self.vocab_path = (project_root / vocab_path).resolve()
        self.candidate_limit = candidate_limit

        self.trie = None
        self.bigrams = None
        self.model = None
        self.char_to_idx = None

        self._load_lstm()
        self.trie = build_trie(self.corpus_path)
        self.bigrams = build_bigrams(self.corpus_path)

    def _load_lstm(self):
        vocab_json = self.vocab_path.read_text(encoding="utf-8")
        self.char_to_idx = json.loads(vocab_json)

        self.model = CharLSTM(len(self.char_to_idx))

        state_dict = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=True,
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _parse_text(self, text):
        words = tokenize(text[-RECENT_TEXT_WINDOW:])

        if text.endswith(" ") or not words:
            current_word_prefix = ""
            previous_word = words[-1] if words else ""
        else:
            current_word_prefix = words[-1]
            previous_word = words[-2] if len(words) > 1 else ""

        return previous_word, current_word_prefix

    def suggest(self, text, n=5):
        """Return up to n ranked (word, score) suggestions for text."""
        if not text or n <= 0:
            return []

        previous_word, current_word_prefix = self._parse_text(text)

        scores = rank_candidates(
            previous_word,
            text,
            current_word_prefix,
            self.trie,
            self.bigrams,
            self.model,
            self.char_to_idx,
            k=self.candidate_limit,
        )

        ranked_candidates = top_n(scores, n=len(scores))
        non_repeating_candidates = filter_repeating_candidates(
            text,
            current_word_prefix,
            ranked_candidates,
        )

        return non_repeating_candidates[:n]
