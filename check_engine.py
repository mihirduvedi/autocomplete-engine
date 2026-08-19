import math
from unittest.mock import patch

import torch

from engine import AutocompleteEngine, filter_repeating_candidates
from notebooks.train_lstm import CharLSTM as TrainingCharLSTM
from ranker import (
    LSTM_CONTEXT_WINDOW,
    compute_score,
    compute_weights,
    get_bigram_scores,
    get_lstm_scores,
    get_untyped_suffix,
    normalize_bigram_scores,
    normalize_lstm_context,
    rank_candidates,
    score_word,
)

engine = AutocompleteEngine()

assert len(engine.char_to_idx) == 99
assert engine.model.training is False
assert engine.trie is not None
assert engine.trie.getCount("darcy") == 385
assert engine.bigrams is not None
assert engine.bigrams["mr"]["darcy"] > 0

training_model = TrainingCharLSTM(len(engine.char_to_idx))
engine_parameter_shapes = {
    name: tuple(parameter.shape)
    for name, parameter in engine.model.state_dict().items()
}
training_parameter_shapes = {
    name: tuple(parameter.shape)
    for name, parameter in training_model.state_dict().items()
}
assert training_parameter_shapes == engine_parameter_shapes

sample_text = "dar"
input_ids = [engine.char_to_idx[ch] for ch in sample_text]
input_tensor = torch.tensor([input_ids], dtype=torch.long)

with torch.inference_mode():
    logits, hidden = engine.model(input_tensor)

hidden_state, cell_state = hidden

assert input_tensor.shape == (1, 3)
assert input_tensor.dtype == torch.long
assert logits.shape == (1, 3, 99)
assert hidden_state.shape == (2, 1, 256)
assert cell_state.shape == (2, 1, 256)

assert engine._parse_text("") == ("", "")
assert engine._parse_text("dar") == ("", "dar")
assert engine._parse_text("mr dar") == ("mr", "dar")
assert engine._parse_text("mr ") == ("mr", "")
assert engine._parse_text("pride and pre") == ("and", "pre")
assert engine._parse_text("pride and ") == ("and", "")

assert get_untyped_suffix("prejudice", "pre") == "judice"
assert get_untyped_suffix("prejudice", "") == "prejudice"
assert get_untyped_suffix("pre", "pre") == ""

expected_suffix_score = score_word(
    engine.model,
    "pride and pre",
    "judice",
    engine.char_to_idx,
)

lstm_scores = get_lstm_scores(
    {"prejudice"},
    "pride and pre",
    "pre",
    engine.model,
    engine.char_to_idx,
)

assert set(lstm_scores) == {"prejudice"}
assert lstm_scores["prejudice"] == expected_suffix_score
assert expected_suffix_score < 0
assert engine.model.training is False

print("LSTM suffix-scoring checks passed.")

score_word_calls = []


def recording_score_word(
    model,
    previous_chars,
    candidate_suffix,
    char_to_idx,
    prepared_context=None,
):
    score_word_calls.append((previous_chars, candidate_suffix))
    return score_word(
        model,
        previous_chars,
        candidate_suffix,
        char_to_idx,
        prepared_context,
    )


with (
    patch(
        "ranker.get_candidates",
        return_value=["pre", "prejudice"],
    ),
    patch("ranker.get_bigram_scores", return_value={}),
    patch(
        "ranker.score_word",
        side_effect=recording_score_word,
    ),
):
    ranker_scores = rank_candidates(
        "and",
        "pride and pre",
        "pre",
        engine.trie,
        engine.bigrams,
        engine.model,
        engine.char_to_idx,
        k=50,
    )

assert "prejudice" in ranker_scores
assert "pre" not in ranker_scores
assert score_word_calls == [
    ("pride and pre", "judice"),
]
assert "".join(score_word_calls[0]) == "pride and prejudice"
assert engine.model.training is False

print("Ranker suffix-routing regression passed.")

assert engine.suggest("", n=5) == []
assert engine.suggest("dar", n=0) == []

dar_suggestions = engine.suggest("dar", n=5)

assert len(dar_suggestions) <= 5
assert dar_suggestions[0][0] == "darcy"
assert engine.model.training is False

print("Facade boundary and truncation checks passed.")
print("Suggestions for 'dar':", dar_suggestions)

da_suggestions = engine.suggest("da", n=5)

assert 0 < len(da_suggestions) <= 5
assert da_suggestions[0][0] == "darcy"
assert engine.model.training is False

print("Current-word facade check passed.")
print("Suggestions for 'da':", da_suggestions)

mr_suggestions = engine.suggest("mr ", n=5)

assert 0 < len(mr_suggestions) <= 5
assert mr_suggestions[0][0] == "darcy"
assert engine.model.training is False

print("Next-word facade check passed.")
print("Suggestions for 'mr ':", mr_suggestions)

controlled_scores = {
    "alpha": 1.0,
    "beta": 2.0,
    "gamma": 3.0,
}

with patch(
    "engine.rank_candidates",
    return_value=controlled_scores,
) as mocked_rank_candidates:
    controlled_suggestions = engine.suggest("dar", n=2)

mocked_rank_candidates.assert_called_once_with(
    "",
    "dar",
    "dar",
    engine.trie,
    engine.bigrams,
    engine.model,
    engine.char_to_idx,
    k=engine.candidate_limit,
)
assert controlled_suggestions == [
    ("gamma", 3.0),
    ("beta", 2.0),
]

print("Facade candidate-limit separation check passed.")

uncapped_bigram_counts = {
    "alpha": 60,
    "beta": 30,
    "gamma": 10,
}

with (
    patch(
        "ranker.get_candidates",
        return_value=["alpha", "beta"],
    ),
    patch(
        "ranker.get_bigram_scores",
        return_value=uncapped_bigram_counts,
    ),
    patch(
        "ranker.normalize_bigram_scores",
        wraps=normalize_bigram_scores,
    ) as mocked_normalize_bigrams,
    patch(
        "ranker.get_lstm_scores",
        return_value={"alpha": -1.0, "beta": -1.0},
    ),
):
    capped_bigram_scores = rank_candidates(
        "context",
        "context ",
        "",
        engine.trie,
        engine.bigrams,
        engine.model,
        engine.char_to_idx,
        k=2,
    )

assert set(capped_bigram_scores) == {"alpha", "beta"}
mocked_normalize_bigrams.assert_called_once_with(
    {"alpha": 60, "beta": 30},
    external_total=100,
)

print("Uncapped Bigram denominator check passed.")


class UniformModel:
    def eval(self):
        return self

    def __call__(self, input_tensor, hidden=None):
        batch_size, sequence_length = input_tensor.shape
        logits = torch.zeros((batch_size, sequence_length, 3))
        return logits, None


uniform_model = UniformModel()
uniform_char_to_idx = {"a": 0, "b": 1, "c": 2}


class RecordingContextModel:
    def __init__(self):
        self.input_shapes = []

    def eval(self):
        return self

    def __call__(self, input_tensor, hidden=None):
        self.input_shapes.append(tuple(input_tensor.shape))
        batch_size, sequence_length = input_tensor.shape
        logits = torch.zeros((batch_size, sequence_length, 3))
        return logits, None


recording_context_model = RecordingContextModel()
bounded_context_scores = get_lstm_scores(
    {"ab", "ac"},
    "a" * (LSTM_CONTEXT_WINDOW + 50),
    "a",
    recording_context_model,
    uniform_char_to_idx,
)

assert set(bounded_context_scores) == {"ab", "ac"}
assert recording_context_model.input_shapes == [
    (1, LSTM_CONTEXT_WINDOW),
]

one_character_score = score_word(
    uniform_model,
    "a",
    "b",
    uniform_char_to_idx,
)
two_character_score = score_word(
    uniform_model,
    "a",
    "bc",
    uniform_char_to_idx,
)

assert math.isclose(
    one_character_score,
    math.log(1 / 3),
    abs_tol=1e-7,
)
assert math.isclose(
    two_character_score,
    one_character_score,
    abs_tol=1e-7,
)

try:
    score_word(
        uniform_model,
        "a",
        "",
        uniform_char_to_idx,
    )
except ValueError as error:
    assert str(error) == "candidate_suffix must not be empty"
else:
    raise AssertionError("score_word accepted an empty suffix")

assert compute_weights(0) == (0.0, 0.8, 0.2)
assert all(
    math.isclose(actual, expected)
    for actual, expected in zip(
        compute_weights(3),
        (0.8, 0.1, 0.1),
    )
)

redistributed_score = compute_score(
    "candidate",
    0.6,
    {"candidate": -2.0},
    engine.trie,
    1,
    0.2,
    {},
    0,
    0.2,
    {"candidate": -4.0},
)
assert math.isclose(redistributed_score, -2.5)

with (
    patch(
        "ranker.get_candidates",
        return_value=["trie_only", "shared"],
    ),
    patch(
        "ranker.get_bigram_scores",
        return_value={"bigram_only": 4, "shared": 6},
    ),
    patch(
        "ranker.get_lstm_scores",
        return_value={
            "trie_only": -1.0,
            "bigram_only": -1.0,
            "shared": -1.0,
        },
    ),
):
    union_scores = rank_candidates(
        "context",
        "context ",
        "",
        engine.trie,
        engine.bigrams,
        engine.model,
        engine.char_to_idx,
        k=50,
    )

assert set(union_scores) == {
    "trie_only",
    "bigram_only",
    "shared",
}

print("Ranker semantic regression batch passed.")

unsupported_ascii = '"\'<=>@\\`|~'
unsupported_context = f"hello{unsupported_ascii} da"
normalized_context = normalize_lstm_context(
    unsupported_context,
    engine.char_to_idx,
)

assert len(normalized_context) == len(unsupported_context)
assert normalized_context == (
    "hello"
    + (" " * len(unsupported_ascii))
    + " da"
)
assert all(ch in engine.char_to_idx for ch in normalized_context)

unsupported_suggestions = engine.suggest(
    "hello~ da",
    n=5,
)
assert 0 < len(unsupported_suggestions) <= 5
assert engine.model.training is False

print("Unsupported LSTM context normalization check passed.")

exact_prefix_bigram_counts = {
    "pre": 70,
    "prejudice": 30,
}

with (
    patch(
        "ranker.get_candidates",
        return_value=["pre", "prejudice"],
    ),
    patch(
        "ranker.get_bigram_scores",
        return_value=exact_prefix_bigram_counts,
    ),
    patch(
        "ranker.normalize_bigram_scores",
        wraps=normalize_bigram_scores,
    ) as mocked_exact_prefix_normalizer,
    patch(
        "ranker.get_lstm_scores",
        return_value={"prejudice": -1.0},
    ),
):
    exact_prefix_scores = rank_candidates(
        "and",
        "pride and pre",
        "pre",
        engine.trie,
        engine.bigrams,
        engine.model,
        engine.char_to_idx,
        k=50,
    )

assert set(exact_prefix_scores) == {"prejudice"}
mocked_exact_prefix_normalizer.assert_called_once_with(
    exact_prefix_bigram_counts,
    external_total=100,
)

synthetic_bigrams = {
    "known": {
        "alpha": 5,
    },
}
assert get_bigram_scores("unseen", "z", synthetic_bigrams) == {}
assert get_bigram_scores("known", "z", synthetic_bigrams) == {}

print("Bigram policy checks passed.")

cycle_text = (
    "little of the world and the whole party were to be a very "
    "little of "
)
cycle_candidates = [
    ("the", -1.0),
    ("his", -2.0),
]
assert filter_repeating_candidates(
    cycle_text,
    "",
    cycle_candidates,
) == [("his", -2.0)]

cycle_suggestions = engine.suggest(cycle_text, n=5)
assert cycle_suggestions
assert "the" not in {
    word
    for word, _ in cycle_suggestions
}

generated_words = ["little"]
generated_text = "little "
generated_trigrams = set()

for _ in range(40):
    generated_suggestions = engine.suggest(generated_text, n=5)
    assert generated_suggestions

    next_word = generated_suggestions[0][0]
    if len(generated_words) >= 2:
        next_trigram = tuple(generated_words[-2:] + [next_word])
        assert next_trigram not in generated_trigrams
        generated_trigrams.add(next_trigram)

    generated_words.append(next_word)
    generated_text += f"{next_word} "

print("No-repeat trigram checks passed.")

print("Suffix checks passed.")
print("Text parsing checks passed.")
print("Initialization checks passed.")
print("Input IDs:", input_ids)
print("Input tensor:", input_tensor)
print("Input tensor shape:", input_tensor.shape)
print("Logits shape:", logits.shape)
print("Hidden-state shape:", hidden_state.shape)
print("Cell-state shape:", cell_state.shape)
print("Trie count for 'darcy':", engine.trie.getCount("darcy"))
print(
    "Bigram count for 'mr' -> 'darcy':",
    engine.bigrams["mr"]["darcy"],
)
