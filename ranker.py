import string
import math

import torch

import autocomplete_cpp


LSTM_CONTEXT_WINDOW = 100


def tokenize(text):
    cleaned = text.translate(
        str.maketrans(
            string.punctuation,
            " " * len(string.punctuation),
        )
    )
    return cleaned.lower().split()


def build_trie(corpus_path):
    with open(corpus_path, encoding="utf-8") as corpus_file:
        text = corpus_file.read()

    words = tokenize(text)
    trie = autocomplete_cpp.Trie()
    for word in words:
        trie.insert(word)

    return trie


def build_bigrams(corpus_path):
    with open(corpus_path, encoding="utf-8") as corpus_file:
        text = corpus_file.read()

    words = tokenize(text)
    return autocomplete_cpp.buildBigrams(words)


def get_candidates(
    current_word_prefix,
    trie,
    previous_word=None,
    bigrams=None,
    k=10,
):
    if (
        current_word_prefix == ""
        and previous_word is not None
        and bigrams is not None
    ):
        bigram_candidates = get_bigram_scores(previous_word, current_word_prefix, bigrams)
        if bigram_candidates:
            # Bigram has real data for this previous word, so use it as the
            # candidate pool. Trie weight is already zero for an empty prefix.
            top_bigram_words = top_n(bigram_candidates, n=k)
            return [word for word, _ in top_bigram_words]

        # The previous word was unseen, or none of its followers matched the
        # prefix. Fall back to the Trie's generic top-k candidate pool.
        return trie.topK(current_word_prefix, k)

    return trie.topK(current_word_prefix, k)


def get_bigram_scores(previous_word, current_word_prefix, bigrams):
    if previous_word not in bigrams:
        return {}

    next_word_counts = bigrams[previous_word]

    filtered = {}
    for word, count in next_word_counts.items():
        if word.startswith(current_word_prefix):
            filtered[word] = count

    return filtered


def get_untyped_suffix(candidate_word, current_word_prefix):
    if not candidate_word.startswith(current_word_prefix):
        raise ValueError(
            "candidate_word must start with current_word_prefix"
        )

    return candidate_word[len(current_word_prefix):]


def normalize_lstm_context(previous_chars, char_to_idx):
    return "".join(
        ch if ch in char_to_idx else " "
        for ch in previous_chars
    )


def prepare_lstm_context(
    model,
    previous_chars,
    char_to_idx,
):
    model.eval()

    bounded_previous_chars = previous_chars[-LSTM_CONTEXT_WINDOW:]
    normalized_previous_chars = normalize_lstm_context(
        bounded_previous_chars,
        char_to_idx,
    )

    if not normalized_previous_chars:
        raise ValueError("previous_chars must not be empty")

    context_tensor = torch.tensor(
        [[char_to_idx[ch] for ch in normalized_previous_chars]],
        dtype=torch.long,
    )

    with torch.inference_mode():
        context_output, context_hidden = model(context_tensor)

    first_suffix_logits = context_output[0, -1, :]
    return first_suffix_logits, context_hidden


def get_lstm_scores(
    candidates,
    previous_chars,
    current_word_prefix,
    model,
    char_to_idx,
):
    if not candidates:
        return {}

    prepared_context = prepare_lstm_context(
        model,
        previous_chars,
        char_to_idx,
    )
    lstm_log_probs = {}

    for word in candidates:
        candidate_suffix = get_untyped_suffix(
            word,
            current_word_prefix,
        )
        lstm_log_probs[word] = score_word(
            model,
            previous_chars,
            candidate_suffix,
            char_to_idx,
            prepared_context,
        )

    return lstm_log_probs


# Score the untyped suffix using mean log probability per character.
def score_word(
    model,
    previous_chars,
    candidate_suffix,
    char_to_idx,
    prepared_context=None,
):
    if not candidate_suffix:
        raise ValueError("candidate_suffix must not be empty")

    model.eval()

    if prepared_context is None:
        prepared_context = prepare_lstm_context(
            model,
            previous_chars,
            char_to_idx,
        )

    first_suffix_logits, context_hidden = prepared_context
    first_suffix_probabilities = torch.softmax(
        first_suffix_logits,
        dim=0,
    )

    log_probability = math.log(
        first_suffix_probabilities[
            char_to_idx[candidate_suffix[0]]
        ].item()
    )

    if len(candidate_suffix) > 1:
        continuation_tensor = torch.tensor(
            [
                [
                    char_to_idx[ch]
                    for ch in candidate_suffix[:-1]
                ]
            ],
            dtype=torch.long,
        )

        with torch.inference_mode():
            continuation_output, _ = model(
                continuation_tensor,
                context_hidden,
            )

        for position, ch in enumerate(candidate_suffix[1:]):
            logits = continuation_output[0, position, :]
            probabilities = torch.softmax(logits, dim=0)
            log_probability += math.log(
                probabilities[char_to_idx[ch]].item()
            )

    return log_probability / len(candidate_suffix)


def normalize_trie_scores(candidates, trie):
    counts = {word: trie.getCount(word) for word in candidates}
    total = sum(counts.values())

    if total == 0:
        return {}, total

    log_probs = {}
    for word, count in counts.items():
        if count == 0:
            continue

        probability = count / total
        log_probs[word] = math.log(probability)

    return log_probs, total


def normalize_bigram_scores(bigram_counts, external_total=None):
    total = (
        external_total
        if external_total is not None
        else sum(bigram_counts.values())
    )

    if total == 0:
        return {}, total

    log_probs = {}
    for word, count in bigram_counts.items():
        probability = count / total
        log_probs[word] = math.log(probability)

    return log_probs, total


def compute_weights(prefix_length):
    if prefix_length == 0:
        return 0.0, 0.8, 0.2

    trie_weight = min(prefix_length / 3, 0.8)
    remaining = 1 - trie_weight
    bigram_weight = remaining / 2
    lstm_weight = remaining / 2
    return trie_weight, bigram_weight, lstm_weight


def get_trie_log_prob(word, trie_log_probs, trie, total):
    if word in trie_log_probs:
        return trie_log_probs[word]

    count = trie.getCount(word)

    if count == 0:
        probability = 1 / (total + 1)
    else:
        probability = count / total

    return math.log(probability)


def get_bigram_log_prob(word, bigram_log_probs, total):
    if word in bigram_log_probs:
        return bigram_log_probs[word]

    if total == 0:
        # The previous word was unseen, or none of its followers matched the
        # current prefix. Either way, Bigram provides no ranking distinction.
        return None

    probability = 1 / (total + 1)
    return math.log(probability)


def compute_score(
    word,
    trie_weight,
    trie_log_probs,
    trie,
    trie_total,
    bigram_weight,
    bigram_log_probs,
    bigram_total,
    lstm_weight,
    lstm_log_probs,
):
    trie_score = get_trie_log_prob(word, trie_log_probs, trie, trie_total)
    bigram_score = get_bigram_log_prob(word, bigram_log_probs, bigram_total)
    lstm_score = lstm_log_probs[word]

    if bigram_score is None:
        remaining = trie_weight + lstm_weight
        adjusted_trie_weight = trie_weight / remaining
        adjusted_lstm_weight = lstm_weight / remaining
        final_score = (
            adjusted_trie_weight * trie_score
            + adjusted_lstm_weight * lstm_score
        )
    else:
        final_score = (
            trie_weight * trie_score
            + bigram_weight * bigram_score
            + lstm_weight * lstm_score
        )

    return final_score


def rank_candidates(
    previous_word,
    previous_chars,
    current_word_prefix,
    trie,
    bigrams,
    model,
    char_to_idx,
    k=50,
):
    candidates_from_trie = get_candidates(
        current_word_prefix,
        trie,
        previous_word,
        bigrams,
        k,
    )
    bigram_counts = get_bigram_scores(previous_word, current_word_prefix, bigrams)

    true_bigram_total = sum(bigram_counts.values())

    if len(bigram_counts) > k:
        top_bigram_only = top_n(bigram_counts, n=k)
        bigram_counts = dict(top_bigram_only)

    candidate_words = (
        set(candidates_from_trie)
        | set(bigram_counts.keys())
    )
    # An exact-prefix candidate is a no-op suggestion. Keep its Bigram count
    # in the denominator as real corpus probability mass, but do not return it.
    candidate_words.discard(current_word_prefix)

    trie_log_probs, trie_total = normalize_trie_scores(
        candidate_words,
        trie,
    )
    bigram_log_probs, bigram_total = normalize_bigram_scores(
        bigram_counts,
        external_total=true_bigram_total,
    )
    lstm_log_probs = get_lstm_scores(
        candidate_words,
        previous_chars,
        current_word_prefix,
        model,
        char_to_idx,
    )

    prefix_length = len(current_word_prefix)
    trie_weight, bigram_weight, lstm_weight = compute_weights(prefix_length)

    scores = {}
    for word in candidate_words:
        scores[word] = compute_score(
            word,
            trie_weight,
            trie_log_probs,
            trie,
            trie_total,
            bigram_weight,
            bigram_log_probs,
            bigram_total,
            lstm_weight,
            lstm_log_probs,
        )

    return scores


def top_n(scores, n=10):
    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:n]
