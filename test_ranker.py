from engine import AutocompleteEngine
from ranker import get_bigram_scores, rank_candidates, top_n


engine = AutocompleteEngine()


def rank(previous_word, previous_chars, current_word_prefix, k=50):
    return rank_candidates(
        previous_word,
        previous_chars,
        current_word_prefix,
        engine.trie,
        engine.bigrams,
        engine.model,
        engine.char_to_idx,
        k=k,
    )


def print_ranked(label, scores, n=10):
    print(label)
    for word, score in top_n(scores, n=n):
        print(f"  {word}: {score:.4f}")


# Test 1: ordinary current-word completion.
previous_word = "and"
previous_chars = "pride and pre"
current_word_prefix = "pre"

scores = rank(
    previous_word,
    previous_chars,
    current_word_prefix,
)
print_ranked(
    f"Candidates for prefix '{current_word_prefix}' after '{previous_word}':",
    scores,
)


# Test 2: the previous word is unseen, so Bigram weight redistributes.
previous_word_unseen = "qzxw"
previous_chars_unseen = "the qzxw pr"
current_word_prefix_unseen = "pr"

scores_unseen = rank(
    previous_word_unseen,
    previous_chars_unseen,
    current_word_prefix_unseen,
)
print_ranked(
    "\nCandidates after unseen previous word "
    f"'{previous_word_unseen}':",
    scores_unseen,
)


# Test 3: a small Trie cap can still be supplemented by Bigram candidates.
previous_word_truncated = "of"
previous_chars_truncated = "it was the talk of th"
current_word_prefix_truncated = "th"

scores_truncated = rank(
    previous_word_truncated,
    previous_chars_truncated,
    current_word_prefix_truncated,
    k=5,
)
print_ranked(
    "\nCandidates with k=5 for prefix "
    f"'{current_word_prefix_truncated}' after '{previous_word_truncated}':",
    scores_truncated,
    n=15,
)

for word in ["thorough", "though", "the"]:
    print(f"{word}: count = {engine.trie.getCount(word)}")


# Test 4: known previous word, but some Trie candidates never followed it.
previous_word_sparse = "very"
previous_chars_sparse = "she was very pr"
current_word_prefix_sparse = "pr"

scores_sparse = rank(
    previous_word_sparse,
    previous_chars_sparse,
    current_word_prefix_sparse,
)
print_ranked(
    "\nCandidates where Bigram data is sparse for "
    f"'{previous_word_sparse}':",
    scores_sparse,
)

bigram_counts_sparse = get_bigram_scores(
    previous_word_sparse,
    current_word_prefix_sparse,
    engine.bigrams,
)
print(
    f"\nFiltered Bigram total for '{previous_word_sparse}': "
    f"{sum(bigram_counts_sparse.values())}"
)
print(f"Matching followers: {len(bigram_counts_sparse)}")
for word in ["proud", "pretty", "present"]:
    print(
        f"  '{word}' count following '{previous_word_sparse}': "
        f"{bigram_counts_sparse.get(word, 0)}"
    )


# Test 5: Bigram cap with several close-count candidates.
previous_word_capped = "and"
previous_chars_capped = "she stayed with her sister and a"
current_word_prefix_capped = "a"

scores_capped = rank(
    previous_word_capped,
    previous_chars_capped,
    current_word_prefix_capped,
)
print_ranked(
    "\nCandidates with k=50 for prefix "
    f"'{current_word_prefix_capped}' after '{previous_word_capped}':",
    scores_capped,
)

bigram_counts_capped = get_bigram_scores(
    previous_word_capped,
    current_word_prefix_capped,
    engine.bigrams,
)
print(
    f"\nFiltered candidates: {len(bigram_counts_capped)}, "
    f"true total: {sum(bigram_counts_capped.values())}"
)
for word in ["as", "a", "after", "at", "all", "aunt"]:
    print(
        f"  '{word}' count following '{previous_word_capped}': "
        f"{bigram_counts_capped.get(word, 0)}"
    )
