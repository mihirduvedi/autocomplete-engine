import string
import math

import torch

import autocomplete_cpp


def tokenize(text):
    cleaned = text.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
    return cleaned.lower().split()

def build_trie(corpus_path):
    text = open(corpus_path).read()
    words = tokenize(text)
    trie = autocomplete_cpp.Trie()
    for w in words:
        trie.insert(w)
    return trie

def build_bigrams(corpus_path):
    text = open(corpus_path).read()
    words = tokenize(text)
    bigrams = autocomplete_cpp.buildBigrams(words)
    return bigrams

def get_candidates(current_word_prefix, trie, previous_word=None, bigrams=None, k=10):
    if current_word_prefix == "" and previous_word is not None and bigrams is not None:
        bigram_candidates = get_bigram_scores(previous_word, current_word_prefix, bigrams)
        if bigram_candidates:
            # bigram has real data for this previous_word — use that as the
            # candidate pool, skip trie entirely. trie's weight is already 0
            # here via compute_weights, but pulling its candidates anyway
            # would just add scoring noise with no benefit
            top_bigram_words = top_n(bigram_candidates, n=k)
            return [word for word, count in top_bigram_words]
        # bigram came up empty (previous_word unseen, or nothing followed it
        # in the corpus) — fall back to trie's generic top-k as a last resort.
        return trie.topK(current_word_prefix, k)

    return trie.topK(current_word_prefix, k)

def get_bigram_scores(previous_word, current_word_prefix, bigrams):
    if previous_word not in bigrams:
        return{}
    
    next_word_counts = bigrams[previous_word]

    filtered = {}
    for word, count in next_word_counts.items():
        if word.startswith(current_word_prefix):
            filtered[word] = count
    
    return filtered

def get_lstm_scores(candidates, previous_chars, model, char_to_idx):
    lstm_log_probs = {}

    for word in candidates:
        lstm_log_probs[word] = score_word(model, previous_chars, word, char_to_idx)

    return lstm_log_probs

# score word using log-space (closer to 0 is more probable, more negative is more unlikely)
def score_word(model, previous_chars, candidate_word, char_to_idx):
    model.eval()
    full_seq = previous_chars + candidate_word
    input_seq = torch.tensor([[char_to_idx[ch] for ch in full_seq[:-1]]])

    log_probability = 0.0
    hidden = None
    with torch.no_grad():
        output, hidden = model(input_seq, hidden)

        for i, ch in enumerate(candidate_word):
            position = len(previous_chars) + i - 1
            last_logits = output[0, position, :]
            probs = torch.softmax(last_logits, dim = 0)
            char_idx = char_to_idx[ch]
            log_probability += math.log(probs[char_idx].item())
    
    model.train()
    return log_probability

def normalize_trie_scores(candidates, trie):
    counts = {word: trie.getCount(word) for word in candidates}
    total = sum(counts.values())

    if total == 0:
        return {}, total
    
    log_probs = {}
    for word, count in counts.items():
        probability = count / total
        log_probs[word] = math.log(probability)

    return log_probs, total

def normalize_bigram_scores(bigram_counts, external_total = None):
    total = external_total if external_total is not None else sum(bigram_counts.values())

    if total == 0:
        return {}, total
    
    log_probs = {}
    for word, count in bigram_counts.items():
        probability = count / total
        log_probs[word] = math.log(probability)

    return log_probs, total

def compute_weights(prefix_length):
    trie_weight = min(prefix_length / 3, 0.8)
    remaining = 1 - trie_weight
    bigram_weight = remaining / 2
    lstm_weight = remaining / 2
    return trie_weight, bigram_weight, lstm_weight

# find prob of trie and bigram, check for missing word cases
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
        # previous word was never seen in corpus, no info
        return None

    probability = 1 / (total + 1)
    return math.log(probability)

# combine weight and scores to get final score
def compute_score(word, trie_weight, trie_log_probs, trie, trie_total, 
                    bigram_weight, bigram_log_probs, bigram_total,
                    lstm_weight, lstm_log_probs):
    trie_score = get_trie_log_prob(word, trie_log_probs, trie, trie_total)
    bigram_score = get_bigram_log_prob(word, bigram_log_probs, bigram_total)
    lstm_score = lstm_log_probs[word]

    if bigram_score is None:
        remaining = trie_weight + lstm_weight
        adjusted_trie_weight = trie_weight / remaining
        adjusted_lstm_weight = lstm_weight / remaining
        final_score = (adjusted_trie_weight * trie_score) + (adjusted_lstm_weight * lstm_score)
    else:
        final_score = (trie_weight * trie_score) + (bigram_weight * bigram_score) + (lstm_weight * lstm_score)

    return final_score

def rank_candidates(previous_word, previous_chars, current_word_prefix, trie, bigrams, model, char_to_idx, k = 50):
    candidates_from_trie = get_candidates(current_word_prefix, trie, previous_word, bigrams, k)
    bigram_counts = get_bigram_scores(previous_word, current_word_prefix, bigrams)

    true_bigram_total = sum(bigram_counts.values())

    if len(bigram_counts) > k:
        top_bigram_only = top_n(bigram_counts, n=k)
        bigram_counts = dict(top_bigram_only)

    candidate_words = set(candidates_from_trie) | set(bigram_counts.keys())

    trie_log_probs, trie_total = normalize_trie_scores(candidate_words, trie)
    bigram_log_probs, bigram_total = normalize_bigram_scores(bigram_counts, external_total = true_bigram_total)
    lstm_log_probs = get_lstm_scores(candidate_words, previous_chars, model, char_to_idx)

    prefix_length = len(current_word_prefix)
    trie_weight, bigram_weight, lstm_weight = compute_weights(prefix_length)

    scores = {}
    for word in candidate_words:
        scores[word] = compute_score(word, trie_weight, trie_log_probs, trie, trie_total,
                                      bigram_weight, bigram_log_probs, bigram_total,
                                      lstm_weight, lstm_log_probs)

    return scores

# helper
def top_n(scores, n = 10):
    ranked = sorted(scores.items(), key = lambda item: item[1], reverse = True)
    return ranked[:n]