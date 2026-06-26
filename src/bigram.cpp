#include "bigram.h"
#include <queue>

unordered_map<string, unordered_map<string, int>> buildBigrams(const vector<string>& tokens) {
    unordered_map<string, unordered_map<string, int>> bigrams;
    for (int i = 0; i + 1 < (int)tokens.size(); i++) {
        bigrams[tokens[i]][tokens[i+1]]++;
    }
    return bigrams;
}

vector<string> topNextWords(
    const unordered_map<string, unordered_map<string, int>>& bigrams,
    const string& word, int k)
{
    // 1. check if word exists in bigrams — if not, return {}
    if (bigrams.count(word) == 0) return {};
    // 2. get the inner map: bigrams.at(word)
    priority_queue<pair<int, string>,
                    vector<pair<int, string>>,
                    greater<pair<int, string>>> minHeap;

    for (auto& [nextWord, freq] : bigrams.at(word)) {
        if ((int)minHeap.size() < k) {
            minHeap.push({freq, nextWord});
        }
        else if (freq > minHeap.top().first) {
            minHeap.pop();
            minHeap.push({freq, nextWord});
        }
    }
    // 3. use a min-heap (same pattern as trie) to find top-k by frequency
    // 4. return results
    vector<string> results;
    while (!minHeap.empty()) {
        results.push_back(minHeap.top().second);
        minHeap.pop();
    }
    return results;
}