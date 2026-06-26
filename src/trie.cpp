#include "trie.h"
#include <queue>
#include <functional>

Trie::Trie() { root = new TrieNode(); }

void Trie::insert(const string& word) {
    // implement
    TrieNode* curr = root;
    for (char c : word) {
        if (curr->children.count(c) == 0) {
            curr->children[c] = new TrieNode();
        }
        curr = curr->children[c];
    }
    curr->is_end = true;
    curr->freq++;
}

int Trie::getCount(const string& word) {
    TrieNode* curr = root;
    for (char c : word) {
        if (curr->children.count(c) == 0) return 0;
        curr = curr->children[c];
    }
    return curr->is_end ? curr->freq : 0;
}

vector<string> Trie::topK(const string& prefix, int k) {
    // step 1: traverse to prefix node
    TrieNode* curr = root;
    for (char c : prefix) {
        if (curr->children.count(c) == 0) return {};
        curr = curr->children[c];
    }
    // step 2: DFS + min-heap
    priority_queue<pair<int,string>,
                vector<pair<int,string>>,
                greater<pair<int,string>>> minHeap;

    // DFS helper
    function<void(TrieNode*, string)> dfs = [&](TrieNode* node, string current) {
        if (node->is_end) {
            if ((int)minHeap.size() < k) {
                minHeap.push({node->freq, current});
            } else if (node->freq > minHeap.top().first) {
                minHeap.pop();
                minHeap.push({node->freq, current});
            }
        }
        for (auto& [ch, child] : node->children) {
            dfs(child, current + ch);
        }
    };
    dfs(curr, prefix);

    // step 3: extract results from heap into a vector and return
    vector<string> results;
    while (!minHeap.empty()) {
        results.push_back(minHeap.top().second);  // .second = the word (first = freq)
        minHeap.pop();
    }
    return results;
}