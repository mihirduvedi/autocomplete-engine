#ifndef TRIE_H
#define TRIE_H

#include <string>
#include <vector>
#include <unordered_map>

using namespace std;

struct TrieNode {
    unordered_map<char, TrieNode*> children;
    int freq;
    bool is_end;

    TrieNode() : freq(0), is_end(false) {}
};

class Trie {
    TrieNode* root;
public:
    Trie();
    void insert(const string& word);
    int getCount(const string& word);
    vector<string> topK(const string& prefix, int k);
};

#endif