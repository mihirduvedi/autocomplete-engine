#ifndef BIGRAM_H
#define BIGRAM_H

#include <string>
#include <vector>
#include <unordered_map>

using namespace std;

unordered_map<string, unordered_map<string, int>> buildBigrams(const vector<string>& tokens);

vector<string> topNextWords(
    const unordered_map<string, unordered_map<string, int>>& bigrams,
    const string& word, int k);

#endif