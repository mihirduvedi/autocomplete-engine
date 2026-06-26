#include "trie.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <cctype>

// --- tokenize (copy from tokenizer.cpp) ---
vector<string> tokenize(const string& text) {
    // 1. make a copy of text to modify
    string copy = text;
    // 2. loop over every character: if punctuation replace with space, else lowercase
    for (char& c : copy) {
        if (ispunct(c)) c = ' ';
        else c = tolower(c);
    }
    // 3. split into words using istringstream
    vector<string> words;
    istringstream iss(copy);
    string word;
    while (iss >> word) {
        words.push_back(word);
    }
    // 4. return the vector
    return words;
}

// --- main ---
int main() {
    // 1. Read corpus
    ifstream file("data/corpus.txt");
    stringstream buffer;
    buffer << file.rdbuf();
    string text = buffer.str();

    // 2. Tokenize
    vector<string> tokens = tokenize(text);
    cout << "Total tokens: " << tokens.size() << "\n\n";

    // 3. Build trie
    Trie trie;
    for (const string& word : tokens) {
        trie.insert(word);
    }
    cout << "Trie built.\n\n";

    // 4. Test queries
    vector<string> testPrefixes = {"wh", "the", "be", "sh", "pr"};
    for (const string& prefix : testPrefixes) {
        cout << "Top 5 for \"" << prefix << "\":\n";
        vector<string> results = trie.topK(prefix, 5);
        for (const string& word : results) {
            cout << "  " << word << "\n";
        }
        cout << "\n";
    }

    return 0;
}