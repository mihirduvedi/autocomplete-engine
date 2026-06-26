#include "bigram.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cctype>

using namespace std;

// tokenize() — copy it again (same duplication as trie_test.cpp, flagged tidiness item)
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

int main() {
    ifstream file("data/corpus.txt");
    stringstream buffer;
    buffer << file.rdbuf();
    string text = buffer.str();

    vector<string> tokens = tokenize(text);
    cout << "Building bigrams from " << tokens.size() << " tokens...\n\n";

    auto bigrams = buildBigrams(tokens);
    cout << "Bigram table built. Unique first words: " << bigrams.size() << "\n\n";

    vector<string> testWords = {"she", "mr", "it", "could", "i", "there"};
    for (const string& word : testWords) {
        cout << "Top 5 after \"" << word << "\":\n";
        vector<string> results = topNextWords(bigrams, word, 5);
        for (const string& w : results) {
            cout << "  " << w << "\n";
        }
        cout << "\n";
    }

    return 0;
}