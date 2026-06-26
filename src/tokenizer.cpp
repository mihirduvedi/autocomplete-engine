#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cctype>
using namespace std;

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
    // 1. open data/corpus.txt
    ifstream file("data/corpus.txt");
    // 2. read it into a string
    stringstream buffer;
    buffer << file.rdbuf();
    string text = buffer.str();
    // 3. call tokenize()
    vector<string> tokens = tokenize(text);
    // 4. print the first 50 tokens and the total count
    for (int i = 0; i < tokens.size(); i++) {
        cout << tokens[i] << endl;
    }
    cout << "Total tokens: " << tokens.size() << endl;
    return 0;
}