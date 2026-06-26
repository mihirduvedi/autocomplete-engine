#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "trie.h"
#include "bigram.h"

namespace py = pybind11;

PYBIND11_MODULE(autocomplete_cpp, m) {
    // Trie bindings
    py::class_<Trie>(m, "Trie")
        .def(py::init<>())
        .def("insert", &Trie::insert)
        .def("topK", &Trie::topK)
        .def("getCount", &Trie::getCount);
    
    // Bigram bindings
    m.def("buildBigrams", &buildBigrams);
    m.def("topNextWords", &topNextWords);
}