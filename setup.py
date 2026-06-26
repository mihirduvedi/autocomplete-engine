"""
Build script for the C++ extension module `autocomplete_cpp`.

This compiles the Trie and Bigram implementations (src/*.cpp) into a Python
extension via pybind11. Build it in place with:

    pip install pybind11
    python setup.py build_ext --inplace

That produces an `autocomplete_cpp.*.so` (Linux/macOS) or `.pyd` (Windows)
next to this file, which `ranker.py`, `demo.py`, and `test_ranker.py` import.
"""
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "autocomplete_cpp",
        ["src/trie.cpp", "src/bigram.cpp", "src/bindings.cpp"],
        cxx_std=17,
    ),
]

setup(
    name="autocomplete_cpp",
    version="0.1.0",
    description="C++ Trie + Bigram backend for the hybrid autocomplete engine",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
