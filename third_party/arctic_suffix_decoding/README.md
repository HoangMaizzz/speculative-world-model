# SuffixDecoding (vendored)

Unmodified copy of the SuffixDecoding suffix-tree core from Snowflake ArcticInference
(https://github.com/snowflakedb/ArcticInference), PyPI sdist `arctic-inference==0.3.0`
(sha256 7f22e3e1b1071c6061c0d6951be17c0fb50b08d06d6e543144c8f52faba60a36), Apache-2.0 (see LICENSE).

Files: `csrc/` = `csrc/suffix_decoding/` (C++ suffix tree + nanobind bindings),
`cache.py` = `arctic_inference/suffix_decoding/cache.py` (SuffixDecodingCache).
The full package needs vLLM; only this standalone part is used. `scripts/build_suffix_decoding.py`
compiles it with CMake + nanobind 2.9.2.
