# FITQ 2.0 decoder

Opens a FITQ 2.0 folder (safetensors and `fitq_manifest.json`) and gives its weights as FP32. MIT, no dependencies, no
ggml. Nothing in the build uses it yet: it is offered for a FITQ 2.0 to q4_lite converter
([#12704](https://github.com/Niko1221/Strata/issues/12704)).

| File | What it is |
|---|---|
| `fq2_index.py` | checks the folder (manifest, digests, shards, records) and writes a text index; `--verify` hashes every tensor |
| `fq2_index.hpp` | reads that index |
| `fq2_decode.hpp` | the decoder: all 15 codes, `plain8`, `int8row`, `packedrow`, block-scaled FP8 / FP4 |
| `fq2_dump.cpp` | decodes everything into files; also the example |
| `fq2_vectors_test.py` | checks the lot against the format's conformance vectors |

```sh
python3 fq2_index.py <folder> --out model.idx
```

```cpp
fq2::Index ix;
std::string err;
if (!ix.load("model.idx", err)) ...          // ix.files: the shards, in order
fq2::Mat m = ix.mat(ix.mats.at(name), base); // base[i]: where shard i is mapped
fq2::decode_mat(m, out);                     // FP32 [m.n, m.k], original basis
```

It is scalar code: right for a converter, too slow for an engine. It does not rename tensors, does not change them for
q4_lite and writes no pack. FITQ 1.0 files are not read.

Written from `FORMAT.md` of [Morrowmake/fitq](https://github.com/Morrowmake/fitq) after also reading its Apache-2.0
reference decoder and reader.
