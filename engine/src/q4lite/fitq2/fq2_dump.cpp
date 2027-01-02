// SPDX-License-Identifier: MIT
// fq2_dump.cpp - every tensor of an indexed FITQ 2.0 folder, decoded into files (and an example of how to use the headers).
//
//   fq2_dump <index> <folder> <out>     matrices: .rot as stored, .orig in the original basis; tables and block-scaled
//                                       weights: .values (all FP32); other tensors: .raw
#include "fq2_decode.hpp"
#include "fq2_index.hpp"

#include <cstdio>
#include <iterator>

namespace fq = strata::q4lite::fq2;

static std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}
template <class T>
static void write(const std::string& p, const std::vector<T>& v) {
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
}

static int dump(const std::string& idx, const std::string& folder, const std::string& out) {
    fq::Index   ix;
    std::string err;
    if (!ix.load(idx, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<std::vector<uint8_t>> files;
    std::vector<const uint8_t*>       base;
    for (size_t i = 0; i < ix.files.size(); ++i) {
        files.push_back(read_file(folder + "/" + ix.files[i]));
        if (int64_t(files.back().size()) != ix.sizes[i]) {
            std::fprintf(stderr, "%s: %zu bytes\n", ix.files[i].c_str(), files.back().size());
            return 1;
        }
        base.push_back(files.back().data());
    }
    for (const auto& [name, e] : ix.mats) {
        const fq::Mat      m = ix.mat(e, base.data());
        std::vector<float> v(size_t(m.n * m.k));
        fq::decode_mat_rotated(m, v.data());
        write(out + "/" + name + ".rot", v);
        fq::decode_mat(m, v.data());
        write(out + "/" + name + ".orig", v);
    }
    for (const auto& [name, e] : ix.tables) {
        std::vector<float> v(size_t(e.rows * e.d));
        const uint8_t*     s  = ix.at(e.streams, base.data());
        const auto*        sc = reinterpret_cast<const uint16_t*>(ix.at(e.scales, base.data()));
        for (int64_t r = 0; r < e.rows; ++r, s += fq::Index::row_bytes(e)) {
            if (e.code == fq::kPlain8) {
                fq::decode_int8row(s, sc[r], e.d, v.data() + r * e.d);
                continue;
            }
            const auto* w = reinterpret_cast<const uint32_t*>(s);
            if (e.d % 256 != 0 && !fq::ring_pad_ok(e.code, w + e.d / 256 * fq::kCodes[e.code].W, int(e.d % 256))) {
                std::fprintf(stderr, "%s: row %lld has pad bits set\n", name.c_str(), static_cast<long long>(r));
                return 1;
            }
            fq::decode_packedrow(e.code, w, sc[r], e.unit, e.d, v.data() + r * e.d);
        }
        write(out + "/" + name + ".values", v);
    }
    for (const auto& [name, e] : ix.exact) {
        const uint8_t* p = ix.at(e.data, base.data());
        write(out + "/" + name + ".raw", std::vector<uint8_t>(p, p + e.bytes));
    }
    for (const auto& [name, e] : ix.block_float) {
        std::vector<float> v(size_t(e.n * e.k));
        fq::decode_block_float(e.format, ix.at(e.data, base.data()), e.n, e.k, fq::Index::scales(e, base.data()).data(), e.br, e.bc, v.data());
        write(out + "/" + name + ".values", v);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: fq2_dump <index> <folder> <out>\n");
        return 2;
    }
    return dump(argv[1], argv[2], argv[3]);
}
