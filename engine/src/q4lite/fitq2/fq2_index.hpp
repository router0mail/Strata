// SPDX-License-Identifier: MIT
// fq2_index.hpp - reads the index fq2_index.py writes for a FITQ 2.0 folder.
//
// The script has checked the container; this checks each line's form, its codes and that every part lies inside its shard.
// Where the shards' bytes come from (mmap, a RAM copy) is the caller's business: `base` is one pointer per shard.
#pragma once

#include "fq2_decode.hpp"

#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace strata::q4lite::fq2 {

struct Part {
    int     shard = 0;
    int64_t off   = -1;  // -1: the part is not there
};

struct MatEntry {
    int8_t  code = kPlain8;
    int64_t n = 0, k = 0;
    int32_t rot_in = 1, rot_out = 1;
    float   unit = 1.0f;
    Part    streams, s_row, out_signs, in_signs;
};
struct TableEntry {        // packedrow, or int8row (code kPlain8)
    int8_t  code = kPlain8;
    int64_t rows = 0, d = 0;
    float   unit = 1.0f;
    Part    streams, scales;
};
struct ExactEntry {
    std::string          dtype;
    Part                 data;
    int64_t              bytes = 0;
    std::vector<int64_t> dims;
};
struct BlockFloatEntry {
    BlockFloat  format = BlockFloat::E4M3;
    int64_t     n = 0, k = 0, br = 1, bc = 1;
    std::string scale_dtype;
    Part        data, scale;
};

struct Index {
    int64_t                                a8 = 128;  // values that share an activation scale, 0 = the whole row
    std::vector<std::string>               files;
    std::vector<int64_t>                   sizes;
    std::map<std::string, MatEntry>        mats;
    std::map<std::string, TableEntry>      tables;
    std::map<std::string, ExactEntry>      exact;
    std::map<std::string, BlockFloatEntry> block_float;

    bool load(const std::string& path, std::string& err) {
        std::ifstream f(path);
        std::string   line, kind;
        if (!f || !std::getline(f, line)) return fail(err, path + ": cannot be read");
        {
            std::istringstream s(line);
            int                version = 0;
            if (!(s >> kind >> version >> a8) || kind != "fitq" || version != 2 || a8 < 0)
                return fail(err, path + ": not a FITQ 2 index");
        }
        for (int no = 2; std::getline(f, line); ++no) {
            std::istringstream s(line);
            std::string        name, code, unit;
            s >> kind >> name;
            bool ok = false;
            if (kind == "s") {
                int64_t size = 0;
                std::string file;
                ok = bool(s >> size >> file) && name == std::to_string(files.size());
                files.push_back(file);
                sizes.push_back(size);
            } else if (kind == "m") {
                MatEntry e;
                ok = bool(s >> code >> e.n >> e.k >> e.rot_in >> e.rot_out >> unit >> e.streams.shard >> e.streams.off >>
                          e.s_row.off >> e.out_signs.off >> e.in_signs.shard >> e.in_signs.off);
                e.code = find_code(code.c_str());
                e.unit = hex_float(unit);
                e.s_row.shard = e.out_signs.shard = e.streams.shard;
                ok = ok && code_known(e.code) && e.n > 0 && e.k > 0 && e.n % 16 == 0 && e.k % 16 == 0 && divides(e.rot_in, e.k) &&
                     divides(e.rot_out, e.n) && (e.in_signs.off >= 0) == (e.rot_in > 1) && (e.out_signs.off >= 0) == (e.rot_out > 1) &&
                     inside(e.streams, streams_bytes(e.code, e.n, e.k)) && inside(e.s_row, e.n * 4) &&
                     (e.rot_out == 1 || inside(e.out_signs, (e.n + 31) / 32 * 4)) &&
                     (e.rot_in == 1 || inside(e.in_signs, (e.k + 31) / 32 * 4));
                mats[name] = e;
            } else if (kind == "r") {
                TableEntry e;
                ok = bool(s >> code >> e.rows >> e.d >> unit >> e.streams.shard >> e.streams.off >> e.scales.off);
                e.code = code == "int8row" ? int8_t(kPlain8) : find_code(code.c_str());
                e.unit = hex_float(unit);
                e.scales.shard = e.streams.shard;
                ok = ok && code_known(e.code) && (code != "plain8") && e.rows > 0 && e.d > 0 && row_bytes(e) > 0 &&
                     inside(e.streams, e.rows * row_bytes(e)) && inside(e.scales, e.rows * 2);
                tables[name] = e;
            } else if (kind == "e") {
                ExactEntry  e;
                std::string dims;
                ok = bool(s >> e.dtype >> e.data.shard >> e.data.off >> e.bytes >> dims) && inside(e.data, e.bytes);
                std::istringstream ds(dims);
                for (std::string d; std::getline(ds, d, ',');) e.dims.push_back(std::atoll(d.c_str()));
                exact[name] = e;
            } else if (kind == "b") {
                BlockFloatEntry e;
                ok = bool(s >> code >> e.n >> e.k >> e.br >> e.bc >> e.data.shard >> e.data.off >> e.scale_dtype >> e.scale.shard >>
                          e.scale.off);
                e.format = code == "e2m1" ? BlockFloat::E2M1 : code == "e5m2" ? BlockFloat::E5M2 : BlockFloat::E4M3;
                ok = ok && (code == "e2m1" || code == "e4m3" || code == "e5m2") && e.n > 0 && e.k > 0 && e.br > 0 && e.bc > 0 &&
                     scale_item(e.scale_dtype) > 0 && inside(e.data, e.n * (code == "e2m1" ? e.k / 2 : e.k)) &&
                     inside(e.scale, n_scales(e) * scale_item(e.scale_dtype));
                block_float[name] = e;
            }
            if (!ok) return fail(err, path + ":" + std::to_string(no) + ": " + line.substr(0, 200));
        }
        return true;
    }

    // Bytes of a table's row.
    static int64_t row_bytes(const TableEntry& e) { return e.code == kPlain8 ? e.d : packedrow_words(e.code, e.d) * 4; }

    // A matrix where its file has it (2.0 tile order).
    static Mat mat(const MatEntry& e, const uint8_t* const* base) {
        Mat m;
        m.streams = at(e.streams, base);
        m.s_row   = reinterpret_cast<const float*>(at(e.s_row, base));
        if (e.rot_in > 1) m.in_signs = reinterpret_cast<const uint32_t*>(at(e.in_signs, base));
        if (e.rot_out > 1) m.out_signs = reinterpret_cast<const uint32_t*>(at(e.out_signs, base));
        m.n = e.n, m.k = e.k, m.rot_in = e.rot_in, m.rot_out = e.rot_out, m.unit = e.unit, m.code = e.code;
        return m;
    }
    static const uint8_t* at(const Part& p, const uint8_t* const* base) { return base[p.shard] + p.off; }

    static int64_t n_scales(const BlockFloatEntry& e) { return ((e.n + e.br - 1) / e.br) * ((e.k + e.bc - 1) / e.bc); }
    // The scales of a block-scaled weight as FP32.
    static std::vector<float> scales(const BlockFloatEntry& e, const uint8_t* const* base) {
        std::vector<float> v(size_t(n_scales(e)));
        const uint8_t*     p = at(e.scale, base);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t h = 0;
            if (e.scale_dtype == "F32") std::memcpy(&v[i], p + 4 * i, 4);
            else if (scale_item(e.scale_dtype) == 1) v[i] = e8m0_to_f32(p[i]);
            else {
                std::memcpy(&h, p + 2 * i, 2);
                v[i] = e.scale_dtype == "F16" ? f16_to_f32(h) : from_bits(uint32_t(h) << 16);
            }
        }
        return v;
    }

private:
    static bool fail(std::string& err, const std::string& why) {
        err = why;
        return false;
    }
    static bool  divides(int64_t a, int64_t b) { return a > 0 && (a & (a - 1)) == 0 && b % a == 0; }
    static float hex_float(const std::string& s) { return from_bits(uint32_t(std::strtoul(s.c_str(), nullptr, 16))); }
    static int   scale_item(const std::string& d) { return d == "F32" ? 4 : d == "F16" || d == "BF16" ? 2 : d == "U8" || d == "F8_E8M0" ? 1 : 0; }
    bool inside(const Part& p, int64_t bytes) const {
        return p.shard >= 0 && size_t(p.shard) < sizes.size() && p.off >= 0 && bytes >= 0 && p.off <= sizes[size_t(p.shard)] - bytes;
    }
};

}  // namespace strata::q4lite::fq2
