#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""fq2_index.py - a FITQ 2.0 folder's tensors as one text file for fq2_index.hpp.

The weights stay where they are: each line gives a tensor's shard and its parts' offsets there.  What the format says a
reader must refuse is refused here, so the C++ side needs no JSON.  --verify also hashes every tensor and looks at the
values (reads the whole checkpoint); without it the manifest's own signature and digest are checked.

  fq2_index.py <folder> [--out FILE] [--verify] [--allow-partial]

Lines:  fitq 2 <a8 block, 0 = whole row>
        s <shard> <bytes> <file>
        m <name> <code> <N> <K> <rot_in> <rot_out> <unit, hex FP32> <shard> <streams> <s_row> <out_signs> <shard> <in_signs>
        r <name> <code, or int8row> <R> <d> <unit> <shard> <streams> <scales>
        e <name> <dtype> <shard> <offset> <bytes> <dims, comma>
        b <name> <e4m3|e5m2|e2m1> <N> <K> <br> <bc> <shard> <offset> <scale's dtype> <shard> <offset>
Offsets are from the start of the shard's file; -1 = the part is not there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import struct
import sys

CODES = {  # name: (values a step, state bits, coarse bits a step, fine bits, words a tile)
    "fq0p5": (16, 32, 8, 0, 4), "fq0p75": (16, 32, 12, 0, 6), "fq1": (8, 32, 8, 0, 8), "fq1p25": (8, 32, 10, 0, 10),
    "fq1p5": (8, 32, 12, 0, 12), "fq1p75": (4, 32, 7, 0, 14), "fq2": (4, 32, 8, 0, 16), "fq2p5": (4, 32, 10, 0, 20),
    "fq3": (4, 32, 8, 1, 24), "fq3p5": (4, 24, 6, 2, 28), "fq4": (4, 32, 8, 2, 32), "fq4p5": (4, 32, 10, 2, 36),
    "fq5": (4, 32, 8, 3, 40), "fq5p5": (4, 24, 6, 4, 44), "fq6": (4, 32, 8, 4, 48),
}
ITEM = {t: size for size, names in {1: "BOOL U8 I8 F8_E4M3 F8_E5M2 F8_E8M0", 2: "U16 I16 F16 BF16", 4: "U32 I32 F32",
                                    8: "U64 I64 F64"}.items() for t in names.split()}


def record_keys(kind: str) -> set[str] | None:
    """The keys a record of this kind has (section 1.3), None for an unknown kind."""
    own = {"packed": "code effort unit tile_order rot_in rot_out sign_in", "plain8": "rot_in rot_out sign_in",
           "packedrow": "code effort unit", "int8row": "", "signs": "n block", "exact": "dtype"}.get(kind)
    return None if own is None else set(f"kind role layer shape shard parts {own}".split())


RAGGED = "ragged_expert_intermediate"
SCALE_DTYPES = {"F8_E8M0", "U8", "F32", "F16", "BF16"}


class Refused(Exception):
    pass


def need(ok, why: str) -> None:
    if not ok:
        raise Refused(why)


def canon(v) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def is_int(v) -> bool:
    return type(v) is int


def pow2(v) -> bool:
    return is_int(v) and v > 0 and v & (v - 1) == 0


def no_dup(pairs):
    d = dict(pairs)
    need(len(d) == len(pairs), "a JSON object has a key twice")
    return d


def row_words(d: int, code: str) -> int:
    v, window, coarse, fine, words = CODES[code]
    need(d % 32 == 0 and (v < 16 or d % 64 == 0), f"row width {d} is not one {code} can hold")
    n, steps = d // 256 * words, d % 256 // v
    if steps:
        need(steps * coarse >= window and steps % 4 == 0, f"row width {d} leaves too short a ring for {code}")
        n += (steps * coarse + 31) // 32 + (0, (steps + 7) // 8, steps // 4, (3 * steps + 7) // 8, steps // 2)[fine]
    return n


class Folder:
    def __init__(self, path: pathlib.Path, allow_partial: bool = False):
        self.path = path
        raw = (path / "fitq_manifest.json").read_bytes()
        try:
            doc = json.loads(raw, object_pairs_hook=no_dup)
            need(canon(doc).encode() == raw, "the manifest is not canonical JSON")
        except ValueError as e:
            raise Refused(f"manifest: {e}") from None
        need(type(doc) is dict and set(doc) == {"format", "meta", "tensors", "tile_order", "version"}, "manifest keys")
        need(doc["format"] == "FITQ" and is_int(doc["version"]) and doc["version"] == 2, "not a FITQ container of version 2")
        need(doc["tile_order"] == "input_major", f"tile_order {doc['tile_order']!r}")
        self.meta, self.tensors = doc["meta"], doc["tensors"]
        need(type(self.tensors) is dict and self.tensors, "no tensors")
        self.check_meta(raw, allow_partial)
        self.open_shards()
        self.named_scales: dict[str, str] = {}
        for name, r in self.tensors.items():
            self.check_record(name, r)
        need(bool(self.named_scales) == ("exact_block_float" in self.features),
             "required feature exact_block_float and the records' block_float do not agree")
        self.check_experts()

    def check_meta(self, raw: bytes, allow_partial: bool) -> None:
        m = self.meta
        need(m.get("snapshot") in ("2.0", "2.0-dev"), f"meta.snapshot {m.get('snapshot')!r}")
        names = m.get("names")
        need(type(names) is dict and set(names) == {"embedding", "experts", "head", "layers"}
             and all(type(v) is str and v for v in names.values()), "meta.names")
        need("partial" in m, "meta.partial is missing")
        need(allow_partial or (m["partial"] is None and m.get("trim") is None), "only part of a model (partial / trim)")
        self.a8 = m.get("a8_block_size", 128)
        need(self.a8 is None or (pow2(self.a8) and self.a8 >= 16), f"meta.a8_block_size {self.a8!r}")
        need(not {"sizes", "stats"} & set(m), "meta.sizes / meta.stats are not allowed")
        self.features = m.get("required_features", [])
        need(type(self.features) is list and all(type(f) is str for f in self.features)
             and self.features == sorted(set(self.features)), "meta.required_features")
        for f in self.features:
            need(f in (RAGGED, "exact_block_float"), f"required feature {f!r} is not known here")
        sig = m.get("signature")
        need(type(sig) is str and re.fullmatch("[0-9a-f]{64}", sig), "meta.signature")
        need(raw.count(sig.encode()) == 1 and hashlib.sha256(raw.replace(sig.encode(), b"0" * 64)).hexdigest() == sig,
             "meta.signature does not match the manifest")
        hashes = m.get("tensor_sha256")
        need(type(hashes) is dict and set(hashes) == set(self.tensors), "meta.tensor_sha256 names other tensors")
        logical = {}
        for name, r in self.tensors.items():
            e = {k: v for k, v in r.items() if k not in ("parts", "shard")}
            if "unit" in e:
                need(type(e["unit"]) in (int, float) and math.isfinite(e["unit"]), f"{name}: unit")
                e["unit"] = struct.pack(">f", e["unit"]).hex()
            logical[name] = e
        digest = hashlib.sha256(canon({"tensor_sha256": hashes, "tensors": logical}).encode()).hexdigest()
        need(digest == m.get("weights_sha256"), "meta.weights_sha256 does not match the records")

    def open_shards(self) -> None:
        self.shards, self.where = [], []
        for s in self.meta["shards"]:
            need(re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", s["file"]), f"shard name {s['file']!r}")
            f = self.path / s["file"]
            need(f.is_file(), f"{s['file']} is missing")
            size = f.stat().st_size
            need(size == s["bytes"], f"{s['file']}: {size} bytes, the manifest says {s['bytes']}")
            with f.open("rb") as fp:
                n = struct.unpack("<Q", fp.read(8))[0]
                need(8 + n == s["data_offset"] and 8 + n <= size and (8 + n) % 256 == 0, f"{s['file']}: header length")
                head = json.loads(fp.read(n), object_pairs_hook=no_dup)
            need(head.pop("__metadata__", {}).get("tile_order") == "input_major", f"{s['file']}: __metadata__")
            for k, v in head.items():
                a, b = v["data_offsets"]
                need(0 <= a <= b <= size - 8 - n and b - a == math.prod(v["shape"]) * ITEM[v["dtype"]], f"{k}: data_offsets")
            self.shards.append(s["file"])
            self.where.append((8 + n, head))

    def part(self, name: str, key: str, st_name: str, dtype: str, shape: list[int]) -> int:
        """The offset of a record's part in its shard's file, its safetensors entry compared with the record."""
        r = self.tensors[name]
        need(r["parts"].get(key) == st_name, f"{name}: part {key!r}")
        base, head = self.where[r["shard"]]
        e = head.get(st_name)
        need(e is not None, f"{st_name} is not in {self.shards[r['shard']]}")
        need(e["dtype"] == dtype and e["shape"] == shape, f"{st_name}: {e['dtype']} {e['shape']}, expected {dtype} {shape}")
        at = base + e["data_offsets"][0]
        need(at % 256 == 0 or (math.prod(shape) * ITEM[dtype] < 256 and not st_name.endswith((".streams", ".q", ".s_row", ".scales"))),
             f"{st_name} is not aligned")
        return at

    def check_record(self, name: str, r: dict) -> None:
        need(not re.search(r"\s", name) and name, f"tensor name {name!r}")
        kind = r.get("kind")
        want = record_keys(kind)
        need(want is not None, f"{name}: kind {kind!r}")
        if kind == "exact" and "block_float" in r:
            want.add("block_float")
        need(set(r) == want, f"{name}: keys {sorted(set(r) ^ want)}")
        need(is_int(r["shard"]) and 0 <= r["shard"] < len(self.shards), f"{name}: shard")
        sh = r["shape"]
        need(type(sh) is list and all(is_int(v) and v >= 0 for v in sh), f"{name}: shape")
        if "code" in r:
            need(r["code"] in CODES, f"{name}: code {r['code']!r} is not one of 2.0")
            need(struct.unpack("<f", struct.pack("<f", r["unit"]))[0] == r["unit"] and r["unit"] > 0, f"{name}: unit")
        at = {}
        if kind in ("packed", "plain8"):
            need(len(sh) == 2 and all(v > 0 and v % 16 == 0 for v in sh), f"{name}: shape {sh}")
            n, k = sh
            need(pow2(r["rot_in"]) and k % r["rot_in"] == 0 and pow2(r["rot_out"]) and n % r["rot_out"] == 0, f"{name}: rotation")
            need((r["sign_in"] is not None) == (r["rot_in"] > 1), f"{name}: sign_in")
            if r["sign_in"] is not None:
                s = self.tensors.get(r["sign_in"])
                need(s is not None and s["kind"] == "signs" and s["n"] == k and s["block"] == r["rot_in"],
                     f"{name}: input signs {r['sign_in']!r}")
            if kind == "packed":
                need(r["tile_order"] == "input_major", f"{name}: tile_order")
                at["streams"] = self.part(name, "streams", name + ".streams", "U32", [k // 16, n // 16, CODES[r["code"]][4]])
            else:
                at["streams"] = self.part(name, "u8", name + ".q", "U8", sh)
            at["s_row"] = self.part(name, "s_row", name + ".s_row", "F32", [n])
            if r["rot_out"] > 1:
                at["out_signs"] = self.part(name, "out_signs", name + ".out_signs", "U32", [(n + 31) // 32])
        elif kind in ("int8row", "packedrow"):
            need(len(sh) == 2 and min(sh) > 0, f"{name}: shape {sh}")
            if kind == "int8row":
                at["streams"] = self.part(name, "u8", name + ".q", "U8", sh)
            else:
                at["streams"] = self.part(name, "streams", name + ".streams", "U32", [sh[0], row_words(sh[1], r["code"])])
            at["scales"] = self.part(name, "scale", name + ".scales", "F16", [sh[0]])
        elif kind == "signs":
            need(is_int(r["n"]) and sh == [r["n"]] and r["n"] > 0 and pow2(r["block"]) and r["n"] % r["block"] == 0, f"{name}: n, block")
            at["bits"] = self.part(name, "bits", name + ".signs", "U32", [(r["n"] + 31) // 32])
        else:
            need(r["dtype"] in ITEM and math.prod(sh) > 0, f"{name}: dtype, shape")
            at["data"] = self.part(name, "data", name, r["dtype"], sh)
            if "block_float" in r:
                self.check_block_float(name, r)
        need(len(r["parts"]) == len(at), f"{name}: parts {sorted(r['parts'])}")
        r["_at"] = at

    def check_block_float(self, name: str, r: dict) -> None:
        bf, sh = r["block_float"], r["shape"]
        need(type(bf) is dict and set(bf) == {"block", "format", "scale"}, f"{name}: block_float keys")
        pair = (bf["format"], r["dtype"])
        need(pair in (("fp8", "F8_E4M3"), ("fp8", "F8_E5M2"), ("fp4", "I8"), ("fp4", "U8")) and len(sh) == 2, f"{name}: block_float {bf['format']!r} as {r['dtype']} {sh}")
        br, bc = bf["block"]
        need(is_int(br) and is_int(bc) and br > 0 and bc > 0, f"{name}: block")
        n, k = sh[0], sh[1] * (2 if bf["format"] == "fp4" else 1)
        s = self.tensors.get(bf["scale"])
        need(s is not None and s["kind"] == "exact" and "block_float" not in s and s["dtype"] in SCALE_DTYPES
             and math.prod(s["shape"]) == -(-n // br) * -(-k // bc) and (s["role"], s["layer"]) == (r["role"], r["layer"]),
             f"{name}: its scale {bf['scale']!r}")
        need(bf["scale"] not in self.named_scales, f"{bf['scale']}: two weights name it")
        self.named_scales[bf["scale"]] = name

    def check_experts(self) -> None:
        """Section 1.4: experts of different widths only with the feature, and as its summary says."""
        names = self.meta["names"]
        pat = re.compile(re.escape(names["layers"]) + r"(\d+)\." + re.escape(names["experts"]) + r"\.(\d+)\.(gate_up|gate|up|down)(?:\.weight)?$")
        mtp = re.compile(r"mtp(?:\.|_)layers\.(\d+)\..*?\.(\d+)\.(gate_up|gate|up|down)(?:\.weight)?$")
        layers: dict[str, dict[int, dict[str, dict]]] = {}
        for name, r in self.tensors.items():
            if r["kind"] not in ("packed", "plain8"):
                continue
            m, key = pat.match(name), ""
            if m is None:
                m, key = mtp.match(name), "mtp."
            if m is not None:
                layers.setdefault(key + m[1], {}).setdefault(int(m[2]), {})[m[3]] = r
        info = self.meta.get(RAGGED)
        need((info is not None) == (RAGGED in self.features), f"{RAGGED}: the feature and its summary go together")
        listed = {}
        if info is not None:
            need(type(info) is dict and set(info) == {"align_blocks", "block", "layers"} and info["layers"], f"{RAGGED}: keys")
            need(info["block"] == 128, f"{RAGGED}: block {info['block']!r}")
            need(info["align_blocks"] == 1, f"{RAGGED}: align_blocks {info['align_blocks']!r}, only 1 is defined")
            need(self.a8 in (None, 128), f"{RAGGED}: a8_block_size {self.a8}")
            listed = info["layers"]
            need(set(listed) <= set(layers), f"{RAGGED}: layers without experts are listed")
        for key, experts in layers.items():
            # down = [D, I_e], gate_up = [2 I_e, D], gate and up = [I_e, D]; without a gate, gate_up = up alone
            width = {}
            for e, parts in experts.items():
                need("down" in parts, f"layer {key} expert {e}: no down")
                d, i = parts["down"]["shape"]
                for p, r in parts.items():
                    need(p == "down" or r["shape"] in ([i, d], [2 * i, d] if p == "gate_up" else [i, d]),
                         f"layer {key} expert {e}: {p} {r['shape']} beside down {[d, i]}")
                width[e] = i
            if key not in listed:
                need(len(set(width.values())) == 1, f"layer {key}: experts of different widths without the feature {RAGGED}")
                continue
            full, blocks = listed[key]["full_blocks"], listed[key]["blocks"]
            need(sorted(width) == list(range(len(blocks))) and all(is_int(b) and 1 <= b <= full for b in blocks)
                 and min(blocks) < full, f"layer {key}: {RAGGED} blocks")
            for e, b in enumerate(blocks):
                need(width[e] == 128 * b, f"layer {key} expert {e}: {width[e]} neurons, the summary says {b} blocks")
                for p, r in experts[e].items():
                    need(r["rot_in" if p == "down" else "rot_out"] == 128, f"layer {key} expert {e}: {p}'s rotation")

    def verify(self) -> None:
        import numpy as np
        maps = [np.memmap(self.path / f, dtype=np.uint8, mode="r") for f in self.shards]
        for name, r in self.tensors.items():
            base, head = self.where[r["shard"]]
            h = hashlib.sha256()
            for key in sorted(r["parts"]):
                a, b = head[r["parts"][key]]["data_offsets"]
                raw = maps[r["shard"]][base + a:base + b]
                h.update(raw)
                if key == "s_row":
                    v = np.abs(raw.view("<f4"))
                    need(np.isfinite(v).all() and (v >= 2.0 ** -126).all(), f"{name}: a row's scale is not a normal number")
                elif key == "scale":
                    v = raw.view("<f2")
                    need(np.isfinite(v).all() and (v != 0).all(), f"{name}: a row's scale is zero or not finite")
                elif key in ("bits", "out_signs"):
                    n = r["shape"][0] % 32
                    need(n == 0 or int(raw.view("<u4")[-1]) >> n == 0, f"{name}: sign bits past the end")
            need(h.hexdigest() == self.meta["tensor_sha256"][name], f"{name}: its bytes do not match meta.tensor_sha256")

    def lines(self):
        unit = lambda r: struct.pack(">f", r.get("unit", 1.0)).hex()
        yield f"fitq 2 {self.a8 or 0}"
        for i, f in enumerate(self.shards):
            yield f"s {i} {(self.path / f).stat().st_size} {f}"
        for name, r in sorted(self.tensors.items()):
            at, sh, i = r["_at"], r["shape"], r["shard"]
            if r["kind"] in ("packed", "plain8"):
                s = self.tensors[r["sign_in"]] if r["sign_in"] is not None else None
                yield (f"m {name} {r.get('code', 'plain8')} {sh[0]} {sh[1]} {r['rot_in']} {r['rot_out']} {unit(r)} "
                       f"{i} {at['streams']} {at['s_row']} {at.get('out_signs', -1)} "
                       f"{s['shard'] if s else 0} {s['_at']['bits'] if s else -1}")
            elif r["kind"] in ("int8row", "packedrow"):
                yield f"r {name} {r.get('code', 'int8row')} {sh[0]} {sh[1]} {unit(r)} {i} {at['streams']} {at['scales']}"
            elif r["kind"] == "exact" and "block_float" in r:
                bf = r["block_float"]
                s = self.tensors[bf["scale"]]
                f = "e2m1" if bf["format"] == "fp4" else r["dtype"][3:].lower()
                yield (f"b {name} {f} {sh[0]} {sh[1] * (2 if f == 'e2m1' else 1)} {bf['block'][0]} {bf['block'][1]} "
                       f"{i} {at['data']} {s['dtype']} {s['shard']} {s['_at']['data']}")
            elif r["kind"] == "exact":
                yield (f"e {name} {r['dtype']} {i} {at['data']} {math.prod(sh) * ITEM[r['dtype']]} "
                       f"{','.join(map(str, sh)) or '1'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Index a FITQ 2.0 folder.")
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, help="default: <folder>/fitq.idx")
    ap.add_argument("--verify", action="store_true", help="hash every tensor (reads the whole checkpoint)")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    try:
        f = Folder(a.folder, a.allow_partial)
        if a.verify:
            f.verify()
    except (Refused, KeyError, TypeError, OSError) as e:
        print(f"fq2_index: {a.folder}: refused: {e}", file=sys.stderr)
        return 1
    text = "\n".join(f.lines()) + "\n"
    (a.out or a.folder / "fitq.idx").write_text(text)
    print(f"fq2_index: {len(f.tensors)} tensors in {len(f.shards)} shards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
