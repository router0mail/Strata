#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""fq2_vectors_test.py - the decoder against the format's own conformance vectors.

  git clone https://github.com/Morrowmake/fitq
  g++ -std=c++20 -O2 fq2_dump.cpp -o fq2_dump
  python3 fq2_vectors_test.py fitq/vectors_v2 ./fq2_dump

Every folder goes through fq2_index.py and fq2_dump; the decoded values must have the SHA-256 the vectors give.  Faults
must be seen: the folders a reader has to refuse, and one flipped bit for each matrix and table.
"""
import base64
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

TOOL = pathlib.Path(__file__).resolve().with_name("fq2_index.py")
fails = checks = 0


def check(ok, what):
    global fails, checks
    checks += 1
    if not ok:
        fails += 1
        print("FAIL", what)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def decode(binary, folder, out, verify=True):
    out.mkdir()
    r = subprocess.run([sys.executable, TOOL, folder, "--out", out / "idx"] + ["--verify"] * verify, capture_output=True, text=True)
    if r.returncode:
        return r.stderr.strip()
    r = subprocess.run([binary, out / "idx", folder, out], capture_output=True, text=True)
    return r.stderr.strip() if r.returncode else ""


def row_error(a, ref):
    return float((np.abs(a.astype("f8") - ref).max(-1) / np.maximum(np.abs(ref).max(-1), 1e-300)).max())


def main():
    vec, binary = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    want = json.loads((vec / "EXPECTED.json").read_text())
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="fitq-vec-"))
    exact = close = 0
    for key, ent in want["files"].items():
        out = tmp / key
        err = decode(binary, vec / key, out)
        check(not err, f"{key}: {err}")
        for name, e in ent["tensors"].items():
            get = lambda ext: (out / f"{name}.{ext}").read_bytes()
            if e["kind"] == "signs":
                continue  # seen through the matrices that use them
            if "orig_f32_sha256" in e:
                check(sha(get("rot")) == e["rotated_f32_sha256"], f"{key} {name}: rotated values")
                if sha(get("orig")) == e["orig_f32_sha256"]:
                    exact += 1
                else:  # the format allows 2^-22 of the row's largest value here (FP64 sums in another order)
                    ref = np.frombuffer(base64.b64decode(e["orig_f32_b64"]), "<f4").reshape(e["shape"])
                    err = row_error(np.frombuffer(get("orig"), "<f4").reshape(e["shape"]), ref)
                    close += 1
                    check(err <= 2.0 ** -22, f"{key} {name}: original values, error {err:.3g}")
            elif "values_f32_sha256" in e:
                check(sha(get("values")) == e["values_f32_sha256"], f"{key} {name}: values")
            else:
                check(sha(get("raw")) == e["raw_sha256"], f"{key} {name}: bytes")
    print(f"matrices in the original basis: {exact} bit for bit, {close} within the format's 2^-22")

    for key in want["refused"]:
        check("refused" in decode(binary, vec / key, tmp / key.replace("/", "_")), f"{key} must be refused")
    # one flipped bit: --verify names it, and without --verify the decoded values differ
    bad = tmp / "flipped"
    shutil.copytree(vec / "single", bad)
    ent = want["files"]["single"]["tensors"]
    sys.path.insert(0, str(TOOL.parent))
    import fq2_index
    recs = fq2_index.Folder(bad).tensors
    clean = (bad / "model.safetensors").read_bytes()
    for i, (name, e) in enumerate(sorted(ent.items())):
        if e["kind"] not in ("packed", "packedrow", "int8row", "plain8"):
            continue
        raw = bytearray(clean)
        raw[recs[name]["_at"]["streams"] + 1] ^= 0x10
        (bad / "model.safetensors").write_bytes(raw)
        check("do not match" in decode(binary, bad, tmp / f"f{i}"), f"{name}: a flipped bit passes --verify")
        check(not decode(binary, bad, tmp / f"g{i}", verify=False), f"{name}: dump of the flipped file")
        ext, k = ("rot", "rotated_f32_sha256") if "orig_f32_sha256" in e else ("values", "values_f32_sha256")
        check(sha((tmp / f"g{i}" / f"{name}.{ext}").read_bytes()) != e[k], f"{name}: a flipped bit is not seen")
    shutil.rmtree(tmp)
    print(f"fq2_vectors_test: {checks} checks, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
