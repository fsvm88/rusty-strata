"""Writes a vocabulary-only copy of a GGUF with `tokenizer.ggml.pre` replaced (S02-R016, S17-R005 oracle input).

The copy keeps every metadata key/value byte-for-byte (tokens, merges, token types, hyperparameters) except the value of
`tokenizer.ggml.pre`, and has no tensors (tensor count 0, nothing after the key/value section). llama.cpp's vocab-only load
then sees the same vocabulary with the requested pre-tokenizer name. Nothing is copied from the weights.

Usage: gguf_pre_vocab.py SRC OUT PRE      (PRE == '-' keeps the file's own value)
Prints the sha256 of OUT and the original pre value."""
import hashlib
import struct
import sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (3 <= len(sys.argv) - 1 <= 3):
    sys.exit("usage: gguf_pre_vocab.py <src.gguf> <out.gguf> <pre-tokenizer>")

sys.dont_write_bytecode = True

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_str(buf, pos):
    (n,) = struct.unpack_from("<Q", buf, pos)
    return buf[pos + 8 : pos + 8 + n].decode("utf-8"), pos + 8 + n


def skip_value(buf, pos, vtype):
    if vtype in SCALAR:
        return pos + struct.calcsize("<" + SCALAR[vtype])
    if vtype == 8:
        _, pos = read_str(buf, pos)
        return pos
    if vtype == 9:
        (etype,) = struct.unpack_from("<I", buf, pos)
        (count,) = struct.unpack_from("<Q", buf, pos + 4)
        pos += 12
        if etype in SCALAR:
            return pos + count * struct.calcsize("<" + SCALAR[etype])
        for _ in range(count):
            pos = skip_value(buf, pos, etype)
        return pos
    raise ValueError(f"unknown GGUF value type {vtype}")


def parse_kv(body, n_kv):
    """Returns (pre value, byte span of the pre value's type field + value, end of the KV section) or raises IndexError
    when `body` is too short to hold the whole key/value section."""
    pos = 24
    pre_info = None
    for _ in range(n_kv):
        key, pos = read_str(body, pos)
        (vtype,) = struct.unpack_from("<I", body, pos)
        pos += 4
        vstart = pos
        pos = skip_value(body, pos, vtype)
        if key == "tokenizer.ggml.pre":
            assert vtype == 8, "tokenizer.ggml.pre is not a string"
            pre_info = (read_str(body, vstart)[0], vstart - 4, pos)
    return pre_info, pos


def write_vocab_copy(src, out, pre):
    """Writes the vocabulary-only copy of `src` with `pre` as its pre-tokenizer name ('-' keeps the original).
    Returns (sha256 hex of the copy, original pre value, written pre value)."""
    with open(src, "rb") as f:
        magic, version, _n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", "not a GGUF file"
        assert version in (2, 3), f"unsupported GGUF version {version}"
        # The key/value section sits at the start of the file, before any tensor data. Read a growing prefix until it parses.
        size = 64 << 20
        while True:
            f.seek(0)
            body = f.read(size)
            try:
                pre_info, kv_end = parse_kv(body, n_kv)
                break
            except (IndexError, struct.error):
                if len(body) < size:
                    raise SystemExit("file ends inside the key/value section")
                size *= 2
    if pre_info is None:
        if pre != "-":
            raise SystemExit("tokenizer.ggml.pre is missing; refusing to add it")
        # PRE '-' on a file without the key (gemma4 has none): the key/value section is copied as it is
        data = struct.pack("<4sIQQ", b"GGUF", version, 0, n_kv) + body[24:kv_end]
        with open(out, "wb") as g:
            g.write(data)
        return hashlib.sha256(data).hexdigest(), "(absent)", "(absent)"
    original, type_at, value_end = pre_info
    new_pre = original if pre == "-" else pre
    encoded = new_pre.encode("utf-8")
    new_value = struct.pack("<I", 8) + struct.pack("<Q", len(encoded)) + encoded
    header = struct.pack("<4sIQQ", b"GGUF", version, 0, n_kv)
    data = header + body[24:type_at] + new_value + body[value_end:kv_end]
    with open(out, "wb") as g:
        g.write(data)
    return hashlib.sha256(data).hexdigest(), original, new_pre


def main():
    src, out, pre = sys.argv[1], sys.argv[2], sys.argv[3]
    digest, original, new_pre = write_vocab_copy(src, out, pre)
    print("sha256", digest)
    print("original_pre", original, "written_pre", new_pre)


if __name__ == "__main__":
    main()
