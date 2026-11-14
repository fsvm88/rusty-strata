"""S02-O9 evidence: does llama.cpp accept two special tokens with the same text (equal-length literals)?

llama.cpp sorts its special-token cache by text length with an unstable std::sort (llama-vocab.cpp:3038), so the order of
equal-length literals would matter only if two different ids could carry the same text. This writes a tiny byte-level
GGUF (byte tokens plus CONTROL specials) and runs tokenize_batch on it:

  * `uniq N`: N distinct special literals (a control case, must succeed);
  * `dup N`: the same, with a second copy of `<dup>` at another id (llama.cpp aborts at load:
    GGML_ASSERT(id_to_token.size() == token_to_id.size()), llama-vocab.cpp:2539).

Usage: gen_dup_literal.py uniq|dup N WORKDIR TOKENIZE_BATCH_BIN
"""
import os
import struct
import subprocess
import sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (4 <= len(sys.argv) - 1 <= 4):
    sys.exit("usage: gen_dup_literal.py <mode> <n> <workdir> <binary>")

sys.dont_write_bytecode = True


def gs(s):
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv(key, vtype, payload):
    return gs(key) + struct.pack("<I", vtype) + payload


def bytechar(b):
    """GPT-2 bytes_to_unicode, written out here (S02-R003)."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for x in range(256):
        if x not in bs:
            bs.append(x)
            cs.append(256 + n)
            n += 1
    return chr(cs[bs.index(b)])


def write_gguf(path, tokens, types):
    kvs = [
        kv("general.architecture", 8, gs("llama")),
        kv("llama.context_length", 4, struct.pack("<I", 128)),
        kv("llama.embedding_length", 4, struct.pack("<I", 8)),
        kv("llama.block_count", 4, struct.pack("<I", 1)),
        kv("llama.feed_forward_length", 4, struct.pack("<I", 8)),
        kv("llama.attention.head_count", 4, struct.pack("<I", 1)),
        kv("tokenizer.ggml.model", 8, gs("gpt2")),
        kv("tokenizer.ggml.pre", 8, gs("qwen2")),
        kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(gs(t) for t in tokens)),
        kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(types)) + struct.pack("<%di" % len(types), *types)),
        kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 0)),
        kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 0)),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs)) + b"".join(kvs))


def main():
    mode, n, workdir, binary = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    os.makedirs(workdir, exist_ok=True)
    base = [bytechar(b) for b in range(256)]
    specials = [f"<s{k:02d}>" for k in range(n)]
    if mode == "dup":
        specials = specials[: n // 2] + ["<dup>"] + specials[n // 2 :] + ["<dup>"]
    tokens = base + specials
    types = [1] * 256 + [3] * len(specials)
    path = os.path.join(workdir, f"{mode}{n}.gguf")
    write_gguf(path, tokens, types)
    hexin = path + ".hex"
    with open(hexin, "w") as f:
        f.write("a<dup>b<s00>c".encode("utf-8").hex() + "\n")
    out = subprocess.run([binary, path, "1", hexin], capture_output=True, text=True)
    print(mode, n, "rc", out.returncode, out.stdout.strip(), "|", out.stderr.strip()[-200:])


if __name__ == "__main__":
    main()
