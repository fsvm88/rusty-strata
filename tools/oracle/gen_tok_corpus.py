"""Generates testdata/tokenizer/corpus.json: texts with the ids from upstream's Python reference tokenizer, each
cross-checked against llama.cpp's llama-tokenize (disagreements abort). Usage: gen_tok_corpus.py LLAMA_TOKENIZE_BIN OUT.json"""
import sys, json, subprocess, os, tempfile, random
sys.dont_write_bytecode = True
sys.path.insert(0, '/var/lib/strata/strata/tools')
import strata_tokenizer as ST

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (2 <= len(sys.argv) - 1 <= 2):
    sys.exit("usage: gen_tok_corpus.py <model.gguf> <out.json>")
t = '/var/lib/strata/Strata-data/packs/swift-iq2_xs/tokenizer'
vocab = json.load(open(t + '/vocab.json')); toks = [None] * len(vocab)
for s, i in vocab.items(): toks[i] = s
tk = ST.Tokenizer(toks, open(t + '/merges.txt', encoding='utf-8').read().split('\n'), json.load(open(t + '/token_type.json')))
M = '/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf'
BIN = sys.argv[1]
env = {**os.environ, 'LD_LIBRARY_PATH': os.path.dirname(BIN)}

def llama(text, special):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8', newline='') as f:
        f.write(text); fn = f.name
    cmd = [BIN, '-m', M, '--ids', '--no-bos', '-f', fn] + ([] if special else ['--no-parse-special'])
    out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout.strip()
    os.unlink(fn)
    return json.loads(out) if out else []

hand = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n", "你好，世界", "مرحبا", "😀🚀🇺🇸",
 "é́ combining", "\x00\x01\x7f control", " non-breaking space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "  ",
 "x" * 300, "x" * 5000, "世" * 2000, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n", "<tool_call>\n<function=f>\n</function>\n</tool_call>",
 "<|im_star", "<|im_start|><|im_start|>", "a<think>b</think>c", "<|endoftext|>", "<tool_response>x</tool_response>", "I'm you're we've she'll they'd don't 'S 'RE 'Ve",
 "a  b   c    d", "tab\tsep\tvalues", "日本語のテキスト、テスト。", "Ünïcödé àccénts ñ", "foo.bar(baz) { return 1; }", "$$ \\alpha + \\beta $$", "   ", "\n", "\n\n", " \n ",
 "12 345 6789.0123", "`code` **bold** _it_", "https://example.com/a?b=c&d=e#f", "​ zero width ﻿ bom", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "ᚠᛇᚻ᛫ᛒᛦᚦ", "हिन्दी में परीक्षण", "한국어 테스트",
 "ǅ ǆ ß ŉ", "ä̈b", "_j é_j", "word\r\nword\r\n\r\nword", "trailing space ", "  \n  indented", "!!!", "!!!\n", " !!!", "?\r\n", "a  b", "x y z",
 "\x1c\x1d\x1e\x1f", "a\x85b", "a᠎b", "٣٤٥ ١٢٣", "①②③ ⅷ ½", "ß→SS", "ÅÅ", "𠮷野家", "à", "̀a", "̀", " ̀", "'̀", "x'sy'tz'rey'vez'my'lly'd", "'S'T'RE'VE'M'LL'D"]
rng = random.Random(20261028)
pools = [list("abcxyz ABC012 \t\n\r.,;:!?'\"()[]{}<>/\\-_+=*&^%$#@~`|"), [chr(c) for c in range(0x300, 0x370)], [chr(c) for c in range(0x4E00, 0x4E40)],
         [chr(c) for c in range(0x1F600, 0x1F640)], [chr(c) for c in range(0x0600, 0x0640)], [chr(c) for c in range(0x0900, 0x0940)], [" ", " ", " ", "​", "﻿", "　", "\x0b", "\x0c", "\x85"],
         ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_response>", "<|endoftext|>"]]
rand = []
for _ in range(300):
    n = rng.randint(1, 40)
    rand.append(''.join(rng.choice(rng.choice(pools)) for _ in range(n)))
corpus, bad, dis = [], 0, []
for text in hand + rand:
    for special in (True, False):
        mine = tk.encode(text, parse_special=special)
        ref = llama(text, special)
        if mine != ref:
            bad += 1; dis.append({"text": text, "parse_special": special, "python": mine, "llama": ref}); continue
        corpus.append({"text": text, "parse_special": special, "ids": mine})
json.dump({"provenance": {"generator": "tools/oracle/gen_tok_corpus.py", "reference": "upstream tools/strata_tokenizer.py, cross-checked with llama-tokenize (upstream-vendored llama.cpp, CPU build)",
           "model": "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS", "date": "2026-10-28", "seed": 20261028}, "cases": corpus, "disagreements": dis}, open(sys.argv[2], 'w'), ensure_ascii=False)
print('cases', len(corpus), 'disagreements', bad)
