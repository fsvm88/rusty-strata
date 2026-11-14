import sys, json, subprocess, os, tempfile
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,'/var/lib/strata/strata/tools')
sys.dont_write_bytecode=True
import strata_tokenizer as ST

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: tokcmp.py <model.gguf>")
t='/var/lib/strata/Strata-data/packs/swift-iq2_xs/tokenizer'
vocab=json.load(open(t+'/vocab.json')); toks=[None]*len(vocab)
for s,i in vocab.items(): toks[i]=s
tk=ST.Tokenizer(toks, open(t+'/merges.txt',encoding='utf-8').read().split('\n'), json.load(open(t+'/token_type.json')))
M='/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf'
BIN=sys.argv[1]
corpus=["Hello, world!","  leading and trailing  ","a\n\n\nb","def f(x):\n\treturn x  # comment\n","你好，世界","مرحبا","😀🚀🇺🇸","é́ combining","\x01\x7f control"," non-breaking space","1234567890","MixedCASE_and-dashes","\r\n\r\n","  ","x"*300,
"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n","<tool_call>\n<function=f>\n</function>\n</tool_call>","<|im_star","I'm you're we've she'll they'd don't","a  b   c    d","tab\tsep\tvalues","日本語のテキスト、テスト。","Ünïcödé àccénts ñ","foo.bar(baz) { return 1; }","$$ \\alpha + \\beta $$","   ","\n","","12 345 6789.0123","`code` **bold** _it_","https://example.com/a?b=c&d=e#f","​ zero width ﻿ bom","𝔘𝔫𝔦𝔠𝔬𝔡𝔢","ᚠᛇᚻ᛫ᛒᛦᚦ","हिन्दी में परीक्षण","한국어 테스트","ǅ ǆ ß ŉ","ä̈b","_j é_j"]
bad=0
for s in corpus:
    with tempfile.NamedTemporaryFile('w',suffix='.txt',delete=False,encoding='utf-8',newline='') as f: f.write(s); fn=f.name
    out=subprocess.run([BIN,'-m',M,'--ids','--no-bos','-f',fn],capture_output=True,text=True,env={**os.environ,'LD_LIBRARY_PATH':os.path.dirname(BIN)}).stdout.strip()
    os.unlink(fn)
    try: ref=json.loads(out) if out else []
    except Exception as e: ref=('ERR',out[:80])
    mine=tk.encode(s,parse_special=True)
    if mine!=ref:
        bad+=1; print('DIFF',repr(s[:40]),'py=',mine[:12],'llama=',ref[:12] if isinstance(ref,list) else ref)
print('strings',len(corpus),'diffs',bad)
