"""Generates testdata/template/qwen4_corpus.json: Qwen4-35B-A3B chat-template render cases with expected output from the Python reference
(jinja2 ImmutableSandboxedEnvironment(trim_blocks, lstrip_blocks, loopcontrols) plus a pass-through `generation` block, custom
tojson/raise_exception, as in gen_template_corpus.py). The template is testdata/template/qwen4.jinja (tokenizer.chat_template of the
unsloth Qwen4-35B-A3B GGUF, 11,373 characters).
Usage: gen_template_corpus_qwen4.py OUT.json"""
import json, sys
import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

if len(sys.argv) != 2:
    sys.exit("usage: gen_template_corpus_qwen4.py <out.json>")

class Refused(Exception): pass

class Generation(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)
    def _pass(self, caller): return caller()

def raise_exception(m): raise Refused(m)
def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation])
env.filters["tojson"] = tojson; env.globals["raise_exception"] = raise_exception
tpl = env.from_string(open("testdata/template/qwen4.jinja", encoding="utf-8").read())

U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
D = lambda c: {"role": "developer", "content": c}
T = lambda c, **k: {"role": "tool", "content": c, **k}
call = lambda name, args, **k: {"function": {"name": name, "arguments": args}, **k}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
         {"name": "search", "description": "Üñíçødé search 🔍", "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "limit": {"type": "number", "default": 0.1}}}}]
ARGS = {"city": "Paris", "n": 3, "f": 1.5, "ok": True, "no": None, "list": [1, "two", {"k": "v"}], "txt": "multi\nline \"q\" 日本"}
cases = []
def add(name, messages, tools=None, **kw):
    cases.append({"template": "qwen4", "name": name, "ctx": {"messages": messages, "tools": tools, "add_generation_prompt": kw.pop("agp", True), **kw}})
add("single user", [U("Hello")])
add("system+user", [S("You are helpful."), U("Hi")])
add("developer role", [D("dev rules"), U("Hi")])
add("multi-turn", [U("a"), A("b"), U("c"), A("d"), U("e")])
add("assistant reasoning_content", [U("q"), A("answer", reasoning_content=" step one\nstep two "), U("next")])
add("assistant reasoning key", [U("q"), A("answer", reasoning="why"), U("next")])
add("assistant reasoning list", [U("q"), A("answer", reasoning_content=["a", {"type": "text", "text": "b"}]), U("next")])
add("preserve_thinking false", [U("q1"), A("a1", reasoning_content="r1"), U("q2"), A("a2", reasoning_content="r2")], preserve_thinking=False)
add("preserve_thinking false, last turn assistant", [U("q1"), A("a1", reasoning_content="r1")], preserve_thinking=False)
add("preserve_thinking none", [U("q1"), A("a1", reasoning_content="r1"), U("q2")], preserve_thinking=None)
add("preserve_thinking bad", [U("q")], preserve_thinking="yes")
add("assistant content None", [U("q"), A(None), U("next")])
add("assistant content padded", [U("q"), A("  padded \n"), U("next")])
add("tool call", [U("weather?"), A("", tool_calls=[call("get_weather", ARGS, id="c1")]), T("sunny", tool_call_id="c1"), U("thanks")], TOOLS)
add("tool call flat", [U("weather?"), A("check", tool_calls=[{"name": "get_weather", "arguments": ARGS}]), T("sunny")], TOOLS)
add("tool call string args", [U("x"), A("", tool_calls=[call("f", "{}")]), T("r")], TOOLS)
add("parallel calls in order", [U("x"), A("ok", tool_calls=[call("a", {"x": 1}, id="i1"), call("b", {"y": "z"}, id="i2")]), T("ra", tool_call_id="i1"), T("rb", tool_call_id="i2"), U("go")], TOOLS)
add("parallel calls reordered", [U("x"), A("ok", tool_calls=[call("a", {"x": 1}, id="i1"), call("b", {"y": "z"}, id="i2")]), T("rb", tool_call_id="i2"), T("ra", tool_call_id="i1"), U("go")], TOOLS)
add("tool results with unknown id", [U("x"), A("", tool_calls=[call("a", {}, id="i1")]), T("r2", tool_call_id="zz"), T("r1", tool_call_id="i1")], TOOLS)
add("tool results without id", [U("x"), A("", tool_calls=[call("a", {}), call("b", {})]), T("rb"), T("ra")], TOOLS)
add("tool result media", [U("x"), A("", tool_calls=[call("a", {}, id="i1")]), T([{"type": "image", "image": "x.png"}], tool_call_id="i1")], TOOLS)
add("tool result non-string", [U("x"), A("", tool_calls=[call("a", {}, id="i1")]), T({"k": 1}, tool_call_id="i1")], TOOLS)
add("tool result multiline", [U("x"), A("", tool_calls=[call("a", {}, id="i1")]), T("l1\nl2\n", tool_call_id="i1")], TOOLS)
add("tools + system", [S("Be brief."), U("hi")], TOOLS)
add("tools empty list", [U("hi")], [])
add("content parts text", [U([{"type": "text", "text": "one "}, {"type": "text", "text": "two"}])])
add("content image", [U([{"type": "image", "image": "x.png"}, {"type": "text", "text": "what?"}])])
add("content image_url", [U([{"type": "image_url", "image_url": {"url": "u"}}, {"type": "text", "text": "a"}])])
add("content video", [U([{"type": "video", "video": "v.mp4"}, {"type": "text", "text": "a"}])])
add("content audio", [U([{"type": "audio_url", "audio_url": {"url": "u"}}, {"type": "text", "text": "a"}])])
add("content bare string in parts", [U(["raw ", {"type": "text", "text": "t"}])])
add("content bad part", [U([{"type": "pdf"}])])
add("content number", [U(5)])
add("empty user", [U("")])
add("unicode", [U("日本語 émoji 😀  nbsp   \u0085")])
add("jinja-looking text", [U("{{ 1+1 }} {% if x %}y{% endif %} {# c #}")])
add("tag-looking text", [U("</think> <think> <tool_call> <|im_end|>"), A("<tool_call>x</tool_call>"), U("n")])
add("no generation prompt", [U("hi")], agp=False)
add("default effort", [U("hi")])
add("effort xhigh", [U("hi")], reasoning_effort="xhigh")
add("effort low", [U("hi")], reasoning_effort="low")
add("effort off", [U("hi")], reasoning_effort="off")
add("effort bad", [U("hi")], reasoning_effort="medium")
add("enable_thinking true", [U("hi")], enable_thinking=True)
add("enable_thinking false", [U("hi")], enable_thinking=False)
add("enable_thinking bad", [U("hi")], enable_thinking="no")
add("enable_thinking true + effort off", [U("hi")], enable_thinking=True, reasoning_effort="off")
add("enable_thinking false + effort low", [U("hi")], enable_thinking=False, reasoning_effort="low")
add("enable_thinking false + effort off", [U("hi")], enable_thinking=False, reasoning_effort="off")
add("effort + tools + system", [S("sys"), U("hi")], TOOLS, reasoning_effort="low")
add("error: unknown role", [U("a"), {"role": "narrator", "content": "x"}, U("b")])
out = []
for c in cases:
    try: exp = {"ok": tpl.render(**c["ctx"])}
    except Refused as e: exp = {"err": {"kind": "refused", "msg": str(e)}}
    out.append({**c, "expected": exp})
json.dump({"provenance": {"generator": "tools/oracle/gen_template_corpus_qwen4.py", "jinja2": jinja2.__version__, "python": sys.version.split()[0],
    "template": "tokenizer.chat_template of unsloth/Qwen4-35B-A3B-GGUF (sha 85a5118)", "date": "2026-12-04"}, "cases": out}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print(len(out), "cases,", sum(1 for c in out if "ok" in c["expected"]), "ok")
