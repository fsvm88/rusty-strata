"""Generates testdata/template/corpus.json: chat-template render cases with expected output from the Python reference
(jinja2 ImmutableSandboxedEnvironment(trim_blocks, lstrip_blocks, loopcontrols), custom tojson/raise_exception, exactly as
upstream serve/frontend.py ChatTemplate.__init__). Each case is rendered against both real model templates.
Usage: gen_template_corpus.py OUT.json"""
import json, sys, copy
import jinja2

import sys
# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: gen_template_corpus.py <out.json>")
from jinja2.sandbox import ImmutableSandboxedEnvironment

class Refused(Exception): pass

def make(path):
    def raise_exception(m): raise Refused(m)
    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson; env.globals["raise_exception"] = raise_exception
    return env.from_string(open(path, encoding='utf-8').read())

U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
T = lambda c: {"role": "tool", "content": c}
call = lambda name, args, wrap=True: ({"function": {"name": name, "arguments": args}} if wrap else {"name": name, "arguments": args})
TOOLS = [{"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "days": {"type": "integer", "minimum": 1, "maximum": 7.5}}, "required": ["city"]}},
         {"name": "search", "description": "Üñíçødé search 🔍", "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "limit": {"type": "number", "default": 0.1}, "tiny": {"type": "number", "default": 1e-07}, "big": {"type": "number", "default": 1e+16}, "flag": {"type": "boolean", "default": True}, "none": {"default": None}}}}]
ARGS = {"city": "Paris", "n": 3, "f": 1.5, "g": 0.1, "h": 1e-07, "i": 1e+22, "ok": True, "no": None, "list": [1, "two", [3], {"k": "v"}], "obj": {"a": {"b": "ü"}}, "txt": "multi\nline \"q\" 日本"}
cases = []
def add(name, messages, tools=None, **kw): cases.append({"name": name, "ctx": {"messages": messages, "tools": tools, "add_generation_prompt": kw.pop("agp", True), **kw}})
add("single user", [U("Hello")])
add("system+user", [S("You are helpful."), U("Hi")])
add("system with spaces", [S("  padded system \n"), U("  padded user \n\n")])
add("multi-turn", [U("a"), A("b"), U("c")])
add("multi-turn+system", [S("sys"), U("a"), A("b"), U("c"), A("d"), U("e")])
add("assistant reasoning", [U("q"), A("answer", reasoning_content="step one\nstep two"), U("next")])
add("assistant reasoning, preserve off", [U("q"), A("answer", reasoning_content=" think "), U("next")], preserve_thinking=False)
add("assistant reasoning, preserve on", [U("q"), A("answer", reasoning_content=" think "), U("next")], preserve_thinking=True)
add("assistant reasoning non-string", [U("q"), A("answer", reasoning_content=5), A("x", reasoning_content=None), U("next")])
add("assistant content None", [U("q"), A(None), U("next")])
add("assistant empty content", [U("q"), A(""), U("next")])
add("tool call (wrapped)", [U("weather?"), A("", tool_calls=[call("get_weather", ARGS)]), T("sunny"), U("thanks")], TOOLS)
add("tool call (flat)", [U("weather?"), A("let me check", tool_calls=[call("get_weather", ARGS, False)]), T("sunny")], TOOLS)
add("tool call string args", [U("x"), A("", tool_calls=[call("f", "")]), T("r")], TOOLS)
add("tool call no args key", [U("x"), A("", tool_calls=[{"function": {"name": "f"}}]), T("r")], TOOLS)
add("tool call empty dict args", [U("x"), A("", tool_calls=[call("f", {})]), T("r")], TOOLS)
add("parallel tool calls", [U("x"), A("ok", tool_calls=[call("a", {"x": 1}), call("b", {"y": "z"})]), T("ra"), T("rb"), U("go on")], TOOLS)
add("tool responses then assistant", [U("x"), A("", tool_calls=[call("a", {})]), T("r1"), A("done"), U("more")], TOOLS)
add("tool message last", [U("x"), A("", tool_calls=[call("a", {})]), T("r1")], TOOLS)
add("tool response multiline", [U("x"), A("", tool_calls=[call("a", {})]), T("line1\nline2\n")], TOOLS)
add("user tool_response wrapper only (no query)", [U("<tool_response>\nx\n</tool_response>")])
add("tools + system", [S("Be brief."), U("hi")], TOOLS)
add("tools empty list", [U("hi")], [])
add("tools single", [U("hi")], TOOLS[:1])
add("content parts text", [U([{"type": "text", "text": "one "}, {"type": "text", "text": "two"}])])
add("content part image", [U([{"type": "image", "image": "x.png"}, {"type": "text", "text": "what?"}])])
add("content part image_url + vision ids", [U([{"type": "image_url", "image_url": {"url": "u"}}, {"type": "text", "text": "a"}, {"type": "image"}])], add_vision_id=True)
add("content part video", [U([{"type": "video", "video": "v.mp4"}, {"type": "text", "text": "a"}])], add_vision_id=True)
add("system parts", [S([{"type": "text", "text": "sys parts"}]), U("hi")])
add("system with image (error)", [S([{"type": "image"}]), U("hi")])
add("empty user", [U("")])
add("whitespace/newlines", [U("\n\n  a \n b \n\n")])
add("unicode", [U("日本語 émoji 😀  nbsp   \u0085")])
add("jinja-looking text", [U("{{ 1+1 }} {% if x %}y{% endif %} {# c #}")])
add("tag-looking text", [U("</think> <think> <tool_call> <|im_end|>"), A("<tool_call>x</tool_call>"), U("n")])
add("no generation prompt", [U("hi")], agp=False)
add("thinking disabled", [U("hi")], enable_thinking=False)
add("thinking enabled", [U("hi")], enable_thinking=True)
add("effort low", [U("hi")], reasoning_effort="low")
add("effort medium", [U("hi")], reasoning_effort="medium")
add("effort xhigh", [U("hi")], reasoning_effort="xhigh")
add("effort bad", [U("hi")], reasoning_effort="turbo")
add("effort + thinking off", [U("hi")], reasoning_effort="low", enable_thinking=False)
add("effort + system + tools", [S("sys"), U("hi")], TOOLS, reasoning_effort="low")
add("error: no messages", [])
add("error: system not first", [U("a"), S("late"), U("b")])
add("error: unknown role", [U("a"), {"role": "narrator", "content": "x"}, U("b")])
add("developer role", [{"role": "developer", "content": "dev"}, U("b")])
add("developer + system", [{"role": "developer", "content": "dev"}, S("sys"), U("b")])
add("error: content int", [U(5)])
add("error: content part unknown", [U([{"type": "audio"}])])
add("content mapping", [U({"text": "x"})])
add("only assistant", [A("hi")])
add("long conversation", [m for i in range(6) for m in (U(f"q{i}"), A(f"a{i}", reasoning_content=f"t{i}"))] + [U("last")])
out = []
for tname in ("swift", "qwen36"):
    t = make(f"testdata/template/{tname}.jinja")
    for c in cases:
        ctx = copy.deepcopy(c["ctx"])
        try:
            res = {"ok": t.render(**ctx)}
        except Refused as e:
            res = {"err": {"kind": "refused", "msg": str(e)}}
        except Exception as e:
            res = {"err": {"kind": "other", "msg": f"{type(e).__name__}: {e}"}}
        out.append({"template": tname, "name": c["name"], "ctx": c["ctx"], "expected": res})
json.dump({"provenance": {"generator": "tools/oracle/gen_template_corpus.py", "jinja2": jinja2.__version__, "python": sys.version.split()[0],
           "templates": "tokenizer.chat_template of Swift-Qwen3.8-Flash-Next IQ2_XS and Qwen3.6-35B-A3B-UD-IQ2_M", "date": "2026-10-28"}, "cases": out}, open(sys.argv[1], "w"), ensure_ascii=False, indent=0)
ok = sum(1 for o in out if "ok" in o["expected"]); ref = sum(1 for o in out if o["expected"].get("err", {}).get("kind") == "refused")
print("cases", len(out), "ok", ok, "refused", ref, "other-errors", len(out) - ok - ref)
