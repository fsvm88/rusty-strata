"""Generates testdata/template/corpus_moe.json: render cases for the chat templates of gpt-oss and the DeepSeek models
(S03-R012), with expected output from the Python reference (jinja2 ImmutableSandboxedEnvironment(trim_blocks, lstrip_blocks,
loopcontrols), custom tojson / raise_exception, plus `strftime_now` fixed at 2026-11-09 12:00:00 UTC and `from_json`).
The templates are llama.cpp's own copies (models/templates, MIT) of the vendors' chat templates:
  gptoss = openai-gpt-oss-120b, deepseek_v31 / _v32 / _v4 / _v4_flash = DeepSeek-V3.1 / V3.2 / V4 / V4-Flash-0731,
  deepseek_r1_qwen = DeepSeek-R1-Distill-Qwen-32B.
Usage: gen_template_corpus_moe.py OUT.json   (run from the repository root)"""
import copy
import datetime
import json
import sys

import jinja2

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: gen_template_corpus_moe.py <out.json>")
from jinja2.sandbox import ImmutableSandboxedEnvironment

NOW = datetime.datetime(2026, 11, 9, 12, 0, 0, tzinfo=datetime.timezone.utc)
TEMPLATES = ["gptoss", "deepseek_v31", "deepseek_v32", "deepseek_v4", "deepseek_v4_flash", "deepseek_r1_qwen"]


class Refused(Exception):
    pass


def make(path):
    def raise_exception(m):
        raise Refused(m)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.filters["from_json"] = lambda s: json.loads(s)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: NOW.strftime(fmt)
    return env.from_string(open(path, encoding="utf-8").read())


U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
D = lambda c: {"role": "developer", "content": c}
T = lambda c, **k: {"role": "tool", "content": c, **k}
call = lambda name, args: {"type": "function", "function": {"name": name, "arguments": args}}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                       "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"},
                       "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search", "description": "Search 🔍",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "limit": {"type": "number"},
                       "flag": {"type": "boolean"}, "opts": {"type": "object", "properties": {"a": {"type": "string"}}}}}}},
    {"type": "function", "function": {"name": "noargs", "description": "No arguments", "parameters": {"type": "object", "properties": {}}}},
]
ARGS = {"city": "Paris", "days": 3, "ok": True, "no": None, "list": [1, "two"], "obj": {"a": {"b": "ü"}}, "txt": "multi\nline \"q\" 日本"}
cases = []


def add(name, messages, tools=None, **kw):
    cases.append({"name": name, "ctx": {"messages": messages, "tools": tools, "add_generation_prompt": kw.pop("agp", True), **kw}})


add("single user", [U("Hello")])
add("system+user", [S("You are helpful."), U("Hi")])
add("developer+user", [D("Answer in French."), U("Hi")])
add("multi-turn", [U("a"), A("b"), U("c")])
add("multi-turn+system", [S("sys"), U("a"), A("b"), U("c"), A("d"), U("e")])
add("no generation prompt", [U("hi")], agp=False)
add("ends with assistant, no prompt", [U("hi"), A("hello")], agp=False)
add("assistant thinking field", [U("q"), A("answer", thinking="step one\nstep two"), U("next")])
add("assistant reasoning_content", [U("q"), A("answer", reasoning_content="step one\nstep two"), U("next")])
add("last assistant with reasoning, no prompt", [U("q"), A("answer", thinking="why", reasoning_content="why")], agp=False)
add("tools only", [U("weather?")], TOOLS)
add("tools + system", [S("Be brief."), U("weather?")], TOOLS)
add("tools single", [U("hi")], TOOLS[:1])
add("tools empty list", [U("hi")], [])
add("tool call and result", [U("weather?"), A("", tool_calls=[call("get_weather", {"city": "Paris"})]), T("sunny"), U("thanks")], TOOLS)
add("tool call, final answer after", [U("weather?"), A("", tool_calls=[call("get_weather", {"city": "Paris"})]), T("sunny"), A("It is sunny."), U("thanks")], TOOLS)
add("tool call with content", [U("weather?"), A("checking", tool_calls=[call("get_weather", ARGS)]), T("sunny")], TOOLS)
add("tool call with thinking", [U("weather?"), A("", thinking="need weather", tool_calls=[call("get_weather", ARGS)]), T("sunny")], TOOLS)
add("tool call content and thinking (error)", [U("x"), A("c", thinking="t", tool_calls=[call("a", {})]), T("r")], TOOLS)
add("tool call string arguments", [U("x"), A("", tool_calls=[call("get_weather", '{"city": "Rome", "days": 2}')]), T("r")], TOOLS)
add("tool call flat", [U("x"), A("", tool_calls=[{"name": "get_weather", "arguments": {"city": "Rome"}}]), T("r")], TOOLS)
add("tool result json", [U("x"), A("", tool_calls=[call("search", {"q": "a"})]), T('{"hits": [1, 2]}')], TOOLS)
add("tool result multiline", [U("x"), A("", tool_calls=[call("search", {"q": "a"})]), T("line1\nline2\n")], TOOLS)
add("parallel tool calls", [U("x"), A("ok", tool_calls=[call("get_weather", {"city": "A"}), call("search", {"q": "b"})]), T("ra"), T("rb"), U("go on")], TOOLS)
add("tool message first (error)", [T("r"), U("x")], TOOLS)
add("tool role without call (error)", [U("x"), T("r")], TOOLS)
add("channel tags in content (error)", [U("x"), A("<|channel|>final<|message|>y"), U("z")])
add("empty user", [U("")])
add("whitespace/newlines", [U("\n\n  a \n b \n\n")])
add("unicode", [U("日本語 émoji 😀  nbsp   \u0085")])
add("jinja-looking text", [U("{{ 1+1 }} {% if x %}y{% endif %} {# c #}")])
add("special-token text", [U("<|end|> <|start|> <｜User｜> <｜Assistant｜>"), A("<|return|>"), U("n")])
add("only assistant", [A("hi")])
add("assistant content None", [U("q"), A(None), U("next")])
add("effort low", [U("hi")], reasoning_effort="low")
add("effort high + system + tools", [S("sys"), U("hi")], TOOLS, reasoning_effort="high")
add("builtin tools browser", [U("hi")], builtin_tools=["browser"])
add("builtin tools both", [U("hi")], builtin_tools=["browser", "python"])
add("model identity", [U("hi")], model_identity="You are TestBot.")
add("enable_thinking true", [U("hi")], enable_thinking=True)
add("enable_thinking false", [U("hi")], enable_thinking=False)
add("thinking true", [U("hi")], thinking=True)
add("thinking false", [U("hi")], thinking=False)
add("thinking + reasoning history", [U("q"), A("a", reasoning_content="r"), U("n")], thinking=True)
add("tools + thinking", [U("hi")], TOOLS, thinking=True)
add("drop_thinking false", [U("q"), A("a", reasoning_content="r"), U("n")], thinking=True, drop_thinking=False)
add("reasoning effort max (v4)", [U("hi")], thinking=True, reasoning_effort="max")
add("response_format", [U("hi")], response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}})
add("prefix assistant (v3.1)", [U("q"), A("start of reply", prefix=True)], agp=False)
add("system with tools and thinking", [S("sys"), U("hi")], TOOLS, thinking=True)
add("long conversation", [m for i in range(6) for m in (U(f"q{i}"), A(f"a{i}", reasoning_content=f"t{i}"))] + [U("last")])
add("tool loop with reasoning", [U("w?"), A("", reasoning_content="think1", tool_calls=[call("get_weather", {"city": "P"})]), T("sun"), A("", reasoning_content="think2", tool_calls=[call("search", {"q": "z"})]), T("res"), A("final", reasoning_content="think3"), U("more")], TOOLS, thinking=True)
add("error: no messages", [])
add("content parts", [U([{"type": "text", "text": "one "}, {"type": "text", "text": "two"}])])
add("content parts repr", [U([{"type": "text", "text": "it's \"q\" \\ \n\t", "flag": True, "n": None, "f": 1.5, "l": [1, "a'b"], "e": {}}])])
add("content mapping", [U({"text": "x", "k": [True, None]})])

out = []
for tname in TEMPLATES:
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
json.dump({"provenance": {"generator": "tools/oracle/gen_template_corpus_moe.py", "jinja2": jinja2.__version__,
           "python": sys.version.split()[0], "now_unix": int(NOW.timestamp()), "date": "2026-11-09",
           "templates": "llama.cpp models/templates copies (MIT): " + ", ".join(TEMPLATES)}, "cases": out},
          open(sys.argv[1], "w"), ensure_ascii=False, indent=0)
ok = sum(1 for o in out if "ok" in o["expected"]); ref = sum(1 for o in out if o["expected"].get("err", {}).get("kind") == "refused")
print("cases", len(out), "ok", ok, "refused", ref, "other-errors", len(out) - ok - ref)
