# S03: Chat template rendering

Status: **implemented and tested; reviewed** (crate `strata-template`, 11/11 requirements covered by `xtask spec-coverage`, R011 added then; R010 probing is S12's). **Decision: minijinja 2.x** (+`minijinja-contrib` pycompat, `fuel`), with Python-compatible `tojson`, `trim` (Python `str.strip` whitespace incl. U+001C-1F), `string`/output formatting for floats and None, `raise_exception` -> typed `Refused`. Result: all **108** corpus cases (54 scenarios x 2 real templates: Swift's and Qwen3.6's; 91 renders + 17 refusals) are **byte-identical** to the Python jinja2 reference. Findings: (1) GGUF `tokenizer.chat_template` == the pack's `chat_template.jinja` for Swift (O1 resolved: the GGUF is the source of truth); (2) the two templates differ materially (Qwen3.6 merges system/developer messages and prints float arguments with `| string`), so per-arch template behaviour is data, not code. Known divergences (not covered by the corpus): `~` concatenation and `|string` on floats/None other than via the registered filter/formatter, integers beyond u64 in `tojson`, `tojson(ensure_ascii=true)`/`separators` unsupported (error).

## Purpose
Turn an OpenAI/Anthropic-style message list (+ tools, flags) into the exact prompt string the model was trained on, by
executing the model's own Jinja template (`tokenizer.chat_template` in the GGUF; also exported as pack
`tokenizer/chat_template.jinja`). Request normalisation (OpenAI/Anthropic -> template message form) is S12, not here.

## Sources studied
- `serve/frontend.py` L38-L100 (`ChatTemplate`): Python `jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])`, filter `tojson` overridden, global `raise_exception`.
- The pack's actual template (170 lines, 8,952 bytes; Swift 1.5). `serve/chat_template.jinja` is only a **fallback** and **differs** from the pack's (fine-tunes change templates; the pack/GGUF one wins).
- `serve/chat_golden.json`: 10 cases `{name, messages, [tools, add_generation_prompt, enable_thinking], rendered, hf, error}`; all 10 have `rendered == hf` (rendered by Hugging Face transformers' `apply_chat_template` per the file's description). Names: single user, system+user, multi-turn, assistant with thinking, no generation prompt, thinking disabled, unicode content, tool call and response, empty user, whitespace and newlines. **Which template those goldens were rendered with (serve's or the pack's) is unverified** (the single-user golden contains "Reasoning effort is set to xhigh", matching the pack's template text).

## Template features actually exercised by the Swift template (must work; the interpreter must be correct for these)
Statements: `set` (incl. attribute set on a `namespace`), `macro` with defaults and call, `if/elif/else`, `for` with `loop.first/last/index0/previtem/nextitem`, slicing `messages[::-1]`, `raise_exception`, whitespace control `{%-`/`-%}`, `{{-`/`-}}`, `trim_blocks`, `lstrip_blocks`.
Tests: `is string`, `is iterable`, `is mapping`, `is none`, `is undefined`, `is defined`, `is true`, `is false`, `in`, `not in` with tuple, `not(...)`.
Filters: `trim`, `default`, `tojson`, `string`, `safe`, `items`, `length`, `|trim` chained, string methods `startswith`/`endswith`, string `~` concat and `+`.
Variables supplied: `messages`, `tools`, `add_generation_prompt`, plus caller kwargs seen in the template: `enable_thinking`, `reasoning_effort`, `preserve_thinking`, `add_vision_id`.

## Requirements
- **S03-R001** Render with trim_blocks=true, lstrip_blocks=true, keep_trailing_newline=false (Jinja default: a single trailing newline of the template is removed). `[UNVERIFIED]` for the last item, confirm with golden.
- **S03-R002** Undefined variables behave as Jinja's default `Undefined` (print as empty, `is undefined` true, attribute access on undefined raises; `|default` works). The template relies on `x is undefined` and `message.reasoning_content is string` on missing keys.
- **S03-R003** `tojson` = Python `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`: **default separators `", "` and `": "`**, insertion-ordered keys, non-ASCII verbatim, Python float repr, `NaN/Infinity` allowed, no HTML escaping. (The stock minijinja/Jinja `tojson` differs: HTML-escapes `<>&'` and compact separators in some builds.) Input objects therefore need **insertion-ordered maps** end to end.
- **S03-R004** `raise_exception(msg)` aborts rendering with a typed error carrying `msg`; the server maps it to HTTP 400 with that text (upstream: `TemplateRequestError`, issue #365).
- **S03-R005** `items` filter yields (key, value) pairs in insertion order; `string` converts like Python `str()` for str/number/bool/None (`None` -> `"None"`, `True` -> `"True"`); `|safe` is a no-op on output (no autoescape).
- **S03-R006** Autoescape off. Output is exactly the concatenation of emitted text.
- **S03-R007** Sandboxed: templates cannot touch the filesystem/OS, call arbitrary Rust, or loop unboundedly (set fuel/recursion/output-size limits; behavior on exhaustion = error, not hang). Immutable: templates cannot mutate passed-in message objects (except `namespace`).
- **S03-R008** For all 10 golden cases and the corpus below, rendered output is **byte-identical** to the Python reference.
- **S03-R009** Template source selection: GGUF `tokenizer.chat_template` (string), else pack `chat_template.jinja`, else a configured fallback; a GGUF with named-template arrays (`tokenizer.chat_template.<name>`) is out of scope until seen (`[UNVERIFIED]` whether any target pack has them).
- **S03-R011 Hostile template metadata:** for any change to a `tokenizer.chat_template` value (truncation at every byte, seeded damage), `ChatTemplate::from_gguf` either compiles the source or returns a typed error; never a panic. Status: tested in `tests/hostile_gguf.rs` for compilation only; rendering a hostile template is limited by the sandbox (S03-R007) and is not run per mutation.
- **S03-R010** Capability probing (does the template support tools / system role / parallel tool calls / preserved reasoning) is done by rendering probe conversations and string-searching (as upstream does); that logic lives in S12 but needs this crate to be deterministic and cheap.
- **S03-R012 Real MoE templates (added for gpt-oss and DeepSeek, S17e-U7, S17f-U6):** the chat templates of gpt-oss (Harmony), DeepSeek V3.1, V3.2, V4, V4-Flash and R1-Distill-Qwen (llama.cpp's `models/templates` copies, in `testdata/template/`) render byte-identically to the Python reference on 336 cases (56 conversations x 6 templates: tools, parallel calls, thinking and reasoning fields, builtin tools, developer role, error paths). Added for them: the `strftime_now(fmt)` function (UTC, specifiers `%Y %y %m %d %e %H %I %M %S %p %j %a %A %b %B %%`, any other is an error; `ChatTemplate::new_at` fixes the clock for tests), the `from_json` filter, Jinja's `length` of an undefined value being 0, and Python `repr` for a list or mapping printed by `{{ }}` (single quotes, `True`/`None`). Corpus: `testdata/template/corpus_moe.json` from `tools/oracle/gen_template_corpus_moe.py`; 20 cases are ones where Python raises a non-`raise_exception` error and the Rust side must also fail (text not compared). **Not covered:** that a real GGUF carries exactly these template strings (no gpt-oss or DeepSeek file is on this machine), the special tokens of the real vocabularies, and `strftime_now` specifiers beyond the list.

## Design note (not a requirement)
"Any MoE model" means arbitrary vendor templates, so full Jinja compatibility matters more than the Swift template alone.
Candidate: `minijinja` (+ `minijinja-contrib` pycompat for `startswith`/`items`/etc., custom `tojson`, custom `raise_exception`).
Gaps to verify early: `loop.previtem/nextitem`, slice-with-step on lists, `namespace`, `is iterable`/`is mapping` semantics, `|trim` whitespace set (Python `str.strip()` = Unicode whitespace), `loopcontrols`, macro scoping with closures over `namespace`, string `*`/`%` operators, `|dictsort`, `|tojson(indent=...)`. Alternative: own interpreter. Decide by running the differential corpus against minijinja before committing (ADR).

## Test-vector plan
1. The 10 golden cases (verbatim from `chat_golden.json`) against the **pack** template and, separately, against `serve/chat_template.jinja`.
2. Extend with a generated corpus rendered by the Python reference (jinja2 same settings): parallel tool calls, tool messages sequences, system with images/video content lists, assistant with `reasoning_content` and `preserve_thinking=false`, `enable_thinking=false`, each `reasoning_effort`, `tools` as list/mapping/None, unicode/emoji/`\r\n`, content as list-of-parts, error cases (no messages, system not first, unknown role, bad effort, no user query, image in system) with expected error text.
3. Extract `tokenizer.chat_template` from every GGUF on disk (Swift IQ2_XS, IQ3_S, `strata-eval/baseline/*` Qwen3.6/3.8 models) and run the same message corpus; record any template where minijinja and Python disagree.
4. Property: same input -> same output (determinism), and rendering never panics on arbitrary JSON message structures.

## Open questions
- **O1** Which template produced `chat_golden.json` (to avoid enshrining a mismatch).
- **O2** Jinja engine choice (above). Includes Python-vs-Rust differences in `str()` of floats, `tojson` of large ints, `|trim` whitespace definition, integer/float arithmetic.
- **O3** The empty-assistant-turn filter (`#843`, env `STRATA_KEEP_EMPTY_TURNS`) happens before rendering in `ChatTemplate.render`; spec'd in S12 but affects golden parity, so tests here must state whether it is applied.
- **O4** Additional template kwargs the server passes (`preserve_thinking`, `add_vision_id`, `reasoning_effort`): enumerate fully in S12.
