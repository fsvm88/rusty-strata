# ADR 0050: the API passes `reasoning_effort` as given; the model's template decides what it means

Status: accepted, built.

## Context
S12a-R010 (following upstream) mapped effort inside the API. That suits the Qwen3.8 template and is wrong for others
(Qwen4 refused `medium` and received `xhigh` for `high`; gpt-oss prints the value).

## Decision
1. API (`openai::effort_kwargs`): the value goes into the template kwargs trimmed and lower-cased; it must be a short word
   (`[a-z0-9_-]`, up to 32 characters), else 400. `false` becomes `enable_thinking=false`; null or empty is no request.
2. Model side (`ChatTemplate::resolve_effort`): the template's own `reasoning_effort ... not in (...)` check is read as its
   accepted set. An accepted value is kept. Otherwise the disable words become `off` or `enable_thinking=false`;
   `high|xhigh|max|maximum` becomes `xhigh`, else `high`; `medium` becomes `medium`, else `high`; anything else is left for
   the template. A template with no check gets the value as passed (disable words still set `enable_thinking=false`).
3. Anthropic `thinking.budget_tokens` yields `low`/`medium`/`xhigh`, mapped the same way.

## Alternatives
An API-wide table (the mapping is per model); a per-architecture table in the engine (the template already states what it
accepts); refusing unlisted values at the API.

## Consequences and invalidation
A template that validates in another syntax declares nothing and gets values verbatim. Tests:
`strata-template/tests/effort.rs`, `strata-server/tests/chat.rs::the_model_template_decides_what_an_effort_means`.
Not run end to end against a real Qwen4 server.
