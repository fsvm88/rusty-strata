# ADR 0050: the API passes `reasoning_effort` as given; the model's template decides what it means

## Context
S12a-R010 (following upstream) mapped a client's effort inside the API: `high|xhigh|max|maximum` -> `xhigh`, `low` and `medium` as given, `none|off|minimal|disabled|false` -> `enable_thinking=false`, anything else a 400. That is right for the Swift/Qwen3.8 template (accepts `xhigh, medium, low`) and wrong for others. Qwen4's template accepts `xhigh, high, low, off` and raises on anything else, so `medium` was refused and the card's default `high` was silently sent as `xhigh` (more thinking than asked). gpt-oss prints the value into the system prompt; the DeepSeek V4 templates compare it with `high`/`max`.

## Decision (user,: "make the API respect the actual values passed; if the model maps them to different things, that belongs on the model's side")
1. **API** (`openai::effort_kwargs`, used by the OpenAI, Responses and Anthropic paths and the shared web-app default): the value goes into the template kwargs as given (trimmed, lower-cased). It must be a short word (`[a-z0-9_-]`, up to 32 characters; some templates print it, so no free text), else 400. `false` becomes `enable_thinking=false`; null and the empty string are no request.
2. **Model side** (`strata_template::ChatTemplate::resolve_effort`, called in `prepare_request` after the kwargs merge, so `chat_template_kwargs.reasoning_effort` is covered too): the template's own check (`reasoning_effort ... not in ('a', 'b', ...)`) is read at compile time as the set it accepts (`accepted_efforts`). A value in the set is kept. Otherwise: `none|off|minimal|disabled|false` -> `off` if the template has it, else the effort is dropped and `enable_thinking=false` (unless the request set it); `high|xhigh|max|maximum` -> `xhigh`, else `high`; `medium` -> `medium`, else `high`; anything else is left for the template to refuse (S12a-R011) or print. A template with no check (gpt-oss, DeepSeek V4) gets the value as passed, except the disable spellings, which still give `enable_thinking=false`.
3. The Anthropic `thinking.budget_tokens` hint still produces `low`/`medium`/`xhigh` (server-chosen, not a client value); the model side maps them.

## Effect
Swift/Qwen3.8 and the mock/Qwen3-style templates behave as before (their old mapping is what step 2 gives them). Qwen4: `high` is `high`, `medium` is `high`, `off` is `off`, `turbo` is a 400 from the template. gpt-oss now receives `high`/`max` verbatim (before: `xhigh`) and an unknown word instead of a 400 (it is printed after `Reasoning: `; the charset guard bounds it).

## Alternatives
Keep the API-wide table and add Qwen4 aliases there (rejected by the user: the mapping is per model). A per-architecture table in the engine (rejected: the template already states what it accepts, and a new model needs no code). Refuse every unlisted value at the API (rejected: the API cannot know the model).

## Would invalidate this
A template that accepts effort values without a `not in (...)` check but still cares about them (the DeepSeek V4 `high`/`max` style): it gets the value verbatim and no aliasing, which may need a declared set per such template. The check is read from the template text; a template that validates in another syntax declares nothing and is treated as non-validating.

## Status
Built and tested: `strata-template/tests/effort.rs` (real Qwen4, Swift, gpt-oss and DeepSeek V4 templates), `strata-server/tests/chat.rs::the_model_template_decides_what_an_effort_means`. Not run against the real Qwen4 server end to end.
