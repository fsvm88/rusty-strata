# S10: Conversation / prompt cache and slot save-restore

Status: **implemented.** The CPU engine keeps an in-memory prefix cache under a byte budget (LRU) with upstream's retention policy and message-boundary selector, root/periodic/last-turn/message-boundary/tail/pin checkpoints and the `strata_prefix`/`strata_checkpoint` request hints on all three dialects. The Vulkan engine keeps saved sessions. No disk form of the cache is built.

## Purpose
Don't re-read what was already processed: a follow-up request that extends a previous prompt reads only the new tokens. Agents resend 20K+ token prompts every turn, so this dominates real latency.

## Sources
Upstream `docs/DETAILS.md` (conversation cache), `docs/{MESSAGE_BOUNDARY_CACHE,PROMPT_CACHE_TAIL}.md`, `serve/server.py` (`strata_prefix`, `strata_checkpoint`, `/slots` actions).

## Behaviour
- The snapshots are independent per conversation (whole sequence states keyed by their token ids), so parking a conversation is the snapshot cache itself. A snapshot is reused only if the new prompt starts with exactly its tokens; the request then processes only the remaining suffix.
- The count is `model.prompt_cache` (`--set model.prompt_cache=N`, default 6, 0 = off) and the byte budget `model.prompt_cache_mib` (default 4,096).
- Device sessions (Vulkan): at most 6 entries, within a byte budget of a quarter of available host RAM clamped to 1-8 GiB, or `STRATA_SNAPSHOT_MIB`. A session larger than the budget is not read back.

## Requirements
- **S10-R001 Exactness:** reuse changes only latency: the logits and tokens after a cache hit equal those of a cold run on the same prompt (within S11 tolerance; bitwise on the same backend and chunking is the goal, and tested).
- **S10-R002 Validation:** a checkpoint matches iff its token sequence is a prefix of the new prompt (token ids, not text) and its model identity equals; a model reload or config change invalidates everything.
- **S10-R003 Best-prefix selection:** among the live session and the checkpoints choose the longest matching prefix. Recurrent state cannot be rolled back to an arbitrary position (`truncate_to` works only for KV), which is why checkpoints exist.
- **S10-R004 Checkpoint contents:** the whole sequence state (position, per-layer KV and recurrent/convolution state, and PLE history where the model has it), serialisable to a file with a versioned header and checksum (`/slots/{id}?action=save|restore`). This engine serialises the KV; it does not reference the live prefix.
- **S10-R005 Memory bound:** total checkpoint memory <= the configured budget, evicting per R010; exhaustion is graceful. A snapshot larger than the whole budget is refused before its state is copied, leaving the others alone. The budget includes the retained ids and logits. The CPU default (`model.prompt_cache_mib`) is 4,096 MiB (user's decision; 1,024 held no `nemochonk` snapshot beyond about 50,000 tokens). It is a ceiling: only existing snapshots take memory. 8,192 is not the default because `nemochonk`'s experts (about 45 GiB) are read from the page cache, which that much more private memory could push out on a 62 GiB machine (not measured).
- **S10-R006 Slot files:** saved under `slot_save_path`, file name rules from S12; versioned format; restore validates model identity (architecture, hyperparameter, tokenizer and quantisation digests) and refuses a mismatch with a precise error; atomic writes (tmp + fsync + rename).
- **S10-R007 Concurrency:** cache operations are serialised with generation (one request at a time).
- **S10-R008 Turn marker from the template:** the prompt-cache turn marker (the id the prefix snapshot is taken before) is not a metadata key or a fixed id. `template_turn_tokens` (`strata-server/src/cpu.rs`) renders the chat template with a probe user message and a probe assistant reply (`add_generation_prompt` false), tokenises the text before the probe user text, and takes the **last special token** there (CONTROL or USER_DEFINED, S02-R007): `<|im_start|>` for ChatML (248045 on Qwen3.6), the header closer for a llama-3 style header. `None` when the render fails or no special token precedes the probe. A wrong or missing marker changes only reuse, never output. Tests: `tests/special_turn.rs`, `tests/special_real.rs`. Not verified on a real non-ChatML file.
- **S10-R009 End-of-turn cross-check:** the same probe finds the first special token after the probe reply. When it is not in the stop set (S02-R021), the load logs a warning (`strata::load`). The stop set is never extended from template text. The derivation is tested in `tests/special_turn.rs`; the warning itself is not asserted.
- **S10-R010 Retention policy:** the upstream conversation cache's policy (`include/strata/program/conv_cache.hpp`, ported as `strata_engine::prefix_cache::eviction_victim`; stamps advance on creation, on a checkpoint landing on an existing length and on a mount). In order: a budget below two slots has no room for root and leaf, so the pin is off and the oldest leaves; a stale `--prompt-cache-tail` checkpoint leaves before the oldest leaf, but the newest item is never the victim; then the least recently used item that is neither the root nor pinned; when every other item is pinned, the oldest pinned one, never the root. One root and one pin at a time (`pin=N` and the root are exclusive; a checkpoint on an existing length keeps its roles and takes the new stamp). `PrefixCache::insert_with` carries the role, `set_pin(N)` pins only the most recently used snapshot of that length. The twelve `conv_cache_test.cpp` scenarios are ported in `strata-engine/tests/prefix_cache.rs`.
- **S10-R011 Checkpoint schedule** (`src/program/generate.cpp`; `strata-server/src/prompt_cache.rs::Schedule::cuts`), the checkpoints a prompt takes beyond its own end:
  - root: the first turn marker at or past `prompt_cache_root` (default 2048, 0 = off), only when the request read from 0;
  - the last turn boundary, which the next request of the same chat reuses;
  - periodic: every `prompt_cache_every` (default 16384, 0 = off) fresh prompt tokens from where the request resumed;
  - message boundary (opt-in, `model.cache_message_boundary`, env `STRATA_CACHE_MESSAGE_BOUNDARY` over config, S13-R007): `message_checkpoint_boundary` (port of `message_boundary.hpp`, 8,192/1,024), the turn before a short final message;
  - tail (opt-in `model.prompt_cache_tail`, needs `every` > 0): the last full prefill chunk; a periodic checkpoint on the same position wins;
  - pin (`strata_prefix`, upstream `pin=N`): a role for the request's prefix; a pin at or past the last token is ignored.
  Two checkpoints on one position merge by role: root, pin, plain, tail.
  **Request hints:** `strata_checkpoint: false` (only the JSON boolean) saves no checkpoint while still reusing one. `strata_prefix` is `{"tokens": N}`, or `{"messages": K}` / `{"message": I, "chars": N}`, resolved by rendering that head and taking the longest common prefix with the prompt's ids; a malformed field is a 400 and an unusable one is dropped with a log line. A pin needs checkpoints on and 3 or more snapshots; a pin inside the reused prefix pins the checkpoint already there. On Vulkan a pin inside the prompt saves a device session at that length (and the recurrent families save one at the last turn boundary), and the reuse path restores the longest saved session that is a prefix; an MTP engine reuses nothing.
  Tests: `strata-server/tests/prompt_cache.rs` (the 21 `message_boundary_test.cpp` checks, placement and merging, end-to-end), `tests/prefix_hints.rs` (HTTP, all dialects), `device_seq.rs` unit tests. Not built: checkpoints with image inputs (no vision, S18), disk-backed parking.

## Tests
Hit/miss/partial-prefix, cold-vs-warm equality, eviction, save/restore round trip and corruption/mismatch rejection. Real-file round trip: `strata-engine/tests/slotfile_real.rs` (ignored; `STRATA_REAL_QWEN3MOE`, and `STRATA_REAL_QWEN4EXP` whose Swift file is no longer on disk): save, reload, restore, compare four greedy tokens bit for bit.

## Hardening
- Slot restore refuses logits whose length is not the model's vocabulary.
