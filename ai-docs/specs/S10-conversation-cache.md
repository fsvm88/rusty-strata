# S10: Conversation / prompt cache and slot save-restore

Status: **partly implemented** (`strata-engine::prefix_cache::PrefixCache`, LRU under a byte budget and entry cap; `CpuEngine` keeps up to 6 snapshots / 1 GiB per loaded model: one before the last chat turn marker and one at the end of each prompt, dropped on unload. R001-R003, R005, R007 tested (tests/prefix_cache.rs: cloned-state resume is bit-identical to cold on the synthetic model; policy tests). Measured on Qwen3.6-35B IQ2_M: cold 99-token prompt 20.8 s, extended follow-up 4.9 s, identical repeat 1.6 s, same greedy answer. Slot files (R004/R006) implemented in `strata_engine::slotfile` (magic, version, model fingerprint = ModelId, ids, logits, state, SHA-256; refuses foreign/damaged/mismatched files) and wired to `/slots` (S12f); round trip is bit-exact on the synthetic model, NOT yet verified end to end on a real model (the manual save/restart/restore run was interrupted). NOT done: every-N-token and root checkpoints, parked conversations, slot save/restore files (R004, R006), qwen4exp cache untested on a real pack, cached-token count in usage.) Original status: drafted, shallow. Crate target: `strata-engine` (cache module) + `strata-server` (slot endpoints).

## Purpose
Don't re-read what was already processed: a follow-up request that extends a previous prompt reads only the new tokens. Agents (Claude Code, Codex, opencode) resend 20K+ token prompts every turn, so this dominates real latency.

## Sources studied
`docs/DETAILS.md` L868-L915 (conversation cache section), `docs/{MESSAGE_BOUNDARY_CACHE,PROMPT_CACHE_TAIL}.md`, `serve/server.py` (`strata_prefix`, `strata_checkpoint`, billing-stamp pinning, `/slots` actions), engine options `--prompt-cache N --prompt-cache-every N --prompt-cache-root N --turn-token ID --conversation-cache-mib`. Not read: `src/core/conversation_*.cpp` (state, snapshot, file, memory), `program/generate.cpp` cache logic.

## Behavior (from upstream docs)
- The engine holds the **live session** (state after the last request) and up to **6 checkpoints** in RAM (~118 MB each): taken (a) at the start of each new assistant turn (the `turn token` id = `<|im_start|>` for chat), (b) every 16,384 prompt tokens (`--prompt-cache-every`), (c) at the end of the system prompt ("root", `--prompt-cache-root`). Oldest evicted except the root; a tail checkpoint is evicted first.
- A checkpoint is reused **only if the new prompt starts with exactly its tokens (and, with images, the same pictures)**; the request then processes only the remaining suffix.
- "Parked" conversations: with a cache budget (`--conversation-cache-mib`, default 0 = disabled) other conversations' state can be parked in RAM/disk and restored; `--prompt-cache 0` disables parking too.
- Optional extras (opt-in, later): message-boundary checkpoint (prefix >= 8,192 with tail <= 1,024), tail checkpoint, `strata_prefix {tokens:N}` pin, `strata_checkpoint:false` for one-shot calls.

## Requirements
- **S10-R001 Exactness:** reuse changes only latency: the logits/tokens produced after a cache hit equal those of a cold run on the same prompt (within S11 tolerance; bitwise for same backend/chunking is a *goal*, test it).
- **S10-R002 Validation:** a checkpoint matches iff its token sequence is a prefix of the new prompt (compare token ids, not text) and its tokenizer/model identity equals; model reload or config change invalidates everything.
- **S10-R003 Best-prefix selection:** among live session and checkpoints choose the longest matching prefix; if the live session's tokens are a strict prefix of the new prompt, extend it (KV/state truncation `truncate_to` for partial matches **is only possible for KV, not for recurrent state**: recurrent state cannot be rolled back to an arbitrary earlier position without a snapshot/replay, which is why checkpoints exist).
- **S10-R004 Checkpoint contents** = recurrent state + conv states + PLE history + position (+ KV or a reference to the KV prefix still held by the live session; `[UNVERIFIED]`, decide in S10 review); serialisable to a file with a versioned header and checksum (slot save/restore, `/slots/{id}?action=save|restore`).
- **S10-R005 Memory bound:** total checkpoint+parked memory <= configured budget, evicting per the policy above; budget exhaustion is graceful.
- **S10-R006 Slot files:** saved under `slot_save_path`, file name rules from S12; format versioned; restore validates model identity (arch, hparams hash, tokenizer hash, quant mix) and refuses a mismatch with a precise error; atomic writes (tmp + fsync + rename).
- **S10-R007 Concurrency:** cache operations are serialised with generation (one request at a time initially).

## Tests
Hit/miss/partial-prefix property tests using the synthetic model and a counting engine (tokens processed per request); cold-vs-warm equality; eviction policy tests (6-slot cap, root retained, tail first); save/restore round trip + corruption/mismatch rejection; image-prefix mismatch (when vision exists).

## Open questions
O1 Does a checkpoint carry the attention KV? (affects size and S07). O2 `turn token` for non-ChatML templates (S17). O3 Disk-backed parking format (upstream `conversation_file`).
