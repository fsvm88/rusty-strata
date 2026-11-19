# ADR 0044: an always-on router trace for the live service

Status: accepted (user request: "have the service write ALL routing decisions to /var/lib/strata/traces. I'll use it for 7-14d, and see what happens"). Step 1 of the MoE-pruning plan in `ai-docs/research/moe-pruning.md`.

## Why
The pruning question (can a Rust / text-extraction / tool-calling specialist drop half its experts?) cannot be answered from the one 1,836-token agent session and the 33k-token general corpus the analyses had. It needs routing from the real delegated traffic, over days. The existing activation dump (`STRATA_DUMP_ACT`, ADR-less developer tool, `actdump.rs`) is the wrong tool for that: it refuses every path it does not cover (the one-token path, the non-grouped expert path) and would fail live requests, it downloads ids and weights with a synchronising read per layer, and it records activations at 2.3 MB per sampled token.

## Decision
`STRATA_ROUTE_TRACE=DIR` (and `STRATA_ROUTE_TRACE_MAX_GIB`, default 200) makes the HIP `qwen4exp` engine append every router decision to `DIR/route-<unix seconds>-<n>.bin` (`strata-engine/src/routetrace.rs`; layout in its module doc):
- per token row a 13-byte token record (`seq`, `pos`, token id), per (layer, row) a layer record of `5 + 4 * used` bytes (expert ids as u16, gate weights as f16). 2.2 KB per token if the pack picks 10 experts of 512 in 48 layers (the measured figure is in "Measured" below).
- **Never fails a request.** Any I/O error, a size cap, or a failed read-back stops the trace and logs one line; the model keeps serving. A trace that cannot open does not stop the model loading.
- **No stall in the layer loop.** Each layer copies its ids and weights into a device staging buffer with an asynchronous device copy; `HipQwen4::step_rows` reads the buffer once, after the step (and its logits read-back) succeeded. A failed step writes nothing, so the trace holds only committed rows.
- One file per model load (the service reloads after every idle unload) and a new one every 1 GiB; the cap counts everything already under the directory.
- `seq` steps when a row does not continue the previous one (reset, new prompt, rollback), so a reader can split the stream into sequences. A prefix-cache hit does not re-run its tokens, so those rows are not re-recorded; the trace is per computed row, not per request.

## What it does not cover
- The CPU-layer one-token path (`step`, used when layers are split to the CPU or the host selection is on): untraced. The daily config runs 48/48 on the device, where it is never used.
- Other architectures and the wgpu engine: untraced.
- Request boundaries and timestamps beyond the file's start time: a reader sees `seq`, not wall-clock per token. Enough for domain/usage analysis, not for latency studies.

## Privacy
The trace holds token ids, which are the prompts and outputs in a different encoding. `/var/lib/strata/traces` is owned by the service user and not world-readable; keep it out of backups and out of git. Delete it when the analysis is done.

## Alternatives
- Extend `STRATA_DUMP_ACT` with a route-only mode: it keeps the failing semantics and the per-layer synchronisation. Rejected.
- Record ids only: smaller, but the gate weights are what REAP-style saliency uses, and the extra bytes are 40% of a record. Kept.
- Log to the server's JSON log: too slow and too large for 48 records per token.

## What would invalidate it
A measured decode slowdown on the daily config (see below), or a trace that grows faster than the cap allows over the 7-14 day window.

## Measured
(filled in after the first live run; see `.claude/session-state.md`)
