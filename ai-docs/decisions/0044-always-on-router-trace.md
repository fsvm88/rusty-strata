# ADR 0044: an always-on router trace for the live service

Status: accepted, built for the `nemochonk` CPU engine.

## Context
Routing questions (expert pruning, `research/moe-pruning.md`; cache sizing, ADR 0058) need routing from real traffic over
days. The activation dump (`STRATA_DUMP_ACT`) refuses paths it does not cover, so it would fail live requests.

## Decision
`STRATA_ROUTE_TRACE=DIR` (cap `STRATA_ROUTE_TRACE_MAX_GIB`, default 200) appends every router decision to
`DIR/route-<unix seconds>-<n>.bin`: a 13-byte record per token (sequence, position, token id) and per layer the expert ids
and gate weights as f16 (layout in `strata-engine/src/routetrace.rs`). One file per model load, a new one every 1 GiB.
It **never fails a request**: any I/O error or the size cap stops the trace and logs once.
`xtask route-curve` and `xtask trace-counts` read it.

## Privacy
The trace holds token ids, which are the prompts and replies. Keep the directory private, out of backups and git.

## Alternatives
A route-only mode of the activation dump (it keeps the failing semantics); ids only (gate weights carry the saliency);
the JSON log (too slow and large).

## Invalidation
A measured decode slowdown, or growth past the cap within the intended window. Only `nemochonk` writes it; other
architectures and the device paths are untraced.
