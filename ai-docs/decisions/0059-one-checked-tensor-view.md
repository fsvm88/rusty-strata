# ADR 0059: one checked tensor view for every loader

Status: accepted, built.

## Context
Finding a tensor, comparing its dims and checking its byte length against the type's blocks was copied per engine with
small differences, and each architecture's metadata rules could only be tested with a whole model file.

## Decision
1. The check is a pure function in `strata-gguf`, applied to a named tensor by `GgufSet::view`.
2. The dims rule is a parameter (`Dims`), because the differences are real: `Exact` (merged pairs, draft files, plans);
   `Padded` (trailing ones on either side: matrices, expert stacks, device matrices and offloads); `PaddedOrFlat` (also
   `[cols, rows*n]` for `[cols, rows, n]`: the grouped output projections); `Count` (vectors).
3. It returns `GgufError`; each crate converts it in one place, and the CPU engine keeps its error texts.
4. What a backend can run (kernel types, non-finite scans, uploads) stays with the backend.
5. A loader reads its hyperparameters in its own function (`<Hparams>::read`) through one reader of keys (`keys.rs`): a
   missing optional key means its default, a key of the wrong type is an error (exceptions listed under "of another type:
   loads" in `testdata/golden/load_errors.txt`, checked by `tests/load_golden.rs`).

## Alternatives
A declarative schema per architecture (the fallbacks differ in kind, so it would need code); a loader trait across
backends (uploads have nothing in common, ADR 0026); the check in `strata-engine` (needs only GGUF types).

## Invalidation
A backend needing a tensor whose bytes are not one slice of the file.
