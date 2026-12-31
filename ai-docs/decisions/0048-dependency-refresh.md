# ADR 0048: dependency refresh to latest releases

Status: done.

## Context
The user asked to bring every dependency to its latest version.

## Decision
Requirements name current releases, majors included (`sha2` 0.11, `jsonschema` 0.63, `base64` 0.23, `minijinja` 3).
`sha2` 0.11 digests no longer implement `LowerHex`, so `hex` 0.4.3 was added.

## Alternatives
For hex rendering: `base16ct` (less common API) or a hand-written loop at about 20 call sites.

## Invalidation
A `minijinja` release that changes rendering: rerun the template corpus (`strata-template`) before accepting an update.
