# 0048: Dependency refresh to latest

Status: done (user request: "bring everything to latest version"). `scripts/ci.sh` exit 0 after each step (commits `b2364890`, `89de9d1f`).

## What changed
Every workspace dependency requirement now names the latest release on crates.io (`cargo upgrade --incompatible allow`; `cargo upgrade --dry-run` reports nothing outdated). Majors:

| Crate | From | To | Code impact |
|---|---|---|---|
| `sha2` | 0.10 | 0.11 | digests no longer implement `LowerHex`: ~20 `format!("{:x}", digest)` sites became `hex::encode(..)` |
| `jsonschema` | 0.33 | 0.63 | `ValidationError::instance_path` is a method (`strata-server/src/structured.rs`) |
| `base64` | 0.22 | 0.23 | none |
| `pollster` | 0.4 | 1.0 | none |
| `minijinja`, `minijinja-contrib` | 2.24 | 3.1 | `serde` is an opt-in feature (enabled); `Value::from_serialize(x)` -> `Value::from(minijinja::value::Serde(x))`; `trim_blocks`/`lstrip_blocks`/`keep_trailing_newline` moved to `SyntaxConfig` (a build error is `TemplateError::Compile`); formatters take `&mut State` |

All other crates moved to their latest compatible release (tokio 1.54, axum 0.8.9, rayon 1.12, wgpu 30.0.2, ...).

## New dependency: `hex` 0.4.3
Needed only to render digests as lowercase hex after the `sha2` 0.11 change (added to `strata-gguf`, `-tok`, `-engine`, `-cli`). Alternatives: `base16ct` (sha2's own transitive dependency, a less common API), a hand-written `format!("{b:02x}")` loop per call site (what `strata-cli` already did in two places; ~20 repeats). `hex` is tiny and ubiquitous, so it won.

## Evidence and limits
- The template corpus (all cases byte-identical to the Python jinja2 reference, S03) passes unchanged on minijinja 3.1.
- The HIP build was not exercised with a real `hipcc` (stub path only); no dependency touched by the HIP crate changed API (`rayon` only). Device-feature builds (`gpu`, `vulkan`) type-check with `--all-features`; no real-model device run was made for this refresh.
- Not measured: any speed effect of the new tokio/rayon/wgpu versions.

## What would invalidate this
A future minijinja release that changes rendering semantics: rerun the corpus (`cargo nextest run -p strata-template`) before accepting an update.
