# testdata/quant provenance
Generated 2026-10-28 by `tools/oracle/gen_quant_fixtures.c` against `libggml-base` built from upstream's vendored llama.cpp fork
(`/var/lib/strata/strata/third_party/llama.cpp`, upstream Strata commit e8ca9af; recipe in `tools/README.md`).
Per file: random blocks (xorshift64*, seed `0x5EED0000 + type id`, regenerated until the output is finite), one all-zero block, one all-0xFF block when finite.
Format `QFX1`: u32 type, elems/block, bytes/block, n_blocks, input bytes, f32 LE outputs. Reference = ggml `type_traits.to_float`.
