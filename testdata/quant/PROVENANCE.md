# testdata/quant provenance

Generator: `tools/oracle/gen_quant_fixtures.c`. Reference: ggml `type_traits.to_float`.

- All files except `pq2_0.bin` and `ptq1_0.bin`: `libggml-base` (ggml 0.24.0) built from upstream Strata's vendored
  llama.cpp fork (`/var/lib/strata/strata/third_party/llama.cpp`, upstream commit e8ca9af; recipe in `tools/README.md`).
- `pq2_0.bin`, `ptq1_0.bin` (ids 142, 143): `libggml-base` of PrismML's fork (`PrismML-Eng/llama.cpp`), with
  `STRATA_FIXTURE_EXTRA_TYPES=142,143` (S01-R033).

Per file: random blocks (xorshift64*, seed `0x5EED0000 + type id`, regenerated until the output is finite), one all-zero
block, one all-0xFF block when finite. Regenerating a type with the same build reproduces its file byte for byte.

Format `QFX1`: u32 type, elems/block, bytes/block, n_blocks, input bytes, f32 LE outputs.
