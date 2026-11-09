# testdata/quant provenance
Generated 2026-10-28 by `tools/oracle/gen_quant_fixtures.c` against `libggml-base` built from upstream's vendored llama.cpp fork
(`/var/lib/strata/strata/third_party/llama.cpp`, upstream Strata commit e8ca9af; recipe in `tools/README.md`).
Per file: random blocks (xorshift64*, seed `0x5EED0000 + type id`, regenerated until the output is finite), one all-zero block, one all-0xFF block when finite.
Format `QFX1`: u32 type, elems/block, bytes/block, n_blocks, input bytes, f32 LE outputs. Reference = ggml `type_traits.to_float`.

`q2_K.bin` was added 2026-11-01 with the same generator (Q2_K appended to its type list) and the same oracle build
(`.oracle-build`, ggml 0.24.0); regenerating every type with that build reproduced the twelve older files byte for byte
before `q2_K.bin` was copied in, so all fixtures come from one reference implementation.

`q3_K.bin` (Q3_K, id 11) was added 2026-11-01 the same way (Q3_K appended to the generator's type list, same oracle
build); regenerating every type again reproduced all thirteen committed files byte for byte, `q2_K.bin` included.

`q4_0.bin`, `q4_1.bin`, `q5_0.bin` and `q5_1.bin` (ids 2, 3, 6, 7; S01-R030) were added 2026-11-09 the same way (the four types appended to the generator's type list, same oracle build `.oracle-build`, ggml 0.24.0); regenerating all fifteen older files reproduced them byte for byte.
