# cargo-fuzz targets

Coverage-guided fuzzing for the parsers that see untrusted input (GGUF container, spec S01-R008; tokenizer
vocabulary, S02; chat template, S03), plus the block dequantisers. This is local tooling: it needs a nightly toolchain and `cargo-fuzz`, so it is **not** part of
`scripts/ci.sh` (which stays on stable 1.98). The seeded mutation harness in
`crates/strata-gguf/tests/hostile.rs` still runs 6,000+ cases in every CI run.

```sh
rustup toolchain install nightly
cargo install cargo-fuzz --locked
cd fuzz
cargo +nightly run --bin gen_corpus   # valid seeds; the corpora themselves are ignored by git

cargo +nightly fuzz run gguf_parse          # container reader, tensor data, dequantised rows
cargo +nightly fuzz run tokenizer_vocab     # vocabulary loaders, encode/decode
cargo +nightly fuzz run quant_blocks        # every block type on arbitrary bytes
cargo +nightly fuzz run template_render     # the chat-template compiler and renderer
```

Useful flags: `-- -runs=100000`, `-- -max_total_time=60`, `-j N`. A crash is saved under
`fuzz/artifacts/<target>/`; reproduce it with `cargo +nightly fuzz run <target> fuzz/artifacts/<target>/<file>`.

The targets are bounded per input (64 tensors, 65,536-wide rows, 64 blocks, 256 token ids, 64 KiB of template
source) so a fuzz iteration stays cheap; the parsers have the library's own caps (32 MiB per GGUF array).
