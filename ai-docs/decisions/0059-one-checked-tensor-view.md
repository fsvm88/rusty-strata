# 0059 - One checked tensor view for every loader

Status: accepted (2026-12-27; user: "focus now on refactoring: ideally I want to have more pure functions and have them properly unit-tested. And I guess the file-loading, reading at different quants etc, could be written once"). What is built is in `research/refactor-survey.md`, section 13.

## Context

- Decoding a quantised row was already written once (`dequantize_row`), and the CPU engines share `Matrix`, `ExpertSet` and the readers `matrix`, `experts` and `f32_tensor`.
- What was repeated is the step before it: find the tensor, compare its dims, get its bytes, compare their length with the type's blocks. The CPU engine, the HIP and the Vulkan crate each had their own copies, with small differences, and the device ones could only be tested with a card.
- Each architecture's `load` read its metadata and bound its tensors in one function, so the metadata rules could only be tested with a whole model file.

## Decision

1. `strata-gguf` holds the check: a pure function over the type, the stored dims, the wanted dims and the byte length, and `GgufSet::view`, which applies it to a named tensor. It is the only crate all engines depend on.
2. The rule for the dims is a parameter (`Dims`), because the differences are real:

   | Rule | Accepts | Used by |
   |---|---|---|
   | `Exact` | the wanted dims only | merged pairs on the CPU, the draft file, the plan of an expert placement |
   | `Padded` | trailing ones on either side | matrices and expert stacks on the CPU, Vulkan matrices, the matvec offloads |
   | `PaddedOrFlat` | also `[cols, rows * n]` for `[cols, rows, n]` | HIP matrices, the grouped output projection of `deepseek4`/`deepseek41` |
   | `Count` | any dims with that many values | vectors |

3. It returns `GgufError`; each crate turns that into its own error in one place. The CPU engine keeps its error texts.
4. What a backend can run stays with the backend: which types have a kernel, the scan for non-finite values, uploads.
5. A loader reads its hyperparameters in a function of its own (`<Hparams>::read`), separate from binding tensors, through one reader of keys (`Keys`): a missing optional key means its default, and a key of the wrong type is an error (exceptions under "Limits").

## Alternatives

- **A declarative schema of tensors and keys per architecture.** Rejected: the fallbacks differ in kind (`mixtral` takes the expert width from `feed_forward_length`, `qwen2moe` has no tied output, `nemotron_h_moe` has a second epsilon key), so the schema would need code in it.
- **A loader trait that every backend implements.** Rejected: ADR 0026 decided against a common backend layer, and the uploads have nothing in common.
- **The check in `strata-engine`.** Rejected: it needs only GGUF types, and `strata-gguf` can test it without a model.

## Limits

- `strata-gpu` keeps its own readers: the user asked to leave that crate as it is (2026-12-27).
- Reopen this if a backend needs a tensor whose bytes are not one slice of the file.
- Read as absent when the type is wrong, as before: `expert_weights_norm` in `bailingmoe3` and `nemotron_h_moe`, `rope.scaling.finetuned` in `granitehybrid` and `nemotron_h_moe`, `ple.layers`, `attention.compress_ratios` and `attention.recurrent_layers` in `qwen4exp`. `testdata/golden/load_errors.txt` lists them ("of another type: loads"), with the keys no loader reads.
