# ADR 0030: prefill GEMM on the HIP engine

Status: retired (HIP removed, ADR 0061).

Decided: in the HIP fast mode, dense models ran prompt chunks of up to 256 rows as an fp16 GEMM (hipBLASLt) over
dequantised weights, giving up bit-exactness in prefill.

Still holds: token-batched prefill is compute bound on multi-column dot-product kernels; a matrix-core GEMM is the lever.
The Vulkan engine does the same with cooperative matrices (ADR 0047).
