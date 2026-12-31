# 0011: Integer matvec kernels on the device (G2b)

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (WGSL kernels deleted).

**Decided:** device kernels read the CPU's `vec_dot_type` activations (Q8_K or Q8_0), use packed integer dot products
with the sign split into a mask, and take codebooks from `strata_gguf::vecdot` table accessors (still the source of the
grids).

**Lessons that hold:** float-order noise of about 1e-7 flips one quant of an activation now and then, and one flip can
move the output by 2e-2 (IQ4_XS) with no kernel fault. Bounds on device-against-CPU output must allow for this, and
the kernel itself should be checked on identical quants.
