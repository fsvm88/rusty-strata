# 0028: Which device quantisation kernels to build

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (a HIP kernel plan).

**Decided:** add Q4_1 and Q5_1 device kernels, skip 1-bit IQ1_S. The CPU kernels for Q4_1/Q5_1 remain (S01-R034).

**Census that holds** (196 popular MoE GGUFs): every stored type parses; Q5_1 occurs inside ordinary Q4_K_M files (for
example Gemma 4 and Nemotron), Q4_1 mostly in plain Q4_1 files, and MXFP4 almost only in gpt-oss. One tensor without a
device kernel keeps a whole model off the device.
