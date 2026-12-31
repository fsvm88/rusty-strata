# ADR 0031: gpt-oss routing and expert activation on the HIP device

Status: retired (HIP removed, ADR 0061). The Vulkan `gpt-oss` engine replaces this path.

Decided: in fast mode the router and `swiglu_oai` ran on the device instead of on the host, giving up bit-identity.

Lessons that still hold:
- Softmax over the top-k logits equals the renormalised full softmax up to rounding.
- Per-kernel dispatch latency is a GPU-side floor; only fewer kernels (fusion) lower a launch-bound decode.
- A host attention that rebuilds a dequantised K and V per token costs O(context) per layer.
