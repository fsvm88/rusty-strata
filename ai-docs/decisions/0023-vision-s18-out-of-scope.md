# 0023: Vision input (S18) is out of scope for now

Status: accepted. Revisit when a projector file is available.

**Decision.** S18 (image input) is not built and is not planned. No spec file is written, no requirement IDs are assigned, and no code path is reserved for it. Requests carrying image content parts keep the behaviour they have today (S21 lists image input as not covered).

**Why.**
- Vision-language models pair the text model with a vision encoder and a projector, which GGUF ships as a separate `mmproj-*.gguf`. Building S18 means loading that file, running the encoder, projecting patch embeddings into the language model's embedding space and splicing them into the token sequence with the model's own image-token layout and positions.
- There is no projector file on this machine for any supported architecture, so nothing could be checked against llama.cpp. This repository's rule is real-file evidence against an oracle; an encoder written from the spec alone would be an unverified stub.
- Nobody has asked for it: the clients we target (OpenCode, Claude Code, Codex) are text and tool-call clients here.

**Alternatives.** Write the encoder from upstream's source without a file (rejected: nothing to compare numbers with); accept image parts and drop them silently (rejected: wrong answers with no error).

**Invalidated if** the user supplies an `mmproj` GGUF matching a model we already run (the `qwen35moe` family is the likeliest), or asks for image input. Then write the S18 spec first, with llama.cpp's output on that file as the oracle.
