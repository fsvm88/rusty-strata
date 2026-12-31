# 0023: Vision input (S18) is out of scope

Status: accepted.

**Context:** vision models pair the text model with an encoder and projector shipped as a separate `mmproj-*.gguf`. There
is none here to check an implementation against, and the clients we target send text and tool calls.

**Decision:** S18 is not built or planned; no spec, requirement IDs or reserved code path. Image content parts keep the
current behaviour (S21).

**Alternatives:** write the encoder from upstream source without a file (nothing to compare with); accept and drop images
(wrong answers with no error).

**Invalidated if** an `mmproj` GGUF matching a model we run is supplied, or image input is requested. Then write S18
first, with llama.cpp's output on that file as the oracle.
