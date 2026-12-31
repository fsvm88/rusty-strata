# ADR 0043: qwen4exp decode speed pass on HIP

Status: retired (HIP removed, ADR 0061), except items 8 and 11 as noted.

Decided: a set of bit-identical launch and round-trip savings on the HIP Qwen4 decode. Items other documents cite by
number: 1 shared expert overlapping the routed-id read-back; 6 one-token sparse attention in the chunk step; 7 adaptive
tier and in-place resize under the host cache; 10 warp-parallel packed KV append; 20 the `hc` up projection taking four
rows per wave.

Live:
- **Item 8, opportunistic cap:** `scripts/vram-opportunistic.sh idle|active` calls `POST /v1/vram` to shrink or grow the
  `qwen4exp` expert cache in place (ADR 0056); `tools/idle-watch` is the activity source.
- **Method note (item 11):** changes too small to see in separate A/B runs are measured paired inside one running server,
  switched by a file between short rotated runs (`scripts/paired-ab.sh`, `paired-sum.py`).
