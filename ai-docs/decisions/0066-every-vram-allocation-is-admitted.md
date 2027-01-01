# ADR 0066: every VRAM allocation is admitted against the card's state

Status: accepted (2027-01-01, the user's requirement: "every time VRAM is allocated, the governor checks the current
state of things and decides whether to allow the allocation. We should never get into a situation where we run out of
VRAM"). Implemented; **not yet run on a card**.

## Context

The desktop session crashed twice on 2027-01-01 during large model loads. The VRAM governor (ADR 0056) sizes expert
pools and shrinks them later; nothing checked an individual allocation, and a test harness that opens an engine
directly had no check at all. A watchdog script outside the process was tried and rejected by the user.

## Decision

The one place that allocates device memory (`Vulkan::allocate`) asks a pure function (`vram_gate::admit`) before every
allocation from a device-local heap, host-visible ones included.

- **State**, read for each allocation: the smaller of the driver's free figure (`VK_EXT_memory_budget`) and the
  kernel's (`mem_info_vram_total - mem_info_vram_used` of the card's PCI device). With neither, the allocation is
  refused.
- **Floor:** 1,024 MiB stays free. `STRATA_VRAM_FLOOR_MIB` changes it, never below 256 MiB.
- **Races:** check and allocation run under an exclusive file lock on the card's `mem_info_vram_used`, so processes of
  this program do not both take the same room.
- **Refusal** is the typed out-of-memory error. A pool that is filling stops there and takes what it holds as its
  budget; anything else fails its load or request with the figures in the message.
- The governor keeps at least the floor plus 256 MiB free, so that what an engine allocates after its pool is sized is
  still admitted.

## Alternatives

- A watchdog that kills the process: rejected by the user; it acts after the fact and polls.
- Checking only in the server: misses test harnesses and tools, which is how the first crash happened.
- `VK_EXT_memory_budget` alone: the driver reports freed and foreign memory late or not at all in some states (ADR 0056).

## Limits

- Only this program's allocations are refused. Other programs can still fill the card.
- The second crash was a lack of video memory as the kernel saw it (`Not enough memory for command submission`,
  `Failed to pin framebuffer: -ENOMEM`), yet a watchdog sampling `mem_info_vram_used` ten times a second saw it stay
  under 15,200 of 16,304 MiB, and this gate reads the same counter. Whether 1,024 MiB is margin enough is **not known**;
  fragmentation is a suspect, unproven: the 35B's pool makes about 28,000 separate allocations (`qwen4exp` uses large
  segments), and this gate does not bound their number.
- Only expert pools react to a refusal. The `gpt-oss` MXFP4 stacks, `qwen4exp`'s segments and scratch or staging
  buffers fail their load or request instead.
- What the driver allocates for itself (command buffers, shaders) is covered by the floor only.

## Invalidation

A crash or ENOMEM with the floor intact: then the cause is not capacity, and this rule cannot fix it.
