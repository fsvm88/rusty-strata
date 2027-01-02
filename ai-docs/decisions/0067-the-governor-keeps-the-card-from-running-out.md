# ADR 0067: the governor keeps the card from running out of memory

Status: accepted (2027-01-01). The user: the governor's only job is to make sure the card does not run out of memory
when we use it, by any technique needed. Built and run on the card (below).

## Context
ADR 0066 refuses an allocation that would leave less than the floor free. Refusing is not enough: outside a filling
expert pool a refusal fails the load or request, two resizes can leave an engine unusable, and one shrink allocates
before it frees. Found by reading the code, not reproduced on a card.

## Decision
Refusal stays the one hard rule (ADR 0066, floor 768 MiB (the user, 2027-01-01), the service included: a configured reserve below it is
raised). On top of it, whoever can give memory back does so and tries again.

1. A refusal says how many bytes are missing.
2. **Retry** is bounded and gives memory back first: wait for the card to show what was freed (2 s at most), ask
   again, and give up when nothing more can be given back. The wait and the ask-for-less loop are device-free
   (`make_room.rs`); the expert miss is `ExpertPool::ensure_making_room`.
3. It runs where the owner of the memory knows what is safe to drop, **never inside the allocator**: the pools are
   borrowed there and recorded commands may read their buffers. A pass that has failed is not run again (recurrent state
   may have advanced).
4. One free-memory figure for the allocator and every wait: the smaller of the driver's and the kernel's.
5. Host-visible memory on the card that is refused falls back to host memory, so that uploads go on.
6. A pool that shrinks frees first when both sizes do not fit (`gpt-oss` stacks, which also do so on a grow since
   2027-01-02, `qwen4exp` segments), and rounds a
   shrink up to whole segments. A resize or fill that is refused keeps what fits; it never leaves a pool without a layer.
7. A load that misses a routed expert for lack of memory evicts others and loads again.
8. An allocation that turns out to have landed below the floor (another program in between) is given back.
9. Whatever sizes itself to free memory keeps the floor and 256 MiB more, and a governed shrink starts from what the
   pool holds, not from its budget.

## Not done
- What a pass allocates besides experts is not reserved at its start: it relies on the 256 MiB above the floor
  (measured below). A refusal there fails the request; that the sequence is
  usable afterwards is **not verified**.
- Dense models and `deepseek4` have nothing to give back: one that does not fit is refused at load (before ADR 0066 it
  loaded with a warning).
- Dense weights share slabs since 2027-01-02 (S19-R190); `qwen4exp`'s and the `gpt-oss` stacks' pools react to refusals in resizes
  and loads only.

## Card runs (2027-01-01, RX 9070 XT, desktop running)
"The 35B" below is Qwen4 (`qwen4exp`), which has its own segments and does not use the slabs.
Full CI passed (2,326 default and 1,030 device tests). Real files through `strata serve`, no kernel errors, never less
than the floor free:
- `qwen4exp` 35B, service settings, 13.5 GB cap: same reply before and after reserves of 6,000 and 500 MiB, a long
  prompt included; peak 14,899 of 16,304 MiB.
- Qwen3.6-35B `qwen35moe` IQ2_M, the model that was loading at the second crash (context 8,192, not necessarily the
  crash's settings): fresh loads at reserves of 6,000, 3,000 and 1,024 MiB, each shrunk to 9,000 and grown back, the same
  reply every time; peak 15,376 MiB, 928 MiB free; GTT peak 369 MiB. The crash is still unexplained.
- `gpt-oss` 20B (no cap): same reply at expert pools from 711 to 10,322 MiB; peak 15,252. The size reached at one
  reserve depended on the path (9,966 against 10,322 MiB); not looked into.
- `lfm2moe` 8B: same reply across a 3.3 GB shrink and the grow back. Dense `qwen3` 4B: ran.
- Two processes: a second load beside a full card was refused (206 MiB wanted, 798 free); with about 2.7 GB left, the
  second's pool stopped at a real refusal and replied correctly while the first shrank.

The miss that evicts and retries (S19-R185) runs in a device test with a raised floor on a synthetic `qwen3moe` file;
that test found that a refused full slab was not asked for again as one slot, since fixed.

**Seen later (2027-01-02):** on Qwen3.6-35B with a second process holding 5 GiB and the between-request governor off,
the card refused expert slabs during a reply, experts were evicted and loaded again (16 times), and both replies were the
same as without pressure. The in-request shrink ran on real `gpt-oss` and DeepSeek V2-Lite.
**Not seen on a card:** the give-back after an allocation (S19-R188; it needs another program to allocate between the
check and the allocation).

Installed in `strata.service` (2027-01-01): the 35B `qwen4exp` loaded and answered with 14,499 MiB in use; four short
requests decoded at 37.9 (cold), 62, 69 and 73 tok/s. There is no old-binary figure for the same requests.

**Decode cost of the larger reserve** (2027-01-02, the service's config, one process, three alternating rounds of
`POST /v1/vram`, 400 tokens): configured reserves of 1,024 / 1,536 / 2,048 MiB gave 59-63, 56-59 and 56-60 tok/s at hit
rates 0.899, 0.881 and 0.861 (cache 6.9, 6.4, 5.9 GiB). So half a GiB of expert cache is worth about 2 tok/s here. The
service lost about that (524 MiB) against the old build: **extrapolated, not measured**; the old build has no admission
gate and was not run.

**What a request allocates after the load** (2027-01-02, every real model that loads, a 1.7k-token prompt and 60
tokens): 0 to 2 MiB, except `qwen3moe` 30B (115 MiB): within the 256 MiB slack, so nothing more is reserved for it.
`qwen4exp` allocates its layer-major buffers for each long prompt, 1,032 MiB live at a 38,400-token prompt, which was
8 MiB over its headroom and the slack (the run passed because the guard shrank the pool first); the headroom is now
800 MiB. Longer contexts than 64k were not measured.

## Crash evidence
Neither crash of 2027-01-01 is explained. The kernel logged `Not enough memory for command submission` and `Failed to
pin framebuffer: -ENOMEM`, without saying which memory ran out; no OOM-killer or page allocation failure line. In the
second, a 10 Hz watchdog saw at most 15,200 of 16,304 MiB used, which is outside the floor. Host RAM history was not
checked. **This design cannot be said to prevent that crash.** Slabs (ADR 0066) remove most of the 35B's roughly 28,000
allocations, a suspect, unproven.

## Alternatives
- Shrinking from a callback inside `Vulkan::allocate`: borrow panics, a deadlock on the slab lock, buffers destroyed
  under recorded commands.
- A kernel limit through the `dmem` cgroup controller (present on this host): it would bound what the process holds
  whatever the program does. System configuration, so the user's decision; not done.
- A watchdog process: rejected by the user.

## Invalidation
An out-of-memory on the card with the floor intact and no refusal logged: capacity is then not the cause.
