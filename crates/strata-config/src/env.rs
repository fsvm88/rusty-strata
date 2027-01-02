//! Every environment variable the program reads (spec S13-R007). Upstream has hundreds of undocumented `STRATA_*`
//! switches; here a variable exists only if it is listed below with its default and meaning, and a test fails when
//! the sources name a `STRATA_*` variable that is not listed.

use crate::ConfigError;
use crate::upstream_env::UPSTREAM;

/// One supported variable.
#[derive(Debug, Clone, Copy)]
pub struct EnvVar {
    /// Variable name.
    pub name: &'static str,
    /// What happens when it is unset.
    pub default: &'static str,
    /// What it does.
    pub doc: &'static str,
}

/// The registry.
pub static REGISTRY: &[EnvVar] = &[
    EnvVar {
        name: "STRATA_API_KEY",
        default: "none (no key required on 127.0.0.1)",
        doc: "API key the server requires (`strata serve`), or the key `strata launch` passes to the server it starts.",
    },
    EnvVar {
        name: "STRATA_QWEN35_MTP",
        default: "unset: 3 draft tokens for a Ternary Bonsai file that carries the MTP head, up to a 32768-cell context; off beyond",
        doc: "Longest MTP draft chain (1 to 7; 0 = off) of the Ternary Bonsai draft head on the Vulkan engine: a one-block head that proposes the next tokens, verified by the main model in one batched window whose rejected tail rewinds with a few copies. Output equals plain decoding up to float rounding. Costs about 1.7 GB of video memory (the head, a state per window row, its cache). Unset it is best effort and does not start past a 32768-cell context; set explicitly it must load (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_MTP_BLOCK",
        default: "unset (64): the Vulkan MTP draft head digests the prompt 64 rows per call",
        doc: "Rows per catch-up call of the Ternary Bonsai MTP draft head on the Vulkan engine (1 to 64; 1 runs the single-row path throughout). A diagnostic for comparing block sizes: drafts are identical for 16 and 64 and differ from 1 only by rounding (ADR 0047).",
    },
    EnvVar {
        name: "STRATA_VRAM_FLOOR_MIB",
        default: "768 MiB",
        doc: "Video memory every allocation has to leave free (ADR 0066, S19-R178); never below 256 MiB. An allocation that would cross it is refused and an expert pool makes room instead (ADR 0067); what sizes itself to free memory keeps this and 256 MiB more, whatever the configured reserve.",
    },
    EnvVar {
        name: "STRATA_VK_QUEUE",
        default: "unset: the device's dedicated compute-only queue family when it has one (AMD's async compute queues), else the first family with compute",
        doc: "Set to `graphics` to run the Vulkan engine on the first queue family with compute (on AMD the graphics + compute ring) instead of the dedicated compute family. The default keeps our long dispatches off the graphics ring that the desktop compositor uses. Measured the same speed on both on an RX 9070 XT (prefill 1,408 against 1,416 tok/s); the desktop measurements under load are in ADR 0047.",
    },
    EnvVar {
        name: "STRATA_VK_JOIN",
        default: "unset: independent projections of the Vulkan engine (q/k/v, qkv/z/alpha/beta, gate/up, conv with the gates) share one barrier",
        doc: "Set to `0` to put a barrier after every dispatch again. The grouped form lets the card overlap the ramp-down of one matvec with the ramp-up of the next; it is about 3% faster decode on an RX 9070 XT and the results are identical (ADR 0047, memory-bound audit).",
    },
    EnvVar {
        name: "STRATA_VK_CPU_MISSES",
        default: "unset: a routed expert that is not on the card is loaded before it runs",
        doc: "Set to `1` to have the host compute the routed experts that are not resident during decode on the Vulkan `qwen3moe`, `qwen2moe` and Mixtral engines, while the card computes the others (S19-R196). Off for a file with an expert type other than `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` or `IQ4_XS`. Logits then depend on which experts are resident (within the parity bounds against the CPU engine). Not run on a card; no speed gain is shown.",
    },
    EnvVar {
        name: "STRATA_VK_SLOTS",
        default: "unset: the Qwen4 Vulkan engine runs routed experts through its slot-indexed k-quant kernels (one launch for all selected slots, device-side routing)",
        doc: "Set to `0` to use the per-slot/per-expert-group launches instead (the reference path the slot-indexed kernels are checked against; requires `bufferDeviceAddress` for the indexed path). Same logits up to float rounding of the router softmax path and the slot order.",
    },
    EnvVar {
        name: "STRATA_VK_PTQ1",
        default: "unset: a Ternary Bonsai `PTQ1_0` file keeps its own 28-byte blocks on the Vulkan device (native ternary kernels)",
        doc: "Set to `repack` to convert a `PTQ1_0` matrix to the 36-byte 2-bit device form at load, as the other two Bonsai packings are, and run it through the 2-bit kernels. The native form is a fifth smaller (6.3 against 7.9 GiB of weights on the 27B model) and decodes about 12% faster, but its prompt GEMM is about 12% slower (ADR 0047, native PTQ1_0; with the 128-token GEMM tile the prompt penalty is about 5%).",
    },
    EnvVar {
        name: "STRATA_LOG",
        default: "info",
        doc: "Log filter for `strata serve` (tracing syntax: `warn`, `debug`, `strata::request=debug,info`); overrides the config's `log.level`. Logs go to stderr (`log.format` text or json) and, with `log.file`, to a daily-rotated JSON-lines file; requests log ids, sizes and timings, never prompts or keys.",
    },
    EnvVar {
        name: "STRATA_SPEC_GUMBEL",
        default: "unset: the config file's sampling.gumbel decides (off by default)",
        doc: "1 draws sampled tokens by Gumbel-max (spec S05-R010) instead of the Philox draw, 0 keeps the Philox draw; `serve --gumbel` overrides it. Greedy decoding ignores it.",
    },
    EnvVar {
        name: "STRATA_SPEC_COUPLED",
        default: "unset: the config file's speculation.accept decides (exact by default)",
        doc: "1 samples MTP drafts with the verify row's own draw (coupled drafting, spec S06-R020) instead of argmax drafts, 0 leaves the rule to the config; `STRATA_SPEC_PROB` wins when both are set. A drafter with nothing to sample (prompt lookup) is unchanged.",
    },
    EnvVar {
        name: "STRATA_SPEC_PROB",
        default: "unset: the config file's speculation.accept decides (exact by default)",
        doc: "1 turns probabilistic draft acceptance (spec S06-R021) on for every request: a draft with a distribution is kept with min(1, p/q) and a residual draw replaces a reject; 0 leaves the rule to the config. Wins over `STRATA_SPEC_COUPLED`.",
    },
    EnvVar {
        name: "STRATA_SPEC_MIN_TEMP",
        default: "0: every sampled request drafts from its distribution",
        doc: "Below this temperature the sampled drafters (coupled/probabilistic, S06-R020/R021) keep argmax drafts instead (spec S06 Part B, upstream's switch). Draft-only: the emitted text never changes.",
    },
    EnvVar {
        name: "STRATA_SPEC_PROB_GATE",
        default: "unset: the drawn token's own probability gates the chain",
        doc: "`top` makes the `--spec-min-p` length gate read the drafter distribution's top probability instead of the drawn token's (spec S06 Part B, upstream's switch). Any other value keeps the drawn token's. Draft-only.",
    },
    EnvVar {
        name: "STRATA_SPEC_PROB_DT",
        default: "1: the probability-based drafter runs at the request's temperature",
        doc: "Scale on the probabilistic drafter chain's temperature (`0.5` = half, `2` = twice; a non-positive value means 1; spec S06 Part B, upstream's switch). Draft-only.",
    },
    EnvVar {
        name: "STRATA_CACHE_MESSAGE_BOUNDARY",
        default: "unset: the config file's model.cache_message_boundary decides (off by default)",
        doc: "1 saves an extra prompt-cache checkpoint at the turn boundary before a short final message, 0 keeps it off (spec S10-R011, upstream's opt-in switch). `strata serve` reads it at startup.",
    },
    EnvVar {
        name: "STRATA_NO_SIMD",
        default: "unset: the AVX2 integer kernels are used when the CPU has AVX2",
        doc: "1 makes the engine use the scalar integer kernels (bit-identical results, slower). Read once per process by `strata-gguf` (spec S11-R010).",
    },
    EnvVar {
        name: "STRATA_PLE_STREAM",
        default: "on: the qwen4exp PLE/ngram table is streamed from SSD",
        doc: "0 keeps the qwen4exp PLE/ngram table on the OS page cache; any other value (or unset) streams it: reads rows with `pread`, off the process's resident set, and keeps an optional bounded dequantised row cache (Q1/Q2 in ai-docs/research/qwen4exp-ssd-queue.md). Read by `strata-engine` at model load; process-wide.",
    },
    EnvVar {
        name: "STRATA_PLE_CACHE_MIB",
        default: "0 when STRATA_PLE_STREAM is on (row cache disabled)",
        doc: "Dequantised PLE row cache size in MiB (0-4096) when the PLE streamer is on; ignored otherwise. The measured default is 0: the 1 GiB cache was slower than no cache in the 64k Q8 A/B.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE",
        default: "on (Q5 host LRU expert cache)",
        doc: "0 turns the Qwen4 host RAM cache off on Vulkan, so device misses use the mapped GGUF. Any other value (or unset) preloads the profile's non-resident experts into the Vulkan host cache (`qwen4_host_cache.rs`, `STRATA_HOST_EXPERT_PRELOAD_MIB`). Read by `strata-server` for `qwen4exp`; process-wide.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_SOFT_PCT",
        default: "65",
        doc: "Soft ceiling of the host LRU expert cache, in percent of `MemTotal` (1-100). On Vulkan the cache is filled at load by the profile preload, up to this; the hard ceiling is used only while the host hit rate is below `STRATA_HOST_EXPERT_CACHE_HIT_PCT`. 65% is the default because a 39.8 GiB cold set (Swift IQ3_S) must fit on this 62 GiB machine: at the old 40% ceiling it thrashed (Q7/Q8 sweep, ~8 s TTFT per distinct prompt).",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_HARD_PCT",
        default: "85",
        doc: "Hard ceiling of the host LRU expert cache, in percent of `MemTotal` (1-100), used only after the soft ceiling is reached and the host hit rate is below `STRATA_HOST_EXPERT_CACHE_HIT_PCT`; always bounded by `MemAvailable` minus the reserve and by the cold expert set.",
    },
    EnvVar {
        name: "STRATA_SNAPSHOT_MIB",
        default: "a quarter of `MemAvailable` at load, clamped to 1-8 GiB",
        doc: "Byte budget in MiB of the saved sessions the Vulkan engine keeps for prefix reuse (S19-R105/R118/R119): the turn-boundary, pin, prompt-end and reply-end sessions of recurrent models. A session over the budget is not read back or kept; 0 turns reuse off. Read by `strata-server` at model load.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_RESERVE_MIB",
        default: "2048",
        doc: "Host memory kept free from the host LRU expert cache, in MiB: the cache never grows past `MemAvailable` minus this reserve, so the desktop and page cache keep headroom.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_HIT_PCT",
        default: "80",
        doc: "Host LRU hit-rate threshold in percent (1-100): at the soft ceiling, the cache may grow toward the hard ceiling while the measured host hit rate stays below this value.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_PRELOAD_MIB",
        default: "16384",
        doc: "MiB of the expert profile's hottest non-resident experts staged into the host LRU expert cache at load (upstream's `--resident-budget-gib`), so the first requests after a load do not stage them one miss at a time; 0 disables. Bounded by the cache's ceilings and `MemAvailable` reserve like any growth. Measured on Swift IQ2_XS 8k from an empty page cache: first-pass decode 15.0/18.5 -> 24.0/27.1 tok/s, load ~10 s longer, five requests 7 s sooner; warm decode unchanged. Only applies when the host LRU expert cache is on.",
    },
    EnvVar {
        name: "STRATA_CPU_EXPERTS",
        default: "0 (off): the Vulkan server sets 0 when the variable is unset",
        doc: "CPU expert pool (S08-R014, upstream's CPU pool): on a one-token `qwen4exp` step with the host expert cache on, the CPU computes up to this many of each layer's host-resident routed experts (the highest slots) while the device computes the rest; on the Vulkan engine the synchronous host path is slower and the server's automatic default is 0. A set value (0 included) overrides the server's automatic choice. The CPU sums in another order, so text can differ from the pool-off path. Measured +5-10% decode at 3 on Qwen4 Q5_K_XL and Q6_K (s10/s12 in `research/qwen4-35b-a3b.md`) and +4% on IQ2_XS; 2 was slower on IQ2_XS.",
    },
    EnvVar {
        name: "STRATA_NEMOCHONK_GRAPH",
        default: "unset: `--device vulkan` serves a `nemochonk` file with the CPU engine and its matrices on the card (matvec offload)",
        doc: "Set to `1` to serve `nemochonk` under an explicit `--device vulkan` with the native device graph instead: every matrix, the recurrent state and the attention caches on the card, routed experts in a store of what memory is left, logits with the CPU engine's bits (S27-R040..R046). `auto` and `cpu` are unchanged. Run on the card for synthetic files only as far as the ignored real-file test says; speed is not measured.",
    },
    EnvVar {
        name: "STRATA_DEVICE_TOPK",
        default: "1",
        doc: "Plain decoding on the Vulkan qwen4exp engine reads back only the sampler's candidates of the logits row (S05-R014); 0 reads the whole row.",
    },
    EnvVar {
        name: "STRATA_Q4_SPIN_THREADS",
        default: "one fewer than the configured workers, capped at 7 helpers (8 threads with the caller)",
        doc: "Helper threads of the Vulkan Qwen4 CPU-miss spin pool (the calling thread works too). Read on the first CPU miss through the engine's persistent pool (`qwen4.rs`); process-wide.",
    },
    EnvVar {
        name: "STRATA_SPEC_OVERLAP",
        default: "1",
        doc: "Speculative decoding with an MTP drafter proposes on a second thread while the decoder feeds the token just sampled, then verifies the drafts against that feed's logits and a window of the drafts alone (S06). The emitted text is identical; 0 restores the serial round (propose, then feed [token, drafts...]).",
    },
    EnvVar {
        name: "STRATA_ROUTE_TRACE",
        default: "unset (no trace)",
        doc: "A directory: the `nemochonk` engine appends **every** router decision (per token and layer the selected expert ids and gate weights as f16, plus a token record with the token id) to `DIR/route-<unix seconds>-<n>.bin`, one file per model load and a new one every 1 GiB. Meant to stay on under a live service (ADR 0044): it never fails a request (an I/O error stops the trace and is logged once), and it stops at the size cap. The trace holds token ids, so it is a record of what was asked: keep the directory private. Read back with `strata_engine::routetrace::read`.",
    },
    EnvVar {
        name: "STRATA_PHASE_PROFILE",
        default: "unset (off)",
        doc: "`1`: print, every 64 tokens, the per-token wall time of each phase of a decode step (`strata_engine::prof`; `nemochonk` only so far; phases that run at the same time are each counted in full). Changes no result.",
    },
    EnvVar {
        name: "STRATA_SPEC_TIMING",
        default: "unset (no timing)",
        doc: "Any value but 0: the speculative decode loop prints one `spec-timing:` block per request on stderr (time in the draft proposal, the verify window, single-token feeds, the checkpoint restore and replay, and the loop total). A diagnostic for MTP and prompt-lookup speed.",
    },
    EnvVar {
        name: "STRATA_ROUTE_TRACE_MAX_GIB",
        default: "200",
        doc: "With `STRATA_ROUTE_TRACE`: the cap, in GiB, on the bytes under the trace directory (earlier runs count). The trace stops, with one log line, when the next record would pass it.",
    },
    EnvVar {
        name: "STRATA_INSTALL_DIR",
        default: "the data directory's models folder",
        doc: "Directory `strata models list` searches exclusively when set.",
    },
    EnvVar {
        name: "STRATA_DEBUG",
        default: "unset: MCP server stderr is kept only for error messages",
        doc: "1 logs the stderr lines of MCP servers at debug level (spec S12g-R006); the last 40 lines are kept for error text either way.",
    },
];

/// How this build treats an upstream `STRATA_*` switch (spec S13-R012, O2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamClass {
    /// Read by this build: listed in [`REGISTRY`].
    Honoured,
    /// Not read by name; this build covers the same knob under another name (the note names it).
    Mapped(&'static str),
    /// Not implemented; the note says why (another backend, a diagnostic, a subsystem this build does not have).
    Dropped(&'static str),
}

/// The upstream switches whose behaviour this build covers under another name (S13-R012), each with the note
/// `strata env --upstream` prints.
static MAPPED: &[(&str, &str)] = &[
    (
        "STRATA_MODEL",
        "our `--model` / the config file's `model.path` (S13-R001)",
    ),
    ("STRATA_PORT", "our `--port` / `server.port` (S13-R001)"),
];

/// The ordered prefix rules of the "dropped" reason (S13-R012): the first group whose needle the name contains wins.
/// Every other upstream name falls back to the generic reason.
static DROP_RULES: &[(&[&str], &str)] = &[
    (
        &[
            "CUDA", "HIP", "ROCM", "HIPBLAS", "CUBLAS", "SYCL", "METAL", "VULKAN", "WMMA", "MFMA",
            "DP4A", "AMX", "GFX", "NVIDIA", "SLANG", "DX12", "D3D", "OPENCL",
        ],
        "another backend or its tuning; this build uses the CPU integer kernels or the Vulkan device path, which read no tuning switches",
    ),
    (
        &["TRACE", "DEBUG", "DBG", "PROBE", "DUMP", "TRAP", "ASSERT"],
        "an upstream diagnostic switch; ours are `STRATA_LOG` and `STRATA_DEBUG`",
    ),
    (
        &[
            "BENCH",
            "TUNE",
            "CALIB",
            "PROFILE",
            "PERF",
            "STAT",
            "LAT",
            "THROUGHPUT",
        ],
        "an upstream benchmark or autotuning switch; this build has no runtime tuning",
    ),
    (
        &[
            "ARENA", "CVEC", "BATCH", "JOB", "POOL", "ADAPT", "PRIORITY", "EVICT", "PREFETCH",
            "DMA", "PIN", "MMAP",
        ],
        "an upstream scheduler or memory-subsystem switch; this build has no such subsystem",
    ),
];

/// The class of an upstream switch, or `None` when `name` is not one of the upstream names in
/// [`crate::upstream_env::UPSTREAM`] (our own variables such as `STRATA_LOG` are [`UpstreamClass::Honoured`] only when
/// they appear upstream too; `strata env` lists them from [`REGISTRY`]).
#[must_use]
pub fn upstream_class(name: &str) -> Option<UpstreamClass> {
    if !UPSTREAM.contains(&name) {
        return None;
    }
    if REGISTRY.iter().any(|v| v.name == name) {
        return Some(UpstreamClass::Honoured);
    }
    if let Some((_, note)) = MAPPED.iter().find(|(n, _)| *n == name) {
        return Some(UpstreamClass::Mapped(note));
    }
    Some(UpstreamClass::Dropped(reason_of(name)))
}

/// The "dropped" reason of `name`, from [`DROP_RULES`] (the generic reason when no rule matches).
#[must_use]
fn reason_of(name: &str) -> &'static str {
    for (needles, reason) in DROP_RULES {
        if needles.iter().any(|n| name.contains(n)) {
            return reason;
        }
    }
    "an upstream engine switch this build does not implement (S13-R007: only the registered variables are read)"
}

/// The set upstream switches present in `vars` that this build does not read (S13-R012), as `(name, note)` in name
/// order. `vars` is an environment snapshot (`std::env::vars`); only names in the inventory are reported, so an
/// unrelated `STRATA_*` variable of another program is never mentioned.
#[must_use]
pub fn unimplemented_switches(
    vars: impl Iterator<Item = (String, String)>,
) -> Vec<(String, &'static str)> {
    let mut out: Vec<(String, &'static str)> = vars
        .filter_map(|(name, _)| match upstream_class(&name) {
            Some(UpstreamClass::Honoured) | None => None,
            Some(UpstreamClass::Mapped(note)) | Some(UpstreamClass::Dropped(note)) => {
                Some((name, note))
            }
        })
        .collect();
    out.sort();
    out
}

/// One stderr line per set-but-unread upstream switch, for the server's startup (S13-R012):
/// `{name} is an upstream switch this build does not read ({note}); ignored`.
#[must_use]
pub fn unimplemented_notice(vars: impl Iterator<Item = (String, String)>) -> Vec<String> {
    unimplemented_switches(vars)
        .into_iter()
        .map(|(name, note)| {
            format!("{name} is an upstream switch this build does not read ({note}); ignored")
        })
        .collect()
}

/// Reads a registered variable through `lookup` (normally `std::env::var(..).ok()`); empty counts as unset.
///
/// # Errors
/// [`ConfigError::Invalid`] when `name` is not in [`REGISTRY`].
pub fn get(
    name: &str,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<String>, ConfigError> {
    if !REGISTRY.iter().any(|v| v.name == name) {
        return Err(ConfigError::Invalid(format!(
            "{name} is not a supported environment variable (see `strata env`)"
        )));
    }
    Ok(lookup(name).filter(|v| !v.is_empty()))
}

/// Reads a finite number, for a variable such as `STRATA_SPEC_MIN_TEMP`.
///
/// # Errors
/// [`ConfigError::Invalid`] naming `name` for text that is not a finite number.
pub fn parse_f32(name: &str, text: &str) -> Result<f32, ConfigError> {
    let v: f32 = text
        .trim()
        .parse()
        .map_err(|_| ConfigError::Invalid(format!("{name}: expected a number, not {text:?}")))?;
    if !v.is_finite() {
        return Err(ConfigError::Invalid(format!(
            "{name}: expected a finite number, not {text:?}"
        )));
    }
    Ok(v)
}

/// Reads a `1` or `0` switch value, for a variable such as `STRATA_SPEC_GUMBEL`.
///
/// # Errors
/// [`ConfigError::Invalid`] naming `name` for any other text.
pub fn parse_switch(name: &str, text: &str) -> Result<bool, ConfigError> {
    match text.trim() {
        "1" => Ok(true),
        "0" => Ok(false),
        other => Err(ConfigError::Invalid(format!(
            "{name}: expected 1 or 0, not {other:?}"
        ))),
    }
}
