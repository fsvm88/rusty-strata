//! A real Ternary Bonsai file on the native Vulkan engine (ADR 0047 stage 3) against the CPU engine and its speed. Hand-run:
//! `STRATA_REAL_BONSAI=<gguf> cargo test -p strata-vulkan --release --test bonsai_real -- --ignored --nocapture --test-threads=1`.
//! Always with `--test-threads=1`: each test loads the whole model (about 8 GB of video memory), and parallel tests fill the card, spill
//! into GTT and make every speed figure meaningless.
#![allow(missing_docs)]

use std::time::Instant;
use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;
use strata_vulkan::VkBonsai;

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) },
        )
        .0
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .fold(0f64, |a, (&g, &w)| a.max(f64::from((g - w).abs() / scale)))
}

/// Resident set of this process (file-backed and anonymous), from `/proc/self/status`.
fn rss() -> String {
    let st = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| {
        st.lines()
            .find(|l| l.starts_with(k))
            .map_or(String::new(), |l| {
                l.split_whitespace()
                    .skip(1)
                    .take(2)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
    };
    format!(
        "RSS {} (file {}, anon {})",
        get("VmRSS:"),
        get("RssFile:"),
        get("RssAnon:")
    )
}

fn open() -> Option<GgufSet> {
    let Some(path) = std::env::var_os("STRATA_REAL_BONSAI") else {
        eprintln!("SKIP: STRATA_REAL_BONSAI is not set");
        return None;
    };
    Some(GgufSet::open(std::path::Path::new(&path)).expect("open"))
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_vulkan_engine_matches_the_cpu_engine_on_the_real_file() {
    let Some(set) = open() else { return };
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let mut eng = VkBonsai::load(&set, 256).expect("vulkan load");
    let mut st = cpu.new_state();
    let prompt = [760u32, 6511, 314, 9338, 369, 11, 220, 2192];
    let mut want = Vec::new();
    let mut flips = 0;
    // single tokens through the Vulkan path, teacher forced against the CPU engine
    for (pos, &tok) in prompt.iter().enumerate() {
        want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let got = eng.forward(tok).expect("vulkan forward");
        let (a, b) = (argmax(&got), argmax(&want));
        flips += usize::from(a != b);
        eprintln!(
            "token {pos}: worst relative {:e}, top-1 vulkan {a} cpu {b}",
            rel(&got, &want)
        );
    }
    // the same prompt as one chunk
    eng.reset().expect("reset");
    let got = eng.prefill(&prompt).expect("prefill");
    eprintln!(
        "chunk of {}: worst relative {:e}, top-1 vulkan {} cpu {}",
        prompt.len(),
        rel(&got, &want),
        argmax(&got),
        argmax(&want)
    );
    assert_eq!(argmax(&got), argmax(&want));
    assert_eq!(flips, 0, "top-1 must agree token by token");
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_vulkan_engine_speed() {
    let Some(set) = open() else { return };
    let ctx = 4096;
    let t0 = Instant::now();
    let mut eng = VkBonsai::load(&set, ctx).expect("vulkan load");
    eprintln!("load {:.1} s, {}", t0.elapsed().as_secs_f64(), rss());
    let toks: Vec<u32> = (0..2048u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    for n in [256usize, 1024, 2048] {
        eng.reset().expect("reset");
        let _ = eng.prefill(&toks[..256]).expect("warm");
        eng.reset().expect("reset");
        let t = Instant::now();
        let _ = eng.prefill(&toks[..n]).expect("prefill");
        let s = t.elapsed().as_secs_f64();
        eprintln!("prefill {n} tokens: {s:.2} s = {:.0} tok/s", n as f64 / s);
    }
    eng.reset().expect("reset");
    let _ = eng.prefill(&toks[..128]).expect("prefill");
    let t = Instant::now();
    let mut tok = 1234u32;
    for _ in 0..32 {
        let l = eng.forward(tok).expect("forward");
        tok = argmax(&l) as u32;
    }
    let s = t.elapsed().as_secs_f64();
    eprintln!("decode 32 tokens: {:.1} tok/s", 32.0 / s);
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_state_moves_between_the_cpu_and_the_vulkan_engine() {
    let Some(set) = open() else { return };
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let mut eng = VkBonsai::load(&set, 256).expect("vulkan load");
    let prompt = [760u32, 6511, 314, 9338, 369, 11, 220, 2192];
    let next = 4521u32;
    // CPU state in, Vulkan continues
    let mut st = cpu.new_state();
    for &t in &prompt {
        cpu.forward(&mut st, t, None).expect("cpu forward");
    }
    eng.reset().expect("reset");
    eng.install_state(&st).expect("install");
    assert_eq!(eng.positions(), prompt.len());
    let mut st_cpu = st.clone();
    let want = cpu.forward(&mut st_cpu, next, None).expect("cpu next");
    let got = eng.forward(next).expect("vulkan next");
    eprintln!("cpu state -> vulkan: worst relative {:e}", rel(&got, &want));
    assert_eq!(argmax(&got), argmax(&want));
    // Vulkan state out, CPU continues
    eng.reset().expect("reset");
    eng.prefill(&prompt).expect("prefill");
    let mut out = eng.state().expect("state");
    assert_eq!(out.pos as usize, prompt.len());
    let got_cpu = cpu
        .forward(&mut out, next, None)
        .expect("cpu from vulkan state");
    eprintln!(
        "vulkan state -> cpu: worst relative {:e}",
        rel(&got_cpu, &want)
    );
    assert_eq!(argmax(&got_cpu), argmax(&want));
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn a_window_returns_the_logits_of_every_row() {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load(&set, 256).expect("vulkan load");
    let prompt = [760u32, 6511, 314, 9338];
    let win = [369u32, 11, 220, 2192, 4521];
    eng.prefill(&prompt).expect("prefill");
    let rows = eng.window(&win).expect("window");
    let n = eng.vocab();
    assert_eq!(rows.len(), win.len() * n);
    assert_eq!(eng.positions(), prompt.len() + win.len());
    eng.reset().expect("reset");
    eng.prefill(&prompt).expect("prefill");
    for (i, &t) in win.iter().enumerate() {
        let one = eng.forward(t).expect("forward");
        let row = &rows[i * n..(i + 1) * n];
        eprintln!("row {i}: worst relative {:e}", rel(row, &one));
        assert_eq!(argmax(row), argmax(&one), "row {i}");
        // drafts must never change the text: a window row is the single step's logits exactly
        assert!(
            row == one.as_slice(),
            "row {i} differs from the single step"
        );
    }
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn a_rollback_returns_to_the_marked_state() {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load(&set, 256).expect("vulkan load");
    let prompt = [760u32, 6511, 314, 9338];
    eng.prefill(&prompt).expect("prefill");
    eng.mark().expect("mark");
    let want = eng.forward(369).expect("forward");
    eng.window(&[11, 220, 2192]).expect("window");
    assert_eq!(eng.positions(), prompt.len() + 4);
    assert_eq!(eng.rollback().expect("rollback"), prompt.len());
    let got = eng.forward(369).expect("forward again");
    eprintln!("after rollback: worst relative {:e}", rel(&got, &want));
    assert!(rel(&got, &want) < 1e-6, "the state must come back exactly");
    eng.reset().expect("reset");
    assert!(eng.rollback().is_err(), "the point goes with its sequence");
    assert_eq!(eng.positions(), 0);
}

#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_mtp_head_drafts_what_the_model_then_says() {
    mtp_drafts(false);
}

#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_mtp_head_works_on_an_f16_cache() {
    mtp_drafts(true);
}

fn mtp_drafts(f16: bool) {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load_with(&set, 512, f16).expect("vulkan load");
    eng.arm_mtp(&set, 3).expect("arm");
    // a repetitive prompt: the continuation is predictable, so a working head is right most of the time
    let text = "the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog. the quick brown";
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    let prompt = tok.encode(text, false).expect("encode");
    let mut logits = eng.prefill(&prompt).expect("prefill");
    let (mut proposed, mut accepted) = (0usize, 0usize);
    let mut out = Vec::new();
    let rounds: usize = std::env::var("STRATA_MTP_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    for _ in 0..rounds {
        let next = argmax(&logits) as u32;
        out.push(next);
        let drafts = eng.mtp_propose(next, 3).expect("propose");
        // plain decoding of the same positions tells what the model would say after `next`
        let mut want = Vec::new();
        eng.mark().expect("mark");
        let mut l = eng.forward(next).expect("forward");
        for _ in 0..drafts.len() {
            let t = argmax(&l) as u32;
            want.push(t);
            l = eng.forward(t).expect("forward");
        }
        proposed += drafts.len();
        let ok = drafts.iter().zip(&want).take_while(|(a, b)| a == b).count();
        accepted += ok;
        // continue plainly from after `next` and the accepted tokens
        eng.rollback().expect("rollback");
        logits = eng.forward(next).expect("forward");
        for &t in &want[..ok] {
            out.push(t);
            logits = eng.forward(t).expect("forward");
        }
        if ok < want.len() && ok < drafts.len() {
            // the first wrong draft is not taken; the model's own token comes next round
        }
    }
    eprintln!("MTP drafts: {accepted} of {proposed} accepted");
    assert!(proposed > 0, "the head proposed nothing");
    assert!(
        accepted * 2 >= proposed,
        "a working head is right at least half the time on repeated text ({accepted}/{proposed})"
    );
}

/// The MTP head's prompt catch-up: the same prefill with and without the head armed, then the first proposal (the rest of the catch-up).
/// `STRATA_PROFILE_DEPTH` (default 8192) tokens.
#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_mtp_catch_up_rate() {
    let Some(set) = open() else { return };
    let n: usize = std::env::var("STRATA_PROFILE_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8192);
    let toks: Vec<u32> = (0..n as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut eng = VkBonsai::load_kv(&set, n + 64, strata_vulkan::KvKind::F16).expect("load");
    let t = Instant::now();
    let logits = eng.prefill(&toks).expect("prefill");
    let plain = t.elapsed().as_secs_f64();
    eprintln!(
        "prefill {n}, head not armed: {plain:.2} s = {:.0} tok/s",
        n as f64 / plain
    );
    let _ = eng.reset();
    eng.arm_mtp(&set, 3).expect("arm");
    let t = Instant::now();
    let logits2 = eng.prefill(&toks).expect("prefill");
    let armed = t.elapsed().as_secs_f64();
    eprintln!(
        "prefill {n}, head armed: {armed:.2} s = {:.0} tok/s",
        n as f64 / armed
    );
    assert_eq!(argmax(&logits), argmax(&logits2));
    let t = Instant::now();
    let d = eng
        .mtp_propose(argmax(&logits2) as u32, 3)
        .expect("propose");
    eprintln!("first proposal {:?}: {:.2} s", d, t.elapsed().as_secs_f64());
    eprintln!("head cost: {:.2} s over {n} tokens", armed - plain + 0.0);
}

/// Draft acceptance on real text, for comparing head block sizes (`STRATA_MTP_BLOCK`, one value per process): `STRATA_MTP_DOCS` prompts of
/// `STRATA_MTP_PROMPT` tokens cut from the repo's own markdown, `STRATA_MTP_ROUNDS` rounds each; one TSV line per round into
/// `STRATA_MTP_OUT`: `prompt round drafts accepted-count want-tokens`.
#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_mtp_acceptance_on_real_text() {
    use std::io::Write;
    let Some(set) = open() else { return };
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (docs, plen, rounds) = (
        env("STRATA_MTP_DOCS", 12),
        env("STRATA_MTP_PROMPT", 160),
        env("STRATA_MTP_ROUNDS", 30),
    );
    let out_path = std::env::var("STRATA_MTP_OUT").unwrap_or_else(|_| "/dev/null".into());
    let mut out = std::fs::File::create(out_path).expect("out");
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ai-docs");
    let mut files: Vec<_> = std::fs::read_dir(root)
        .expect("ai-docs")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();
    let mut eng = VkBonsai::load_kv(&set, 1024, strata_vulkan::KvKind::F16).expect("load");
    eng.arm_mtp(&set, 3).expect("arm");
    let (mut proposed, mut accepted) = (0usize, 0usize);
    for d in 0..docs {
        let text = std::fs::read_to_string(&files[d % files.len()]).expect("read");
        // a different slice of each document (by index), so the prompts are not all headers
        let start = (d / files.len()) * 3000 + 1000;
        let slice: String = text.chars().skip(start).take(3000).collect();
        let mut ids = tok.encode(&slice, false).expect("encode");
        ids.truncate(plen);
        // a document shorter than its slice start yields nothing (ai-docs changes over time): skip it
        if ids.is_empty() {
            eprintln!("doc {d}: slice at {start} is empty, skipped");
            continue;
        }
        eng.reset().expect("reset");
        let mut logits = eng.prefill(&ids).expect("prefill");
        for round in 0..rounds {
            let next = argmax(&logits) as u32;
            let drafts = eng.mtp_propose(next, 3).expect("propose");
            let mut want = Vec::new();
            eng.mark().expect("mark");
            let mut l = eng.forward(next).expect("forward");
            for _ in 0..drafts.len() {
                let t = argmax(&l) as u32;
                want.push(t);
                l = eng.forward(t).expect("forward");
            }
            let ok = drafts.iter().zip(&want).take_while(|(a, b)| a == b).count();
            proposed += drafts.len();
            accepted += ok;
            eng.rollback().expect("rollback");
            logits = eng.forward(next).expect("forward");
            for &t in &want[..ok] {
                logits = eng.forward(t).expect("forward");
            }
            writeln!(out, "{d}\t{round}\t{drafts:?}\t{ok}\t{want:?}").expect("write");
        }
    }
    eprintln!("MTP real text: {accepted} of {proposed} accepted");
}

/// Device memory by stage (live and peak bytes of every device-local allocation, driver sizes): the model, the cache per format and
/// context, the MTP head, a prompt chunk's peak. `STRATA_PROFILE_DEPTH` is the context (default 32768).
#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_vram_breakdown() {
    let Some(set) = open() else { return };
    let n: usize = std::env::var("STRATA_PROFILE_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32768);
    let mib = |b: u64| b as f64 / 1048576.0;
    let base = strata_vulkan::device_bytes().0;
    for kind in [
        strata_vulkan::KvKind::F32,
        strata_vulkan::KvKind::F16,
        strata_vulkan::KvKind::Int8,
        strata_vulkan::KvKind::Q4,
        strata_vulkan::KvKind::K8V4,
    ] {
        let mut eng = VkBonsai::load_kv(&set, n, kind).expect("load");
        let loaded = strata_vulkan::device_bytes().0 - base;
        eng.arm_mtp(&set, 3).expect("arm");
        let armed = strata_vulkan::device_bytes().0 - base;
        let (w, sc, kv) = eng.memory();
        let toks: Vec<u32> = (0..600u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        eng.prefill(&toks).expect("prefill");
        let (live, peak) = strata_vulkan::device_bytes();
        eprintln!(
            "{kind:?} ctx {n}: weights {:.0} + scratch {:.0} + kv {:.0} = loaded {:.0} MiB, +head {:.0} MiB, live after a 600-token prompt {:.0} MiB, process peak {:.0} MiB",
            mib(w),
            mib(sc),
            mib(kv),
            mib(loaded),
            mib(armed - loaded),
            mib(live - base),
            mib(peak - base)
        );
        drop(eng);
    }
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_window_rate() {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load(&set, 1024).expect("vulkan load");
    let toks: Vec<u32> = (0..64u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    eng.prefill(&toks).expect("prefill");
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = Instant::now();
        for _ in 0..8 {
            f();
        }
        t.elapsed().as_secs_f64() * 1e3 / 8.0
    };
    let step = time(&mut || {
        eng.mark().expect("mark");
        eng.forward(1234).expect("forward");
        eng.rollback().expect("rollback");
    });
    eprintln!("one token: {step:.1} ms");
    for n in [2usize, 3, 4, 5, 6, 8] {
        let w: Vec<u32> = (0..n as u32).map(|i| 2000 + i).collect();
        let ms = time(&mut || {
            eng.mark().expect("mark");
            eng.window(&w).expect("window");
            eng.rollback().expect("rollback");
        });
        eprintln!("window of {n}: {ms:.1} ms = {:.2} steps", ms / step);
    }
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn an_f16_cache_follows_the_f32_cache() {
    let Some(set) = open() else { return };
    let prompt: Vec<u32> = (0..40).map(|i| 700 + 37 * i).collect();
    let mut a = VkBonsai::load_with(&set, 256, false).expect("f32 load");
    let want = a.prefill(&prompt).expect("f32 prefill");
    let f32_bytes = a.kv_bytes();
    drop(a);
    let mut b = VkBonsai::load_with(&set, 256, true).expect("f16 load");
    assert!(b.kv_f16());
    let got = b.prefill(&prompt).expect("f16 prefill");
    eprintln!("f16 vs f32 cache: worst relative {:e}", rel(&got, &want));
    assert_eq!(argmax(&got), argmax(&want));
    assert!(rel(&got, &want) < 3e-2);
    assert_eq!(b.kv_bytes() * 2, f32_bytes, "half the cache memory");
    // single tokens read the cache the chunk wrote
    let t1 = b.forward(argmax(&got) as u32).expect("f16 step");
    let st = b.state().expect("state");
    assert_eq!(st.pos as usize, prompt.len() + 1);
    assert_eq!(t1.len(), want.len());
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn a_rewind_to_a_window_row_equals_running_that_prefix() {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load(&set, 256).expect("vulkan load");
    let base: Vec<u32> = (0..12).map(|i| 900 + 31 * i).collect();
    let win = [4521u32, 760, 6511, 314, 9338];
    let next = 369u32;
    for kept in 1..win.len() {
        eng.reset().expect("reset");
        eng.prefill(&base).expect("prefill");
        eng.mark().expect("mark");
        eng.window(&win).expect("window");
        assert!(eng.rewind_rows(kept).expect("rewind"), "kept {kept}");
        assert_eq!(eng.positions(), base.len() + kept);
        let got = eng.forward(next).expect("after rewind");
        eng.reset().expect("reset");
        eng.prefill(&base).expect("prefill");
        eng.prefill(&win[..kept]).expect("kept rows");
        let want = eng.forward(next).expect("plain");
        eprintln!("kept {kept}: worst relative {:e}", rel(&got, &want));
        assert_eq!(argmax(&got), argmax(&want));
        assert!(rel(&got, &want) < 1e-5, "kept {kept}");
    }
    // a longer window than the saved rows, and a chunk that is not a window, replay instead
    eng.reset().expect("reset");
    eng.prefill(&base).expect("prefill");
    eng.mark().expect("mark");
    eng.window(&[1, 2, 3, 4, 5, 6]).expect("window");
    assert!(!eng.rewind_rows(2).expect("rewind"));
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_window_profile() {
    let Some(set) = open() else { return };
    // STRATA_PROFILE_DEPTH: the context the rows are profiled at (default 64)
    let depth: usize = std::env::var("STRATA_PROFILE_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    // STRATA_PROFILE_KV: f32 | f16 (default) | int8 | q4 | k8v4
    let kind = match std::env::var("STRATA_PROFILE_KV").as_deref() {
        Ok("f32") => strata_vulkan::KvKind::F32,
        Ok("int8") => strata_vulkan::KvKind::Int8,
        Ok("q4") => strata_vulkan::KvKind::Q4,
        Ok("k8v4") => strata_vulkan::KvKind::K8V4,
        _ => strata_vulkan::KvKind::F16,
    };
    // STRATA_PROFILE_ROWS: the chunk lengths profiled, comma separated (default 1,4)
    let rows: Vec<usize> = std::env::var("STRATA_PROFILE_ROWS")
        .unwrap_or_else(|_| "1,4".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let widest = rows.iter().copied().max().unwrap_or(4);
    let mut eng = VkBonsai::load_kv(&set, depth + widest + 512, kind).expect("vulkan load");
    let toks: Vec<u32> = (0..depth as u32)
        .map(|i| 1000 + (i * 7919) % 50000)
        .collect();
    eng.prefill(&toks).expect("prefill");
    for n in rows {
        let w: Vec<u32> = (0..n as u32).map(|i| 2000 + i).collect();
        for _ in 0..2 {
            eng.mark().expect("mark");
            let p = eng.profile_chunk(&w).expect("profile");
            eng.rollback().expect("rollback");
            if n == 1 || true {
                let total: f64 = p.iter().map(|x| x.2).sum();
                eprintln!("--- {n} row(s): {:.2} ms in dispatches", total / 1e6);
                for (name, count, ns) in p.iter().take(14) {
                    eprintln!("{name:34} x{count:4} {:8.1} us", ns / 1e3);
                }
            }
        }
    }
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_reset_time() {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load(&set, 1024).expect("vulkan load");
    eng.reset().expect("reset");
    let t = Instant::now();
    for _ in 0..5 {
        eng.reset().expect("reset");
    }
    eprintln!("reset: {:.1} ms", t.elapsed().as_secs_f64() * 200.0);
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_state_readback_time() {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load(&set, 1024).expect("vulkan load");
    let toks: Vec<u32> = (0..62u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    eng.prefill(&toks).expect("prefill");
    eng.state().expect("warm");
    let t = Instant::now();
    let st = eng.state().expect("state");
    eprintln!(
        "state: {:.1} ms (pos {})",
        t.elapsed().as_secs_f64() * 1e3,
        st.pos
    );
    // one id per cached position (the decode steps above added some)
    let ids: Vec<u32> = (0..eng.positions() as u32).collect();
    let t = Instant::now();
    let b = eng.slot_bytes(&ids, &vec![0.0; eng.vocab()]).expect("slot");
    eprintln!(
        "slot_bytes: {:.1} ms, {} MB",
        t.elapsed().as_secs_f64() * 1e3,
        b.len() >> 20
    );
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn a_long_session_reads_back_through_a_bounded_staging_buffer() {
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load(&set, 4096).expect("vulkan load");
    let toks: Vec<u32> = (0..3000u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    eng.prefill(&toks).expect("prefill");
    let st = eng.state().expect("state");
    assert_eq!(st.pos as usize, toks.len());
    // restore into a fresh sequence and continue: the next logits equal those of the original
    let want = eng.forward(777).expect("next");
    eng.reset().expect("reset");
    eng.install_state(&st).expect("install");
    let got = eng.forward(777).expect("next after restore");
    assert_eq!(argmax(&got), argmax(&want));
    assert!(rel(&got, &want) < 1e-5, "{}", rel(&got, &want));
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_deep_prefill_rate() {
    let Some(set) = open() else { return };
    let n: usize = std::env::var("STRATA_PROFILE_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(21000);
    // STRATA_PROFILE_KV: f32 | f16 (default) | int8 | q4 | k8v4
    let kind = match std::env::var("STRATA_PROFILE_KV").as_deref() {
        Ok("f32") => strata_vulkan::KvKind::F32,
        Ok("int8") => strata_vulkan::KvKind::Int8,
        Ok("q4") => strata_vulkan::KvKind::Q4,
        Ok("k8v4") => strata_vulkan::KvKind::K8V4,
        _ => strata_vulkan::KvKind::F16,
    };
    let mut eng = VkBonsai::load_kv(&set, n + 64, kind).expect("vulkan load");
    if std::env::var("STRATA_PROFILE_MTP").is_ok() {
        eng.arm_mtp(&set, 3).expect("arm");
    }
    let toks: Vec<u32> = (0..n as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut done = 0;
    let t0 = Instant::now();
    for piece in toks.chunks(n.div_ceil(5)) {
        let t = Instant::now();
        eng.prefill(piece).expect("prefill");
        done += piece.len();
        eprintln!(
            "to depth {done}: {:.0} tok/s for this piece",
            piece.len() as f64 / t.elapsed().as_secs_f64()
        );
    }
    eprintln!(
        "{n} tokens: {:.1} s = {:.0} tok/s",
        t0.elapsed().as_secs_f64(),
        n as f64 / t0.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let mut next = 1234u32;
    for _ in 0..32 {
        next = argmax(&eng.forward(next).expect("forward")) as u32;
    }
    eprintln!(
        "decode at depth {n}: {:.1} tok/s",
        32.0 / t.elapsed().as_secs_f64()
    );
    // the session read-back is f32 on the host (about 32 GB for the K and V of a 250k context, and the slot encode holds a second copy): skipped
    // above 150k tokens or with STRATA_PROFILE_NOSTATE (a 250k run once exhausted the host's memory here)
    if n > 150_000 || std::env::var("STRATA_PROFILE_NOSTATE").is_ok() {
        eprintln!("state() and slot_bytes skipped at depth {n} (host memory)");
        return;
    }
    let t = Instant::now();
    let st = eng.state().expect("state");
    eprintln!(
        "state() at depth {}: {:.2} s",
        st.pos,
        t.elapsed().as_secs_f64()
    );
    drop(st);
    // one id per cached position (the decode steps above added some)
    let ids: Vec<u32> = (0..eng.positions() as u32).collect();
    let t = Instant::now();
    let b = eng.slot_bytes(&ids, &vec![0.0; eng.vocab()]).expect("slot");
    eprintln!(
        "slot_bytes at depth: {:.2} s, {} MB",
        t.elapsed().as_secs_f64(),
        b.len() >> 20
    );
    // the restore of a saved session (a follow-up request that reuses it)
    let t = Instant::now();
    eng.load_slot(&b).expect("load_slot");
    eprintln!("load_slot at depth: {:.2} s", t.elapsed().as_secs_f64());
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn an_int8_cache_follows_the_f32_cache() {
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    // a prompt long enough for a chunk, a split attention (2,048+ cells) and a window
    let n: u32 = std::env::var("STRATA_I8_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2600);
    let prompt: Vec<u32> = (0..n).map(|i| 700 + (i * 37) % 9000).collect();
    let mut a = VkBonsai::load_kv(&set, 3000, KvKind::F32).expect("f32 load");
    let want = a.prefill(&prompt).expect("f32 prefill");
    let f32_bytes = a.kv_bytes();
    let want_next = a.forward(argmax(&want) as u32).expect("f32 step");
    drop(a);
    let mut b = VkBonsai::load_kv(&set, 3000, KvKind::Int8).expect("int8 load");
    assert_eq!(b.kv_kind(), KvKind::Int8);
    let got = b.prefill(&prompt).expect("int8 prefill");
    eprintln!("int8 vs f32 cache: worst relative {:e}", rel(&got, &want));
    assert_eq!(argmax(&got), argmax(&want));
    assert!(rel(&got, &want) < 5e-2, "{}", rel(&got, &want));
    let bytes = b.kv_bytes();
    eprintln!("kv bytes: f32 {f32_bytes}, int8 {bytes}");
    assert!(bytes * 3 < f32_bytes, "int8 is about a quarter of f32");
    let got_next = b.forward(argmax(&got) as u32).expect("int8 step");
    eprintln!("next step: worst relative {:e}", rel(&got_next, &want_next));
    assert!(rel(&got_next, &want_next) < 5e-2);
    // the state moves out and back in: the next logits equal the original's
    let st = b.state().expect("state");
    assert_eq!(st.pos as usize, prompt.len() + 1);
    let again = b.forward(777).expect("after");
    b.reset().expect("reset");
    b.install_state(&st).expect("install");
    let restored = b.forward(777).expect("after restore");
    eprintln!(
        "state round trip: worst relative {:e}",
        rel(&restored, &again)
    );
    assert_eq!(argmax(&restored), argmax(&again));
    assert!(rel(&restored, &again) < 1e-2);
}

#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_mtp_head_works_on_an_int8_cache() {
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load_kv(&set, 512, KvKind::Int8).expect("vulkan load");
    eng.arm_mtp(&set, 3).expect("arm");
    let text = "the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog. the quick brown";
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    let prompt = tok.encode(text, false).expect("encode");
    let mut logits = eng.prefill(&prompt).expect("prefill");
    let (mut proposed, mut accepted) = (0usize, 0usize);
    for _ in 0..24 {
        let next = argmax(&logits) as u32;
        let drafts = eng.mtp_propose(next, 3).expect("propose");
        let mut want = Vec::new();
        eng.mark().expect("mark");
        let mut l = eng.forward(next).expect("forward");
        for _ in 0..drafts.len() {
            let t = argmax(&l) as u32;
            want.push(t);
            l = eng.forward(t).expect("forward");
        }
        proposed += drafts.len();
        let ok = drafts.iter().zip(&want).take_while(|(a, b)| a == b).count();
        accepted += ok;
        eng.rollback().expect("rollback");
        logits = eng.forward(next).expect("forward");
        for &t in &want[..ok] {
            logits = eng.forward(t).expect("forward");
        }
    }
    eprintln!("MTP drafts on int8: {accepted} of {proposed} accepted");
    assert!(proposed > 0 && accepted * 2 >= proposed);
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run (the CPU engine decodes at a few tok/s)"]
fn the_int8_cache_tracks_the_cpu_engines_int8_cache() {
    use strata_engine::attention::KvFormat;
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let n: u32 = std::env::var("STRATA_I8_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let prompt: Vec<u32> = (0..n).map(|i| 700 + (i * 37) % 9000).collect();
    let (mut s32, mut s8) = (cpu.new_state(), cpu.new_state_with(KvFormat::Int8));
    let (mut l32, mut l8) = (Vec::new(), Vec::new());
    for &t in &prompt {
        l32 = cpu.forward(&mut s32, t, None).expect("cpu f32");
        l8 = cpu.forward(&mut s8, t, None).expect("cpu int8");
    }
    let mut eng = VkBonsai::load_kv(&set, 512, KvKind::Int8).expect("vulkan load");
    let got = eng.prefill(&prompt).expect("prefill");
    eprintln!("cpu int8 vs cpu f32:        {:e}", rel(&l8, &l32));
    eprintln!("vulkan int8 vs cpu int8:    {:e}", rel(&got, &l8));
    eprintln!("vulkan int8 vs cpu f32:     {:e}", rel(&got, &l32));
    assert_eq!(argmax(&got), argmax(&l8));
    assert!(rel(&got, &l8) < 2.5e-2, "vulkan int8 vs cpu int8");
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn a_q4_cache_follows_the_f32_cache() {
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    // a prompt long enough for a chunk, a split attention (2,048+ cells) and a window
    let n: u32 = std::env::var("STRATA_Q4_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2600);
    let prompt: Vec<u32> = (0..n).map(|i| 700 + (i * 37) % 9000).collect();
    let mut a = VkBonsai::load_kv(&set, 3000, KvKind::F32).expect("f32 load");
    let want = a.prefill(&prompt).expect("f32 prefill");
    let f32_bytes = a.kv_bytes();
    let want_next = a.forward(argmax(&want) as u32).expect("f32 step");
    drop(a);
    let mut b = VkBonsai::load_kv(&set, 3000, KvKind::Q4).expect("q4 load");
    assert_eq!(b.kv_kind(), KvKind::Q4);
    let got = b.prefill(&prompt).expect("q4 prefill");
    eprintln!("q4 vs f32 cache: worst relative {:e}", rel(&got, &want));
    assert_eq!(argmax(&got), argmax(&want));
    assert!(rel(&got, &want) < 2e-1, "{}", rel(&got, &want));
    let bytes = b.kv_bytes();
    eprintln!("kv bytes: f32 {f32_bytes}, q4 {bytes}");
    assert!(bytes * 6 < f32_bytes, "q4 is about an eighth of f32");
    let got_next = b.forward(argmax(&got) as u32).expect("q4 step");
    eprintln!("next step: worst relative {:e}", rel(&got_next, &want_next));
    assert!(rel(&got_next, &want_next) < 2e-1);
    // the state moves out and back in: the next logits equal the original's
    let st = b.state().expect("state");
    assert_eq!(st.pos as usize, prompt.len() + 1);
    let again = b.forward(777).expect("after");
    b.reset().expect("reset");
    b.install_state(&st).expect("install");
    let restored = b.forward(777).expect("after restore");
    eprintln!(
        "state round trip: worst relative {:e}",
        rel(&restored, &again)
    );
    assert_eq!(argmax(&restored), argmax(&again));
    assert!(rel(&restored, &again) < 1e-2);
}

#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_mtp_head_works_on_a_q4_cache() {
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load_kv(&set, 512, KvKind::Q4).expect("vulkan load");
    eng.arm_mtp(&set, 3).expect("arm");
    let text = "the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog. the quick brown";
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    let prompt = tok.encode(text, false).expect("encode");
    let mut logits = eng.prefill(&prompt).expect("prefill");
    let (mut proposed, mut accepted) = (0usize, 0usize);
    for _ in 0..24 {
        let next = argmax(&logits) as u32;
        let drafts = eng.mtp_propose(next, 3).expect("propose");
        let mut want = Vec::new();
        eng.mark().expect("mark");
        let mut l = eng.forward(next).expect("forward");
        for _ in 0..drafts.len() {
            let t = argmax(&l) as u32;
            want.push(t);
            l = eng.forward(t).expect("forward");
        }
        proposed += drafts.len();
        let ok = drafts.iter().zip(&want).take_while(|(a, b)| a == b).count();
        accepted += ok;
        eng.rollback().expect("rollback");
        logits = eng.forward(next).expect("forward");
        for &t in &want[..ok] {
            logits = eng.forward(t).expect("forward");
        }
    }
    eprintln!("MTP drafts on q4: {accepted} of {proposed} accepted");
    assert!(proposed > 0 && accepted * 3 >= proposed);
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run (the CPU engine decodes at a few tok/s)"]
fn the_q4_cache_tracks_the_cpu_engines_q4_cache() {
    use strata_engine::attention::KvFormat;
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let n: u32 = std::env::var("STRATA_Q4_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let prompt: Vec<u32> = (0..n).map(|i| 700 + (i * 37) % 9000).collect();
    let (mut s32, mut s8) = (cpu.new_state(), cpu.new_state_with(KvFormat::Q4));
    let (mut l32, mut l8) = (Vec::new(), Vec::new());
    for &t in &prompt {
        l32 = cpu.forward(&mut s32, t, None).expect("cpu f32");
        l8 = cpu.forward(&mut s8, t, None).expect("cpu q4");
    }
    let mut eng = VkBonsai::load_kv(&set, 512, KvKind::Q4).expect("vulkan load");
    let got = eng.prefill(&prompt).expect("prefill");
    eprintln!("cpu q4 vs cpu f32:        {:e}", rel(&l8, &l32));
    eprintln!("vulkan q4 vs cpu q4:    {:e}", rel(&got, &l8));
    eprintln!("vulkan q4 vs cpu f32:     {:e}", rel(&got, &l32));
    assert_eq!(argmax(&got), argmax(&l8));
    assert!(rel(&got, &l8) < 1e-1, "vulkan q4 vs cpu q4");
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn a_k8v4_cache_follows_the_f32_cache() {
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    // a prompt long enough for a chunk, a split attention (2,048+ cells) and a window
    let n: u32 = std::env::var("STRATA_K8V4_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2600);
    let prompt: Vec<u32> = (0..n).map(|i| 700 + (i * 37) % 9000).collect();
    let mut a = VkBonsai::load_kv(&set, 3000, KvKind::F32).expect("f32 load");
    let want = a.prefill(&prompt).expect("f32 prefill");
    let f32_bytes = a.kv_bytes();
    let want_next = a.forward(argmax(&want) as u32).expect("f32 step");
    drop(a);
    let mut b = VkBonsai::load_kv(&set, 3000, KvKind::K8V4).expect("k8v4 load");
    assert_eq!(b.kv_kind(), KvKind::K8V4);
    let got = b.prefill(&prompt).expect("k8v4 prefill");
    eprintln!("k8v4 vs f32 cache: worst relative {:e}", rel(&got, &want));
    assert_eq!(argmax(&got), argmax(&want));
    assert!(rel(&got, &want) < 2e-1, "{}", rel(&got, &want));
    let bytes = b.kv_bytes();
    eprintln!("kv bytes: f32 {f32_bytes}, k8v4 {bytes}");
    assert!(bytes * 5 < f32_bytes, "k8v4 is about a fifth of f32");
    let got_next = b.forward(argmax(&got) as u32).expect("k8v4 step");
    eprintln!("next step: worst relative {:e}", rel(&got_next, &want_next));
    assert!(rel(&got_next, &want_next) < 2e-1);
    // the state moves out and back in: the next logits equal the original's
    let st = b.state().expect("state");
    assert_eq!(st.pos as usize, prompt.len() + 1);
    let again = b.forward(777).expect("after");
    b.reset().expect("reset");
    b.install_state(&st).expect("install");
    let restored = b.forward(777).expect("after restore");
    eprintln!(
        "state round trip: worst relative {:e}",
        rel(&restored, &again)
    );
    assert_eq!(argmax(&restored), argmax(&again));
    // the state is dequantised and re-quantised: a value may land one 4-bit step away
    assert!(rel(&restored, &again) < 2e-2);
}

#[test]
#[ignore = "real Bonsai file with an MTP head + a Vulkan device; hand-run"]
fn the_mtp_head_works_on_a_k8v4_cache() {
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    let mut eng = VkBonsai::load_kv(&set, 512, KvKind::K8V4).expect("vulkan load");
    eng.arm_mtp(&set, 3).expect("arm");
    let text = "the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog. the quick brown";
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    let prompt = tok.encode(text, false).expect("encode");
    let mut logits = eng.prefill(&prompt).expect("prefill");
    let (mut proposed, mut accepted) = (0usize, 0usize);
    for _ in 0..24 {
        let next = argmax(&logits) as u32;
        let drafts = eng.mtp_propose(next, 3).expect("propose");
        let mut want = Vec::new();
        eng.mark().expect("mark");
        let mut l = eng.forward(next).expect("forward");
        for _ in 0..drafts.len() {
            let t = argmax(&l) as u32;
            want.push(t);
            l = eng.forward(t).expect("forward");
        }
        proposed += drafts.len();
        let ok = drafts.iter().zip(&want).take_while(|(a, b)| a == b).count();
        accepted += ok;
        eng.rollback().expect("rollback");
        logits = eng.forward(next).expect("forward");
        for &t in &want[..ok] {
            logits = eng.forward(t).expect("forward");
        }
    }
    eprintln!("MTP drafts on k8v4: {accepted} of {proposed} accepted");
    assert!(proposed > 0 && accepted * 3 >= proposed);
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run (the CPU engine decodes at a few tok/s)"]
fn the_k8v4_cache_tracks_the_cpu_engines_k8v4_cache() {
    use strata_engine::attention::KvFormat;
    use strata_vulkan::KvKind;
    let Some(set) = open() else { return };
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let n: u32 = std::env::var("STRATA_K8V4_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let prompt: Vec<u32> = (0..n).map(|i| 700 + (i * 37) % 9000).collect();
    let (mut s32, mut s8) = (cpu.new_state(), cpu.new_state_with(KvFormat::K8V4));
    let (mut l32, mut l8) = (Vec::new(), Vec::new());
    for &t in &prompt {
        l32 = cpu.forward(&mut s32, t, None).expect("cpu f32");
        l8 = cpu.forward(&mut s8, t, None).expect("cpu k8v4");
    }
    let mut eng = VkBonsai::load_kv(&set, 512, KvKind::K8V4).expect("vulkan load");
    let got = eng.prefill(&prompt).expect("prefill");
    eprintln!("cpu k8v4 vs cpu f32:        {:e}", rel(&l8, &l32));
    eprintln!("vulkan k8v4 vs cpu k8v4:    {:e}", rel(&got, &l8));
    eprintln!("vulkan k8v4 vs cpu f32:     {:e}", rel(&got, &l32));
    assert_eq!(argmax(&got), argmax(&l8));
    assert!(rel(&got, &l8) < 1e-1, "vulkan k8v4 vs cpu k8v4");
}
