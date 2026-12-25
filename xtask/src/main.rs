//! Repository automation. `cargo run -p xtask -- spec-coverage` maps spec requirement ids to tests.
#![allow(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

mod routecurve;

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("spec-coverage") => spec_coverage(),
        Some("hip-layout") => hip_layout(),
        Some("trace-counts") => trace_counts(&std::env::args().skip(2).collect::<Vec<_>>()),
        Some("route-curve") => route_curve(&std::env::args().skip(2).collect::<Vec<_>>()),
        _ => {
            eprintln!(
                "usage: xtask spec-coverage|hip-layout|trace-counts <trace dir or files...> <out.counts>|route-curve <trace dir or files...> [--sizes N,N] [--every N] [--decay F] [--expert-mib F] [--prompt-lens N,N]"
            );
            ExitCode::from(2)
        }
    }
}

/// Finds `Sxx[a]-Rnnn` ids (e.g. `S04-R010`, `S12a-R003`) at `pos`.
fn id_at(s: &[u8], pos: usize) -> Option<String> {
    let rest = s.get(pos..)?;
    if rest.first() != Some(&b'S') || !rest.get(1..3)?.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut i = 3;
    if rest.get(i).is_some_and(u8::is_ascii_lowercase) {
        i += 1;
    }
    if rest.get(i..i + 2)? != b"-R" || !rest.get(i + 2..i + 5)?.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(String::from_utf8_lossy(&rest[..i + 5]).into_owned())
}

fn all_ids(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    (0..b.len()).filter_map(|i| id_at(b, i)).collect()
}

fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            walk(&p, ext, out);
        } else if p.extension().is_some_and(|x| x == ext) {
            out.push(p);
        }
    }
}

/// Compiles and runs the host-only C++ check of the HIP block-layout header. The HIP kernels are compiled by hipcc
/// in the device CI pass; this check needs only a host C++ compiler, and skips cleanly when none is installed.
fn hip_layout() -> ExitCode {
    use std::process::Command;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let hip = root.join("crates/strata-hip/hip");
    let out = root.join("target/hip-block-layout-test");
    let compile = Command::new("c++")
        .args(["-std=c++17", "-I"])
        .arg(&hip)
        .arg("-I")
        .arg(hip.join("ggml"))
        .arg("-I")
        .arg(hip.join("include"))
        .arg(hip.join("block_layout_test.cpp"))
        .arg("-o")
        .arg(&out)
        .status();
    match compile {
        Ok(s) if s.success() => {}
        Ok(s) => {
            eprintln!("error: the HIP block-layout host check did not compile ({s})");
            return ExitCode::FAILURE;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("hip-layout: no host c++ compiler; skipped");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("error: cannot run c++: {e}");
            return ExitCode::FAILURE;
        }
    }
    match Command::new(&out).status() {
        Ok(s) if s.success() => {
            println!("hip-layout: the block structs match the header");
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("error: the HIP block-layout host check failed: {other:?}");
            ExitCode::FAILURE
        }
    }
}

fn spec_coverage() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut defined = BTreeSet::new();
    let mut specs = Vec::new();
    walk(&root.join("ai-docs/specs"), "md", &mut specs);
    for f in &specs {
        let text = fs::read_to_string(f).unwrap_or_default();
        // a requirement is *defined* where it appears in bold: `**S01-R001`
        for line in text.lines() {
            let mut rest = line;
            while let Some(i) = rest.find("**S") {
                if let Some(id) = id_at(rest.as_bytes(), i + 2) {
                    defined.insert(id);
                }
                rest = &rest[i + 3..];
            }
        }
    }
    let mut covered: BTreeMap<String, usize> = BTreeMap::new();
    let mut unknown = BTreeSet::new();
    let mut srcs = Vec::new();
    walk(&root.join("crates"), "rs", &mut srcs);
    walk(&root.join("xtask"), "rs", &mut srcs);
    for f in &srcs {
        let text = fs::read_to_string(f).unwrap_or_default();
        for line in text.lines().filter(|l| l.contains("covers ")) {
            for id in all_ids(line) {
                if defined.contains(&id) {
                    *covered.entry(id).or_default() += 1;
                } else {
                    unknown.insert(format!("{id} in {}", f.display()));
                }
            }
        }
    }
    println!(
        "requirements defined: {}, with tests: {}",
        defined.len(),
        covered.len()
    );
    let mut per_spec: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for id in &defined {
        let e = per_spec
            .entry(&id[..id.find('-').unwrap_or(3)])
            .or_default();
        e.0 += 1;
        e.1 += usize::from(covered.contains_key(id));
    }
    for (spec, (total, with)) in per_spec {
        println!("  {spec}: {with}/{total}");
    }
    if unknown.is_empty() {
        ExitCode::SUCCESS
    } else {
        for u in unknown {
            eprintln!("error: test covers unknown requirement {u}");
        }
        ExitCode::FAILURE
    }
}

/// `route-curve` (S27-R004): the hit rate of an N-expert cache over router traces, for five placements.
fn route_curve(args: &[String]) -> ExitCode {
    let mut inputs = Vec::new();
    let mut prompt_lens: Option<Vec<usize>> = None;
    let mut sizes: Vec<usize> = vec![500, 1000, 1500, 2000, 2500, 3000, 4000, 6000, 8000];
    let (mut every, mut decay, mut expert_mib) = (32usize, 0.5f64, 3_342_336.0 / 1_048_576.0);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |what: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("route-curve: {what} needs a value"))
        };
        let r: Result<(), String> = match a.as_str() {
            "--sizes" => val("--sizes").and_then(|v| {
                sizes = v
                    .split(',')
                    .map(|x| {
                        x.trim()
                            .parse::<usize>()
                            .map_err(|e| format!("--sizes: {e}"))
                    })
                    .collect::<Result<_, _>>()?;
                Ok(())
            }),
            "--prompt-lens" => val("--prompt-lens").and_then(|v| {
                let lens: Result<Vec<usize>, _> = v.split(',').map(|x| x.trim().parse()).collect();
                prompt_lens = Some(lens.map_err(|e| format!("--prompt-lens: {e}"))?);
                Ok(())
            }),
            "--every" => val("--every").and_then(|v| {
                every = v.parse().map_err(|e| format!("--every: {e}"))?;
                Ok(())
            }),
            "--decay" => val("--decay").and_then(|v| {
                decay = v.parse().map_err(|e| format!("--decay: {e}"))?;
                Ok(())
            }),
            "--expert-mib" => val("--expert-mib").and_then(|v| {
                expert_mib = v.parse().map_err(|e| format!("--expert-mib: {e}"))?;
                Ok(())
            }),
            other => {
                inputs.push(other.to_owned());
                Ok(())
            }
        };
        if let Err(e) = r {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    }
    if inputs.is_empty() || sizes.is_empty() {
        eprintln!(
            "usage: xtask route-curve <trace dir or files...> [--sizes N,N] [--every N] [--decay F] [--expert-mib F] [--prompt-lens N,N]"
        );
        return ExitCode::from(2);
    }
    match routecurve::expand(&inputs).and_then(|f| routecurve::load(&f, prompt_lens.as_deref())) {
        Ok(c) => {
            print!(
                "{}",
                routecurve::report(&c, &sizes, every, decay, expert_mib)
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("route-curve: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Sums the routed experts of router traces (ADR 0044, `STRATA_ROUTE_TRACE`) into a learned route-counts file, the
/// `<device.expert_profile_save>.counts` a HIP server seeds its placement from: a service starts from the traffic it
/// already served instead of relearning it.
fn trace_counts(args: &[String]) -> ExitCode {
    let Some((out, inputs)) = args.split_last().filter(|(_, i)| !i.is_empty()) else {
        eprintln!("usage: xtask trace-counts <trace dir or files...> <out.counts>");
        return ExitCode::from(2);
    };
    let mut files = Vec::new();
    for i in inputs {
        let p = Path::new(i);
        if p.is_dir() {
            match fs::read_dir(p) {
                Ok(rd) => files.extend(rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|f| {
                    f.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("route-") && n.ends_with(".bin"))
                })),
                Err(e) => {
                    eprintln!("trace-counts: {}: {e}", p.display());
                    return ExitCode::FAILURE;
                }
            }
        } else {
            files.push(p.to_path_buf());
        }
    }
    files.sort();
    match sum_traces(&files) {
        Ok((n_layer, n_expert, counts, rows)) => {
            let bytes = strata_engine::expert_plan::counts_to_bytes(n_layer, n_expert, &counts);
            if let Err(e) = strata_engine::expert_plan::write_atomic(Path::new(out), &bytes) {
                eprintln!("trace-counts: {out}: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "trace-counts: {} files, {rows} layer rows, {n_layer} x {n_expert} experts -> {out}",
                files.len()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("trace-counts: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `(n_layer, n_expert, counts, layer rows)` over `files`; every file must have the same dimensions. A file with only a
/// header counts nothing.
fn sum_traces(files: &[PathBuf]) -> Result<(u32, u32, Vec<u64>, u64), String> {
    let mut dims: Option<(u16, u16)> = None;
    let mut counts = Vec::new();
    let mut rows = 0u64;
    for f in files {
        let t = strata_engine::routetrace::read(f)?;
        let d = (t.n_layer, t.n_expert);
        match dims {
            None => {
                dims = Some(d);
                counts = vec![0u64; usize::from(d.0) * usize::from(d.1)];
            }
            Some(have) if have != d => {
                return Err(format!(
                    "{}: {} x {} experts, the others {} x {}",
                    f.display(),
                    d.0,
                    d.1,
                    have.0,
                    have.1
                ));
            }
            Some(_) => {}
        }
        for r in &t.recs {
            if let strata_engine::routetrace::Rec::Layer { layer, ids, .. } = r {
                rows += 1;
                for &e in ids {
                    if *layer as u16 >= d.0 || e >= d.1 {
                        return Err(format!(
                            "{}: layer {layer} expert {e} outside the model",
                            f.display()
                        ));
                    }
                    counts[usize::from(*layer) * usize::from(d.1) + usize::from(e)] += 1;
                }
            }
        }
    }
    let (l, e) = dims.ok_or("no trace files")?;
    Ok((u32::from(l), u32::from(e), counts, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_counts_sum_the_routed_experts_and_refuse_mixed_models() {
        let dir = std::env::temp_dir().join(format!("xtask-trace-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        {
            let mut w =
                strata_engine::routetrace::TraceWriter::open(&dir, 2, 2, 4, 1 << 20).expect("open");
            w.begin_rows(0, &[7, 8]);
            w.layer_rows(0, 0, &[1, 2, 1, 3], &[0.5; 4]);
            w.layer_rows(1, 0, &[0, 3, 0, 3], &[0.5; 4]);
            w.flush();
        }
        let files: Vec<PathBuf> = fs::read_dir(&dir)
            .expect("dir")
            .map(|e| e.expect("entry").path())
            .collect();
        let (l, e, counts, rows) = sum_traces(&files).expect("sum");
        assert_eq!((l, e, rows), (2, 4, 4));
        assert_eq!(counts, vec![0, 2, 1, 1, 2, 0, 0, 2]);
        let other = dir.join("other");
        {
            let mut w = strata_engine::routetrace::TraceWriter::open(&other, 3, 2, 4, 1 << 20)
                .expect("open");
            w.begin_rows(0, &[1]);
            w.layer_rows(0, 0, &[0, 1], &[0.5; 2]);
            w.flush();
        }
        let mut mixed = files.clone();
        mixed.extend(
            fs::read_dir(&other)
                .expect("dir")
                .map(|e| e.expect("entry").path()),
        );
        assert!(
            sum_traces(&mixed)
                .expect_err("mixed")
                .contains("x 4 experts")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // covers S27-R003: a trace of the shape `nemochonk` writes, 40 layers of 512 experts
    #[test]
    fn trace_counts_writes_a_counts_file_from_a_trace_of_40_by_512() {
        let dir = std::env::temp_dir().join(format!("xtask-trace-40-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut want = vec![0u64; 40 * 512];
        {
            let mut w = strata_engine::routetrace::TraceWriter::open(&dir, 40, 2, 512, 1 << 20)
                .expect("open");
            w.begin_rows(0, &[7, 8, 9]);
            for layer in 0..40 {
                // the last expert for every token, another one for each
                let ids = [511, layer as i32, 511, 100, 511, 100];
                w.layer_rows(layer, 0, &ids, &[0.5; 6]);
                for e in ids {
                    want[layer * 512 + e as usize] += 1;
                }
            }
            w.flush();
        }
        let out = dir.join("OUT.counts");
        let args = [&dir, &out].map(|p| p.display().to_string());
        assert_eq!(trace_counts(&args), ExitCode::SUCCESS);
        let bytes = fs::read(&out).expect("the counts file");
        let read = strata_engine::expert_plan::counts_from_bytes(&bytes).expect("a counts file");
        assert_eq!(read, (40, 512, want));
        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn requirement_ids_are_found_exactly_at_their_boundaries() {
        assert_eq!(id_at(b"S01-R001", 0).as_deref(), Some("S01-R001"));
        assert_eq!(id_at(b"S12a-R003", 0).as_deref(), Some("S12a-R003"));
        assert_eq!(id_at(b"xx S04-R010 yy", 3).as_deref(), Some("S04-R010"));
        // not an id: too short, a missing separator, a non-digit, an unknown suffix
        assert_eq!(id_at(b"S01-R00", 0), None);
        assert_eq!(id_at(b"S01X-R001", 0), None);
        assert_eq!(id_at(b"S0a-R001", 0), None);
        assert_eq!(id_at(b"X01-R001", 0), None);
        assert_eq!(id_at(b"S01-R00a", 0), None);
        assert_eq!(id_at(b"S01-R001", 1), None);
        assert_eq!(id_at(b"", 0), None);
    }

    #[test]
    fn every_id_in_a_line_is_collected_in_order() {
        assert_eq!(
            all_ids("the ids S04-R010 and S04-R011, see S12a-R003"),
            ["S04-R010", "S04-R011", "S12a-R003"]
        );
        assert!(all_ids("no ids here S01R001").is_empty());
    }

    #[test]
    fn the_walk_skips_target_directories_and_keeps_the_requested_extension() {
        let dir = std::env::temp_dir().join(format!("xtask-walk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("a/target")).expect("mkdir");
        fs::create_dir_all(dir.join("a/b")).expect("mkdir");
        fs::write(dir.join("a/one.md"), "x").expect("write");
        fs::write(dir.join("a/target/two.md"), "x").expect("write");
        fs::write(dir.join("a/b/three.md"), "x").expect("write");
        fs::write(dir.join("a/b/four.rs"), "x").expect("write");
        let mut found = Vec::new();
        walk(&dir, "md", &mut found);
        found.sort();
        let names: Vec<String> = found
            .iter()
            .map(|p| p.strip_prefix(&dir).unwrap().display().to_string())
            .collect();
        assert_eq!(names, ["a/b/three.md", "a/one.md"]);
        // a missing directory is not an error (it yields nothing)
        let mut none = Vec::new();
        walk(&dir.join("missing"), "md", &mut none);
        assert!(none.is_empty());
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
