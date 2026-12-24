//! CPU placement for the worker threads (`--cpu-set`, config `model.cpu_set`; spec S13-R010, S14-R024).
//!
//! Decode is memory-bound, and on chips whose L3 is split per core complex (AMD CCDs) one complex's cores can beat all
//! of them (ADR 0022 addendum). A cache domain is a set of logical CPUs that share one L3. Two named sets exist:
//! `ccd` is one thread per core of the first domain, `ccd-smt` is every logical CPU of the first domain, `none` is no pinning. With no setting at all the default is `ccd` (one thread per physical core) when the machine has several cache domains, unless `--threads` asks for more threads than the domain has cores; a machine with one domain keeps rayon's default, one thread per logical CPU (S13-R010). The process
//! is pinned with `sched_setaffinity` before the worker pool is built, so the workers inherit the mask. The output
//! never depends on placement (S11-R010).

use std::collections::BTreeMap;

/// The two named sets.
pub const NAMES: [&str; 3] = ["ccd", "ccd-smt", "none"];

/// One cache domain: the logical CPUs that share an L3, and the lowest logical CPU of each physical core among them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Domain {
    /// Every logical CPU of the domain, ascending.
    pub cpus: Vec<usize>,
    /// One logical CPU per physical core, ascending.
    pub cores: Vec<usize>,
}

/// Parses a kernel CPU list such as `0-7,16-23`.
///
/// # Errors
/// The list is malformed.
pub fn parse_cpu_list(text: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in text.trim().split(',').filter(|p| !p.is_empty()) {
        let bad = || format!("bad cpu list {text:?}");
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) =
                    (a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?);
                if a > b || b > 4095 {
                    return Err(bad());
                }
                out.extend(a..=b);
            }
            None => out.push(part.parse().map_err(|_| bad())?),
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Groups `(l3_shared_cpu_list, thread_siblings_list)` per logical CPU into domains, ordered by lowest CPU. Entries
/// that do not parse are skipped.
#[must_use]
pub fn domains_from(entries: &[(String, String)]) -> Vec<Domain> {
    let mut by_l3: BTreeMap<Vec<usize>, Vec<Vec<usize>>> = BTreeMap::new();
    for (l3, sib) in entries {
        if let (Ok(l3), Ok(sib)) = (parse_cpu_list(l3), parse_cpu_list(sib))
            && !l3.is_empty()
            && !sib.is_empty()
        {
            let cores = by_l3.entry(l3).or_default();
            if !cores.contains(&sib) {
                cores.push(sib);
            }
        }
    }
    let mut out: Vec<Domain> = by_l3
        .into_iter()
        .map(|(cpus, mut sibs)| {
            sibs.sort();
            Domain {
                cores: sibs.iter().filter_map(|s| s.first().copied()).collect(),
                cpus,
            }
        })
        .collect();
    out.sort_by_key(|d| d.cpus.first().copied());
    out
}

/// The cache domains of this machine from sysfs, or an empty list when it does not say (non-Linux, a container).
#[must_use]
pub fn detect() -> Vec<Domain> {
    let Ok(rd) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if !name
            .strip_prefix("cpu")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        {
            continue;
        }
        let p = e.path();
        let l3 = std::fs::read_to_string(p.join("cache/index3/shared_cpu_list"));
        let sib = std::fs::read_to_string(p.join("topology/thread_siblings_list"));
        if let (Ok(l3), Ok(sib)) = (l3, sib) {
            entries.push((l3, sib));
        }
    }
    domains_from(&entries)
}

/// The logical CPUs a named set means on these domains.
///
/// # Errors
/// An unknown name, or no domain information on this machine.
pub fn resolve(name: &str, domains: &[Domain]) -> Result<Vec<usize>, String> {
    let first = domains
        .first()
        .ok_or_else(|| "--cpu-set: this machine does not report its cache domains".to_owned())?;
    match name {
        "ccd" => Ok(first.cores.clone()),
        "ccd-smt" => Ok(first.cpus.clone()),
        _ => Err(format!("--cpu-set {name:?}: use ccd, ccd-smt or none")),
    }
}

/// The tune layouts `(threads, cpu_set)`: the first cache domain with one thread per core, with several domains the
/// same domain with all its threads and no pinning with one thread per physical core, and always no pinning with
/// every logical CPU. A one-domain machine is therefore measured as `ccd` against all threads. Without domain
/// information the unpinned physical-core and all-threads layouts remain.
#[must_use]
pub fn default_layouts(
    domains: &[Domain],
    logical: usize,
    physical: Option<usize>,
) -> Vec<(usize, Option<String>)> {
    let mut v: Vec<(usize, Option<String>)> = Vec::new();
    if let Some(d) = domains.first() {
        v.push((d.cores.len(), Some("ccd".into())));
        // with one domain the all-threads set is the whole machine, which the unpinned layout below measures
        if domains.len() > 1 && d.cpus.len() != d.cores.len() {
            v.push((d.cpus.len(), Some("ccd-smt".into())));
        }
    }
    if (domains.len() > 1 || domains.is_empty())
        && let Some(p) = physical.filter(|&p| p >= 1 && p < logical)
    {
        v.push((p, None));
    }
    v.push((logical.max(1), None));
    v
}

/// The `(cpu_set, threads)` to use when a device computes part of the model and the caller chose neither: unpinned, three
/// quarters of the physical cores (S27-R015). The thread driving the device and the runtime's own helpers then have cores to
/// run on; pinned to one domain with a worker per core they wait behind the workers. Measured on one two-domain 16-core
/// machine (ADR 0058); an explicit choice is returned unchanged.
#[must_use]
pub fn offload_defaults(
    domains: &[Domain],
    spec: Option<&str>,
    threads: Option<usize>,
) -> (Option<String>, Option<usize>) {
    let cores: usize = domains.iter().map(|d| d.cores.len()).sum();
    if spec.is_none() && threads.is_none() && cores >= 4 {
        return (Some("none".to_owned()), Some(cores * 3 / 4));
    }
    (spec.map(str::to_owned), threads)
}

/// Pins the calling process (and so the threads it starts later) to `cpus`.
///
/// # Errors
/// The kernel refused the mask.
pub fn pin(cpus: &[usize]) -> Result<(), String> {
    #[allow(unsafe_code)]
    // SAFETY: `set` is a zeroed, fully owned cpu_set_t; CPU_SET only writes inside it for indices below
    // CPU_SETSIZE (checked), and sched_setaffinity(0, ..) reads exactly size_of::<cpu_set_t>() bytes of it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            if c >= libc::CPU_SETSIZE as usize {
                return Err(format!(
                    "cpu {c} is beyond the {} supported",
                    libc::CPU_SETSIZE
                ));
            }
            libc::CPU_SET(c, &mut set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(format!(
                "sched_setaffinity: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(())
}

/// Applies `--cpu-set` (a name from [`NAMES`]) before the worker pool exists, and returns the thread count to use:
/// the explicit one, else the set's size. With no setting the default is `ccd` (the first cache domain, one thread per
/// core) when the machine has several domains, skipped when `threads` asks for more than the domain's cores; a
/// single-domain machine, or one that reports no domains, keeps the caller's count (rayon's default, one thread per
/// logical CPU, S13-R010). An explicit count above an explicitly named set's size is an error.
///
/// # Errors
/// An unknown name, no topology, a count above the set, or the kernel refusing the mask.
pub fn apply(spec: Option<&str>, threads: Option<usize>) -> Result<Option<usize>, String> {
    let domains = detect();
    let (name, explicit) = match spec {
        Some("none") => return Ok(threads),
        Some(n) => (n, true),
        None if domains.len() > 1 && threads.is_none_or(|t| t <= domains[0].cores.len()) => {
            ("ccd", false)
        }
        None => return Ok(threads),
    };
    let cpus = resolve(name, &domains)?;
    if let Some(t) = threads.filter(|&t| explicit && t > cpus.len()) {
        return Err(format!(
            "--threads {t} is more than the {} CPUs of --cpu-set {name}",
            cpus.len()
        ));
    }
    pin(&cpus)?;
    Ok(Some(threads.unwrap_or(cpus.len())))
}
