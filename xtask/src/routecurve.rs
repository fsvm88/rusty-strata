//! `xtask route-curve` (S27-R004): the hit rate of a routed-expert cache of N experts, measured on router traces (ADR 0044 format).
//!
//! Four placements are evaluated for each cache size, every expert counted as the same size (true for the `nemochonk` file):
//! `uniform` (`size / total`), `static held out` (global top-N by the counts of the first half of the sequences, evaluated on the
//! second half; the figure to believe), `static in sample` (an upper bound) and `adaptive` (every `every` tokens the cache is
//! re-ranked by exponentially decayed counts and evaluated online on what follows; optimistic: the real swap rule moves fewer).

use std::path::{Path, PathBuf};

use strata_engine::routetrace::{self, Rec};

/// One token: the global ids (`layer * n_expert + expert`) it read.
pub type Token = Vec<u32>;
/// One sequence of tokens.
pub type Seq = Vec<Token>;

/// Sequences and dimensions read from trace files.
pub struct Corpus {
    pub total: usize,
    pub seqs: Vec<Seq>,
}

/// Reads trace files into sequences: a new sequence starts at each new `(file, seq)`; a layer record joins the latest token
/// record. Every file must have the same dimensions. With `prompt_lens` (one per sequence, in trace order), the rows at
/// `pos < len` are dropped, so only generated tokens remain.
pub fn load(files: &[PathBuf], prompt_lens: Option<&[usize]>) -> Result<Corpus, String> {
    let mut dims: Option<(u16, u16)> = None;
    let mut seqs: Vec<Seq> = Vec::new();
    let mut routing = std::collections::BTreeSet::new();
    for f in files {
        let t = routetrace::read(f)?;
        let d = (t.n_layer, t.n_expert);
        match dims {
            None => dims = Some(d),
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
        let mut cur_seq: Option<u32> = None;
        // the latest token record was dropped as prompt, and its layer records go with it
        let mut skipped = false;
        for r in &t.recs {
            if let Rec::Layer { layer, .. } = r {
                routing.insert(*layer);
            }
            match r {
                Rec::Token { seq, pos, .. } => {
                    if cur_seq != Some(*seq) {
                        seqs.push(Vec::new());
                        cur_seq = Some(*seq);
                    }
                    let len = prompt_lens.and_then(|l| l.get(seqs.len() - 1));
                    skipped = len.is_some_and(|&n| (*pos as usize) < n);
                    if !skipped {
                        seqs.last_mut().ok_or("no sequence")?.push(Vec::new());
                    }
                }
                Rec::Layer { .. } if skipped => {}
                Rec::Layer { layer, ids, .. } => {
                    let tok = seqs.last_mut().and_then(|s| s.last_mut()).ok_or_else(|| {
                        format!("{}: a layer record before any token", f.display())
                    })?;
                    for &e in ids {
                        if e >= d.1 || u16::from(*layer) >= d.0 {
                            return Err(format!(
                                "{}: layer {layer} expert {e} outside the model",
                                f.display()
                            ));
                        }
                        tok.push(u32::from(*layer) * u32::from(d.1) + u32::from(e));
                    }
                }
            }
        }
    }
    let (_, e) = dims.ok_or("no trace files")?;
    if let Some(lens) = prompt_lens
        && lens.len() != seqs.len()
    {
        return Err(format!(
            "{} prompt lengths for {} sequences",
            lens.len(),
            seqs.len()
        ));
    }
    seqs.retain(|s| !s.is_empty());
    Ok(Corpus {
        total: routing.len() * usize::from(e),
        seqs,
    })
}

/// The ids ranked by `score` (descending, ties by id), the first `size`.
fn top(score: &[f64], size: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    idx.truncate(size);
    idx
}

/// One slot per global id: ids are `layer * n_expert + expert`, so they can exceed the number of experts that exist.
fn id_space(seqs: &[Seq], total: usize) -> usize {
    let max = seqs.iter().flatten().flatten().max();
    total.max(max.map_or(0, |&m| m as usize + 1))
}

fn counts(seqs: &[Seq], total: usize) -> Vec<f64> {
    let mut c = vec![0f64; total];
    for t in seqs.iter().flatten().flatten() {
        c[*t as usize] += 1.0;
    }
    c
}

fn hit_rate(resident: &[bool], seqs: &[Seq]) -> f64 {
    let (mut hit, mut all) = (0u64, 0u64);
    for &e in seqs.iter().flatten().flatten() {
        all += 1;
        hit += u64::from(resident[e as usize]);
    }
    if all == 0 {
        0.0
    } else {
        hit as f64 / all as f64
    }
}

fn mask(ids: &[usize], total: usize) -> Vec<bool> {
    let mut m = vec![false; total];
    for &i in ids {
        m[i] = true;
    }
    m
}

/// The train/test split: by sequence when there are at least two, else by tokens of the single sequence.
pub fn split(seqs: &[Seq]) -> (Vec<Seq>, Vec<Seq>) {
    if seqs.len() >= 2 {
        let h = seqs.len() / 2;
        (seqs[..h].to_vec(), seqs[h..].to_vec())
    } else if let Some(s) = seqs.first() {
        let h = s.len() / 2;
        (vec![s[..h].to_vec()], vec![s[h..].to_vec()])
    } else {
        (Vec::new(), Vec::new())
    }
}

/// Static placement: the global top-`size` by `train` counts, evaluated on `test`.
pub fn static_hit(train: &[Seq], test: &[Seq], total: usize, size: usize) -> f64 {
    let space = id_space(test, id_space(train, total));
    let ids = top(&counts(train, space), size);
    hit_rate(&mask(&ids, space), test)
}

/// Adaptive placement over `seqs` in order: starts empty; at every `every`-th token boundary the cache becomes the top-`size`
/// by `score = score * decay + (reads of the period)`, and the next period is evaluated against it.
pub fn adaptive_hit(seqs: &[Seq], total: usize, size: usize, every: usize, decay: f64) -> f64 {
    let every = every.max(1);
    let total = id_space(seqs, total);
    let mut score = vec![0f64; total];
    let mut period = vec![0f64; total];
    let mut resident = vec![false; total];
    let (mut hit, mut all) = (0u64, 0u64);
    let mut n = 0usize;
    for tok in seqs.iter().flatten() {
        for &e in tok {
            all += 1;
            hit += u64::from(resident[e as usize]);
            period[e as usize] += 1.0;
        }
        n += 1;
        if n.is_multiple_of(every) {
            for (s, p) in score.iter_mut().zip(period.iter_mut()) {
                *s = *s * decay + *p;
                *p = 0.0;
            }
            resident = mask(&top(&score, size), total);
        }
    }
    if all == 0 {
        0.0
    } else {
        hit as f64 / all as f64
    }
}

/// The printed table.
pub fn report(c: &Corpus, sizes: &[usize], every: usize, decay: f64, expert_mib: f64) -> String {
    let (train, test) = split(&c.seqs);
    let tokens: usize = c.seqs.iter().map(Vec::len).sum();
    let reads: usize = c.seqs.iter().flatten().map(Vec::len).sum();
    let mut out = format!(
        "{} sequences, {tokens} tokens, {reads} expert reads, {} experts in the model; held-out split: {} train / {} test sequences\n\
         adaptive: every {every} tokens, decay {decay} (optimistic: unlimited swaps)\n\n\
         {:>8} {:>8} {:>9} {:>14} {:>13} {:>10}\n",
        c.seqs.len(),
        c.total,
        train.len(),
        test.len(),
        "experts",
        "GiB",
        "uniform",
        "static held-out",
        "static in-smp",
        "adaptive"
    );
    for &n in sizes {
        let n = n.min(c.total);
        out += &format!(
            "{:>8} {:>8.2} {:>8.1}% {:>13.1}% {:>12.1}% {:>9.1}%\n",
            n,
            n as f64 * expert_mib / 1024.0,
            100.0 * n as f64 / c.total as f64,
            100.0 * static_hit(&train, &test, c.total, n),
            100.0 * static_hit(&c.seqs, &c.seqs, c.total, n),
            100.0 * adaptive_hit(&c.seqs, c.total, n, every, decay),
        );
    }
    out
}

/// Expands trace files and directories (`route-*.bin`) into a sorted file list.
pub fn expand(inputs: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for i in inputs {
        let p = Path::new(i);
        if p.is_dir() {
            let rd = std::fs::read_dir(p).map_err(|e| format!("{}: {e}", p.display()))?;
            files.extend(rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|f| {
                f.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("route-") && n.ends_with(".bin"))
            }));
        } else {
            files.push(p.to_path_buf());
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    const TOTAL: usize = 2_000;
    const USED: usize = 10;

    /// `tokens` tokens, each reading `USED` distinct ids drawn by `pick`.
    fn seq(rng: &mut Rng, tokens: usize, mut pick: impl FnMut(&mut Rng) -> usize) -> Seq {
        (0..tokens)
            .map(|_| {
                let mut ids = Vec::new();
                while ids.len() < USED {
                    let e = pick(rng) as u32;
                    if !ids.contains(&e) {
                        ids.push(e);
                    }
                }
                ids
            })
            .collect()
    }

    // covers S27-R004
    #[test]
    fn a_skewed_distribution_beats_uniform_on_held_out_sequences() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        // 80% of the reads go to the first 200 ids, 20% anywhere
        let pick = |r: &mut Rng| {
            if r.below(10) < 8 {
                r.below(200)
            } else {
                r.below(TOTAL)
            }
        };
        let seqs: Vec<Seq> = (0..8).map(|_| seq(&mut rng, 200, pick)).collect();
        let (train, test) = split(&seqs);
        assert_eq!((train.len(), test.len()), (4, 4));
        let h = static_hit(&train, &test, TOTAL, 200);
        assert!(
            h > 0.75,
            "held-out static hit {h} should reach the 80% hot mass"
        );
        assert!(h > 5.0 * (200.0 / TOTAL as f64));
    }

    // covers S27-R004
    #[test]
    fn uniform_routing_stays_near_the_uniform_baseline_held_out() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let seqs: Vec<Seq> = (0..8)
            .map(|_| seq(&mut rng, 400, |r| r.below(TOTAL)))
            .collect();
        let (train, test) = split(&seqs);
        let h = static_hit(&train, &test, TOTAL, 400);
        let base = 400.0 / TOTAL as f64;
        assert!(
            (h - base).abs() < 0.03,
            "held-out hit {h} should be within 3 points of the baseline {base}"
        );
        // the in-sample bound is allowed to look better than it is; the held-out figure must not
        let ins = static_hit(&seqs, &seqs, TOTAL, 400);
        assert!(
            ins > h,
            "in-sample {ins} is the optimistic bound over held-out {h}"
        );
    }

    // covers S27-R004
    #[test]
    fn the_adaptive_cache_follows_a_distribution_that_changes_the_static_one_does_not() {
        let mut rng = Rng(0xdead_beef_cafe_f00d);
        let a = |r: &mut Rng| r.below(100); // hot set A: ids 0..100
        let b = |r: &mut Rng| 1_000 + r.below(100); // hot set B: ids 1000..1100
        let mut seqs: Vec<Seq> = (0..4).map(|_| seq(&mut rng, 200, a)).collect();
        seqs.extend((0..4).map(|_| seq(&mut rng, 200, b)));
        let (train, test) = split(&seqs);
        let stat = static_hit(&train, &test, TOTAL, 100);
        assert!(
            stat < 0.05,
            "the static cache built on A knows nothing of B: {stat}"
        );
        let adapt = adaptive_hit(&seqs, TOTAL, 100, 32, 0.5);
        assert!(
            adapt > 0.8,
            "the adaptive cache should follow the change: {adapt}"
        );
    }

    // covers S27-R004
    #[test]
    fn a_single_sequence_is_split_by_tokens_and_the_report_has_every_column() {
        let mut rng = Rng(42);
        let one = vec![seq(&mut rng, 100, |r| r.below(50))];
        let (train, test) = split(&one);
        assert_eq!((train.len(), test.len()), (1, 1));
        assert_eq!((train[0].len(), test[0].len()), (50, 50));
        let c = Corpus {
            total: TOTAL,
            seqs: one,
        };
        let r = report(&c, &[50, 5_000], 32, 0.5, 3.19);
        assert!(r.contains("uniform") && r.contains("static held-out") && r.contains("adaptive"));
        assert!(
            r.lines()
                .filter(|l| l.trim_start().starts_with(|ch: char| ch.is_ascii_digit()))
                .count()
                >= 2
        );
    }

    // covers S27-R004
    #[test]
    fn prompt_rows_are_dropped_per_sequence_and_a_wrong_count_is_refused() {
        use strata_engine::routetrace::TraceWriter;
        let dir = std::env::temp_dir().join(format!("routecurve-lens-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = TraceWriter::open(&dir, 1, 2, 8, 1 << 20).expect("open");
        // two sequences of 3 rows each; row p reads experts p and 7
        for _ in 0..2 {
            for pos in 0..3usize {
                w.begin_rows(pos, &[1]);
                w.layer_rows(0, pos, &[pos as i32, 7], &[0.5, 0.5]);
            }
        }
        w.flush();
        let files = expand(&[dir.display().to_string()]).expect("files");
        let all = load(&files, None).expect("load");
        assert_eq!(all.seqs.iter().map(Vec::len).collect::<Vec<_>>(), [3, 3]);
        let dec = load(&files, Some(&[2, 1])).expect("load");
        assert_eq!(dec.seqs, [vec![vec![2, 7]], vec![vec![1, 7], vec![2, 7]]]);
        assert!(load(&files, Some(&[2])).is_err());
        assert!(load(&files, Some(&[2, 1, 1])).is_err());
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    // covers S27-R004
    #[test]
    fn the_expert_total_counts_only_the_layers_that_route() {
        use strata_engine::routetrace::TraceWriter;
        let dir = std::env::temp_dir().join(format!("routecurve-total-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // 4 blocks, of which 1 and 3 have experts
        let mut w = TraceWriter::open(&dir, 4, 2, 8, 1 << 20).expect("open");
        for pos in 0..2usize {
            w.begin_rows(pos, &[1]);
            w.layer_rows(1, pos, &[0, 1], &[0.5, 0.5]);
            w.layer_rows(3, pos, &[2, 3], &[0.5, 0.5]);
        }
        w.flush();
        let files = expand(&[dir.display().to_string()]).expect("files");
        assert_eq!(load(&files, None).expect("load").total, 16);
        assert_eq!(load(&files, Some(&[1])).expect("load").total, 16);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
