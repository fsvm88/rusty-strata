//! `xtask route-curve` (S27-R004): the hit rate of a routed-expert cache of N experts, measured on router traces (ADR 0044 format).
//!
//! Five placements are evaluated for each cache size, every expert counted as the same size (true for the `nemochonk` file):
//! `uniform` (`size / total`), `static held out` (global top-N by the counts of the first half of the sequences, evaluated on the
//! second half; the figure to believe), `static in sample` (an upper bound), `adaptive` (every `every` tokens the cache is
//! re-ranked by exponentially decayed counts and evaluated online on what follows; optimistic: the real swap rule moves fewer)
//! and `built` (the engine's own [`Residency`] replayed from an empty store, with the uploads it asks for).

use std::path::{Path, PathBuf};

use strata_engine::residency::Residency;
use strata_engine::routetrace::{self, Rec};

/// The shape of the model that trace files come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    /// Layers of the model.
    pub n_layer: u16,
    /// Experts a layer.
    pub n_expert: u16,
}

impl Dims {
    /// The shape `(n_layer, n_expert)` of the next file, which must be that of the ones before it (`seen`).
    pub fn join(seen: &mut Option<Self>, (n_layer, n_expert): (u16, u16)) -> Result<Self, String> {
        let this = Self { n_layer, n_expert };
        let first = *seen.get_or_insert(this);
        if first != this {
            return Err(format!(
                "{n_layer} x {n_expert} experts, the others {} x {}",
                first.n_layer, first.n_expert
            ));
        }
        Ok(this)
    }

    /// Experts of the whole model.
    pub fn experts(self) -> usize {
        usize::from(self.n_layer) * usize::from(self.n_expert)
    }

    /// The place of an expert among them, layer after layer.
    pub fn flat(self, layer: u8, expert: u16) -> Result<usize, String> {
        if u16::from(layer) >= self.n_layer || expert >= self.n_expert {
            return Err(format!("layer {layer} expert {expert} outside the model"));
        }
        Ok(usize::from(layer) * usize::from(self.n_expert) + usize::from(expert))
    }
}

/// One token: the ids (`k * n_expert + expert`, `k` counting only the layers that route) it read, layer by layer.
pub type Token = Vec<u32>;
/// One sequence of tokens.
pub type Seq = Vec<Token>;

/// Sequences and dimensions read from trace files.
pub struct Corpus {
    /// Experts in the layers that route; every id is below it.
    pub total: usize,
    /// Experts a layer.
    pub n_expert: usize,
    pub seqs: Vec<Seq>,
}

/// Reads trace files into sequences: a new sequence starts at each new `(file, seq)`; a layer record joins the latest token
/// record. Every file must have the same dimensions. With `prompt_lens` (one per sequence, in trace order), the rows at
/// `pos < len` are dropped, so only generated tokens remain; their layers still count as routing.
pub fn load(files: &[PathBuf], prompt_lens: Option<&[usize]>) -> Result<Corpus, String> {
    let mut dims = None;
    let mut seqs: Vec<Seq> = Vec::new();
    let mut routing = std::collections::BTreeSet::new();
    for f in files {
        let named = |e: String| format!("{}: {e}", f.display());
        let t = routetrace::read(f)?;
        let d = Dims::join(&mut dims, (t.n_layer, t.n_expert)).map_err(named)?;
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
                        tok.push(d.flat(*layer, e).map_err(named)? as u32);
                    }
                }
            }
        }
    }
    let e = dims.ok_or("no trace files")?.n_expert;
    if let Some(lens) = prompt_lens
        && lens.len() != seqs.len()
    {
        return Err(format!(
            "{} prompt lengths for {} sequences",
            lens.len(),
            seqs.len()
        ));
    }
    // only now is every routing layer known: close the gaps between their numbers, so that no id names an expert that is not there
    let mut rank = [0u32; 256];
    for (k, &layer) in (0u32..).zip(&routing) {
        rank[usize::from(layer)] = k;
    }
    let per = u32::from(e);
    for id in seqs.iter_mut().flatten().flatten() {
        *id = rank[(*id / per) as usize] * per + *id % per;
    }
    seqs.retain(|s| !s.is_empty());
    Ok(Corpus {
        total: routing.len() * usize::from(e),
        n_expert: usize::from(e),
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
    let ids = top(&counts(train, total), size);
    hit_rate(&mask(&ids, total), test)
}

/// Adaptive placement over `seqs` in order: starts empty; at every `every`-th token boundary the cache becomes the top-`size`
/// by `score = score * decay + (reads of the period)`, and the next period is evaluated against it.
pub fn adaptive_hit(seqs: &[Seq], total: usize, size: usize, every: usize, decay: f64) -> f64 {
    let every = every.max(1);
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

/// What the built replacement policy did with a trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Built {
    /// Reads of an expert that was already resident.
    pub hits: u64,
    /// Experts uploaded into a slot; the read that causes one is not a hit.
    pub admissions: u64,
}

/// Replays `seqs` in order through the engine's [`Residency`] of `size` slots, empty at the start and kept across sequences,
/// with the calls of `ExpertStore::admit`: one per token and layer.
pub fn built_policy(seqs: &[Seq], n_expert: usize, size: usize) -> Built {
    let mut store = Residency::new(size);
    let mut layers = std::collections::BTreeSet::new();
    let mut built = Built {
        hits: 0,
        admissions: 0,
    };
    let layer = |id: u32| id as usize / n_expert;
    for tok in seqs.iter().flatten() {
        for ids in tok.chunk_by(|&a, &b| layer(a) == layer(b)) {
            layers.insert(layer(ids[0]));
            store.tick(layers.len(), 1);
            store.begin();
            for &id in ids {
                match store.choose((layer(id), id as usize % n_expert)) {
                    Some((_, true)) => built.admissions += 1,
                    Some((_, false)) => built.hits += 1,
                    None => {}
                }
            }
        }
    }
    built
}

/// The printed table.
pub fn report(c: &Corpus, sizes: &[usize], every: usize, decay: f64, expert_mib: f64) -> String {
    let (train, test) = split(&c.seqs);
    let tokens: usize = c.seqs.iter().map(Vec::len).sum();
    let reads: usize = c.seqs.iter().flatten().map(Vec::len).sum();
    let mut out = format!(
        "{} sequences, {tokens} tokens, {reads} expert reads, {} experts in the model; held-out split: {} train / {} test sequences\n\
         adaptive: every {every} tokens, decay {decay} (optimistic: unlimited swaps)\n\
         built policy: the engine's own replacement from an empty store, all sequences in decode order, one token a call; a hit was \
         already resident, an admission (upload) is not a hit\n\n\
         {:>8} {:>8} {:>9} {:>14} {:>13} {:>10} {:>8} {:>10} {:>10}\n",
        c.seqs.len(),
        c.total,
        train.len(),
        test.len(),
        "experts",
        "GiB",
        "uniform",
        "static held-out",
        "static in-smp",
        "adaptive",
        "built",
        "adm/token",
        "MiB/token"
    );
    let per = |n: u64, of: usize| n as f64 / of.max(1) as f64;
    for &n in sizes {
        let n = n.min(c.total);
        let built = built_policy(&c.seqs, c.n_expert, n);
        let admissions = per(built.admissions, tokens);
        out += &format!(
            "{:>8} {:>8.2} {:>8.1}% {:>13.1}% {:>12.1}% {:>9.1}% {:>7.1}% {:>10.1} {:>10.1}\n",
            n,
            n as f64 * expert_mib / 1024.0,
            100.0 * n as f64 / c.total as f64,
            100.0 * static_hit(&train, &test, c.total, n),
            100.0 * static_hit(&c.seqs, &c.seqs, c.total, n),
            100.0 * adaptive_hit(&c.seqs, c.total, n, every, decay),
            100.0 * per(built.hits, reads),
            admissions,
            admissions * expert_mib,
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

    #[test]
    fn files_of_one_model_share_a_shape_and_its_experts_are_numbered_through() {
        let mut seen = None;
        let d = Dims::join(&mut seen, (3, 8)).unwrap();
        assert_eq!(Dims::join(&mut seen, (3, 8)), Ok(d));
        let e = Dims::join(&mut seen, (3, 9)).unwrap_err();
        assert_eq!(e, "3 x 9 experts, the others 3 x 8");
        assert_eq!((d.flat(0, 0), d.flat(2, 7)), (Ok(0), Ok(d.experts() - 1)));
        assert_eq!(d.flat(1, 2), Ok(10));
        assert!(d.flat(3, 0).is_err() && d.flat(0, 8).is_err());
    }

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
            n_expert: TOTAL,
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

    /// A token's reads: `(layer, experts)` in layer order.
    type Routed = Vec<(usize, Vec<i32>)>;

    /// Writes one trace file with the real writer, one token a call; every layer record reads two of `n_expert` experts.
    fn write_trace(tag: &str, blocks: usize, n_expert: usize, seqs: &[Vec<Routed>]) -> PathBuf {
        use strata_engine::routetrace::TraceWriter;
        let dir = std::env::temp_dir().join(format!("routecurve-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = TraceWriter::open(&dir, blocks, 2, n_expert, 1 << 24).expect("open");
        for seq in seqs {
            for (pos, tok) in seq.iter().enumerate() {
                w.begin_rows(pos, &[1]);
                for (layer, ids) in tok {
                    w.layer_rows(*layer, pos, ids, &[0.5, 0.5]);
                }
            }
        }
        w.flush();
        dir
    }

    fn load_dirs(dirs: &[PathBuf], lens: Option<&[usize]>) -> Corpus {
        let files: Vec<PathBuf> = dirs
            .iter()
            .flat_map(|d| expand(&[d.display().to_string()]).expect("files"))
            .collect();
        assert_eq!(files.len(), dirs.len());
        let c = load(&files, lens).expect("load");
        for d in dirs {
            std::fs::remove_dir_all(d).expect("cleanup");
        }
        c
    }

    /// Two sequences over 8 experts a layer; the second reads experts the first never did, so a ranking has zero counts to order.
    fn sparse(layers: &[usize]) -> Vec<Vec<Routed>> {
        let tok = |a: i32, b: i32| -> Routed {
            layers
                .iter()
                .enumerate()
                .map(|(k, &l)| (l, vec![(a + k as i32) % 8, (b + k as i32) % 8]))
                .collect()
        };
        vec![
            vec![tok(0, 1), tok(1, 2), tok(0, 1), tok(1, 0)],
            vec![tok(2, 3), tok(4, 5), tok(6, 7), tok(0, 6), tok(4, 6)],
        ]
    }

    // covers S27-R004
    #[test]
    fn a_cache_of_every_real_expert_misses_nothing_on_layers_with_gaps() {
        let c = load_dirs(&[write_trace("gaps-full", 4, 8, &sparse(&[1, 3]))], None);
        assert_eq!(c.total, 16);
        let (train, test) = split(&c.seqs);
        assert_eq!(static_hit(&c.seqs, &c.seqs, c.total, 16), 1.0, "in sample");
        assert_eq!(static_hit(&train, &test, c.total, 16), 1.0, "held out");
        // re-ranked after every token: only the first token (4 of 36 reads) meets an empty cache
        assert_eq!(
            adaptive_hit(&c.seqs, c.total, 16, 1, 0.5),
            32.0 / 36.0,
            "adaptive"
        );
    }

    // covers S27-R004
    #[test]
    fn layer_numbers_do_not_change_the_curve() {
        for (near, far) in [([0, 1, 2], [1, 3, 4]), ([0, 1, 2], [2, 5, 11])] {
            let a = load_dirs(&[write_trace("near", 12, 8, &sparse(&near))], None);
            let b = load_dirs(&[write_trace("far", 12, 8, &sparse(&far))], None);
            assert_eq!((a.total, b.total), (24, 24));
            let curve = |c: &Corpus, n: usize| {
                let (train, test) = split(&c.seqs);
                [
                    static_hit(&train, &test, c.total, n),
                    static_hit(&c.seqs, &c.seqs, c.total, n),
                    adaptive_hit(&c.seqs, c.total, n, 1, 0.5),
                    adaptive_hit(&c.seqs, c.total, n, 3, 0.5),
                ]
            };
            for n in 0..=24 {
                assert_eq!(curve(&a, n), curve(&b, n), "layers {far:?}, size {n}");
                assert_eq!(
                    built_policy(&a.seqs, a.n_expert, n),
                    built_policy(&b.seqs, b.n_expert, n),
                    "layers {far:?}, size {n}"
                );
            }
            assert_eq!(a.seqs, b.seqs);
        }
    }

    // covers S27-R004
    #[test]
    fn ids_are_mapped_over_the_layers_of_every_file_prompt_rows_included() {
        // the first file routes in block 3 only; block 1 appears in the second, in a prompt row that is dropped
        let first = vec![vec![vec![(3, vec![0, 7])]]];
        let second = vec![vec![
            vec![(1, vec![2, 5]), (3, vec![1, 2])],
            vec![(3, vec![4, 6])],
        ]];
        let dirs = [
            write_trace("late-a", 4, 8, &first),
            write_trace("late-b", 4, 8, &second),
        ];
        let c = load_dirs(&dirs, Some(&[0, 1]));
        assert_eq!((c.total, c.n_expert), (16, 8));
        assert_eq!(c.seqs, [vec![vec![8, 15]], vec![vec![12, 14]]]);
    }

    /// `sets` of ids per token, two layers of 32 experts, skewed so that some experts earn a slot and others do not.
    fn skewed(tokens: usize) -> Vec<Seq> {
        let mut rng = Rng(0x0bad_cafe_1234_5678);
        let mut tok = |t: usize| -> Token {
            let mut out = Vec::new();
            for layer in 0..2u32 {
                let mut ids = Vec::new();
                while ids.len() < 4 {
                    let e = if rng.below(10) < 7 {
                        // the hot set moves every 100 tokens
                        (rng.below(6) + 6 * (t / 100)) % 32
                    } else {
                        rng.below(32)
                    };
                    let id = layer * 32 + e as u32;
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                out.extend(ids);
            }
            out
        };
        let all: Seq = (0..400).map(&mut tok).take(tokens).collect();
        all.chunks(150).map(<[Token]>::to_vec).collect()
    }

    /// The engine's own admission (`ExpertStore::admit`), one launch per layer and token.
    fn by_the_engine_store(seqs: &[Seq], n_expert: usize, size: usize) -> Built {
        use strata_engine::offload::{Experts, Stack};
        use strata_engine::residency::ExpertStore;
        let layers: Vec<Vec<u8>> = (0..2).map(|_| vec![0u8; n_expert]).collect();
        let mut store = ExpertStore::new(size);
        let (mut held, mut admissions) = (0u64, 0u64);
        for tok in seqs.iter().flatten() {
            for (l, data) in layers.iter().enumerate() {
                let ids: Vec<usize> = tok
                    .iter()
                    .map(|&i| i as usize)
                    .filter(|i| i / n_expert == l)
                    .map(|i| i % n_expert)
                    .collect();
                let stack = Stack {
                    data,
                    ty: strata_gguf::GgmlType::F32,
                    rows: 1,
                    cols: 1,
                    n: n_expert,
                };
                let job = Experts {
                    up: stack,
                    down: stack,
                    ids: &ids,
                    token: &vec![0; ids.len()],
                    x: &[0.0],
                    inv: 1.0,
                    clamp: 1.0,
                };
                let got = store.admit(&job);
                admissions += got.fresh.len() as u64;
                held += got.held.iter().filter(|&&h| h).count() as u64;
            }
        }
        Built {
            hits: held - admissions,
            admissions,
        }
    }

    /// A replay with the two mistakes a caller of `Residency` can make: one `begin` per token, or ageing blind to the layers.
    fn replay_wrongly(seqs: &[Seq], size: usize, begin_per_token: bool, layers: usize) -> Built {
        let mut r = strata_engine::residency::Residency::new(size);
        let mut b = Built {
            hits: 0,
            admissions: 0,
        };
        for tok in seqs.iter().flatten() {
            for (l, ids) in tok.chunks(4).enumerate() {
                r.tick(layers, 1);
                if l == 0 || !begin_per_token {
                    r.begin();
                }
                for &e in ids {
                    match r.choose((e as usize / 32, e as usize % 32)) {
                        Some((_, true)) => b.admissions += 1,
                        Some((_, false)) => b.hits += 1,
                        None => {}
                    }
                }
            }
        }
        b
    }

    // covers S27-R004
    #[test]
    fn the_built_policy_column_is_what_the_engine_store_does() {
        let seqs = skewed(400);
        let mut told_apart = (false, false);
        for size in [0, 1, 3, 5, 8, 12, 20, 40, 63, 64] {
            let want = by_the_engine_store(&seqs, 32, size);
            assert_eq!(built_policy(&seqs, 32, size), want, "size {size}");
            assert_eq!(replay_wrongly(&seqs, size, false, 2), want, "size {size}");
            told_apart.0 |= replay_wrongly(&seqs, size, true, 2) != want;
            told_apart.1 |= replay_wrongly(&seqs, size, false, 1) != want;
            if (3..40).contains(&size) {
                assert!(
                    want.admissions > size as u64,
                    "size {size} replaces: {want:?}"
                );
            }
        }
        assert_eq!(
            told_apart,
            (true, true),
            "this data must catch a wrong begin and a wrong tick"
        );
    }

    // covers S27-R004
    #[test]
    fn the_built_policy_with_room_for_all_uploads_each_expert_once() {
        // layer 0 then layer 1, 8 experts each: 5 distinct experts in 8 reads
        let seqs = vec![
            vec![vec![0, 1, 8, 9], vec![0, 1, 8, 10]],
            vec![], // an empty sequence changes nothing
        ];
        let built = |hits, admissions| Built { hits, admissions };
        assert_eq!(built_policy(&seqs, 8, 16), built(3, 5));
        assert_eq!(built_policy(&seqs, 8, 0), built(0, 0));
        assert_eq!(built_policy(&[], 8, 16), built(0, 0));
    }

    // covers S27-R004
    #[test]
    fn the_report_prints_the_built_policy_with_its_uploads() {
        let c = Corpus {
            total: 16,
            n_expert: 8,
            seqs: vec![
                vec![vec![0, 1, 8, 9]],
                vec![vec![0, 1, 8, 10], vec![0, 1, 8, 9]],
            ],
        };
        // 12 reads, 5 uploads, 7 hits, 3 tokens, 6 MiB an expert
        let r = report(&c, &[16], 32, 0.5, 6.0);
        let row = r.lines().last().expect("a row");
        let cells: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(cells.len(), 9, "{r}");
        assert_eq!(cells[6].trim_end_matches('%'), "58.3", "hit rate: {r}");
        assert!(cells[7].starts_with("1.7"), "admissions a token: {r}");
        assert!(cells[8].starts_with("10.0"), "MiB a token: {r}");
        let head = r.to_lowercase();
        for word in ["built policy", "decode order", "one token a call"] {
            assert!(head.contains(word), "the header must say `{word}`: {r}");
        }
        // no tokens at all: no division by zero
        let none = Corpus {
            total: 16,
            n_expert: 8,
            seqs: vec![],
        };
        assert!(!report(&none, &[16], 32, 0.5, 6.0).contains("NaN"));
    }
}
