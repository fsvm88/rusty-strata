//! Token sampling (spec S05): penalties -> top-k -> top-p -> min-p -> temperature -> counter-based draw.
//!
//! The arithmetic (f32 for logits and thresholds, f64 for the softmax sums, the order of every reduction) follows
//! upstream Strata's reference so seeded runs reproduce its choices from identical logits.

/// Widest candidate list the sampled path keeps.
pub const MAX_TOP_K: usize = 64;

/// Sampling parameters; `temperature <= 0` means greedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerParams {
    /// Candidates kept: 1..=64; 0 (off) or more than 64 keep 64; never more than the vocabulary.
    pub top_k: i32,
    /// Nucleus mass in (0, 1]; 1 disables the filter.
    pub top_p: f32,
    /// Keep candidates with `p >= min_p * p_max`; 0 disables.
    pub min_p: f32,
    /// Softmax temperature; `<= 0` selects greedy argmax.
    pub temperature: f32,
    /// top-p never keeps fewer than this many candidates.
    pub min_keep: i32,
    /// Penalty window: how many of the latest history tokens count (0 disables the penalties).
    pub penalty_last_n: i32,
    /// Repeat penalty (1 = off).
    pub penalty_repeat: f32,
    /// Frequency penalty (0 = off).
    pub penalty_freq: f32,
    /// Presence penalty (0 = off).
    pub penalty_present: f32,
    /// Philox seed.
    pub seed: u64,
    /// Absolute draw index of row 0 (the stream is a function of `(seed, counter + row)`).
    pub counter: u64,
    /// Draw by Gumbel-max (S05-R010) instead of the Philox inverse-CDF; off by default. Greedy decoding ignores it.
    pub gumbel: bool,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            temperature: 1.0,
            min_keep: 1,
            penalty_last_n: 0,
            penalty_repeat: 1.0,
            penalty_freq: 0.0,
            penalty_present: 0.0,
            seed: 0,
            counter: 0,
            gumbel: false,
        }
    }
}

/// Sampler failures.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SamplerError {
    /// A parameter is out of range.
    #[error("sampling parameter {name}: {why}")]
    BadParam {
        /// Parameter name.
        name: &'static str,
        /// What is expected.
        why: &'static str,
    },
    /// No logits were given.
    #[error("empty logits")]
    EmptyVocab,
}

impl SamplerParams {
    /// Checks every parameter's range (S05-R011).
    ///
    /// # Errors
    /// [`SamplerError::BadParam`] naming the offending field.
    pub fn validate(&self) -> Result<(), SamplerError> {
        let bad = |name, why| Err(SamplerError::BadParam { name, why });
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return bad("top_p", "expected 0 < top_p <= 1");
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return bad("min_p", "expected 0 <= min_p <= 1");
        }
        if !(self.temperature >= 0.0 && self.temperature.is_finite()) {
            return bad("temperature", "expected a finite number >= 0");
        }
        if self.top_k < 0 {
            return bad("top_k", "expected an integer >= 0");
        }
        if !(self.penalty_repeat > 0.0 && self.penalty_repeat.is_finite()) {
            return bad("penalty_repeat", "expected a finite number > 0");
        }
        if !self.penalty_freq.is_finite() || !self.penalty_present.is_finite() {
            return bad("penalty_freq/penalty_present", "expected finite numbers");
        }
        Ok(())
    }
}

/// Philox4x32-10 with upstream's key schedule (round index as key word 0, key word 1 fixed at 0).
/// Returns a uniform value in `[0, 1)` with 24 bits of mantissa.
#[must_use]
pub fn philox_uniform(seed: u64, counter: u64) -> f32 {
    let (mut c0, mut c1, mut c2, mut c3) = (
        counter as u32,
        (counter >> 32) as u32,
        seed as u32,
        (seed >> 32) as u32,
    );
    for round in 0..10u32 {
        let hi0 = ((u64::from(0x9E37_79B9u32) * u64::from(c0)) >> 32) as u32;
        let hi1 = ((u64::from(0xBB67_AE85u32) * u64::from(c2)) >> 32) as u32;
        let lo0 = 0x9E37_79B9u32.wrapping_mul(c0);
        let lo1 = 0xBB67_AE85u32.wrapping_mul(c2);
        (c0, c1, c2, c3) = (hi1 ^ c1 ^ round, lo1, hi0 ^ c3, lo0);
    }
    (c0 >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Gumbel-max noise `E = -ln u` with `u` in `(0, 1)` from a splitmix64-style hash of `(seed, counter, token)` (S05-R010).
///
/// Transcribed from upstream Strata's `host_gumbel_exp` (`src/kernels/sampler_parity.cpp`, MIT, Copyright (c) Niko1221
/// and contributors; see `LICENSE` of the upstream checkout). The sampled token is the argmax of `p_i / E_i`, an exact
/// sample from `p`. Unlike the Philox path, the draw depends on the candidate's token id as well as the counter.
#[must_use]
pub fn gumbel_exp(seed: u64, counter: u64, token: u32) -> f64 {
    let mut z = seed
        ^ counter.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(token).wrapping_mul(0xD1B5_4A32_D192_ED03);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0);
    -u.ln()
}

fn penalise(logit: f32, count: u32, p: &SamplerParams) -> f32 {
    if count == 0 {
        return logit;
    }
    let l = if logit <= 0.0 {
        logit * p.penalty_repeat
    } else {
        logit / p.penalty_repeat
    };
    l - (count as f32 * p.penalty_freq + 1.0 * p.penalty_present)
}

/// `a` comes before `b` in the selection order: larger value first, lower index on ties.
fn before(a: (f32, usize), b: (f32, usize)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// The penalised logit of every id for one row (S05-R002): the penalty window is the tail of `history` counted per id.
fn penalised_logits<'a>(
    logits: &'a [f32],
    history: &[i32],
    params: &'a SamplerParams,
) -> impl Fn(usize) -> f32 + 'a {
    let n = logits.len();
    // penalty window: the tail of `history`, counted per token id. Neutral penalties (repeat 1, frequency 0, presence 0)
    // leave every logit as it is (`penalise` returns `logit * 1`, `logit / 1` and `- 0`), so the window is skipped: the
    // lookup is a binary search per vocabulary entry and per token, milliseconds on a 248k vocabulary.
    let neutral =
        params.penalty_repeat == 1.0 && params.penalty_freq == 0.0 && params.penalty_present == 0.0;
    let hlen = if neutral {
        0
    } else {
        (params.penalty_last_n.max(0) as usize).min(history.len())
    };
    let mut window: Vec<u32> = history[history.len() - hlen..]
        .iter()
        .filter(|&&t| t >= 0 && (t as usize) < n)
        .map(|&t| t as u32)
        .collect();
    window.sort_unstable();
    move |v: usize| -> f32 {
        if window.is_empty() {
            logits[v]
        } else {
            let lo = window.partition_point(|&t| (t as usize) < v);
            let count = window[lo..]
                .iter()
                .take_while(|&&t| t as usize == v)
                .count() as u32;
            penalise(logits[v], count, params)
        }
    }
}

/// The greedy pick without penalties (S05-R001): the lowest index of the largest value, NaN never wins, 0 when nothing is
/// above `-inf`; the same index as the one-pass loop. Two passes: the maximum over chunks (each chunk's fold has no early exit,
/// so it vectorises; `b > a` skips NaN as the loop's `s > bv` does), then the first index equal to it. A server decode runs
/// it on every token's 248k logits with the device idle: ~78 us as the one-pass loop, ~45 us here (S19-R163).
fn greedy_plain(logits: &[f32]) -> u32 {
    let mut m = f32::NEG_INFINITY;
    for chunk in logits.chunks(256) {
        let cm = chunk
            .iter()
            .fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
        if cm > m {
            m = cm;
        }
    }
    if m > f32::NEG_INFINITY {
        // `m` is one of the values and not NaN, so it compares equal to itself (and `-0.0 == 0.0`, as the loop's `>` keeps
        // the first of the two)
        logits.iter().position(|&x| x == m).map_or(0, |i| i as u32)
    } else {
        0
    }
}

/// The `k` best candidates of one row in the selection order (larger penalised logit first, lower id on ties), at most
/// `k`; NaN and -inf are never candidates.
///
/// With neutral penalties (S05-R013) the row is walked in chunks of 256: once `k` candidates are held, a chunk whose
/// largest value is not above the `k`-th candidate's is skipped whole. That is exact: every id in the chunk is above
/// every held id, so an equal value would lose the tie, and a smaller one cannot enter. The chunk maximum is a fold
/// without early exit (it vectorises; `b > a` skips NaN). On a 248k vocabulary (temperature 1, top-k 20, top-p
/// 0.95) one sample fell from ~420 to ~78 us.
fn top_candidates(
    logits: &[f32],
    history: &[i32],
    params: &SamplerParams,
    k: usize,
) -> Vec<(f32, usize)> {
    let neutral =
        params.penalty_repeat == 1.0 && params.penalty_freq == 0.0 && params.penalty_present == 0.0;
    let mut top: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
    if neutral {
        for (c, chunk) in logits.chunks(256).enumerate() {
            if top.len() == k && k > 0 {
                let cm = chunk
                    .iter()
                    .fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
                // neither side is NaN (the fold skips it, a candidate is never NaN)
                if cm <= top[k - 1].0 {
                    continue;
                }
            }
            for (j, &s) in chunk.iter().enumerate() {
                let v = c * 256 + j;
                if s.is_nan() || s == f32::NEG_INFINITY {
                    continue;
                }
                if top.len() == k && !before((s, v), top[k - 1]) {
                    continue;
                }
                let at = top.partition_point(|&e| before(e, (s, v)));
                top.insert(at, (s, v));
                top.truncate(k);
            }
        }
        return top;
    }
    let penalised = penalised_logits(logits, history, params);
    for v in 0..logits.len() {
        let s = penalised(v);
        // NaN and -inf are never candidates (`s > -inf` is false for both)
        if s.is_nan() || s == f32::NEG_INFINITY {
            continue;
        }
        if top.len() == k && !before((s, v), top[k - 1]) {
            continue;
        }
        let at = top.partition_point(|&e| before(e, (s, v)));
        top.insert(at, (s, v));
        top.truncate(k);
    }
    top
}

/// The sampled chain of one row (S05-R002..R006, temperature > 0): the kept candidate ids in candidate order and their
/// probabilities (f64, the sampler's own `ex`). Both lists have the same length, at least one. The parameters are checked.
fn sampled_chain(
    logits: &[f32],
    history: &[i32],
    params: &SamplerParams,
) -> (Vec<usize>, Vec<f64>) {
    // top-k in the selection order; NaN and -inf are never candidates; empty slots read as (-inf, id 0)
    let k = chain_k(params).min(logits.len());
    chain_from_top(top_candidates(logits, history, params, k), k, params)
}

/// The candidates the sampled chain keeps before top-p and min-p: `top_k` when `0 < top_k < 64`, else 64 (S05-R003).
fn chain_k(params: &SamplerParams) -> usize {
    if params.top_k > 0 && (params.top_k as usize) < MAX_TOP_K {
        params.top_k as usize
    } else {
        MAX_TOP_K
    }
}

/// The sampled chain from the row's first `k` candidates (`top`, at most `k`, in the selection order; `k` already
/// bounded by the vocabulary size).
fn chain_from_top(
    mut top: Vec<(f32, usize)>,
    k: usize,
    params: &SamplerParams,
) -> (Vec<usize>, Vec<f64>) {
    // every logit was masked (NaN or -inf): no candidate exists. Greedy decoding falls back to token 0, and the
    // sampled path returns the same one-hot so callers never see a NaN distribution.
    if top.is_empty() {
        return (vec![0], vec![1.0]);
    }
    // the real candidates come first; the rest are `-inf` padding for a vocabulary shorter than `k`
    let real = top.len();
    while top.len() < k {
        top.push((f32::NEG_INFINITY, 0));
    }
    let sel: Vec<f32> = top.iter().map(|e| e.0).collect();
    let ids: Vec<usize> = top.iter().map(|e| e.1).collect();

    let inv_t = 1.0 / params.temperature;
    let mut n_keep = k;
    let mx = sel.iter().copied().fold(sel[0], f32::max);
    if params.top_p < 1.0 {
        let mut ex: Vec<f64> = sel
            .iter()
            .map(|&l| (f64::from(l) - f64::from(mx)).exp())
            .collect();
        let sum: f64 = ex.iter().sum();
        ex.iter_mut().for_each(|e| *e /= sum);
        let mut cut = k;
        let mut cum = 0.0f64;
        for (i, e) in ex.iter().enumerate() {
            cum += e;
            if cum >= f64::from(params.top_p) {
                cut = i + 1;
                break;
            }
        }
        let min_keep = params.min_keep.max(0) as usize;
        if cut < min_keep {
            cut = min_keep.min(k);
        }
        n_keep = cut;
    }
    if params.min_p > 0.0 {
        let thresh = sel[0] + params.min_p.ln();
        if let Some(i) = sel[..n_keep].iter().position(|&l| l < thresh) {
            n_keep = i;
        }
    }
    let scaled: Vec<f32> = sel[..n_keep].iter().map(|&l| l * inv_t).collect();
    // A subnormal temperature makes 1/t infinite, and a large one can overflow a finite logit (either sign). Either
    // way the softmax below would compute inf - inf (or -inf - -inf) and return a NaN distribution. The limit is
    // greedy, so pick the best candidate outright. Only the real candidates are checked: the `-inf` padding slots of
    // a short vocabulary are expected and simply get probability 0.
    let real_scaled = &scaled[..n_keep.min(real)];
    if !inv_t.is_finite() || real_scaled.iter().any(|l| !l.is_finite()) {
        return (vec![ids[0]], vec![1.0]);
    }
    let smx = scaled
        .iter()
        .copied()
        .fold(scaled.first().copied().unwrap_or(0.0), f32::max);
    let mut ex: Vec<f64> = scaled
        .iter()
        .map(|&l| (f64::from(l) - f64::from(smx)).exp())
        .collect();
    let sum: f64 = ex.iter().sum();
    ex.iter_mut().for_each(|e| *e /= sum);
    (ids[..n_keep].to_vec(), ex)
}

/// The post-chain distribution of one row (S05-R002..R006): the ids the sampler draws from and their probabilities
/// (f64, summing to 1). This is the list `p` of S06-R021. Greedy decoding (`temperature <= 0`) gives the argmax with
/// probability 1.
///
/// # Errors
/// Invalid parameters or empty logits.
pub fn sample_distribution(
    logits: &[f32],
    history: &[i32],
    params: &SamplerParams,
) -> Result<(Vec<u32>, Vec<f64>), SamplerError> {
    params.validate()?;
    if logits.is_empty() {
        return Err(SamplerError::EmptyVocab);
    }
    if params.temperature <= 0.0 {
        let id = sample_token(logits, history, params, 0)?;
        return Ok((vec![id], vec![1.0]));
    }
    let (ids, ex) = sampled_chain(logits, history, params);
    Ok((ids.into_iter().map(|i| i as u32).collect(), ex))
}

/// Picks the next token from one row of logits.
///
/// `history` holds the latest tokens (most recent last; `-1` and ids outside the vocabulary are ignored). `row` is added
/// to `params.counter` to key the random draw, so row `t` of a verify window draws like a single decode at `counter + t`.
/// The draw is Philox inverse-CDF, or Gumbel-max when `params.gumbel` is set (S05-R010).
///
/// # Errors
/// Invalid parameters or empty logits.
pub fn sample_token(
    logits: &[f32],
    history: &[i32],
    params: &SamplerParams,
    row: u64,
) -> Result<u32, SamplerError> {
    params.validate()?;
    let n = logits.len();
    if n == 0 {
        return Err(SamplerError::EmptyVocab);
    }
    if params.temperature <= 0.0 {
        // greedy: argmax, lowest index wins ties, NaN never wins
        let neutral = params.penalty_repeat == 1.0
            && params.penalty_freq == 0.0
            && params.penalty_present == 0.0;
        if neutral {
            return Ok(greedy_plain(logits));
        }
        let penalised = penalised_logits(logits, history, params);
        let (mut best, mut bv) = (n, f32::NEG_INFINITY);
        for v in 0..n {
            let s = penalised(v);
            if s > bv {
                (bv, best) = (s, v);
            }
        }
        return Ok(if best < n { best as u32 } else { 0 });
    }

    let (ids, ex) = sampled_chain(logits, history, params);
    Ok(draw_from(&ids, &ex, params, row))
}

/// How many candidates [`sample_token_top`] needs for `params` (S05-R014): 1 for greedy decoding, else the sampled
/// chain's `k` (`top_k` when `0 < top_k < 64`, else 64). `None` when the penalties are not neutral: the penalised row
/// is then not the row's own top list.
#[must_use]
pub fn top_k_for(params: &SamplerParams) -> Option<usize> {
    let neutral =
        params.penalty_repeat == 1.0 && params.penalty_freq == 0.0 && params.penalty_present == 0.0;
    if !neutral {
        return None;
    }
    Some(if params.temperature <= 0.0 {
        1
    } else {
        chain_k(params)
    })
}

/// [`sample_token`] from the row's candidates alone (S05-R014): `candidates` are the row's first `top_k_for(params)`
/// candidates (fewer when the row has fewer) as (value, id) in the selection order (larger value first, lower id on
/// ties; NaN and -inf left out), and `n_vocab` the row's length. The same token as [`sample_token`] on the full row with
/// any history, because the penalties are neutral.
///
/// # Errors
/// Invalid parameters, penalties that are not neutral, or an empty vocabulary.
pub fn sample_token_top(
    candidates: &[(f32, u32)],
    n_vocab: usize,
    params: &SamplerParams,
    row: u64,
) -> Result<u32, SamplerError> {
    params.validate()?;
    if n_vocab == 0 {
        return Err(SamplerError::EmptyVocab);
    }
    let Some(want) = top_k_for(params) else {
        return Err(SamplerError::BadParam {
            name: "penalty",
            why: "the candidate list needs neutral penalties",
        });
    };
    if params.temperature <= 0.0 {
        // greedy: the first candidate; 0 when the row has none (as `greedy_plain`)
        return Ok(candidates.first().map_or(0, |c| c.1));
    }
    let k = want.min(n_vocab);
    let top: Vec<(f32, usize)> = candidates
        .iter()
        .take(k)
        .map(|&(v, id)| (v, id as usize))
        .collect();
    let (ids, ex) = chain_from_top(top, k, params);
    Ok(draw_from(&ids, &ex, params, row))
}

/// The draw of [`sample_token`] over the kept candidates `(ids, ex)` (S05-R007, S05-R010).
fn draw_from(ids: &[usize], ex: &[f64], params: &SamplerParams, row: u64) -> u32 {
    let last = ids.last().copied().unwrap_or(0);
    let draw = params.counter.wrapping_add(row);
    if params.gumbel {
        // S05-R010: argmax of p_i / E_i over the kept candidates; the first wins ties (strict `>`), best starts at -1
        let mut best = -1.0f64;
        let mut pick = last;
        for (e, &id) in ex.iter().zip(ids) {
            let r = e / gumbel_exp(params.seed, draw, id as u32);
            if r > best {
                best = r;
                pick = id;
            }
        }
        return pick as u32;
    }
    let u = f64::from(philox_uniform(params.seed, draw));
    pick_index(ex, u).map_or(u32::try_from(last).unwrap_or(0), |i| ids[i] as u32)
}

/// The inverse-CDF pick of the sampler's tail (S05-R007) over the list `(ids, ex)`, drawn with `u` in `[0, 1)`: the
/// first entry whose cumulative probability passes `u` wins, the last entry on a rounding miss. Exposed for the
/// coupled drafter (S06-R020/R021), which samples from a list it keeps itself.
#[must_use]
pub fn pick_from_distribution(ids: &[u32], ex: &[f64], u: f64) -> u32 {
    match pick_index(ex, u) {
        Some(i) => ids.get(i).copied().unwrap_or(0),
        None => ids.last().copied().unwrap_or(0),
    }
}

/// The inverse-CDF index over `ex` (the shared core of [`pick_from_distribution`] and the sampler's tail).
fn pick_index(ex: &[f64], u: f64) -> Option<usize> {
    let mut cum = 0.0f64;
    for (i, e) in ex.iter().enumerate() {
        cum += e;
        if u < cum {
            return Some(i);
        }
    }
    None
}

/// Penalty-history rows for a verify window: row `t` is the last `h` tokens of `tail ++ window[..=t]` (most recent last,
/// `-1` in unused front slots), i.e. exactly the history plain decode counts when it picks the token after `window[t]`.
#[must_use]
pub fn penalty_rows(tail: &[i32], window: &[i32], h: usize) -> Vec<Vec<i32>> {
    (0..window.len())
        .map(|t| {
            let avail: Vec<i32> = tail.iter().chain(&window[..=t]).copied().collect();
            let take = avail.len().min(h);
            let mut row = vec![-1; h - take];
            row.extend_from_slice(&avail[avail.len() - take..]);
            row
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one-value-at-a-time selection `top_candidates` must equal (the loop before S05-R013).
    fn top_oracle(
        logits: &[f32],
        history: &[i32],
        params: &SamplerParams,
        k: usize,
    ) -> Vec<(f32, usize)> {
        let penalised = penalised_logits(logits, history, params);
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
        for v in 0..logits.len() {
            let s = penalised(v);
            if s.is_nan() || s == f32::NEG_INFINITY {
                continue;
            }
            if top.len() == k && !before((s, v), top[k - 1]) {
                continue;
            }
            let at = top.partition_point(|&e| before(e, (s, v)));
            top.insert(at, (s, v));
            top.truncate(k);
        }
        top
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    fn bits(top: &[(f32, usize)]) -> Vec<(u32, usize)> {
        top.iter().map(|&(v, i)| (v.to_bits(), i)).collect()
    }

    // covers S05-R013
    #[test]
    fn the_candidates_are_the_one_at_a_time_selection_bit_for_bit() {
        let mut rng = Rng(0x5eed_1234_abcd_0001);
        let mut cases = 0;
        for n in [
            1usize, 5, 63, 64, 65, 255, 256, 257, 1000, 4096, 70_001, 248_320,
        ] {
            for mode in 0..7 {
                let logits: Vec<f32> = (0..n)
                    .map(|i| {
                        let u = (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
                        match mode {
                            // continuous
                            0 => u * 40.0 - 20.0,
                            // few levels: heavy ties across chunks
                            1 => (u * 4.0).floor(),
                            // all equal
                            2 => 1.5,
                            // NaN, -inf, +inf, -0 and +0 among values
                            3 => match rng.next() % 8 {
                                0 => f32::NAN,
                                1 => f32::NEG_INFINITY,
                                2 => f32::INFINITY,
                                3 => -0.0,
                                4 => 0.0,
                                _ => u - 0.5,
                            },
                            // every value masked
                            4 => f32::NEG_INFINITY,
                            // rising: every chunk beats the last (no chunk can be skipped)
                            5 => i as f32 * 1e-3,
                            // falling: the first chunk holds the best values
                            _ => -(i as f32),
                        }
                    })
                    .collect();
                let history: Vec<i32> = (0..64).map(|i| (i * 7919) % n as i32).collect();
                for k in [1usize, 2, 20, 63, 64] {
                    let k = k.min(n);
                    for penalised in [false, true] {
                        let p = SamplerParams {
                            temperature: 1.0,
                            penalty_repeat: if penalised { 1.3 } else { 1.0 },
                            penalty_last_n: 64,
                            ..SamplerParams::default()
                        };
                        assert_eq!(
                            bits(&top_candidates(&logits, &history, &p, k)),
                            bits(&top_oracle(&logits, &history, &p, k)),
                            "n {n} mode {mode} k {k} penalised {penalised}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert!(cases > 700, "{cases}");
    }

    // covers S05-R014
    #[test]
    fn the_candidate_list_samples_the_token_the_full_row_does() {
        let mut rng = Rng(0x7091_5a3b_0c0d_e001);
        let mut checks = 0;
        let grid = [
            SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
            SamplerParams {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..SamplerParams::default()
            },
            SamplerParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                ..SamplerParams::default()
            },
            SamplerParams {
                temperature: 0.7,
                top_k: 64,
                top_p: 0.5,
                min_p: 0.05,
                ..SamplerParams::default()
            },
            SamplerParams {
                temperature: 1.5,
                top_k: 100,
                top_p: 0.9,
                min_keep: 5,
                ..SamplerParams::default()
            },
            SamplerParams {
                temperature: 1.0,
                top_k: 3,
                gumbel: true,
                ..SamplerParams::default()
            },
            SamplerParams {
                temperature: 1e-30,
                top_k: 8,
                ..SamplerParams::default()
            },
        ];
        for n in [1usize, 3, 20, 63, 64, 65, 1000, 248_320] {
            for mode in 0..5 {
                let logits: Vec<f32> = (0..n)
                    .map(|_| {
                        let u = (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
                        match mode {
                            0 => u * 30.0 - 10.0,
                            1 => (u * 3.0).floor(),
                            2 => match rng.next() % 5 {
                                0 => f32::NEG_INFINITY,
                                1 => -0.0,
                                2 => 0.0,
                                _ => u,
                            },
                            3 => f32::NEG_INFINITY,
                            _ => 2.0,
                        }
                    })
                    .collect();
                let history: Vec<i32> = (0..32).map(|i| (i * 13) % n as i32).collect();
                for (pi, base) in grid.iter().enumerate() {
                    for row in 0..3u64 {
                        let p = SamplerParams {
                            seed: 11 + row,
                            counter: 5 * row,
                            ..*base
                        };
                        let k = top_k_for(&p).expect("neutral");
                        let cands: Vec<(f32, u32)> =
                            top_candidates(&logits, &history, &p, k.min(n))
                                .into_iter()
                                .map(|(v, id)| (v, id as u32))
                                .collect();
                        assert_eq!(
                            sample_token_top(&cands, n, &p, row).expect("top"),
                            sample_token(&logits, &history, &p, row).expect("full"),
                            "n {n} mode {mode} params {pi} row {row}"
                        );
                        checks += 1;
                    }
                }
            }
        }
        assert!(checks > 800, "{checks}");
        // penalties: no list
        let p = SamplerParams {
            penalty_repeat: 1.1,
            ..SamplerParams::default()
        };
        assert_eq!(top_k_for(&p), None);
        assert!(sample_token_top(&[(1.0, 0)], 4, &p, 0).is_err());
    }
}
