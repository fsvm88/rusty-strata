//! Per-layer `|up|` thresholds for the `STRATA_EMU_UP_TAU` emulation of channel dropping (`strata actstat --tau-out`).
//!
//! For each layer a log-scale histogram of `|up_j|` (with the energy of `h_j = silu(gate_j) * up_j` per bin) answers two
//! questions: which threshold zeroes a chosen fraction of the channels, and how much of the intermediate energy the
//! channels at or above it keep. Thresholds are bin edges, so both answers are exact for them.

const BINS: usize = 4096;
/// log2 of the lowest and highest bin edge.
const LO: f64 = -24.0;
const HI: f64 = 8.0;

#[derive(Clone)]
struct Layer {
    count: Vec<u64>,
    energy: Vec<f64>,
    total: u64,
}

impl Layer {
    fn new() -> Self {
        Self {
            count: vec![0; BINS],
            energy: vec![0.0; BINS],
            total: 0,
        }
    }
}

/// The accumulator over all layers.
pub(crate) struct TauAcc {
    layers: Vec<Layer>,
}

/// The lower edge of bin `i` (`i == BINS` gives the top edge).
fn edge(i: usize) -> f64 {
    (LO + (HI - LO) * i as f64 / BINS as f64).exp2()
}

fn bin_of(a: f64) -> usize {
    if a <= edge(0) {
        return 0;
    }
    let x = (a.log2() - LO) / (HI - LO) * BINS as f64;
    (x.max(0.0) as usize).min(BINS - 1)
}

impl TauAcc {
    /// An empty accumulator for `n_layer` layers.
    pub(crate) fn new(n_layer: usize) -> Self {
        Self {
            layers: vec![Layer::new(); n_layer],
        }
    }

    /// One expert activation: `gate` and `up` have the same length (the expert width).
    pub(crate) fn add(&mut self, layer: usize, gate: &[f32], up: &[f32]) {
        let Some(l) = self.layers.get_mut(layer) else {
            return;
        };
        for (&g, &u) in gate.iter().zip(up) {
            if !g.is_finite() || !u.is_finite() {
                continue;
            }
            let (g, u) = (f64::from(g), f64::from(u));
            let h = g / (1.0 + (-g).exp()) * u;
            let b = bin_of(u.abs());
            l.count[b] += 1;
            l.energy[b] += h * h;
            l.total += 1;
        }
    }

    /// Per layer, the smallest bin edge `tau` such that at least `sparsity` (0..1) of the values seen have `|up| < tau`.
    pub(crate) fn taus(&self, sparsity: f64) -> Vec<f32> {
        self.layers
            .iter()
            .map(|l| {
                if l.total == 0 {
                    return 0.0;
                }
                let want = (sparsity.clamp(0.0, 1.0) * l.total as f64).ceil() as u64;
                let mut acc = 0u64;
                for (i, &c) in l.count.iter().enumerate() {
                    acc += c;
                    if acc >= want {
                        return edge(i + 1) as f32;
                    }
                }
                edge(BINS) as f32
            })
            .collect()
    }

    /// Bins whose lower edge is at or above `tau`: the channels the rule keeps.
    fn first_kept(tau: f32) -> usize {
        (0..=BINS)
            .find(|&i| edge(i) >= f64::from(tau) * (1.0 - 1e-6))
            .unwrap_or(BINS)
    }

    /// Per layer, the fraction of `sum(h^2)` kept by the rule `|up| >= tau` (1.0 when no energy was seen).
    pub(crate) fn kept_energy(&self, taus: &[f32]) -> Vec<f64> {
        self.layers
            .iter()
            .zip(taus)
            .map(|(l, &t)| {
                let all: f64 = l.energy.iter().sum();
                if all <= 0.0 {
                    return 1.0;
                }
                let from = Self::first_kept(t);
                l.energy[from.min(BINS)..].iter().sum::<f64>() / all
            })
            .collect()
    }

    /// Per layer, the fraction of values with `|up| < tau`.
    pub(crate) fn zeroed_fraction(&self, taus: &[f32]) -> Vec<f64> {
        self.layers
            .iter()
            .zip(taus)
            .map(|(l, &t)| {
                if l.total == 0 {
                    return 0.0;
                }
                let upto = Self::first_kept(t).min(BINS);
                l.count[..upto].iter().sum::<u64>() as f64 / l.total as f64
            })
            .collect()
    }
}

/// Writes the threshold file the engine reads (`strata-up-tau v1`, `n_layer N`, then one value per line).
pub(crate) fn write_taus(path: &std::path::Path, taus: &[f32]) -> std::io::Result<()> {
    use std::fmt::Write as _;
    let mut text = format!("strata-up-tau v1\nn_layer {}\n", taus.len());
    for t in taus {
        let _ = writeln!(text, "{t:.9e}");
    }
    std::fs::write(path, text)
}

/// Reads a threshold file written by [`write_taus`].
///
/// # Errors
/// The problem, as text, for a wrong header, a count that differs from the values, or a negative or non-finite value.
pub(crate) fn read_taus(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines();
    if lines.next() != Some("strata-up-tau v1") {
        return Err(format!("{}: not a strata-up-tau v1 file", path.display()));
    }
    let n: usize = lines
        .next()
        .and_then(|l| l.strip_prefix("n_layer "))
        .and_then(|v| v.trim().parse().ok())
        .ok_or_else(|| format!("{}: no n_layer line", path.display()))?;
    let taus: Vec<f32> = lines
        .map(|l| l.trim().parse::<f32>().map_err(|e| format!("{l}: {e}")))
        .collect::<Result<_, _>>()?;
    if taus.len() != n || taus.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err(format!(
            "{}: {} values for n_layer {n}, or a bad value",
            path.display(),
            taus.len()
        ));
    }
    Ok(taus)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform() -> TauAcc {
        let mut a = TauAcc::new(2);
        let up: Vec<f32> = (1..=1000).map(|i| i as f32 * 1e-3).collect();
        let gate = vec![1.0f32; up.len()];
        a.add(0, &gate, &up);
        a
    }

    #[test]
    fn the_threshold_zeroes_the_asked_fraction() {
        let a = uniform();
        let t = a.taus(0.30);
        let z = a.zeroed_fraction(&t);
        assert!((z[0] - 0.30).abs() < 0.02, "{}", z[0]);
        assert!(t[0] > 0.29 && t[0] < 0.33, "{}", t[0]);
    }

    #[test]
    fn kept_energy_falls_as_sparsity_grows() {
        let a = uniform();
        let zero = a.kept_energy(&[0.0, 0.0]);
        assert!((zero[0] - 1.0).abs() < 1e-12);
        let mut last = 1.0;
        for s in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let k = a.kept_energy(&a.taus(s))[0];
            assert!(k <= last && k > 0.0, "{s}: {k}");
            last = k;
        }
        assert!(last < 0.9);
    }

    #[test]
    fn a_layer_without_data_keeps_everything() {
        let a = uniform();
        let t = a.taus(0.5);
        assert_eq!(t[1], 0.0);
        assert!((a.kept_energy(&t)[1] - 1.0).abs() < 1e-12);
        assert_eq!(a.zeroed_fraction(&t)[1], 0.0);
    }

    #[test]
    fn bad_values_and_layers_are_ignored() {
        let mut a = TauAcc::new(1);
        a.add(5, &[1.0], &[1.0]);
        a.add(0, &[f32::NAN, 1.0], &[1.0, f32::INFINITY]);
        assert_eq!(a.taus(0.5), vec![0.0]);
    }

    #[test]
    fn the_file_has_a_header_a_count_and_one_line_per_layer() {
        let p = std::env::temp_dir().join(format!("strata-tau-{}", std::process::id()));
        write_taus(&p, &[0.5, 0.0, 1.25e-3]).expect("write");
        let text = std::fs::read_to_string(&p).expect("read");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "strata-up-tau v1");
        assert_eq!(lines[1], "n_layer 3");
        assert_eq!(lines.len(), 5);
        assert!(lines[4].parse::<f32>().is_ok());
        let back = read_taus(&p).expect("read back");
        assert_eq!(back.len(), 3);
        assert!((back[2] - 1.25e-3).abs() < 1e-9);
    }
}
