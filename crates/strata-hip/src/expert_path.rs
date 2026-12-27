//! How a `qwen4exp` step runs a layer's routed experts: the choice, apart from the launches.
use crate::mat::CHUNK_ROWS;

/// What the choice needs to know of a layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Experts {
    /// Experts a token is routed to.
    pub(crate) used: usize,
    /// The width of the input and of an expert.
    pub(crate) e: usize,
    pub(crate) n_ff: usize,
    /// The gate and the up matrix both read a `Q8_K` row.
    pub(crate) q8k: bool,
    /// The gate and the up matrix run as one launch ([`crate::mat::Mat::pairs_with`]).
    pub(crate) pairs: bool,
    /// The down matrix reads a `Q8_0` row.
    pub(crate) down_q80: bool,
}

/// How the engine is set up for the step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mode {
    /// The most rows of a verify window that run token by token.
    pub(crate) window_seq: usize,
    /// Such a window may overlap the shared expert (`STRATA_WINDOW_OVERLAP`).
    pub(crate) window_overlap: bool,
    /// The host expert cache is on: the routed ids come back to the host.
    pub(crate) host_cache: bool,
    /// The CPU pool takes some experts.
    pub(crate) cpu_pool: bool,
    /// The activations are recorded or changed (`STRATA_DUMP_ACT`, `STRATA_EMU_UP_TAU`).
    pub(crate) probed: bool,
}

/// The choice for a step of `n` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpertPath {
    /// One token whose experts are the rows of one launch per matrix.
    pub(crate) one: bool,
    /// [`Self::one`] with the ids read back on the way: the publish counts them.
    pub(crate) one_cached: bool,
    /// A verify window whose experts run token by token.
    pub(crate) window: bool,
    /// The shared expert runs while the ids come back.
    pub(crate) overlap: bool,
    /// The CPU pool takes part.
    pub(crate) pool: bool,
    /// One `Q8_K` row of the input serves the gate and the up matrix.
    pub(crate) q8k_row: bool,
}

impl ExpertPath {
    pub(crate) fn of(n: usize, x: &Experts, m: &Mode) -> Self {
        let slots_fit = x.used <= CHUNK_ROWS;
        let q8k_row = x.q8k && x.e.is_multiple_of(256);
        let one = n == 1 && slots_fit;
        let one_cached = one && m.host_cache;
        let window = n > 1
            && n <= m.window_seq
            && slots_fit
            && !m.probed
            && q8k_row
            && x.pairs
            && x.down_q80
            && x.n_ff.is_multiple_of(8)
            && (x.used * x.n_ff).is_multiple_of(32);
        Self {
            one,
            one_cached,
            window,
            overlap: one_cached || window && m.host_cache && m.window_overlap && !m.cpu_pool,
            pool: one_cached && m.cpu_pool && !m.probed,
            q8k_row,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ExpertPath, Experts, Mode};

    const X: Experts = Experts {
        used: 8,
        e: 2048,
        n_ff: 512,
        q8k: true,
        pairs: true,
        down_q80: true,
    };
    const M: Mode = Mode {
        window_seq: 8,
        window_overlap: true,
        host_cache: true,
        cpu_pool: false,
        probed: false,
    };

    #[test]
    fn the_rows_choose_between_one_token_a_window_and_a_chunk() {
        for (n, one, window) in [
            (1, true, false),
            (2, false, true),
            (8, false, true),
            (9, false, false),
        ] {
            let p = ExpertPath::of(n, &X, &M);
            assert_eq!(
                (p.one, p.window, p.overlap),
                (one, window, one || window),
                "{n}"
            );
        }
        for (used, fits) in [(16, true), (17, false)] {
            let x = Experts { used, ..X };
            assert_eq!(ExpertPath::of(1, &x, &M).one, fits, "{used}");
            assert_eq!(ExpertPath::of(2, &x, &M).window, fits, "{used}");
        }
    }

    #[test]
    fn a_window_needs_matrices_that_pair_and_whole_blocks() {
        for x in [
            Experts { q8k: false, ..X },
            Experts { pairs: false, ..X },
            Experts {
                down_q80: false,
                ..X
            },
            Experts { e: 2047, ..X },
            Experts { n_ff: 516, ..X },
            // whole eights, but the slots together are not whole blocks of 32
            Experts {
                used: 3,
                n_ff: 520,
                ..X
            },
        ] {
            let p = ExpertPath::of(4, &x, &M);
            assert!(!p.window && !p.overlap, "{x:?}");
            assert!(ExpertPath::of(1, &x, &M).one, "{x:?}");
        }
        assert!(!ExpertPath::of(4, &X, &Mode { probed: true, ..M }).window);
    }

    #[test]
    fn what_reads_the_ids_back_needs_the_host_cache() {
        for bits in 0..16u8 {
            let m = Mode {
                window_overlap: bits & 1 != 0,
                host_cache: bits & 2 != 0,
                cpu_pool: bits & 4 != 0,
                probed: bits & 8 != 0,
                ..M
            };
            for n in [1, 4, 100] {
                let p = ExpertPath::of(n, &X, &m);
                assert!(
                    !p.overlap || m.host_cache && (p.one || p.window),
                    "{n} {m:?}"
                );
                assert!(!p.pool || p.one_cached && p.overlap, "{n} {m:?}");
                assert_eq!(p.pool, n == 1 && m.host_cache && m.cpu_pool && !m.probed);
            }
            // a window leaves the pool alone, so its experts are the device's: it does not overlap when a pool is set up
            assert!(!(m.cpu_pool && ExpertPath::of(4, &X, &m).overlap), "{m:?}");
        }
    }
}
