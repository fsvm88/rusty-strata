//! Which launches mix the hyper-connection streams of a `qwen4exp` block (down, up, stream sum, inject): the choice, apart from the
//! launches (`model4::hc_mix_rows`).
use strata_gguf::GgmlType;

use crate::mat::Mat;

/// What the choice needs to know of a projection.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Proj {
    pub(crate) kind: GgmlType,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    /// A scaled silu can ride on its write ([`Mat::silu_epilogue_ok`]).
    pub(crate) silu: bool,
    /// It reads a `Q8_0` row ([`Mat::needs_q8_0_input`]).
    pub(crate) q80: bool,
    /// It takes a native `Q8_1` row ([`Mat::fast_q81_ok`]).
    pub(crate) q81: bool,
}

impl From<&Mat> for Proj {
    fn from(m: &Mat) -> Self {
        Self {
            kind: m.kind(),
            cols: m.cols(),
            rows: m.rows(),
            silu: m.silu_epilogue_ok(),
            q80: m.needs_q8_0_input(),
            q81: m.fast_q81_ok(),
        }
    }
}

/// The down projection and the scaled silu of the rank vector after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Down {
    /// The silu rides on the matvec's write.
    Silu,
    /// One token, on the `Q8_1` row that the combine+norm launch wrote.
    Q81,
    /// On the f32 rows.
    Rows,
}

/// The up projection, with the silu when that has not run yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Up {
    /// Silu, up, stream sum and inject: the silu's own launch and one for the rest.
    SumInject,
    /// Silu and up in one launch (S19-R147).
    SiluQ80,
    /// The silu writes the `Q8_1` row that up reads.
    Q81,
    /// Silu (unless [`Down::Silu`]) and up on the f32 rows.
    Rows,
}

/// Where the inject projection runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Inject {
    /// There is none: its output is zero.
    Zero,
    /// In a chunk right after down: both read one fp16 copy of the streams (S19-R127).
    AfterDown,
    /// Beside down, on the same `Q8_1` row (S19-R141).
    BesideDown,
    /// In the stream sum's launch ([`Up::SumInject`] or the sum with inject alone).
    InSum,
    /// After the stream sum.
    Last,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HcPath {
    pub(crate) down: Down,
    pub(crate) up: Up,
    pub(crate) inject: Inject,
}

impl HcPath {
    /// The launches for `n` rows of `hc` streams of `e` values, mixed through a rank of `rank`. `fuse`: launches may be fused with their
    /// quantisation; `combine`: the streams' norm is fused with the previous block's write-back.
    pub(crate) fn of(
        (n, fuse, combine): (usize, bool, bool),
        (e, hc, rank): (usize, usize, usize),
        (down, up, inject): (Proj, Proj, Option<Proj>),
    ) -> Self {
        let silu_on_down = down.silu && !up.q80;
        // one token whose up reads the Q8_1 row of the scaled silu
        let up_q81 =
            !silu_on_down && fuse && n == 1 && rank.is_multiple_of(32) && up.q81 && !up.q80;
        let down_q81 = up_q81
            && combine
            && e.is_multiple_of(256)
            && down.q81
            && !down.q80
            && !inject.is_some_and(|i| i.q80);
        let up_q8_0 = up.kind == GgmlType::Q8_0 && up.cols == rank;
        let in_sum = n == 1 && inject.is_some_and(|i| i.silu && i.rows == hc);
        let up = if !up_q81 {
            Up::Rows
        } else if in_sum && up_q8_0 && hc == 4 && up.rows == hc * e && (e * hc).is_multiple_of(8) {
            Up::SumInject
        } else if up_q8_0 && rank < 1024 {
            Up::SiluQ80
        } else {
            Up::Q81
        };
        let inject = match inject {
            None => Inject::Zero,
            Some(_) if n > 1 => Inject::AfterDown,
            Some(_) if in_sum => Inject::InSum,
            Some(i) if down_q81 && i.q81 && i.cols == hc * e => Inject::BesideDown,
            Some(_) => Inject::Last,
        };
        let down = if silu_on_down {
            Down::Silu
        } else if down_q81 {
            Down::Q81
        } else {
            Down::Rows
        };
        Self { down, up, inject }
    }
}

#[cfg(test)]
mod tests {
    use super::{Down, GgmlType, HcPath, Inject, Proj, Up};

    const SHAPE: (usize, usize, usize) = (2048, 4, 512);

    /// A quantised projection that takes `Q8_1` rows, as the real file's.
    fn fast(cols: usize, rows: usize) -> Proj {
        Proj {
            kind: GgmlType::Q8_0,
            cols,
            rows,
            silu: false,
            q80: false,
            q81: true,
        }
    }

    /// An fp16 projection on whose write a silu can ride.
    fn float(cols: usize, rows: usize) -> Proj {
        Proj {
            kind: GgmlType::Bf16,
            silu: true,
            q81: false,
            ..fast(cols, rows)
        }
    }

    fn layer() -> (Proj, Proj, Option<Proj>) {
        (fast(8192, 512), fast(512, 8192), Some(fast(8192, 4)))
    }

    fn path(n: usize, projs: (Proj, Proj, Option<Proj>)) -> (Down, Up, Inject) {
        let p = HcPath::of((n, true, true), SHAPE, projs);
        (p.down, p.up, p.inject)
    }

    #[test]
    fn one_token_takes_the_quantised_rows_that_other_launches_wrote() {
        let (down, up, inject) = layer();
        assert_eq!(
            path(1, layer()),
            (Down::Q81, Up::SiluQ80, Inject::BesideDown)
        );
        // an fp16 inject goes with the sum, and with up when that is Q8_0
        let bf16 = Some(float(8192, 4));
        assert_eq!(
            path(1, (down, up, bf16)),
            (Down::Q81, Up::SumInject, Inject::InSum)
        );
        let other = Proj {
            kind: GgmlType::Q6K,
            ..up
        };
        assert_eq!(
            path(1, (down, other, bf16)),
            (Down::Q81, Up::Q81, Inject::InSum)
        );
        assert_eq!(
            path(1, (down, other, inject)),
            (Down::Q81, Up::Q81, Inject::BesideDown)
        );
        assert_eq!(
            path(1, (down, up, None)),
            (Down::Q81, Up::SiluQ80, Inject::Zero)
        );
        // the silu rides on an fp16 down: nothing is left to fuse with up
        let bf_down = float(8192, 512);
        assert_eq!(
            path(1, (bf_down, up, inject)),
            (Down::Silu, Up::Rows, Inject::Last)
        );
    }

    #[test]
    fn a_q8_0_reader_or_an_unfused_step_keeps_the_plain_rows() {
        let (down, up, inject) = layer();
        let q80 = |p: Proj| Proj {
            q80: true,
            q81: false,
            ..p
        };
        let plain_down = (Down::Rows, Up::SiluQ80, Inject::Last);
        assert_eq!(path(1, (q80(down), up, inject)), plain_down);
        assert_eq!(path(1, (down, up, inject.map(q80))), plain_down);
        assert_eq!(
            path(1, (down, q80(up), inject)),
            (Down::Rows, Up::Rows, Inject::Last)
        );
        // an fp16 down does not carry the silu when up needs its Q8_0 copy
        let bf_down = float(8192, 512);
        assert_eq!(
            path(1, (bf_down, q80(up), inject)),
            (Down::Rows, Up::Rows, Inject::Last)
        );
        let of = |fuse, combine| HcPath::of((1, fuse, combine), SHAPE, layer());
        assert_eq!(
            (of(false, true).down, of(false, true).up),
            (Down::Rows, Up::Rows)
        );
        // without the write-back there is no launch that could have written down's row
        assert_eq!(
            (of(true, false).down, of(true, false).up),
            (Down::Rows, Up::SiluQ80)
        );
    }

    #[test]
    fn a_chunk_runs_the_rows_and_injects_after_down() {
        let (down, up, _) = layer();
        for n in [2, 8, 512] {
            assert_eq!(path(n, layer()), (Down::Rows, Up::Rows, Inject::AfterDown));
            let bf16 = (float(8192, 512), up, Some(float(8192, 4)));
            assert_eq!(path(n, bf16), (Down::Silu, Up::Rows, Inject::AfterDown));
            assert_eq!(path(n, (down, up, None)).2, Inject::Zero);
        }
    }

    #[test]
    fn the_shape_limits_of_the_fused_launches() {
        let of = |shape: (usize, usize, usize), bf16: bool| {
            let (e, hc, rank) = shape;
            let inject = if bf16 {
                float(e * hc, hc)
            } else {
                fast(e * hc, hc)
            };
            HcPath::of(
                (1, true, true),
                shape,
                (fast(e * hc, rank), fast(rank, e * hc), Some(inject)),
            )
        };
        assert_eq!(of((2048, 4, 992), false).up, Up::SiluQ80);
        assert_eq!(of((2048, 4, 1024), false).up, Up::Q81);
        assert_eq!(of((2048, 4, 1024), true).up, Up::SumInject);
        assert_eq!(of((2048, 3, 512), true).up, Up::SiluQ80);
        assert_eq!(of((2048, 4, 500), false).up, Up::Rows);
        assert_eq!(of((2080, 4, 512), false).down, Down::Rows);
    }

    #[test]
    fn a_fused_launch_is_never_planned_without_what_it_reads() {
        let kinds = [
            fast(0, 0),
            float(0, 0),
            Proj {
                q80: true,
                q81: false,
                ..fast(0, 0)
            },
        ];
        for (d, u, i) in (0..27).map(|k| (kinds[k / 9], kinds[k / 3 % 3], kinds[k % 3])) {
            for flags in 0..8 {
                let (n, fuse, combine) = (1 + (flags & 1), flags & 2 != 0, flags & 4 != 0);
                let down = Proj {
                    cols: 8192,
                    rows: 512,
                    ..d
                };
                let up = Proj {
                    cols: 512,
                    rows: 8192,
                    ..u
                };
                let inject = Proj {
                    cols: 8192,
                    rows: 4,
                    ..i
                };
                let p = HcPath::of((n, fuse, combine), SHAPE, (down, up, Some(inject)));
                // the Q8_1 row of the streams is written by the combine launch, for down alone
                assert!(p.down != Down::Q81 || combine && fuse && n == 1 && p.up != Up::Rows);
                assert!(p.inject != Inject::BesideDown || p.down == Down::Q81);
                assert!(p.up != Up::SumInject || p.inject == Inject::InSum);
                assert!(p.down != Down::Silu || p.up == Up::Rows);
                assert_eq!(p.inject == Inject::AfterDown, n > 1);
            }
        }
    }
}
