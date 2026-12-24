//! S27-R010 without a device: a mock offload that does its share with the CPU's own code and fails wherever the trait lets
//! it. Whatever fails, the logits are the CPU engine's.
#![allow(missing_docs)]
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::linear::Matrix;
use strata_engine::nemochonk::{NemoChonk, relu_sq_clamped};
use strata_engine::offload::{ExpertRuns, Experts, Job, MatvecOffload, Stack, Stored, register};
use strata_gguf::{GgmlType, GgufSet};

const TOKENS: [u32; 40] = {
    let mut t = [0; 40];
    let mut i = 0;
    while i < 40 {
        t[i] = (i as u32 * 7 + 3) % 90;
        i += 1;
    }
    t
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Matvec,
    Group,
    Ffn,
    Experts,
}

/// How [`MatvecOffload::experts`] fails.
#[derive(Clone, Copy, Debug)]
enum Way {
    /// Not taken, `rest` not called.
    None,
    /// Held, run beside `rest`, and no values.
    NoValues,
}

struct Mock {
    fails: Option<Method>,
    /// Every how many calls of that method one fails.
    every: usize,
    way: Way,
    /// Which experts it holds: those below this index.
    holds: usize,
    calls: [AtomicUsize; 4],
    failed: AtomicUsize,
    done: AtomicUsize,
}

thread_local! {
    /// The mock's own products must not come back to it.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

fn product(data: &[u8], ty: GgmlType, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    INSIDE.with(|i| i.set(true));
    let m = Matrix::new(data, ty, rows, cols).unwrap();
    for (x, out) in x.chunks(cols).zip(out.chunks_mut(rows)) {
        m.matvec(x, out);
    }
    INSIDE.with(|i| i.set(false));
}

impl Mock {
    fn new(fails: Option<Method>, every: usize, way: Way, holds: usize) -> Arc<Self> {
        Arc::new(Self {
            fails,
            every,
            way,
            holds,
            calls: [const { AtomicUsize::new(0) }; 4],
            failed: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        })
    }

    /// Whether this call of `method` works.
    fn works(&self, method: Method) -> bool {
        let n = self.calls[method as usize].fetch_add(1, Ordering::Relaxed);
        let ok = self.fails != Some(method) || n % self.every != self.every - 1;
        let count = if ok { &self.done } else { &self.failed };
        count.fetch_add(1, Ordering::Relaxed);
        ok
    }
}

impl MatvecOffload for Mock {
    fn experts(&self, job: &Experts<'_>, rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
        let ok = self.works(Method::Experts);
        if !ok && matches!(self.way, Way::None) {
            return None;
        }
        let held: Vec<bool> = job.ids.iter().map(|&e| e < self.holds).collect();
        rest(&held);
        if !ok {
            return Some((held, None));
        }
        let one = |s: &Stack<'_>, e: usize, x: &[f32], out: &mut [f32]| {
            let per = s.data.len() / s.n;
            product(
                &s.data[e * per..(e + 1) * per],
                s.ty,
                s.rows,
                s.cols,
                x,
                out,
            );
        };
        let mut out = vec![f32::NAN; job.ids.len() * job.down.rows];
        for (((o, &e), &t), _) in out
            .chunks_mut(job.down.rows)
            .zip(job.ids)
            .zip(job.token)
            .zip(&held)
            .filter(|(_, h)| **h)
        {
            let mut h = vec![0f32; job.up.rows];
            let x = &job.x[t * job.up.cols..(t + 1) * job.up.cols];
            one(&job.up, e, x, &mut h);
            relu_sq_clamped(&mut h);
            one(&job.down, e, &h, o);
        }
        Some((held, Some(out)))
    }

    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        if INSIDE.with(Cell::get) || !self.works(Method::Matvec) {
            return false;
        }
        product(data, ty, rows, cols, x, out);
        true
    }

    fn matvec_group(&self, jobs: &mut [Job<'_>], x: &[f32]) -> bool {
        if !self.works(Method::Group) {
            return false;
        }
        for j in jobs {
            product(j.data, j.ty, j.rows, j.cols, x, j.out);
        }
        true
    }

    fn ffn(
        &self,
        up: Stored<'_>,
        down: Stored<'_>,
        x: &[f32],
        _inv: f32,
        _clamp: f32,
        out: &mut [f32],
    ) -> bool {
        if !self.works(Method::Ffn) {
            return false;
        }
        let mut h = vec![0f32; x.len() / up.cols * up.rows];
        product(up.data, up.ty, up.rows, up.cols, x, &mut h);
        relu_sq_clamped(&mut h);
        product(down.data, down.ty, down.rows, down.cols, &h, out);
        true
    }
}

/// The logits of every token: a chunk over the 32-token boundary, then one token at a time.
fn run(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mut st = m.new_state_with(KvFormat::F32);
    let all = m.forward_batch_all(&mut st, &TOKENS[..35]).unwrap();
    let mut out: Vec<Vec<u32>> = all.chunks(all.len() / 35).map(bits).collect();
    out.extend(
        TOKENS[35..]
            .iter()
            .map(|&t| bits(&m.forward(&mut st, t).unwrap())),
    );
    out
}

fn check(set: &GgufSet) {
    let m = NemoChonk::load(set).unwrap();
    let want = run(&m);
    let mut cases = vec![(None, 1, Way::None, 8), (None, 1, Way::None, 4)];
    for every in [1, 2, 5] {
        for method in [Method::Matvec, Method::Group, Method::Ffn] {
            cases.push((Some(method), every, Way::None, 8));
        }
        for holds in [0, 4, 8] {
            cases.push((Some(Method::Experts), every, Way::None, holds));
            cases.push((Some(Method::Experts), every, Way::NoValues, holds));
        }
    }
    for case @ (fails, every, way, holds) in cases {
        let mock = Mock::new(fails, every, way, holds);
        let reg = register(mock.clone());
        let got = run(&m);
        drop(reg);
        let failed = mock.failed.load(Ordering::Relaxed);
        assert_eq!(failed > 0, fails.is_some(), "{case:?}: {failed} failures");
        assert!(mock.done.load(Ordering::Relaxed) > 0, "{case:?}: unused");
        for (p, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(a == b, "{case:?}: position {p} differs");
        }
        assert_eq!(want.len(), got.len());
    }
}

// covers S27-R010; one test, because the registry is the process's
#[test]
fn whatever_an_offload_fails_at_the_logits_are_the_cpu_engines() {
    for bytes in [
        common::tiny_nemochonk_mxfp4(5),
        common::tiny_nemochonk_q8(7),
        // F32 experts have no integer kernel, so no quantised activation to share
        common::tiny_nemochonk_with(3, &[]),
    ] {
        with_bytes(&bytes, check);
    }
}
