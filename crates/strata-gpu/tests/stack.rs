//! The multi-layer device graph (spec S19-R041..R044, S19-R039..R040): a four-layer stack with dense and MoE layers, mixed
//! weight kinds, a Q6_K head and the device argmax, run one token per submission over many tokens. Each layer is checked
//! on the device's own input (S19-R044), the routing of each MoE layer by the rule of S19-R019, the head's logits by the
//! flip-aware bounds, and the argmax by the margin rule of S19-R044 (teacher forcing: the device's token feeds both
//! sides). The CPU reference is `common/layer_ref.rs` and `common/moe_ref.rs`, built from `strata_engine` functions.

mod common;
#[path = "common/shared.rs"]
mod shared;

use common::check::{check_route, quant_flips, weights_at};
use common::layer_ref::{CpuLayer, Weights};
use common::moe_ref::{MoeCpu, Owned, RouterMode};
use common::{Rng, gpu_or_skip, kquant_rows, rel_err, unit_vec};
use shared::{END_TO_END_TOL, EPS, ROUTE_MARGIN, ROUTE_MARGIN_Q, STRICT_TOL};
use strata_engine::linear::Matrix;
use strata_engine::ops::rms_norm_weighted;
use strata_gpu::{
    AttnKinds, DenseLayer, GpuError, Head, LayerKinds, LayerShape, MoeKinds, MoeLayer, MoeShape,
    Ops, RouterType, Stack, StackLayer, WeightKind,
};

const E: usize = 512;
const NH: usize = 8;
const NKV: usize = 2;
const HD: usize = 64;
const MAX_CTX: usize = 32;
const ROPE: f32 = 10_000.0;
const FFN: usize = 512;
const NE: usize = 8;
const K: usize = 2;
const F_EXP: usize = 256;
const SHARED: usize = 256;
const VOCAB: usize = 96;
const TOKENS: usize = 24;

fn lshape(ffn: usize) -> LayerShape {
    LayerShape {
        n_embd: E,
        n_head: NH,
        n_kv_head: NKV,
        head_dim: HD,
        ffn,
        max_ctx: MAX_CTX,
        eps: EPS,
        rope_base: ROPE,
        arch: Default::default(),
    }
}

fn mshape(router: RouterType, norm: bool, shared_ffn: usize) -> MoeShape {
    MoeShape {
        layer: lshape(F_EXP),
        n_expert: NE,
        n_used: K,
        norm,
        shared_ffn,
        router,
    }
}

/// A layer's owned weights and shape, kept alive while the device and the CPU reference borrow them.
enum Built {
    Dense {
        shape: LayerShape,
        kinds: LayerKinds,
        w: Weights,
    },
    Moe {
        shape: MoeShape,
        kinds: MoeKinds,
        w: Owned,
    },
}

impl Built {
    fn spec(&self) -> StackLayer<'_> {
        match self {
            Self::Dense { shape, w, .. } => StackLayer::Dense {
                shape: *shape,
                w: w.view(),
            },
            Self::Moe { shape, w, .. } => StackLayer::Moe {
                shape: *shape,
                residency: None,
                w: w.view(),
            },
        }
    }

    fn cpu(&self) -> Cpu<'_> {
        match self {
            Self::Dense { shape, w, .. } => Cpu::Dense(Box::new(CpuLayer::new(*shape, w.view()))),
            Self::Moe { shape, w, .. } => Cpu::Moe(Box::new(MoeCpu::new(*shape, w.view()))),
        }
    }
}

enum Cpu<'a> {
    Dense(Box<CpuLayer<'a>>),
    Moe(Box<MoeCpu<'a>>),
}

/// The mixed stack of the test: dense Q8_0; MoE with an F32 router, shared expert, K kinds; dense with K kinds and IQ2_S
/// FFN; MoE with a Q8_0 router, IQ3_S and IQ2_XXS experts, no shared expert, `norm = false`.
fn build_layers(rng: &mut Rng) -> Vec<Built> {
    let moe_kinds_a = MoeKinds {
        attn: AttnKinds::all(WeightKind::Iq4Xs),
        gate: WeightKind::Q4K,
        up: WeightKind::Q4K,
        down: WeightKind::Q6K,
        sh_gate: WeightKind::Q8_0,
        sh_up: WeightKind::Q8_0,
        sh_down: WeightKind::Q8_0,
    };
    let moe_kinds_b = MoeKinds {
        attn: AttnKinds::all(WeightKind::Q8_0),
        gate: WeightKind::Iq3S,
        up: WeightKind::Iq3S,
        down: WeightKind::Iq2Xxs,
        sh_gate: WeightKind::Q8_0,
        sh_up: WeightKind::Q8_0,
        sh_down: WeightKind::Q8_0,
    };
    let sa = mshape(RouterType::F32, true, SHARED);
    let sb = mshape(RouterType::Q8_0, false, 0);
    let dense_a = LayerKinds::all(WeightKind::Q8_0);
    let dense_b = LayerKinds {
        attn: AttnKinds {
            q: WeightKind::Q4K,
            k: WeightKind::Q4K,
            v: WeightKind::Q6K,
            o: WeightKind::Q4K,
        },
        gate: WeightKind::Iq2S,
        up: WeightKind::Iq2S,
        down: WeightKind::Q5K,
    };
    let (la, lb) = (lshape(FFN), lshape(FFN));
    vec![
        Built::Dense {
            shape: la,
            kinds: dense_a,
            w: Weights::random_kinds(rng, &la, dense_a),
        },
        Built::Moe {
            shape: sa,
            kinds: moe_kinds_a,
            w: Owned::random_kinds(rng, &sa, RouterMode::Random, moe_kinds_a),
        },
        Built::Dense {
            shape: lb,
            kinds: dense_b,
            w: Weights::random_kinds(rng, &lb, dense_b),
        },
        Built::Moe {
            shape: sb,
            kinds: moe_kinds_b,
            w: Owned::random_kinds(rng, &sb, RouterMode::Random, moe_kinds_b),
        },
    ]
}

/// Index of the largest value, the lowest on equal values, and the gap to the second largest (the CPU greedy rule).
fn cpu_argmax(v: &[f32]) -> (usize, f64) {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    let second = v
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != best)
        .map(|(_, &x)| f64::from(x))
        .fold(f64::NEG_INFINITY, f64::max);
    (best, f64::from(v[best]) - second)
}

fn max_abs(v: &[f32]) -> f64 {
    v.iter().fold(0f64, |m, x| m.max(f64::from(x.abs())))
}

// covers S19-R041
// covers S19-R042
// covers S19-R043
// covers S19-R044
#[test]
fn stack_matches_cpu_chain_over_tokens() {
    let Some(gpu) = gpu_or_skip("stack_matches_cpu_chain_over_tokens") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5EED_0001);
    let built = build_layers(&mut rng);
    let head_norm: Vec<f32> = unit_vec(&mut rng, E)
        .iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let head_w = kquant_rows(&mut rng, WeightKind::Q6K, VOCAB, E, 2e-3);
    let emb = unit_vec(&mut rng, VOCAB * E);
    let specs: Vec<StackLayer> = built.iter().map(Built::spec).collect();
    let head = Head {
        kind: WeightKind::Q6K,
        vocab: VOCAB,
        norm: &head_norm,
        w: &head_w,
        eps: EPS,
    };
    let mut stack = Stack::new(&ops, &specs, &head, true).expect("stack");
    let mut cpus: Vec<Cpu> = built.iter().map(Built::cpu).collect();
    let head_mat = Matrix::new(&head_w, WeightKind::Q6K.ggml(), VOCAB, E).expect("head layout");

    let n_layers = built.len();
    let mut worst_out = vec![0f64; n_layers];
    let mut flip_tokens = vec![0usize; n_layers];
    let mut route_nonexact = vec![0usize; n_layers];
    let mut min_gap = vec![f64::INFINITY; n_layers];
    let mut worst_logit = 0f64;
    let mut logit_flip_tokens = 0usize;
    let mut agree = 0usize;
    let mut disagree = 0usize;
    let mut tok = 0usize;
    for t in 0..TOKENS {
        let x: Vec<f32> = emb[tok * E..(tok + 1) * E].to_vec();
        let out = stack.forward(&gpu, &x).expect("forward");
        let tr = stack.trace(&gpu).expect("trace");
        // The taps copy the shared scratch arena, so each layer's copies must sit right after that layer in the graph: a
        // trace whose copies all run after the layers would show the last layer's activations in every slot.
        assert_ne!(
            tr.layers[0].h1, tr.layers[1].h1,
            "token {t}: the per-layer h1 taps are the same buffers"
        );
        assert_ne!(
            tr.layers[0].h2, tr.layers[1].h2,
            "token {t}: the per-layer h2 taps are the same buffers"
        );
        // The routing returned by the readback is the traced one (one readback, same values).
        let moe_ids: Vec<&Vec<u32>> = tr
            .layers
            .iter()
            .filter(|l| !l.ids.is_empty())
            .map(|l| &l.ids)
            .collect();
        assert_eq!(
            out.routes.len(),
            moe_ids.len(),
            "token {t}: routes per MoE layer"
        );
        for (r, ids) in out.routes.iter().zip(&moe_ids) {
            assert_eq!(r, *ids, "token {t}: readback routing equals the trace");
        }
        // Each layer on the device's own input (the previous device output, or the embedding).
        let mut dev_in = x.clone();
        for (i, (cpu, kinds)) in cpus.iter_mut().zip(built.iter().map(kinds_of)).enumerate() {
            let dev_out = &tr.layers[i].x_out;
            match cpu {
                Cpu::Dense(c) => {
                    let (cpu_out, _, _) = c.forward(&dev_in, t as u32);
                    let st = c.stages.clone();
                    let flips = quant_flips(kinds.attn.q.act(), &st.h, &tr.layers[i].h1)
                        + quant_flips(kinds.attn.o.act(), &st.att, &tr.layers[i].att)
                        + quant_flips(kinds.gate.act(), &st.h2, &tr.layers[i].h2)
                        + quant_flips(kinds.down.act(), &st.act, &tr.layers[i].act);
                    check_layer(
                        i,
                        t,
                        flips,
                        dev_out,
                        &cpu_out,
                        &mut worst_out,
                        &mut flip_tokens,
                    );
                }
                Cpu::Moe(c) => {
                    let ids: Vec<usize> = tr.layers[i].ids.iter().map(|&v| v as usize).collect();
                    let wts = tr.layers[i].wts.clone();
                    let chain = c.chain(&dev_in, t as u32, Some((ids.as_slice(), wts.as_slice())));
                    let h2_flips = quant_flips(kinds.gate.act(), &chain.h2, &tr.layers[i].h2);
                    let flips = quant_flips(kinds.attn.q.act(), &chain.h, &tr.layers[i].h1)
                        + quant_flips(kinds.attn.o.act(), &chain.att, &tr.layers[i].att)
                        + h2_flips
                        + quant_flips(kinds.down.act(), &chain.act, &tr.layers[i].act);
                    let p = c.probs(&chain.h2);
                    let margin = if h2_flips > 0 {
                        ROUTE_MARGIN_Q
                    } else {
                        ROUTE_MARGIN
                    };
                    let rc = check_route(&p, &ids, K, margin);
                    if !rc.exact {
                        route_nonexact[i] += 1;
                    }
                    min_gap[i] = min_gap[i].min(rc.gap);
                    let want_w = weights_at(&p, &ids, built[i].norm());
                    for (a, b) in wts.iter().zip(&want_w) {
                        assert!(
                            (a - b).abs() <= 1e-4,
                            "token {t} layer {i}: device weight {a} vs CPU {b} at selection {ids:?}"
                        );
                    }
                    check_layer(
                        i,
                        t,
                        flips,
                        dev_out,
                        &chain.out,
                        &mut worst_out,
                        &mut flip_tokens,
                    );
                }
            }
            dev_in = dev_out.clone();
        }
        // The head on the device's last output, the device's own normed hidden state, and its logits.
        let last = &tr.layers[n_layers - 1].x_out;
        let mut hn = vec![0f32; E];
        rms_norm_weighted(last, &head_norm, EPS, &mut hn);
        let head_flips = quant_flips(WeightKind::Q6K.act(), &hn, &tr.head_in);
        let bound = if head_flips == 0 {
            STRICT_TOL
        } else {
            END_TO_END_TOL
        };
        if head_flips > 0 {
            logit_flip_tokens += 1;
        }
        let mut logits_cpu = vec![0f32; VOCAB];
        head_mat.matvec(&hn, &mut logits_cpu);
        assert!(
            tr.logits.iter().all(|v| v.is_finite()),
            "token {t}: the device argmax needs finite logits (WGSL leaves NaN unspecified)"
        );
        let le = rel_err(&tr.logits, &logits_cpu);
        worst_logit = worst_logit.max(le);
        assert!(
            le <= bound,
            "token {t}: logits rel err {le:.3e} over {bound:e} (head flips {head_flips})"
        );
        // The device's choice: the lowest index of the largest of its own logits, with the logit it reports.
        let (dev_best, _) = cpu_argmax(&tr.logits);
        assert_eq!(
            out.token as usize, dev_best,
            "token {t}: device argmax of its own logits"
        );
        assert_eq!(
            out.logit.to_bits(),
            tr.logits[out.token as usize].to_bits(),
            "token {t}: reported logit"
        );
        // Agreement with the CPU greedy rule. A disagreement is accepted only inside the logit bound (S19-R044).
        let (cpu_best, gap) = cpu_argmax(&logits_cpu);
        if out.token as usize == cpu_best {
            agree += 1;
        } else {
            let margin = bound * max_abs(&logits_cpu);
            assert!(
                gap < margin,
                "token {t}: argmax disagreement with a CPU gap {gap:.3e} over the margin {margin:.3e} (device {}, CPU {cpu_best})",
                out.token
            );
            disagree += 1;
            println!(
                "token {t}: accepted argmax disagreement, CPU gap {gap:.3e}, margin {margin:.3e}"
            );
        }
        tok = out.token as usize;
    }

    // The KV cache of every layer at the end, chained on the device inputs (S19-R044).
    let mut worst_kv = 0f64;
    for (i, cpu) in cpus.iter().enumerate() {
        let cache = match cpu {
            Cpu::Dense(c) => &c.cache,
            Cpu::Moe(c) => &c.cache,
        };
        let (gk, gv) = stack.kv_host(&gpu, i, TOKENS).expect("kv");
        let kv = rel_err(&gk, &cache.k.to_f32()).max(rel_err(&gv, &cache.v.to_f32()));
        worst_kv = worst_kv.max(kv);
        let bound = if flip_tokens[i] == 0 {
            STRICT_TOL
        } else {
            END_TO_END_TOL
        };
        assert!(kv <= bound, "layer {i}: KV rel err {kv:.3e} over {bound:e}");
    }

    let mem = stack.memory();
    println!(
        "stack: {n_layers} layers, {TOKENS} tokens, {} dispatches per token; greedy agreement {agree}/{} (accepted disagreements {disagree}); head flip tokens {logit_flip_tokens}",
        stack.dispatches(),
        agree + disagree
    );
    for i in 0..n_layers {
        println!(
            "  layer {i} ({}): worst end-to-end {:.2e}, flip tokens {}, routing non-exact {}, smallest gap {:.2e}",
            if built[i].is_moe() { "moe" } else { "dense" },
            worst_out[i],
            flip_tokens[i],
            route_nonexact[i],
            min_gap[i]
        );
    }
    println!(
        "  logits worst rel err {worst_logit:.2e}; KV worst {worst_kv:.2e}; memory: weights {} KB, kv {} KB, arena {} KB, per-layer {} KB",
        mem.weights / 1024,
        mem.kv / 1024,
        mem.arena / 1024,
        mem.per_layer / 1024
    );
    assert_eq!(agree + disagree, TOKENS);
}

/// The kinds of a built layer, copied out for the checks.
fn kinds_of(b: &Built) -> Kinds {
    match b {
        Built::Dense { kinds, .. } => Kinds {
            attn: kinds.attn,
            gate: kinds.gate,
            down: kinds.down,
        },
        Built::Moe { kinds, .. } => Kinds {
            attn: kinds.attn,
            gate: kinds.gate,
            down: kinds.down,
        },
    }
}

#[derive(Clone, Copy)]
struct Kinds {
    attn: AttnKinds,
    gate: WeightKind,
    down: WeightKind,
}

impl Built {
    fn is_moe(&self) -> bool {
        matches!(self, Self::Moe { .. })
    }

    fn norm(&self) -> bool {
        match self {
            Self::Moe { shape, .. } => shape.norm,
            Self::Dense { .. } => false,
        }
    }
}

/// One layer's end-to-end check (S19-R010 check 2): the bound follows the flips of its quantised stages.
fn check_layer(
    i: usize,
    t: usize,
    flips: usize,
    dev_out: &[f32],
    cpu_out: &[f32],
    worst: &mut [f64],
    flip_tokens: &mut [usize],
) {
    let err = rel_err(dev_out, cpu_out);
    let bound = if flips == 0 {
        STRICT_TOL
    } else {
        END_TO_END_TOL
    };
    if flips > 0 {
        flip_tokens[i] += 1;
    }
    worst[i] = worst[i].max(err);
    assert!(
        err <= bound,
        "token {t} layer {i}: end-to-end rel err {err:.3e} over {bound:e} (quant flips {flips})"
    );
}

// covers S19-R042
#[test]
fn argmax_device_matches_the_greedy_rule() {
    let Some(gpu) = gpu_or_skip("argmax_device_matches_the_greedy_rule") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // Hand-made cases: ties take the lowest index, also across the 256-thread stride.
    let cases: Vec<(Vec<f32>, (u32, f32))> = vec![
        (vec![1.0, 3.0, 3.0, 2.0], (1, 3.0)),
        (vec![5.0; 1000], (0, 5.0)),
        (vec![-1.0; 700], (0, -1.0)),
        (
            {
                let mut v = vec![0.0f32; 1000];
                v[300] = 9.0;
                v[700] = 9.0;
                v
            },
            (300, 9.0),
        ),
        (
            {
                let mut v = vec![-1.0f32; 1000];
                v[999] = -0.5;
                v
            },
            (999, -0.5),
        ),
        (vec![7.0], (0, 7.0)),
    ];
    for (i, (v, want)) in cases.iter().enumerate() {
        let got = ops.argmax_host(v).expect("argmax");
        assert_eq!(got, *want, "hand case {i}");
    }
    // Random logits against the CPU rule, over lengths that do and do not fill the stride.
    for (seed, n) in [
        (1u64, 1usize),
        (2, 255),
        (3, 256),
        (4, 257),
        (5, 4096),
        (6, 96),
    ] {
        let mut rng = Rng::new(0xA5_0000 + seed);
        let mut v = unit_vec(&mut rng, n);
        // Plant a tie at the top on half the seeds, so the tie rule is exercised on random data.
        if seed % 2 == 0 && n > 2 {
            let top = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            v[n - 1] = top;
        }
        let (want_i, _) = cpu_argmax(&v);
        let got = ops.argmax_host(&v).expect("argmax");
        assert_eq!(got.0 as usize, want_i, "seed {seed}, n {n}");
        assert_eq!(
            got.1.to_bits(),
            v[want_i].to_bits(),
            "seed {seed}, n {n}: value"
        );
    }
}

// covers S19-R041
// covers S19-R043
#[test]
fn stack_rejects_bad_shapes_and_contexts_with_typed_errors() {
    let Some(gpu) = gpu_or_skip("stack_rejects_bad_shapes_and_contexts_with_typed_errors") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5EED_0002);
    let la = lshape(FFN);
    let mut lb = la;
    lb.n_head = 4;
    let wa = Weights::random_kinds(&mut rng, &la, LayerKinds::all(WeightKind::Q8_0));
    let wb = Weights::random_kinds(&mut rng, &lb, LayerKinds::all(WeightKind::Q8_0));
    let norm = vec![1f32; E];
    let w_head = kquant_rows(&mut rng, WeightKind::Q6K, VOCAB, E, 2e-3);
    let head = Head {
        kind: WeightKind::Q6K,
        vocab: VOCAB,
        norm: &norm,
        w: &w_head,
        eps: EPS,
    };
    // Layers with different attention shapes: one shape per stack (S19-R041).
    let mixed = [
        StackLayer::Dense {
            shape: la,
            w: wa.view(),
        },
        StackLayer::Dense {
            shape: lb,
            w: wb.view(),
        },
    ];
    match Stack::new(&ops, &mixed, &head, false) {
        Err(GpuError::Shape(m)) => assert!(m.contains("attention shape"), "message: {m}"),
        Err(e) => panic!("want Shape, got {e:?}"),
        Ok(_) => panic!("mixed attention shapes must be refused"),
    }
    // An empty stack and an empty vocabulary.
    assert!(matches!(
        Stack::new(&ops, &[], &head, false),
        Err(GpuError::Shape(_))
    ));
    let bad_head = Head { vocab: 0, ..head };
    let one = [StackLayer::Dense {
        shape: la,
        w: wa.view(),
    }];
    assert!(matches!(
        Stack::new(&ops, &one, &bad_head, false),
        Err(GpuError::Shape(_))
    ));
    // A context of two cells: the third token is refused, and a wrong input length is refused first.
    let mut short = la;
    short.max_ctx = 2;
    let wshort = Weights::random_kinds(&mut rng, &short, LayerKinds::all(WeightKind::Q8_0));
    let layers = [StackLayer::Dense {
        shape: short,
        w: wshort.view(),
    }];
    let mut stack = Stack::new(&ops, &layers, &head, false).expect("short-context stack");
    let x = unit_vec(&mut rng, E);
    assert!(matches!(
        stack.forward(&gpu, &x[..E - 1]),
        Err(GpuError::Shape(_))
    ));
    stack.forward(&gpu, &x).expect("token 0");
    stack.forward(&gpu, &x).expect("token 1");
    match stack.forward(&gpu, &x) {
        Err(GpuError::ContextFull { pos: 2, max: 2 }) => {}
        other => panic!("want ContextFull {{ pos: 2, max: 2 }}, got {other:?}"),
    }
    assert_eq!(
        stack.pos(),
        2,
        "a refused token does not advance the position"
    );
    // The single-layer harnesses report the same typed errors.
    let mut dl = DenseLayer::new(&ops, short, &wshort.view()).expect("dense");
    dl.forward(&gpu, &x).expect("dense token");
    dl.forward(&gpu, &x).expect("dense token");
    assert!(matches!(
        dl.forward(&gpu, &x),
        Err(GpuError::ContextFull { pos: 2, max: 2 })
    ));
}

// covers S19-R039
// covers S19-R040
#[test]
fn arena_is_one_set_for_the_stack_and_the_bytes_are_measured() {
    let Some(gpu) = gpu_or_skip("arena_is_one_set_for_the_stack_and_the_bytes_are_measured") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5EED_0003);
    let built = build_layers(&mut rng);
    let norm = vec![1f32; E];
    let w_head = kquant_rows(&mut rng, WeightKind::Q6K, VOCAB, E, 2e-3);
    let head = Head {
        kind: WeightKind::Q6K,
        vocab: VOCAB,
        norm: &norm,
        w: &w_head,
        eps: EPS,
    };
    // Each layer alone, as the single-layer harnesses build it (its own arena).
    let before = gpu.created_bytes();
    let mut separate_arena = 0u64;
    {
        let mut singles: Vec<Single> = Vec::new();
        for b in &built {
            match b {
                Built::Dense { shape, w, .. } => {
                    let l = DenseLayer::new(&ops, *shape, &w.view()).expect("dense layer");
                    separate_arena += l.scratch_bytes();
                    singles.push(Single::Dense(Box::new(l)));
                }
                Built::Moe { shape, w, .. } => {
                    let l = MoeLayer::new(&ops, *shape, &w.view()).expect("moe layer");
                    separate_arena += l.scratch_bytes();
                    singles.push(Single::Moe(Box::new(l)));
                }
            }
        }
    }
    let separate_bytes = gpu.created_bytes() - before;
    // The same layers as one stack with one arena.
    let specs: Vec<StackLayer> = built.iter().map(Built::spec).collect();
    let before = gpu.created_bytes();
    let stack = Stack::new(&ops, &specs, &head, false).expect("stack");
    let stack_bytes = gpu.created_bytes() - before;
    let mem = stack.memory();
    println!(
        "4 layers as separate layers: {separate_bytes} bytes created, arenas {separate_arena} bytes; as one stack: {stack_bytes} bytes created, arena {} bytes (weights {} bytes, kv {} bytes, per-layer {} bytes)",
        mem.arena, mem.weights, mem.kv, mem.per_layer
    );
    assert!(
        mem.arena < separate_arena,
        "the shared arena ({}) must be smaller than four arenas ({separate_arena})",
        mem.arena
    );
    assert!(
        stack_bytes < separate_bytes,
        "the stack ({stack_bytes}) must allocate less than four separate layers ({separate_bytes})"
    );
}

/// The single-layer harnesses, held only to measure their device bytes.
#[allow(dead_code)]
enum Single {
    Dense(Box<DenseLayer>),
    Moe(Box<MoeLayer>),
}

// covers S19-R001
#[test]
fn one_graph_submission_per_token_and_per_chunk() {
    let Some(gpu) = gpu_or_skip("one_graph_submission_per_token_and_per_chunk") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5EED_0042);
    let built = build_layers(&mut rng);
    let head_norm: Vec<f32> = unit_vec(&mut rng, E)
        .iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let head_w = kquant_rows(&mut rng, WeightKind::Q6K, VOCAB, E, 2e-3);
    let specs: Vec<StackLayer> = built.iter().map(Built::spec).collect();
    let head = Head {
        kind: WeightKind::Q6K,
        vocab: VOCAB,
        norm: &head_norm,
        w: &head_w,
        eps: EPS,
    };
    // A device embedding, so a token id is the input (this is the path the server's dense engines take).
    let embed_rows = kquant_rows(&mut rng, WeightKind::Q4K, VOCAB, E, 2e-3);
    let embed = strata_gpu::Embedding {
        kind: strata_gpu::EmbedKind::Q4K,
        table: &embed_rows,
        vocab: VOCAB,
        tied: false,
    };
    let mut stack = Stack::new_with_embedding(&ops, &specs, &embed, &head, true).expect("stack");

    // One token: the graph is recorded into one encoder and submitted once (the readback copies are not graph
    // submissions; see `Gpu::graph_submissions`).
    for token in 0..3u32 {
        let before = gpu.graph_submissions();
        stack.forward_token(&gpu, token).expect("token");
        assert_eq!(
            gpu.graph_submissions() - before,
            1,
            "token {token} must be exactly one graph submission"
        );
    }

    // A chunk is one submission per chunk as well (S19-R106 batches the submissions, S19-R108 keeps that). A traced
    // stack has no chunked prefill (its taps are one token's), so this uses an untraced one.
    let mut chunked =
        Stack::new_with_embedding(&ops, &specs, &embed, &head, false).expect("untraced stack");
    let tokens = [3u32, 4, 5];
    let before = gpu.graph_submissions();
    chunked.prefill_tokens(&gpu, &tokens).expect("chunk");
    assert_eq!(
        gpu.graph_submissions() - before,
        1,
        "a chunk of {} tokens must be one graph submission",
        tokens.len()
    );
}
