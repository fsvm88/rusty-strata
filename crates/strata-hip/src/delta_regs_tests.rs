//! The CPU-order delta rule (`k_gdn_delta_rows_regs`: one state row per thread, held in registers) keeps its recorded bits in all
//! three of its forms (the plain prompt launch, the rewind-snapshot launch and the one-token gated-norm epilogue): a change to how the
//! kernel loads or schedules its operands, not to its arithmetic, must leave every output, state and snapshot bit as it was. The
//! ignored probe times the plain launch at Qwen4-35B-A3B's shape (32 value heads over 16 key heads, a 4,096-row prompt chunk).
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, f32_buffer, f32_buffer_of};

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

/// FNV-1a over the bit patterns.
fn hash(xs: &[f32]) -> u64 {
    xs.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// One fixed input: `rows` token rows of conv outputs (q, k, v), decay inputs, betas and a starting state.
struct Input {
    n_v: usize,
    n_k: usize,
    rows: usize,
    stride: usize,
    conv: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    state: Vec<f32>,
}

impl Input {
    fn new(n_v: usize, n_k: usize, rows: usize, seed: u32) -> Self {
        let hd = 128;
        let stride = (2 * n_k + n_v) * hd;
        let mut r = Lcg(seed);
        // q and k scaled as the model's l2-normalised rows are (unit length over 128 values)
        let conv = (0..rows * stride)
            .map(|i| {
                let u = r.unit();
                if i % stride < 2 * n_k * hd {
                    u * 0.15
                } else {
                    u
                }
            })
            .collect();
        let g = (0..rows * n_v).map(|_| -0.2 * (1.0 + r.unit())).collect();
        let beta = (0..rows * n_v).map(|_| 0.5 + 0.4 * r.unit()).collect();
        let state = (0..n_v * hd * hd).map(|_| 0.1 * r.unit()).collect();
        Self {
            n_v,
            n_k,
            rows,
            stride,
            conv,
            g,
            beta,
            state,
        }
    }

    fn offs(&self) -> (usize, usize, usize) {
        (0, self.n_k * 128, 2 * self.n_k * 128)
    }
}

/// The hashes of the plain launch (output, state), the snapshot launch (output, state, snapshots) and the epilogue launch (output,
/// state) on the inputs of the test below, recorded with the kernel before its operand loads were pipelined.
const GOLDEN: [u64; 7] = [
    0x6190_7cf3_ede7_9591,
    0x116f_7b7e_7d7c_4513,
    0x6190_7cf3_ede7_9591,
    0x116f_7b7e_7d7c_4513,
    0x0236_2919_0c09_3d06,
    0x113c_38ed_8bf4_3d2e,
    0x6bbc_5bea_655a_94f3,
];

// covers S19-R130, S19-R143
#[test]
fn the_cpu_order_delta_rule_keeps_its_recorded_bits_in_all_three_forms() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let x = Input::new(6, 3, 41, 0x5eed_0130);
    let (n_v, hd) = (x.n_v, 128usize);
    let n_out = x.rows * n_v * hd;
    let cb = f32_buffer_of(&hip, &x.conv).expect("conv");
    let gb = f32_buffer_of(&hip, &x.g).expect("g");
    let bb = f32_buffer_of(&hip, &x.beta).expect("beta");

    let (s1, o1) = (
        f32_buffer_of(&hip, &x.state).expect("s1"),
        f32_buffer(&hip, n_out).expect("o1"),
    );
    hip.gdn_delta_rows(
        &s1,
        &cb,
        x.offs(),
        x.stride,
        &gb,
        &bb,
        &o1,
        n_v,
        x.n_k,
        hd,
        x.rows,
    )
    .expect("plain");

    let (s2, o2) = (
        f32_buffer_of(&hip, &x.state).expect("s2"),
        f32_buffer(&hip, n_out).expect("o2"),
    );
    let snap = f32_buffer(&hip, x.rows * n_v * hd * hd).expect("snap");
    hip.gdn_delta_rows_snap(
        (&s2, &cb),
        x.offs(),
        x.stride,
        (&gb, &bb, &o2),
        (n_v, x.n_k),
        x.rows,
        &snap,
    )
    .expect("snap");

    // the epilogue form: one token (the first row of the input), the gated head norm applied to its output
    let mut r = Lcg(0x5eed_0131);
    let z: Vec<f32> = (0..n_v * hd).map(|_| r.unit()).collect();
    let normw: Vec<f32> = (0..hd).map(|_| 1.0 + 0.2 * r.unit()).collect();
    let (zb, nb) = (
        f32_buffer_of(&hip, &z).expect("z"),
        f32_buffer_of(&hip, &normw).expect("normw"),
    );
    let (s3, o3) = (
        f32_buffer_of(&hip, &x.state).expect("s3"),
        f32_buffer(&hip, n_v * hd).expect("o3"),
    );
    let (q_off, k_off, v_off) = x.offs();
    hip.gdn_delta_norm_gate(
        (&s3, &cb),
        (q_off, k_off, v_off, x.stride),
        (&gb, &bb, &zb, &nb),
        (1e-6, true),
        &o3,
        (n_v, x.n_k),
    )
    .expect("epilogue");
    // S19-R143: the same launch writing the Q8_1 row of its output too; the floats and the state are the epilogue form's,
    // and the row is the native quantiser's bytes on those floats
    let (s4, o4) = (
        f32_buffer_of(&hip, &x.state).expect("s4"),
        f32_buffer(&hip, n_v * hd).expect("o4"),
    );
    let qbytes = Hip::q8_1_bytes(n_v * hd, 1);
    let (q4, qref) = (
        hip.buffer(&vec![0u8; qbytes]).expect("q4"),
        hip.buffer(&vec![0u8; qbytes]).expect("qref"),
    );
    hip.gdn_delta_norm_gate_q81(
        (&s4, &cb),
        (q_off, k_off, v_off, x.stride),
        (&gb, &bb, &zb, &nb),
        (1e-6, true),
        (&o4, Some(&q4)),
        (n_v, x.n_k),
    )
    .expect("epilogue q81");
    hip.quantize_q8_1_native(&o4, &qref, n_v * hd)
        .expect("native quantiser");
    hip.sync().expect("sync");
    assert_eq!(
        hip.download_f32(&o4, n_v * hd).unwrap(),
        hip.download_f32(&o3, n_v * hd).unwrap(),
        "the Q8_1 epilogue changed the floats"
    );
    assert_eq!(
        hip.download_f32(&s4, x.state.len()).unwrap(),
        hip.download_f32(&s3, x.state.len()).unwrap(),
        "the Q8_1 epilogue changed the state"
    );
    assert_eq!(
        hip.download(&q4, qbytes).unwrap(),
        hip.download(&qref, qbytes).unwrap(),
        "the epilogue's Q8_1 row is not the native quantiser's"
    );

    let n_state = x.state.len();
    let got = [
        hash(&hip.download_f32(&o1, n_out).unwrap()),
        hash(&hip.download_f32(&s1, n_state).unwrap()),
        hash(&hip.download_f32(&o2, n_out).unwrap()),
        hash(&hip.download_f32(&s2, n_state).unwrap()),
        hash(&hip.download_f32(&snap, x.rows * n_state).unwrap()),
        hash(&hip.download_f32(&o3, n_v * hd).unwrap()),
        hash(&hip.download_f32(&s3, n_state).unwrap()),
    ];
    // the plain and snapshot launches run the same recurrence
    assert_eq!(got[0], got[2], "the snapshot launch's output differs");
    assert_eq!(got[1], got[3], "the snapshot launch's state differs");
    assert_eq!(got, GOLDEN, "the delta rule's bits changed (now {got:#x?})");
}

/// Times the plain launch at Qwen4-35B-A3B's shape. Run alone:
/// `cargo test -p strata-hip --release --lib delta_regs_tests::probe -- --ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_delta_rule_time_at_the_qwen4_shape() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let x = Input::new(32, 16, 4096, 0x5eed_0132);
    let (n_v, hd) = (x.n_v, 128usize);
    let n_out = x.rows * n_v * hd;
    let cb = f32_buffer_of(&hip, &x.conv).expect("conv");
    let gb = f32_buffer_of(&hip, &x.g).expect("g");
    let bb = f32_buffer_of(&hip, &x.beta).expect("beta");
    let s = f32_buffer_of(&hip, &x.state).expect("state");
    let o = f32_buffer(&hip, n_out).expect("out");
    let run_on = |s: &crate::Buffer| {
        hip.gdn_delta_rows(
            s,
            &cb,
            x.offs(),
            x.stride,
            &gb,
            &bb,
            &o,
            n_v,
            x.n_k,
            hd,
            x.rows,
        )
        .expect("launch");
    };
    let run = || run_on(&s);
    // a second of launches first, so the clocks have ramped up before the timed ones
    let warm = std::time::Instant::now();
    let mut launches = 0u32;
    while warm.elapsed().as_secs_f64() < 1.0 {
        run();
        hip.sync().expect("sync");
        launches += 1;
    }
    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        run();
    }
    hip.sync().expect("sync");
    let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
    eprintln!("({launches} warm-up launches)");
    // the bits of one launch from the fixed start state
    let s0 = f32_buffer_of(&hip, &x.state).expect("state");
    run_on(&s0);
    hip.sync().expect("sync");
    let fold = hash(&hip.download_f32(&o, n_out).unwrap())
        ^ hash(&hip.download_f32(&s0, x.state.len()).unwrap()).rotate_left(1);
    eprintln!(
        "delta rule, {n_v} heads x {} rows: {ms:.3} ms a launch ({:.3} us a row); fold {fold:016x}",
        x.rows,
        ms * 1e3 / x.rows as f64
    );
}
