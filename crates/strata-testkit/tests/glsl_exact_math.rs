//! S27-R028: the `expf` and `logf` of `strata-vulkan/shaders/exact.glsl`, as a Rust twin that reads the shader's own tables and
//! constants, against the C library's `f32::exp` and `f32::ln` (what the CPU engine calls). The shader runs the same double
//! operations; that it does so with the same bits on a card is `strata-vulkan/tests/nemochonk_gdp_graph.rs`'s to show.
#![allow(missing_docs)]

const GLSL: &str = include_str!("../../strata-vulkan/shaders/exact.glsl");

/// The doubles of the constant or table declared as `name`, in order.
fn doubles(name: &str) -> Vec<f64> {
    let at = GLSL
        .find(&format!("const uvec2 {name}"))
        .unwrap_or_else(|| panic!("{name} is not in exact.glsl"));
    let decl = &GLSL[at..at + GLSL[at..].find(';').unwrap()];
    let words: Vec<u64> = decl
        .split("0x")
        .skip(1)
        .map(|w| u64::from_str_radix(&w[..w.find('u').unwrap()], 16).unwrap())
        .collect();
    words
        .chunks(2)
        .map(|w| f64::from_bits(w[0] | (w[1] << 32)))
        .collect()
}

struct Twin {
    expf_tab: Vec<f64>,
    logf_tab: Vec<f64>,
    invln2n: f64,
    shift: f64,
    c: [f64; 3],
    ln2: f64,
    a: [f64; 3],
}

impl Twin {
    fn new() -> Self {
        let one = |n: &str| doubles(n)[0];
        let t = Self {
            expf_tab: doubles("EXPF_TAB"),
            logf_tab: doubles("LOGF_TAB"),
            invln2n: one("EXPF_INVLN2N"),
            shift: one("EXPF_SHIFT"),
            c: [one("EXPF_C0"), one("EXPF_C1"), one("EXPF_C2")],
            ln2: one("LOGF_LN2"),
            a: [one("LOGF_A0"), one("LOGF_A1"), one("LOGF_A2")],
        };
        assert_eq!((t.expf_tab.len(), t.logf_tab.len()), (32, 32));
        t
    }

    fn expf(&self, x: f32) -> f32 {
        let ux = x.to_bits();
        let mag = ux & 0x7FFF_FFFF;
        if mag > 0x7F80_0000 {
            return x;
        }
        if mag >= 0x42B0_0000 {
            if ux == 0xFF80_0000 {
                return 0.0;
            }
            if mag == 0x7F80_0000 {
                return x;
            }
            if x > f32::from_bits(0x42B1_7217) {
                return f32::INFINITY;
            }
            if x < f32::from_bits(0xC2CF_F1B4) {
                return 0.0;
            }
        }
        let x = f64::from(x);
        let kd = self.invln2n.mul_add(x, self.shift);
        let ki = kd.to_bits() as u32;
        let r = self.invln2n.mul_add(x, -(kd - self.shift));
        let mut s = self.expf_tab[(ki % 32) as usize].to_bits();
        s = s.wrapping_add(u64::from(ki << 15) << 32);
        let p = self.c[0].mul_add(r, self.c[1]);
        let r2 = r * r;
        let y = self.c[2].mul_add(r, 1.0);
        (p.mul_add(r2, y) * f64::from_bits(s)) as f32
    }

    fn logf(&self, x: f32) -> f32 {
        let ix = x.to_bits();
        if ix == 0x3F80_0000 {
            return 0.0;
        }
        if ix & 0x7FFF_FFFF > 0x7F80_0000 || ix == 0x7F80_0000 {
            return x;
        }
        if ix << 1 == 0 {
            return f32::NEG_INFINITY;
        }
        if ix & 0x8000_0000 != 0 {
            return f32::NAN;
        }
        let tmp = ix.wrapping_sub(0x3F33_0000);
        let i = ((tmp >> 19) % 16) as usize;
        let k = (tmp as i32) >> 23;
        let iz = ix.wrapping_sub(tmp & 0xFF80_0000);
        let (invc, logc) = (self.logf_tab[2 * i], self.logf_tab[2 * i + 1]);
        let r = f64::from(f32::from_bits(iz)).mul_add(invc, -1.0);
        let y0 = f64::from(k).mul_add(self.ln2, logc);
        let r2 = r * r;
        let y = self.a[1].mul_add(r, self.a[2]);
        let y2 = self.a[0].mul_add(r2, y);
        y2.mul_add(r2, y0 + r) as f32
    }
}

/// `div_exact` of the shader from the device's estimate `at` (the bits of its `x / d`).
fn div_twin(x: f32, d: f32, at: u32) -> f32 {
    let mut best = at;
    let mut left = 0.0f64;
    for step in -3i32..=3 {
        let c = at.wrapping_add_signed(step);
        let r = (f64::from(x) - f64::from(d) * f64::from(f32::from_bits(c))).abs();
        if step == -3 || r < left {
            best = c;
            left = r;
        }
    }
    f32::from_bits(best)
}

/// `sqrt_exact` of the shader from the device's estimate `q`.
fn sqrt_twin(a: f32, mut q: u32) -> f32 {
    for _ in 0..4 {
        let v = f64::from(f32::from_bits(q));
        let down = (v + f64::from(f32::from_bits(q - 1))) * 0.5;
        let up = (v + f64::from(f32::from_bits(q + 1))) * 0.5;
        if down * down > f64::from(a) {
            q -= 1;
        } else if up * up < f64::from(a) {
            q += 1;
        } else {
            break;
        }
    }
    f32::from_bits(q)
}

// covers S27-R028
#[test]
fn the_corrections_of_division_and_root_find_the_rounded_result_from_a_poor_estimate() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut word = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as u32 & 0x7FFF_FFFF
    };
    for _ in 0..2_000_000 {
        let (x, d) = (f32::from_bits(word()), f32::from_bits(word()));
        let q = x / d;
        // the range the shader corrects (outside it, it keeps the device's quotient)
        if x.is_normal() && d.is_normal() && (1e-37..1e38).contains(&q) {
            for off in -3i32..=3 {
                let got = div_twin(x, d, q.to_bits().wrapping_add_signed(off));
                assert_eq!(
                    got.to_bits(),
                    q.to_bits(),
                    "{x:e} / {d:e}, estimate off {off}"
                );
            }
        }
        if x.is_normal() {
            let r = x.sqrt();
            for off in -3i32..=3 {
                let got = sqrt_twin(x, r.to_bits().wrapping_add_signed(off));
                assert_eq!(got.to_bits(), r.to_bits(), "sqrt {x:e}, estimate off {off}");
            }
        }
    }
}

/// The twin is of glibc's FMA builds: on a CPU or a C library without them there is nothing to compare with.
fn applies() -> bool {
    #[cfg(all(target_arch = "x86_64", target_env = "gnu"))]
    return std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("avx2");
    #[allow(unreachable_code)]
    false
}

/// Compares both functions on the bit patterns `from, from + step, ..` below `to`.
fn check(t: &Twin, from: u64, to: u64, step: u64) {
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    for bits in (from..to).step_by(step as usize) {
        let x = f32::from_bits(bits as u32);
        let (e, want) = (t.expf(x), x.exp());
        assert!(
            same(e, want),
            "expf({x:e} = {bits:#x}): {e:e}, libm {want:e}"
        );
        // a subnormal argument is outside the requirement
        if x.is_subnormal() {
            continue;
        }
        let (l, want) = (t.logf(x), x.ln());
        assert!(
            same(l, want),
            "logf({x:e} = {bits:#x}): {l:e}, libm {want:e}"
        );
    }
}

// covers S27-R028
#[test]
fn the_shaders_exp_and_log_are_the_c_librarys_on_a_sample() {
    let t = Twin::new();
    if !applies() {
        return;
    }
    check(&t, 0, 1 << 32, 1009);
    // every value around 1 and around the overflow and underflow edges of exp
    for at in [0x3F80_0000u64, 0x42B1_7217, 0xC2CF_F1B4, 0x41A0_0000] {
        check(&t, at - 50_000, at + 50_000, 1);
    }
}

// covers S27-R028
#[test]
#[ignore = "every f32: about a minute on all cores, by hand (release)"]
fn the_shaders_exp_and_log_are_the_c_librarys_on_every_f32() {
    let t = Twin::new();
    assert!(applies(), "not the C library the twin is of");
    let threads = std::thread::available_parallelism().map_or(1, usize::from) as u64;
    let each = (1u64 << 32).div_ceil(threads);
    std::thread::scope(|s| {
        for i in 0..threads {
            let t = &t;
            s.spawn(move || check(t, i * each, ((i + 1) * each).min(1 << 32), 1));
        }
    });
}
