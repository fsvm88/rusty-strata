//! Rotary position embedding for text positions (spec S04-R021, S17-R004).
//!
//! Pairing is NEOX: pair `i` (`0..n_rot/2`) rotates elements `(i, i + n_rot/2)`, and its angle is
//! `pos * freq_base^(-2i/n_rot)`, accumulated by repeated multiplication as ggml does.
//!
//! Position tracks. An imrope model (`qwen35moe`, `qwen4exp`) reads four position tracks `[t, h, w, extra]` and
//! `rope.dimension_sections` assigns each pair to one of them (llama.cpp `ggml_mrope_cache_init`, imrope branch). A text
//! token has `P_t = P_h = P_w = pos` and `P_extra = 0` (llama.cpp `llm_graph_input_pos::set_input`). So for text, a pair
//! on the extra track has angle 0 (no rotation), and every other pair has angle `pos * freq_base^(-2i/n_rot)`.
//!
//! [`rope_text`] is the all-tracks-equal rotation (NEOX models, and the indexer keys of `qwen4exp`, which llama.cpp
//! rotates on the block position for all four tracks). [`rope_text_with`] applies the extra-track rule when given
//! sections.

/// `rope.dimension_sections` of an imrope model: the number of rotary pairs on each track `[t, h, w, extra]`.
pub type Sections = [usize; 4];

/// Whether rotary pair `pair` (`0..n_rot/2`) is on the extra position track, as in ggml's imrope branch.
/// `sections` must have a positive sum (the model loader checks this).
pub fn pair_on_extra_track(pair: usize, sections: &Sections) -> bool {
    let total: usize = sections.iter().sum();
    debug_assert!(total > 0, "imrope sections must have a positive sum");
    let [s_t, s_h, s_w, _] = *sections;
    let sector = pair % total;
    let on_t = sector.is_multiple_of(3) && sector < 3 * s_t;
    let on_h = sector % 3 == 1 && sector < 3 * s_h;
    let on_w = sector % 3 == 2 && sector < 3 * s_w;
    !(on_t || on_h || on_w)
}

/// Rotates the first `n_rot` elements of every head in `x` (`heads * head_dim` values) for position `pos`, with every
/// pair at the text position (no extra track). Elements beyond `n_rot` pass through.
pub fn rope_text(x: &mut [f32], head_dim: usize, n_rot: usize, pos: u32, freq_base: f32) {
    rope_text_with(x, head_dim, n_rot, pos, freq_base, None);
}

/// As [`rope_text`]. With `sections`, the pairs on the extra track (see [`pair_on_extra_track`]) get angle 0, as llama.cpp
/// computes them for a text token. With `None` this is exactly [`rope_text`].
///
/// The angle of a pair is `pos * theta_scale^i` accumulated by repeated f32 multiplication exactly as ggml does
/// (`theta_scale = freq_base^(-2/n_rot)`), then `cos`/`sin` in f32.
pub fn rope_text_with(
    x: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    freq_base: f32,
    sections: Option<&Sections>,
) {
    let half = n_rot / 2;
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut cs = Vec::with_capacity(half);
    let mut theta = pos as f32;
    for pair in 0..half {
        let on_extra = sections.is_some_and(|s| pair_on_extra_track(pair, s));
        cs.push(if on_extra {
            (1.0, 0.0)
        } else {
            (theta.cos(), theta.sin())
        });
        theta *= theta_scale;
    }
    for head in x.chunks_exact_mut(head_dim) {
        for (i, &(c, s)) in cs.iter().enumerate() {
            let (x0, x1) = (head[i], head[i + half]);
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn real_layout_has_no_extra_track_pair() {
        // Swift and Qwen3.6: n_rot 64 (32 pairs), sections 11,11,10,0 (sum 32): no pair is on the extra track.
        let s: Sections = [11, 11, 10, 0];
        assert!((0..32).all(|p| !pair_on_extra_track(p, &s)));
        // [2,1,1,0] (the synthetic oracle layout): sum 4, none on the extra track.
        let s: Sections = [2, 1, 1, 0];
        assert!((0..4).all(|p| !pair_on_extra_track(p, &s)));
        // [1,1,1,1]: pair 3 is on the extra track (ggml: sector 3, 3 % 3 == 0 but 3 >= 3 * 1).
        let s: Sections = [1, 1, 1, 1];
        let extra: Vec<usize> = (0..8).filter(|&p| pair_on_extra_track(p, &s)).collect();
        assert_eq!(extra, vec![3, 7]);
    }

    #[test]
    fn real_layout_is_bit_identical_to_the_all_tracks_equal_rotation() {
        // The Swift layout at full size: head 256, n_rot 64, sections 11,11,10,0.
        let s: Sections = [11, 11, 10, 0];
        for pos in [0u32, 1, 5, 100, 1000, 4095] {
            let mut want = data(512, pos + 7);
            let mut got = want.clone();
            rope_text(&mut want, 256, 64, pos, 10_000.0);
            rope_text_with(&mut got, 256, 64, pos, 10_000.0, Some(&s));
            assert!(
                want.iter()
                    .zip(&got)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "pos {pos}: sections 11,11,10,0 changed bits"
            );
        }
    }

    #[test]
    fn extra_track_pair_is_not_rotated_and_the_others_are_unchanged() {
        // [1,1,1,1], n_rot 8 (4 pairs), head 8: pair 3 is on the extra track and must pass through.
        let s: Sections = [1, 1, 1, 1];
        for pos in [1u32, 2, 9] {
            let x0 = data(8, 3);
            let mut legacy = x0.clone();
            let mut got = x0.clone();
            rope_text(&mut legacy, 8, 8, pos, 10_000.0);
            rope_text_with(&mut got, 8, 8, pos, 10_000.0, Some(&s));
            // pair 3 elements are (3, 7): untouched
            assert_eq!(got[3].to_bits(), x0[3].to_bits());
            assert_eq!(got[7].to_bits(), x0[7].to_bits());
            // pairs 0..3 are the legacy rotation
            for i in [0usize, 1, 2, 4, 5, 6] {
                assert_eq!(
                    got[i].to_bits(),
                    legacy[i].to_bits(),
                    "pos {pos} element {i}"
                );
            }
        }
    }

    #[test]
    fn none_sections_is_the_legacy_rotation() {
        let mut a = data(32, 11);
        let mut b = a.clone();
        rope_text(&mut a, 16, 8, 5, 10_000.0);
        rope_text_with(&mut b, 16, 8, 5, 10_000.0, None);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
}
