//! Interleaved multimodal RoPE for text positions (spec S04-R021): all position tracks are equal, NEOX pairing.

/// Rotates the first `n_rot` elements of every head in `x` (`heads * head_dim` values) for position `pos`.
///
/// Angle of pair `i` is `pos * theta_scale^i` accumulated by repeated f32 multiplication exactly as ggml does
/// (`theta_scale = freq_base^(-2/n_rot)`), then `cos`/`sin` in f32. Elements beyond `n_rot` pass through.
pub fn rope_text(x: &mut [f32], head_dim: usize, n_rot: usize, pos: u32, freq_base: f32) {
    let half = n_rot / 2;
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut cs = Vec::with_capacity(half);
    let mut theta = pos as f32;
    for _ in 0..half {
        cs.push((theta.cos(), theta.sin()));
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
