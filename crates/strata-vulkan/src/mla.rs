//! The device kernels of latent (MLA) attention that `deepseek2` and `bailingmoe3` share (`shaders/rust/src/ds2.rs`):
//! the latent cache write, the query preparation, and score, softmax and latent value sum over the cache. How the
//! per-head matrices are applied around them is the engine's.

use crate::qwen35::{d, err, pc};
use crate::{Bind, Buffer, Pipeline, Recorder, VkError, Vulkan, rust_shader};

/// One Rust kernel by name.
pub(crate) fn rust_pipe(
    vk: &Vulkan,
    key: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Pipeline, VkError> {
    let spv = rust_shader(key).ok_or_else(|| err(format!("rust shader {key} was not built")))?;
    let mut p = vk.pipeline_named(key, spv, nb, push, sg)?;
    p.set_label(key);
    Ok(p)
}

/// The widest latent cache row `attention_score` takes.
pub(crate) const MAX_ROW: usize = 576;

pub(crate) struct LatentPipes {
    cache_rows: Pipeline,
    prepare_q: Pipeline,
    score: Pipeline,
    softmax: Pipeline,
    value: Pipeline,
    value_merge: Pipeline,
}

/// The shape of one call: `t` token rows from position `pos0`, caches of at most `max_ctx` rows.
#[derive(Clone, Copy)]
pub(crate) struct LatentShape {
    pub(crate) nh: usize,
    pub(crate) nope: usize,
    pub(crate) rp: usize,
    pub(crate) kl: usize,
    pub(crate) t: usize,
    pub(crate) pos0: usize,
    pub(crate) max_ctx: usize,
}

/// What [`LatentPipes::record_cache_and_query`] reads and writes.
pub(crate) struct CacheBufs<'a> {
    /// `[t][kl + rp]` raw latent and rope part.
    pub(crate) kv_in: &'a Buffer,
    pub(crate) kv_norm: &'a Buffer,
    /// `[t][rp]` cos/sin pairs.
    pub(crate) rope: &'a Buffer,
    /// `[max_ctx][kl + rp]`.
    pub(crate) cache: &'a Buffer,
    /// `[t][nh][nope + rp]` raw query.
    pub(crate) q_in: &'a Buffer,
    /// `[t * nh][nope]` and `[t * nh][rp]`.
    pub(crate) qn: &'a Buffer,
    pub(crate) qpe: &'a Buffer,
}

/// What [`LatentPipes::record_attend`] reads and writes.
pub(crate) struct AttendBufs<'a> {
    /// `[t * nh][kl]` absorbed queries.
    pub(crate) qa: &'a Buffer,
    pub(crate) qpe: &'a Buffer,
    pub(crate) cache: &'a Buffer,
    /// `[t * nh][max_ctx]`.
    pub(crate) scores: &'a Buffer,
    /// `[t * nh][kl]`.
    pub(crate) lat: &'a Buffer,
    /// `[32 * nh][kl]`.
    pub(crate) lat_part: &'a Buffer,
}

impl LatentPipes {
    pub(crate) fn load(vk: &Vulkan) -> Result<Self, VkError> {
        Ok(Self {
            cache_rows: rust_pipe(vk, "ds2::cache_rows", 4, 24, None)?,
            prepare_q: rust_pipe(vk, "ds2::prepare_q", 4, 16, None)?,
            score: rust_pipe(vk, "ds2::attention_score", 4, 36, Some(32))?,
            softmax: rust_pipe(vk, "ds2::attention_softmax", 1, 12, Some(32))?,
            value: rust_pipe(vk, "ds2::attention_value", 4, 24, None)?,
            value_merge: rust_pipe(vk, "ds2::attention_value_merge", 2, 8, None)?,
        })
    }

    /// Writes the `t` new cache rows (RMS-normalised latent, rotated rope part) and splits and rotates the queries.
    pub(crate) fn record_cache_and_query(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        s: &LatentShape,
        eps: f32,
        b: &CacheBufs<'_>,
    ) -> Result<(), VkError> {
        let w = (s.kl + s.rp) as u32;
        let pairs = (s.t * s.nh) as u32;
        d(
            vk,
            rec,
            &self.cache_rows,
            &[
                Bind::all(b.kv_in),
                Bind::all(b.kv_norm),
                Bind::all(b.rope),
                Bind::all(b.cache),
            ],
            &pc(&[s.kl as u32, s.rp as u32, w, w, s.pos0 as u32, eps.to_bits()]),
            [s.t as u32, 1, 1],
        )?;
        d(
            vk,
            rec,
            &self.prepare_q,
            &[
                Bind::all(b.q_in),
                Bind::all(b.rope),
                Bind::all(b.qn),
                Bind::all(b.qpe),
            ],
            &pc(&[
                s.nh as u32,
                s.nope as u32,
                s.rp as u32,
                (s.nope + s.rp) as u32,
            ]),
            [pairs, 1, 1],
        )
    }

    /// Scores the visible cache rows, takes the softmax and sums the latent values into `lat`. One token splits a long
    /// cache over several workgroups.
    pub(crate) fn record_attend(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        s: &LatentShape,
        scale: f32,
        b: &AttendBufs<'_>,
    ) -> Result<(), VkError> {
        let w = (s.kl + s.rp) as u32;
        let pairs = (s.t * s.nh) as u32;
        let splits = if s.t == 1 {
            (s.pos0 + 1).div_ceil(64).clamp(1, 32) as u32
        } else {
            1
        };
        d(
            vk,
            rec,
            &self.score,
            &[
                Bind::all(b.qa),
                Bind::all(b.qpe),
                Bind::all(b.cache),
                Bind::all(b.scores),
            ],
            &pc(&[
                s.nh as u32,
                s.kl as u32,
                s.rp as u32,
                w,
                s.t as u32,
                s.pos0 as u32,
                s.max_ctx as u32,
                scale.to_bits(),
                splits,
            ]),
            [pairs, splits, 1],
        )?;
        d(
            vk,
            rec,
            &self.softmax,
            &[Bind::all(b.scores)],
            &pc(&[s.nh as u32, s.pos0 as u32, s.max_ctx as u32]),
            [pairs, 1, 1],
        )?;
        let kl_groups = (s.kl as u32).div_ceil(256).max(1);
        d(
            vk,
            rec,
            &self.value,
            &[
                Bind::all(b.scores),
                Bind::all(b.cache),
                Bind::all(b.lat),
                Bind::all(b.lat_part),
            ],
            &pc(&[
                s.nh as u32,
                s.kl as u32,
                w,
                s.pos0 as u32,
                s.max_ctx as u32,
                splits,
            ]),
            [kl_groups, pairs, splits],
        )?;
        if splits > 1 {
            d(
                vk,
                rec,
                &self.value_merge,
                &[Bind::all(b.lat_part), Bind::all(b.lat)],
                &pc(&[s.kl as u32, splits]),
                [kl_groups, pairs, 1],
            )?;
        }
        Ok(())
    }
}
