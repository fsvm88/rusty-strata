//! Method blocks shared by the device model types.
//!
//! The model types (`HipMoe`, `HipQwen35`, `HipQwen4`, `HipDeepseek2`, `HipGptOss`)
//! are distinct structs whose fields share names, so one generic helper cannot reach
//! them. Each block is a `macro_rules!` expanded inside the `impl` of every type that carries it: the
//! expansion is the same inherent method, with the same name, visibility, signature and doc comment.
//! A doc comment that differs between the copies is passed at the call site instead of being picked from one.

// Session state: kv refs, truncate, slot state, install, kv shape and usage (HipMoe).
macro_rules! session_state_methods {
    () => {
        fn kv_refs(&self) -> Vec<crate::dense_seq::KvRef<'_>> {
            self.kv
                .iter()
                .map(|c| crate::dense_seq::KvRef {
                    k: &c.k,
                    v: &c.v,
                    host: c.host.as_ref().map(|(a, b)| (a, b)),
                    ring: c.ring,
                })
                .collect()
        }

        /// Rolls the sequence back to its first `n` positions (rejected drafts, prefix reuse; S19-R101 on HIP). The device
        /// cells past `n` stay dead (attention reads `pos + 1` cells) and the CPU tail's caches are truncated.
        ///
        /// # Errors
        /// [`HipError::Invalid`] when `n` is past the current position.
        pub fn truncate_to(&mut self, n: usize) -> Result<(), HipError> {
            if n > self.pos {
                return Err(HipError::Invalid(format!(
                    "cannot roll back to {n}: the position is {}",
                    self.pos
                )));
            }
            crate::dense_seq::truncate_cpu(&mut self.cpu_state, n, self.shape.kvdim);
            crate::dense_seq::refill_rings(
                &self.hip,
                &self.kv_refs(),
                self.split,
                self.shape.kvdim,
                n,
            )?;
            self.pos = n;
            Ok(())
        }

        /// The sequence as one host state over all layers (device KV read back, the tail taken as it is), for a slot file
        /// or a saved session (S19-R103 on HIP).
        ///
        /// # Errors
        /// A device readback error.
        pub fn slot_state(&self) -> Result<SeqState, HipError> {
            crate::dense_seq::read_state(
                &self.hip,
                &self.kv_refs(),
                self.split,
                self.shape.kvdim,
                self.shape.hd,
                self.pos,
                &self.cpu_state,
            )
        }

        /// Installs a state from [`Self::slot_state`] or a decoded slot: uploads the device layers and replaces the tail's.
        ///
        /// # Errors
        /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
        pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
            let pos = state.pos as usize;
            let mut tail = self.cpu.new_state_with(self.hip.kv_format());
            crate::dense_seq::install_state(
                &self.hip,
                &self.kv_refs(),
                self.split,
                self.shape.kvdim,
                self.shape.hd,
                self.context,
                state,
                &mut tail,
            )?;
            self.cpu_state = tail;
            self.pos = pos;
            Ok(())
        }

        /// The KV heads and head dimension, for binding a decoded slot to this model.
        #[must_use]
        pub fn kv_shape(&self) -> (usize, usize) {
            (self.shape.kvdim / self.shape.hd, self.shape.hd)
        }

        /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`); see [`crate::dense_seq::kv_usage`].
        #[must_use]
        pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
            crate::dense_seq::kv_usage(
                &self.kv_refs(),
                self.split,
                self.pos,
                self.kv_shape(),
                self.hip.kv_format_codes(),
                &self.cpu_state,
                // the model's layer count, not the device list's (HipMoe's `layers` is exactly the split)
                self.split < self.hp.n_layer,
            )
        }
    };
}
pub(crate) use session_state_methods;

// The slot pair of a whole-model hybrid engine (`granite`, `lfm2`): layers are read and written in order, with the
// linear mixer's pattern and operations supplied at the call site.
macro_rules! hybrid_slot_fns {
    (
        $(#[$meta:meta])*
        linear: $linear:pat, |$this:ident, $ls:ident|
        read: $read:expr,
        write: $write:expr $(,)?
    ) => {
        $(#[$meta])*
        pub fn slot_state(&self) -> Result<SeqState, HipError> {
            let hp = &self.cpu.hp;
            let mut state = self.cpu.new_state_with(KvFormat::F32);
            for (il, layer) in self.layers.iter().enumerate() {
                match (&layer.mixer, &mut state.layers[il]) {
                    (DMixer::Attn { kv, .. }, LayerState::Attn(c)) => {
                        *c = crate::whole_model::read_kv(
                            &self.hip,
                            kv,
                            self.pos,
                            hp.n_head_kv,
                            hp.head_dim,
                        )?;
                    }
                    ($linear, LayerState::Linear($ls)) => {
                        let $this = self;
                        $read
                    }
                    _ => unreachable!("the state kind always matches the layer kind"),
                }
            }
            state.pos = self.pos as u32;
            Ok(state)
        }

        /// Installs a state from [`Self::slot_state`] or a decoded slot.
        ///
        /// # Errors
        /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
        pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
            let hp = &self.cpu.hp;
            let width = hp.n_head_kv * hp.head_dim;
            let fresh = self.cpu.new_state_with(KvFormat::F32);
            let cells = |_| crate::whole_model::Cells::Both(width);
            let pos = crate::whole_model::check_state(
                (state.pos, &state.layers),
                &fresh.layers,
                self.context,
                cells,
            )?;
            for (il, layer) in self.layers.iter().enumerate() {
                match (&layer.mixer, &state.layers[il]) {
                    (DMixer::Attn { kv, .. }, LayerState::Attn(c)) => {
                        crate::whole_model::write_kv(&self.hip, kv, c, hp.head_dim)?;
                    }
                    ($linear, LayerState::Linear($ls)) => {
                        let $this = &*self;
                        $write
                    }
                    _ => return Err(crate::whole_model::wrong_kind(il)),
                }
            }
            self.pos = pos;
            self.dirty = false;
            Ok(())
        }
    };
}
pub(crate) use hybrid_slot_fns;

// Routed-expert bookkeeping (HipMoe, HipQwen35, HipQwen4).
macro_rules! take_route_counts_fn {
    () => {
        /// The routed-expert counts of every layer, layer-major, since the last call (S08-R013); `None` unless counting is on
        /// (`HipEngine` enables it with the tier). Reads and zeroes the device counters (one download).
        pub fn take_route_counts(&self) -> Result<Option<Vec<u64>>, HipError> {
            match &self.placed {
                Some(a) => a.take_counts(&self.hip, self.routes.as_ref()),
                None => self.routes.as_ref().map(|r| r.take(&self.hip)).transpose(),
            }
        }
    };
}
pub(crate) use take_route_counts_fn;

macro_rules! take_expert_stats_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        pub fn take_expert_stats(&mut self) -> Option<ExpertStats> {
            match &self.placed {
                // a failed counter readback reports nothing for the request (ADR 0021 D9)
                Some(a) => a.take_stats(&self.hip, self.routes.as_ref()).ok().flatten(),
                None => self.experts.take(),
            }
        }
    };
}
pub(crate) use take_expert_stats_fn;

macro_rules! expert_slots_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        pub fn expert_slots(&self) -> u64 {
            match &self.placed {
                Some(a) => self.routes.as_ref().map_or(0, |_| a.slots()),
                None => self
                    .routes
                    .as_ref()
                    .map_or(0, |r| self.experts.resident_layers() * r.n_expert() as u64),
            }
        }
    };
}
pub(crate) use expert_slots_fn;

// Forward and prefill (HipMoe, HipQwen35).
macro_rules! forward_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
            if self.chunk.is_some() {
                return self.step_rows(&[token], true);
            }
            self.step(token, true)
        }
    };
}
pub(crate) use forward_fn;

macro_rules! prefill_moe_fn {
    () => {
        /// Reads `tokens` into the sequence without computing logits (prompt prefill: the head, and on a split model the
        /// CPU tail's head matvec, are skipped; the state ends exactly as after [`Self::forward`] on each token).
        ///
        /// The chunk is checked before anything is written.
        ///
        /// # Errors
        /// [`HipError::Invalid`] for a token outside the vocabulary or a chunk that does not fit the context; a device fault.
        pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
            crate::whole_model::check_prompt(tokens, self.pos, self.context, self.shape_vocab())?;
            if let Some(cap) = self.chunk.as_ref().map(|c| c.cap) {
                for piece in tokens.chunks(cap) {
                    self.step_rows(piece, false)?;
                }
                return Ok(());
            }
            for &t in tokens {
                self.step(t, false)?;
            }
            Ok(())
        }
    };
}
pub(crate) use prefill_moe_fn;

// The three expert resize passes (ADR 0021 stage 3/5), identical in `HipMoe`, `HipQwen35` and `HipQwen4x` apart from
// how the layer list is walked (`direct`: every layer is on the device; `optional`: an `Option<Layer>` per layer) and
// whether the type records `offloaded`. `$mats` is a closure `|layer| [&mut gate, &mut up, &mut down]`.
macro_rules! expert_resize_methods {
    (direct, $mats:expr $(, $offloaded:ident)?) => {
        /// One expert swap pass between requests (ADR 0021 stage 3); see `HipMoe::expert_swap_pass`.
        ///
        /// # Errors
        /// As `HipMoe::expert_swap_pass`.
        pub fn expert_swap_pass(
            &mut self,
            counts: &[u64],
            max_swaps: usize,
        ) -> Result<$crate::expert_place::SwapReport, $crate::HipError> {
            let mats = self
                .layers
                .iter_mut()
                .enumerate()
                .map(|(l, layer)| (l, $mats(layer)))
                .collect();
            let report = $crate::expert_place::swap_pass(
                &self.hip,
                self.placed.as_mut(),
                self.routes.as_ref(),
                mats,
                counts,
                max_swaps,
            )?;
            $( let _ = stringify!($offloaded); self.$offloaded = report.offloaded; )?
            Ok(report)
        }

        /// Frees the coldest device segments, at least `need` bytes (ADR 0021 stage 5, D10 shrink); see
        /// `expert_place::shrink_pass`. Between requests; the output does not change.
        ///
        /// # Errors
        /// As `expert_place::shrink_pass`.
        pub fn expert_shrink_pass(
            &mut self,
            counts: &[u64],
            need: u64,
        ) -> Result<$crate::expert_place::ResizeReport, $crate::HipError> {
            let mats = self
                .layers
                .iter_mut()
                .enumerate()
                .map(|(l, layer)| (l, $mats(layer)))
                .collect();
            let report = $crate::expert_place::shrink_pass(
                &self.hip,
                self.placed.as_mut(),
                self.routes.as_ref(),
                mats,
                counts,
                need,
            )?;
            Ok(report)
        }

        /// Adds segments of the hottest non-resident experts within `max_bytes` of video memory (ADR 0021 stage 5,
        /// D10 grow); see `expert_place::grow_pass`. Between requests; the output does not change.
        ///
        /// # Errors
        /// As `expert_place::grow_pass`.
        pub fn expert_grow_pass(
            &mut self,
            counts: &[u64],
            max_bytes: u64,
        ) -> Result<$crate::expert_place::ResizeReport, $crate::HipError> {
            let mats = self
                .layers
                .iter_mut()
                .enumerate()
                .map(|(l, layer)| (l, $mats(layer)))
                .collect();
            let report = $crate::expert_place::grow_pass(
                &self.hip,
                self.placed.as_mut(),
                self.routes.as_ref(),
                mats,
                counts,
                max_bytes,
            )?;
            Ok(report)
        }
    };
    (optional, $mats:expr) => {
        /// One expert swap pass between requests (ADR 0021 stage 3); see `HipMoe::expert_swap_pass`. The layers off the
        /// device are `None` and are skipped.
        ///
        /// # Errors
        /// As `HipMoe::expert_swap_pass`.
        pub fn expert_swap_pass(
            &mut self,
            counts: &[u64],
            max_swaps: usize,
        ) -> Result<$crate::expert_place::SwapReport, $crate::HipError> {
            let mats = self
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(l, layer)| layer.as_mut().map(|layer| (l, $mats(layer))))
                .collect();
            $crate::expert_place::swap_pass(
                &self.hip,
                self.placed.as_mut(),
                self.routes.as_ref(),
                mats,
                counts,
                max_swaps,
            )
        }

        /// Frees the coldest device segments, at least `need` bytes (ADR 0021 stage 5, D10 shrink); see
        /// `expert_place::shrink_pass`. Between requests; the output does not change. The layers off the device are
        /// skipped.
        ///
        /// # Errors
        /// As `expert_place::shrink_pass`.
        pub fn expert_shrink_pass(
            &mut self,
            counts: &[u64],
            need: u64,
        ) -> Result<$crate::expert_place::ResizeReport, $crate::HipError> {
            let mats = self
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(l, layer)| layer.as_mut().map(|layer| (l, $mats(layer))))
                .collect();
            let report = $crate::expert_place::shrink_pass(
                &self.hip,
                self.placed.as_mut(),
                self.routes.as_ref(),
                mats,
                counts,
                need,
            )?;
            Ok(report)
        }

        /// Adds segments of the hottest non-resident experts within `max_bytes` of video memory (ADR 0021 stage 5,
        /// D10 grow); see `expert_place::grow_pass`. Between requests; the output does not change. The layers off the
        /// device are skipped.
        ///
        /// # Errors
        /// As `expert_place::grow_pass`.
        pub fn expert_grow_pass(
            &mut self,
            counts: &[u64],
            max_bytes: u64,
        ) -> Result<$crate::expert_place::ResizeReport, $crate::HipError> {
            let mats = self
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(l, layer)| layer.as_mut().map(|layer| (l, $mats(layer))))
                .collect();
            let report = $crate::expert_place::grow_pass(
                &self.hip,
                self.placed.as_mut(),
                self.routes.as_ref(),
                mats,
                counts,
                max_bytes,
            )?;
            Ok(report)
        }
    };
}
pub(crate) use expert_resize_methods;

// `plan_fit` of the whole-model engines: refuse when `plan_fit_bytes` exceeds the budget. `$arch` is the
// `general.architecture` string the message names.
macro_rules! whole_model_plan_fit {
    ($arch:literal) => {
        /// Whether the whole model (weights, caches and scratch) fits `budget` bytes.
        ///
        /// # Errors
        /// [`HipError::Unsupported`] when it does not; [`HipError::Invalid`] for a file the CPU engine refuses.
        pub fn plan_fit(set: &GgufSet, context: usize, budget: u64) -> Result<(), HipError> {
            let total = plan_fit_bytes(set, context)?;
            if total > budget {
                return Err(HipError::Unsupported(format!(
                    "the whole {} model needs about {} MiB of video memory, {} MiB are available (no layer split on this engine)",
                    $arch,
                    total >> 20,
                    budget >> 20
                )));
            }
            Ok(())
        }
    };
}
pub(crate) use whole_model_plan_fit;

// The KV usage of a whole-model engine whose KV caches of the attention layers live on the device (the recurrent state is
// not KV).
macro_rules! attn_layers_kv_usage_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        #[must_use]
        pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
            let hp = &self.cpu.hp;
            let attn = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, DMixer::Attn { .. }))
                .count();
            strata_engine::attention::KvUsage {
                device: Some((attn * self.pos * 2 * hp.n_head_kv * hp.head_dim * 4) as u64),
                host: None,
            }
        }
    };
}
pub(crate) use attn_layers_kv_usage_fn;

// The accessors every whole-model engine carries (all of its layers on the device): the CPU engine (`$cpu`, whose doc is
// each architecture's own sentence), the device, the position, the layers on the device and the model's total.
macro_rules! whole_model_accessors {
    ($cpu:ty, $cpu_doc:literal) => {
        #[doc = $cpu_doc]
        #[must_use]
        pub fn cpu(&self) -> &$cpu {
            &self.cpu
        }

        /// The device.
        #[must_use]
        pub fn hip(&self) -> &Hip {
            &self.hip
        }

        /// Tokens consumed so far.
        #[must_use]
        pub fn position(&self) -> usize {
            self.pos
        }

        /// The layers on the device (all of them).
        #[must_use]
        pub fn device_layers(&self) -> usize {
            self.layers.len()
        }

        /// The layers of the model.
        #[must_use]
        pub fn total_layers(&self) -> usize {
            self.cpu.hp.n_layer
        }
    };
}
pub(crate) use whole_model_accessors;

// The one-token `y = m * x` of the whole-model engines: the Q8_0 activation of `x` is made when the kind wants one and
// the fast kernel does not take the call itself.
macro_rules! mv_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        fn mv(hip: &Hip, w: &Work, m: &Mat, x: &Buffer, y: &Buffer) -> Result<(), HipError> {
            if m.wants_q8_0_matvec() {
                hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
            }
            m.matvec(hip, None, x, Some((&w.q8d, &w.q8s)), y)
        }
    };
}
pub(crate) use mv_fn;

// A dense SwiGLU FFN of width `ff` on `work.cur`, into `out`; the weights are the `DDense` fields every engine names the
// same way.
macro_rules! dense_swiglu_fn {
    () => {
        /// A dense SwiGLU FFN of width `ff` on `cur`, into `out`.
        fn swiglu(
            hip: &Hip,
            w: &Work,
            d: &DDense,
            ff: usize,
            out: &Buffer,
        ) -> Result<(), HipError> {
            Self::mv(hip, w, &d.gate, &w.cur, &w.gate)?;
            Self::mv(hip, w, &d.up, &w.cur, &w.up)?;
            silu_mul_rows(hip, &w.gate, &w.up, ff, 1)?;
            Self::mv(hip, w, &d.down, &w.gate, out)
        }
    };
}
pub(crate) use dense_swiglu_fn;

// One token through an attention layer of a whole-model hybrid engine (`granite`, `nemotron`): Q/K/V, optional
// interleaved rope, KV append, sink attention and output projection into `out`.
macro_rules! attn_token_fn {
    () => {
        /// One token through an attention layer: Q/K/V, optional interleaved rope, KV append, sink attention and output
        /// projection into `out`.
        fn attn_token(
            &self,
            (q, k, v, o, kv): (&Mat, &Mat, &Mat, &Mat, &Kv),
            pos: usize,
            out: &Buffer,
        ) -> Result<(), HipError> {
            let hp = &self.cpu.hp;
            let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
            let hip = &self.hip;
            let w = &self.work;
            Self::mv(hip, w, q, &w.cur, &w.qraw)?;
            Self::mv(hip, w, k, &w.cur, &w.kraw)?;
            Self::mv(hip, w, v, &w.cur, &w.vraw)?;
            let (qr, kr) = if hp.rope {
                hip.rope(
                    &w.qraw,
                    nh,
                    hd,
                    hp.n_rot,
                    pos as u32,
                    self.theta_scale,
                    true,
                    &w.q,
                )?;
                hip.rope(
                    &w.kraw,
                    nkv,
                    hd,
                    hp.n_rot,
                    pos as u32,
                    self.theta_scale,
                    true,
                    &w.k,
                )?;
                (&w.q, &w.k)
            } else {
                (&w.qraw, &w.kraw)
            };
            hip.kv_append_rows(kr, &w.vraw, &kv.k, &kv.v, nkv, hd, pos, 1)?;
            hip.attention_sink(
                qr,
                &kv.k,
                &kv.v,
                &self.neg_sinks,
                pos + 1,
                nh,
                nkv,
                hd,
                &w.scores,
                self.context,
                &w.att,
                1,
                0,
                hp.attention_scale,
            )?;
            Self::mv(hip, w, o, &w.att, out)
        }
    };
}
pub(crate) use attn_token_fn;

// The routed expert projection of one token (`granite`, `lfm2`, `bailing`); `$nff` is the expert width field of the
// model's hyperparameters.
macro_rules! routed_token_fn {
    ($nff:ident) => {
        /// One token through a routed FFN's experts: gate, up, SiLU product, down and the weighted slot sum into `out`.
        fn routed_token(
            &self,
            (gate, up, down): (&Mat, &Mat, &Mat),
            out: &Buffer,
        ) -> Result<(), HipError> {
            let hip = &self.hip;
            let w = &self.work;
            let hp = &self.cpu.hp;
            let (e, used, nff) = (hp.n_embd, hp.n_expert_used, hp.$nff);
            if gate.wants_q8_0_ids() || up.wants_q8_0_ids() {
                hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, e)?;
            }
            let q8 = Some((&w.q8d, &w.q8s));
            gate.matvec_slots(hip, &w.ids, &w.cur, q8, None, &w.pg, used)?;
            up.matvec_slots(hip, &w.ids, &w.cur, q8, None, &w.pu, used)?;
            silu_mul_rows(hip, &w.pg, &w.pu, nff, used)?;
            if down.wants_q8_0_ids() {
                hip.quantize_q8_0(&w.pg, &w.q8ad, &w.q8as, used * nff)?;
            }
            down.matvec_rows(
                hip,
                Some((&w.ids, 0, 1)),
                &w.pg,
                Some((&w.q8ad, &w.q8as)),
                &w.pd,
                used,
            )?;
            hip.combine_pairs(out, &w.pd, &w.wts, used, e, 1)
        }
    };
}
pub(crate) use routed_token_fn;

// The plain one-token forward of the split/recurrent engines (`self.step(token, want_logits = true)`).
macro_rules! plain_forward_fn {
    () => {
        /// Runs one token through the model and returns its logits.
        ///
        /// # Errors
        /// As [`Self::step`].
        pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
            self.step(token, true)
        }
    };
}
pub(crate) use plain_forward_fn;

// The prompt pass of an engine with an optional row-batched path (`self.chunk: Option<Chunk>`): chunks of `rows`
// tokens through `prefill_chunk`, single tokens through `step`. The header check runs before anything is written.
macro_rules! chunked_prefill_fn {
    () => {
        /// Consumes `tokens` without computing logits (chunks through the row-batched path when one is built).
        ///
        /// # Errors
        /// As [`Self::forward`].
        pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
            crate::whole_model::check_prompt(tokens, self.pos, self.context, self.cpu.hp.n_vocab)?;
            let rows = self.chunk.as_ref().map_or(1, |c| c.rows);
            for piece in tokens.chunks(rows) {
                if piece.len() == 1 || self.chunk.is_none() {
                    for &t in piece {
                        self.step(t, false)?;
                    }
                } else {
                    self.prefill_chunk(piece)?;
                }
            }
            Ok(())
        }
    };
}
pub(crate) use chunked_prefill_fn;

// The prompt pass of an engine whose batched path has a fixed row budget (`self.crows`): chunks through `prefill_chunk`,
// single tokens through `step`. As in `chunked_prefill_fn!`, the whole prompt is checked before the first chunk commits.
macro_rules! rows_prefill_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        ///
        /// # Errors
        /// As [`Self::forward`].
        pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
            crate::whole_model::check_prompt(tokens, self.pos, self.context, self.cpu.hp.n_vocab)?;
            for chunk in tokens.chunks(self.crows) {
                if chunk.len() == 1 {
                    self.step(chunk[0], false)?;
                } else {
                    self.prefill_chunk(chunk)?;
                }
            }
            Ok(())
        }
    };
}
pub(crate) use rows_prefill_fn;

// The prompt pass of a split engine with a per-layer `mask`: with every layer on the device, token by token; with a
// host tail, chunks of `PREFILL_CHUNK` through `prefill_chunk` (the device runs a chunk token by token, the host runs
// it as one batch).
macro_rules! split_prefill_fn {
    () => {
        /// Consumes `tokens` without computing logits.
        ///
        /// # Errors
        /// As [`Self::forward`].
        pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
            crate::whole_model::check_prompt(tokens, self.pos, self.context, self.cpu.hp.n_vocab)?;
            if self.mask.iter().all(|&m| m) {
                for &t in tokens {
                    self.step(t, false)?;
                }
                return Ok(());
            }
            for chunk in tokens.chunks(PREFILL_CHUNK) {
                if chunk.len() == 1 {
                    self.step(chunk[0], false)?;
                } else {
                    self.prefill_chunk(chunk)?;
                }
            }
            Ok(())
        }
    };
}
pub(crate) use split_prefill_fn;

// The token and chunk passes of an engine with a per-layer `mask` (some layers on the device, the others and then the head on the CPU
// engine). `$prepare` runs before a pass (`|&mut Self| -> Result<(), HipError>`), `$finish` on the device head's logits (`|&hp, &mut Vec<f32>|`).
macro_rules! split_step_fns {
    ($prepare:expr, $finish:expr) => {
        fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
            if self.pos >= self.context {
                return Err(crate::whole_model::context_full(self.context));
            }
            $prepare(self)?;
            let row = self.cpu.embed(token).map_err(model_error)?;
            self.hip.upload_f32(&self.work.x, &row)?;
            let pos = self.pos;
            let n_layer = self.cpu.hp.n_layer;
            // runs of device layers and of host layers, in model order; the hidden vector crosses the bus where they change
            let mut host_x: Vec<f32> = Vec::new();
            let mut on_device = true;
            for run in crate::whole_model::layer_runs(&self.mask) {
                if let Some(device) = run.device {
                    if !on_device {
                        self.hip.upload_f32(&self.work.x, &host_x)?;
                        on_device = true;
                    }
                    self.layers_step(pos, device)?;
                } else {
                    if on_device {
                        host_x = self.hip.download_f32(&self.work.x, self.cpu.hp.n_embd)?;
                        crate::check_device_residual(&host_x, run.layers.start)?;
                        on_device = false;
                    }
                    host_x = self
                        .cpu
                        .forward_layers(&mut self.state, host_x, run.layers, pos as u32)
                        .map_err(model_error)?;
                }
            }
            self.pos += 1;
            let hp = &self.cpu.hp;
            let w = &self.work;
            let Some((out_norm, output)) = &self.head else {
                // some layers on the host: the head on the CPU engine too
                self.state.pos = self.pos as u32;
                if !want_logits {
                    return Ok(Vec::new());
                }
                if on_device {
                    host_x = self.hip.download_f32(&w.x, hp.n_embd)?;
                    crate::check_device_residual(&host_x, n_layer)?;
                }
                return self.cpu.head(&host_x).map_err(model_error);
            };
            if !want_logits {
                return Ok(Vec::new());
            }
            self.hip
                .rms_norm(&w.x, out_norm, hp.n_embd, hp.eps, &w.cur)?;
            Self::mv(&self.hip, w, output, &w.cur, &w.head)?;
            let mut logits = self.hip.download_f32(&w.head, hp.n_vocab)?;
            $finish(hp, &mut logits);
            Ok(logits)
        }

        /// `chunk` prompt tokens through all layers, run by run: a run of device layers takes the tokens one at a time (their state and KV advance in
        /// order), a run of host layers takes all of them through the CPU engine's batched forward. Same values as feeding the tokens one at a time.
        fn prefill_chunk(&mut self, chunk: &[u32]) -> Result<(), HipError> {
            let (e, t) = (self.cpu.hp.n_embd, chunk.len());
            $prepare(self)?;
            let mut xs: Vec<f32> = Vec::with_capacity(t * e);
            for &tok in chunk {
                xs.extend(self.cpu.embed(tok).map_err(model_error)?);
            }
            let pos0 = self.pos;
            for run in crate::whole_model::layer_runs(&self.mask) {
                if let Some(device) = run.device {
                    for i in 0..t {
                        self.hip.upload_f32(&self.work.x, &xs[i * e..(i + 1) * e])?;
                        self.layers_step(pos0 + i, device.clone())?;
                        let x = self.hip.download_f32(&self.work.x, e)?;
                        crate::check_device_residual(&x, run.layers.end)?;
                        xs[i * e..(i + 1) * e].copy_from_slice(&x);
                    }
                } else {
                    xs = self
                        .cpu
                        .forward_layers_batch(&mut self.state, xs, run.layers, pos0 as u32)
                        .map_err(model_error)?;
                }
            }
            self.pos += t;
            self.state.pos = self.pos as u32;
            Ok(())
        }
    };
}
pub(crate) use split_step_fns;

// The token pass of an engine with every layer on the device; the logits are multiplied by `$factor(hp)`.
macro_rules! whole_step_fn {
    ($factor:expr) => {
        fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
            if self.pos >= self.context {
                return Err(crate::whole_model::context_full(self.context));
            }
            if self.dirty {
                self.zero_state()?;
                self.dirty = false;
            }
            let row = self.cpu.embed(token).map_err(model_error)?;
            self.hip.upload_f32(&self.work.x, &row)?;
            self.layers_step(self.pos)?;
            self.pos += 1;
            if !want_logits {
                return Ok(Vec::new());
            }
            let hp = &self.cpu.hp;
            let w = &self.work;
            self.hip
                .rms_norm(&w.x, &self.out_norm, hp.n_embd, hp.eps, &w.cur)?;
            Self::mv(&self.hip, w, &self.output, &w.cur, &w.out)?;
            let mut logits = self.hip.download_f32(&w.out, hp.n_vocab)?;
            let factor: f32 = $factor(hp);
            if factor != 1.0 {
                logits.iter_mut().for_each(|v| *v *= factor);
            }
            Ok(logits)
        }
    };
}
pub(crate) use whole_step_fn;
