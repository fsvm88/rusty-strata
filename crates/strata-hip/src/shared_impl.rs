//! Method blocks shared by the device model types.
//!
//! The model types (`HipMoe`, `HipQwen3Moe`, `HipQwen35`, `HipQwen4`, `HipDeepseek2`, `HipGptOss`,
//! `HipDeepseek4x`) are distinct structs whose fields share names, so one generic helper cannot reach
//! them. Each block is a `macro_rules!` expanded inside the `impl` of every type that carries it: the
//! expansion is the same inherent method, with the same name, visibility, signature and doc comment.
//! A doc comment that differs between the copies is passed at the call site instead of being picked from one.

// Session state: kv refs, truncate, slot state, install, kv shape and usage (HipMoe, HipQwen3Moe).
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
                self.split < self.layers.len(),
            )
        }
    };
}
pub(crate) use session_state_methods;

// Routed-expert bookkeeping (HipMoe, HipQwen3Moe, HipQwen35, HipQwen4).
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

// Host slot state install and usage (HipDeepseek2, HipGptOss, HipDeepseek4x).
macro_rules! install_slot_state_fn {
    () => {
        /// Installs a state from [`Self::slot_state`] or a decoded slot.
        ///
        /// # Errors
        /// [`HipError::Invalid`] for a state longer than the context.
        pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
            let pos = state.pos as usize;
            if pos > self.context {
                return Err(HipError::Invalid(format!(
                    "a state of {pos} positions does not fit the context {}",
                    self.context
                )));
            }
            self.state = state;
            self.pos = pos;
            Ok(())
        }
    };
}
pub(crate) use install_slot_state_fn;

macro_rules! kv_usage_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
            strata_engine::attention::KvUsage {
                device: None,
                host: Some(self.state.bytes() as u64),
            }
        }
    };
}
pub(crate) use kv_usage_fn;

// Forward and prefill (HipMoe, HipQwen3Moe, HipQwen35).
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
            if self.pos + tokens.len() > self.context {
                return Err(HipError::Invalid(format!(
                    "context {} is full",
                    self.context
                )));
            }
            if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.shape_vocab()) {
                return Err(HipError::Invalid(format!(
                    "token {t} outside the vocabulary {}",
                    self.shape_vocab()
                )));
            }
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

// Prefill of HipDeepseek2 and HipGptOss.
macro_rules! prefill_dense_fn {
    ($(#[$meta:meta])*) => {
        $(#[$meta])*
        pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
            for chunk in tokens.chunks(CHUNK) {
                if self.pos + chunk.len() > self.context {
                    return Err(HipError::Invalid(format!(
                        "context {} is full",
                        self.context
                    )));
                }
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
pub(crate) use prefill_dense_fn;
