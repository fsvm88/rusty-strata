//! What the routed GQA engines keep to compute a decode token's non-resident experts on the host (S19-R196): the host's
//! view of the experts, the buffers between host and card, and the event the card waits on. Which files qualify and the
//! arithmetic are `strata_engine::cpu_expert`'s.

use strata_engine::cpu_expert::CpuExperts;
use strata_engine::metrics::CpuPoolCounts;

use crate::{HostBuffer, Pending, Recorder, Signal, VkError, Vulkan};

/// A decode token loads nothing on this path, so placement follows the routes only through swaps between tokens: one
/// pass every this many tokens that had a miss, of at most as many swaps (both chosen, not measured).
pub(crate) const SWAP_EVERY: usize = 16;

/// The state of the mode for one engine.
pub(crate) struct CpuMiss<'a> {
    pub(crate) experts: CpuExperts<'a>,
    /// The CPU experts' outputs on their way to the card: `e` values each, in the order they were computed.
    pub(crate) stage: HostBuffer,
    /// The FFN input row of the layer whose prefix ran last, copied here by that prefix.
    pub(crate) norm: HostBuffer,
    /// Set by the host once `stage` holds the outputs; unset between submissions.
    pub(crate) done: Signal,
    pub(crate) counts: CpuPoolCounts,
    /// Tokens with a miss since the last swap pass.
    pub(crate) missed_tokens: usize,
}

impl<'a> CpuMiss<'a> {
    /// For `k` experts of width `e` a layer.
    pub(crate) fn new(
        vk: &Vulkan,
        experts: CpuExperts<'a>,
        e: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        Ok(Self {
            experts,
            stage: vk.host_buffer_mapped((4 * k * e).max(4) as u64)?,
            norm: vk.host_readback_mapped((4 * e).max(4) as u64)?,
            done: vk.new_signal()?,
            counts: CpuPoolCounts::default(),
            missed_tokens: 0,
        })
    }
}

impl Drop for CpuMiss<'_> {
    fn drop(&mut self) {
        let c = self.counts;
        if c.taken > 0 {
            // this crate has no logger; the totals also go out with the engine's metrics while it runs
            eprintln!(
                "strata: CPU experts: {} of {} routed in {} decode layer steps, {} ms",
                c.taken,
                c.routed,
                c.layers,
                c.job_ns / 1_000_000
            );
        }
    }
}

/// A submission that waits for `done`: whatever happens to the host's work, the event is set before anything waits for
/// the submission, which would never end otherwise.
pub(crate) struct Waiting<'v> {
    vk: &'v Vulkan,
    done: &'v Signal,
    sub: Option<(Pending, Recorder)>,
}

impl<'v> Waiting<'v> {
    /// Starts `rec`, which has a [`Vulkan::wait_host_event`] on `done`. The recorder is freed here or at the release.
    pub(crate) fn start(vk: &'v Vulkan, done: &'v Signal, rec: Recorder) -> Result<Self, VkError> {
        match vk.start(&rec) {
            Ok(p) => Ok(Self {
                vk,
                done,
                sub: Some((p, rec)),
            }),
            Err(e) => {
                vk.free_recorder(rec);
                Err(e)
            }
        }
    }

    /// Lets the card go on, waits for the submission and unsets the event.
    pub(crate) fn release(&mut self) -> Result<(), VkError> {
        let Some((pending, rec)) = self.sub.take() else {
            return Ok(());
        };
        let set = self.vk.set_event(self.done);
        let waited = self.vk.wait(pending);
        self.vk.free_recorder(rec);
        let unset = self.vk.reset_event(self.done);
        set.and(waited).and(unset)
    }
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        // an error is on its way out already
        let _ = self.release();
    }
}
