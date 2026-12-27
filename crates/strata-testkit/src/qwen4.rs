//! The `qwen4exp` decode-loop adapter of the MTP tests (S06-R015/R016).

use strata_engine::model::ModelError;
use strata_engine::model4::{Checkpoint4, Qwen4Exp, SeqState4};
use strata_engine::speculate::Decoder;

/// A `qwen4exp` model and one sequence behind [`Decoder`]. With `residuals` set, `feed_traced` returns the main
/// residual rows; without it, it makes the trait default's single `feed`/`feed_all` call and returns no residuals.
pub struct Qwen4Decoder<'a, 'm> {
    m: &'a Qwen4Exp<'m>,
    pub st: SeqState4,
    residuals: bool,
}

impl<'a, 'm> Qwen4Decoder<'a, 'm> {
    /// Wraps `m` at sequence state `st`; `residuals` selects whether traced calls report residual rows.
    pub fn new(m: &'a Qwen4Exp<'m>, st: SeqState4, residuals: bool) -> Self {
        Self { m, st, residuals }
    }
}

impl Decoder for Qwen4Decoder<'_, '_> {
    type Checkpoint = Checkpoint4;
    fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.m.forward_batch(&mut self.st, t)
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.m.forward_batch_all(&mut self.st, t)
    }
    fn feed_traced(
        &mut self,
        t: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        if !self.residuals {
            let logits = if all_rows {
                self.feed_all(t)?
            } else {
                self.feed(t)?
            };
            return Ok((logits, None));
        }
        let (logits, res) = if all_rows {
            self.m.forward_batch_all_residuals(&mut self.st, t)?
        } else {
            self.m.forward_batch_residuals(&mut self.st, t)?
        };
        Ok((logits, Some(res)))
    }
    fn checkpoint(&self) -> Checkpoint4 {
        self.st.checkpoint()
    }
    fn restore(&mut self, ck: &Checkpoint4) {
        self.st.restore(ck);
    }
}
