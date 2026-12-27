//! What a sampling value may be (spec S12a-R006): once for a request, a model file's own values and the web page's settings.

/// The values a parameter takes, and how an error says so.
pub(crate) struct Limit {
    /// Ends "KEY: ".
    pub(crate) allowed: &'static str,
    pub(crate) fits: fn(f64) -> bool,
}

/// 0 is greedy.
pub(crate) const TEMPERATURE: Limit = Limit {
    allowed: "a number >= 0",
    fits: |t| t >= 0.0 && t.is_finite(),
};

/// The web page's setting stops where its slider does (S21-R009); a request may ask for more.
pub(crate) const SHARED_TEMPERATURE: Limit = Limit {
    allowed: "0..2",
    fits: |t| (0.0..=2.0).contains(&t),
};

/// 0 would leave no token.
pub(crate) const TOP_P: Limit = Limit {
    allowed: "0 < top_p <= 1",
    fits: |p| p > 0.0 && p <= 1.0,
};

/// The sampler and the device's own selection keep 64 candidates at most.
pub(crate) const TOP_K: Limit = Limit {
    allowed: "an integer 1..64",
    fits: |k| k.fract() == 0.0 && (1.0..=64.0).contains(&k),
};

/// 0 is off.
pub(crate) const MIN_P: Limit = Limit {
    allowed: "0 <= min_p <= 1",
    fits: |p| (0.0..=1.0).contains(&p),
};

#[cfg(test)]
mod tests {
    use super::{Limit, MIN_P, SHARED_TEMPERATURE, TEMPERATURE, TOP_K, TOP_P};

    // covers S12a-R006
    #[test]
    fn each_limit_takes_its_ends_and_nothing_past_them() {
        let above = |v: f64| v + 1e-9;
        for (limit, takes, refuses) in [
            (&TEMPERATURE, vec![0.0, 0.7, 2.5], vec![-0.1]),
            (&SHARED_TEMPERATURE, vec![0.0, 2.0], vec![-0.1, above(2.0)]),
            (&TOP_P, vec![1e-9, 0.95, 1.0], vec![0.0, -0.1, above(1.0)]),
            (&TOP_K, vec![1.0, 40.0, 64.0], vec![0.0, 1.5, 65.0, -1.0]),
            (&MIN_P, vec![0.0, 0.05, 1.0], vec![-1e-9, above(1.0)]),
        ] {
            let Limit { allowed, fits } = limit;
            for v in takes {
                assert!(fits(v), "{v} is {allowed}");
            }
            for v in refuses.into_iter().chain([f64::NAN, f64::INFINITY]) {
                assert!(!fits(v), "{v} is not {allowed}");
            }
        }
    }
}
