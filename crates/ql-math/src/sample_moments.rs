//! Mean and sampling error of independent Monte Carlo replicates.
use crate::scaled_math::dd_two_sum;
use ql_ad::{Real, ScaledJetCoeff};
use thiserror::Error;

/// Power-of-two unit for a finite observation, including zero and subnormals.
pub(crate) fn magnitude_unit(x: f64) -> f64 {
    f64::from_bits(x.abs().to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SampleError {
    #[error("sample must be finite")]
    NonFinite,
    #[error("insufficient observations for the requested sample statistic")]
    TooFew,
    #[error("unrepresentable Monte Carlo statistic")]
    Numerical,
}

/// Add signed observations in the caller's order. Retain the low part
/// when cash nearly cancels or a common offset masks the dispersion.
/// The caller checks finite inputs, outputs and active derivative lanes.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct OrderedSum<T: Real> {
    sum: T,
    residual: T,
    low: f64,
    high: f64,
    scale: f64,
}

impl<T: Real> Default for OrderedSum<T> {
    fn default() -> Self {
        Self {
            sum: T::zero(),
            residual: T::zero(),
            low: f64::INFINITY,
            high: f64::NEG_INFINITY,
            scale: 1.,
        }
    }
}

impl<T: Real> OrderedSum<T> {
    #[inline]
    fn error(a: T, b: T, total: T) -> T {
        // A swallowed active term can have zero cash but nonzero sensitivity.
        // Keep ordinary rounding corrections off the reverse tape.
        let (big, small) = if a.val().abs() >= b.val().abs() {
            (a, b)
        } else {
            (b, a)
        };
        if small.val().abs() < 1e-8 * big.val().abs() && small.has_nonzero_derivative_lanes() {
            (big - total) + small
        } else {
            T::from_f64(dd_two_sum(a.val(), b.val()).1)
        }
    }

    #[inline]
    fn observe(&mut self, value: T) {
        self.low = self.low.min(value.val());
        self.high = self.high.max(value.val());
    }

    /// Append one observation without changing the order of earlier terms.
    #[inline]
    pub fn add(&mut self, value: T) {
        self.observe(value);
        self.accumulate(value);
    }

    /// Append the grouped observation `a + b`, returning its rounded
    /// value and retaining the grouping error for later cancellation.
    pub fn add_pair(&mut self, a: T, b: T) -> T {
        let pair = a + b;
        self.residual += Self::error(a, b, pair) * self.scale;
        self.add(pair);
        pair
    }

    /// Sum in the original input units, including any rescaling needed
    /// to keep the running total finite.
    pub fn value(&self) -> T {
        let total = self.total();
        if self.scale == 1. {
            total
        } else {
            total / self.scale
        }
    }

    /// Apply a common weight after netting, before restoring cash units.
    /// The unweighted total need not be representable.
    pub fn weighted_value(&self, weight: f64) -> T {
        if self.scale == 1. && !self.retain_residual() {
            return self.sum * weight;
        }
        let w = ScaledJetCoeff::from_f64(weight) / self.scale;
        T::sum_products(&[(w, [self.sum]), (w, [self.residual])])
    }

    /// Return the running sum and its separate rounding residual in the
    /// original input units. Neither component includes the other. Use only
    /// when both are individually representable, as unscaling can overflow.
    pub fn split_value(&self) -> (T, T) {
        if self.scale == 1. {
            (self.sum, self.residual)
        } else {
            (self.sum / self.scale, self.residual / self.scale)
        }
    }

    #[inline]
    fn accumulate(&mut self, value: T) {
        let term = if self.scale == 1. {
            value
        } else {
            value * self.scale
        };
        self.accumulate_scaled(term);
    }

    #[inline]
    fn accumulate_scaled(&mut self, mut term: T) {
        let mut next = self.sum + term;
        if !next.all_lanes_finite() && self.sum.all_lanes_finite() && term.all_lanes_finite() {
            self.sum = self.sum * 0.5;
            self.residual = self.residual * 0.5;
            term = term * 0.5;
            self.scale *= 0.5;
            next = self.sum + term;
        }
        self.residual += Self::error(self.sum, term, next);
        self.sum = next;
    }

    // Keep both parts in their original units until the large cash legs
    // cancel. Combining their exponents too early can erase a tiny residual.
    fn accumulate_group(&mut self, group: &Self) {
        if self.scale > group.scale {
            let ratio = group.scale / self.scale;
            self.sum = self.sum * ratio;
            self.residual = self.residual * ratio;
            self.scale = group.scale;
        }
        self.accumulate_scaled(group.sum * (self.scale / group.scale));
        self.residual += group.residual * (self.scale / group.scale);
    }

    fn ill_conditioned(&self) -> bool {
        let peak = self.low.abs().max(self.high.abs());
        self.scale != 1.
            || self.sum.val().abs() <= 1e-8 * peak
            || (self.low != self.high && self.high - self.low <= 1e-8 * peak)
    }

    fn numerator(&self) -> ScaledJetCoeff {
        ScaledJetCoeff::from_dd_exp2(self.sum.val(), self.residual.val(), 0)
    }

    fn retain_residual(&self) -> bool {
        self.ill_conditioned()
            && (self.residual.val() != 0. || self.residual.has_nonzero_derivative_lanes())
    }

    fn mean(&self, n: f64) -> T {
        if !self.retain_residual() {
            return self.sum / n;
        }
        let weight = ScaledJetCoeff::from_f64(1.) / n;
        T::lift_jet2(
            &[self.sum, self.residual],
            (self.numerator() / n).to_f64(),
            &ql_ad::Jet2Term {
                grad: [weight; 2],
                ..ql_ad::Jet2Term::zero()
            },
        )
    }

    fn total(&self) -> T {
        if !self.retain_residual() {
            return self.sum;
        }
        let one = ScaledJetCoeff::from_f64(1.);
        ql_ad::sum_products(&[(one, [self.sum]), (one, [self.residual])])
    }
}

/// Retain the caller-order cash result of [`OrderedSum`] while netting each
/// derivative lane independently. Opposing risks can have zero cash. Only
/// active observations require storage. Callers check finite inputs and outputs.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct OrderedRiskSum<T: Real> {
    cash: OrderedSum<T>,
    changes: Vec<(ScaledJetCoeff, [T; 1])>,
}

impl<T: Real> OrderedRiskSum<T> {
    pub fn add(&mut self, value: T) {
        if value.has_nonzero_derivative_lanes() {
            self.cash.add(T::from_f64(value.val()));
            self.changes
                .push((ScaledJetCoeff::from_f64(1.), [value - value.val()]));
        } else {
            self.cash.add(value);
        }
    }

    pub fn value(&self) -> T {
        self.with_risk(self.cash.value())
    }

    /// Apply the weight inside the risk contraction too. A net derivative
    /// may exceed the scalar range before the weight reduces it.
    pub fn weighted_value(&self, weight: f64) -> T {
        let cash = self.cash.weighted_value(weight);
        match self.changes.as_slice() {
            [] => cash,
            [(_, [single])] => cash + *single * weight,
            terms => {
                let w = ScaledJetCoeff::from_f64(weight);
                let scaled: Vec<_> = terms.iter().map(|(_, x)| (w, *x)).collect();
                cash + T::sum_products(&scaled)
            }
        }
    }

    /// Keep the running cash sum without its rounding correction. This is
    /// useful for sums of nonnegative charges whose sensitivities can cancel.
    pub fn uncompensated_value(&self) -> T {
        self.with_risk(self.cash.split_value().0)
    }

    fn with_risk(&self, cash: T) -> T {
        match self.changes.as_slice() {
            [] => cash,
            [(_, [single])] => cash + *single,
            terms => cash + T::sum_products(terms),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Dispersion {
    count: usize,
    mean: f64,
    unit: f64,
    ssq: f64,
    origin: f64,
    first_low: f64,
}
impl Dispersion {
    #[inline]
    fn push(&mut self, x: f64) -> Result<(), SampleError> {
        self.push_split(x, 0.)
    }

    #[inline]
    fn push_split(&mut self, x: f64, low: f64) -> Result<(), SampleError> {
        if !x.is_finite() {
            return Err(SampleError::NonFinite);
        }
        let next = self.count.checked_add(1).ok_or(SampleError::Numerical)?;
        let unit = magnitude_unit(x);
        if unit > self.unit {
            let ratio = self.unit / unit;
            self.mean *= ratio;
            self.origin *= ratio;
            self.ssq = (self.ssq * ratio) * ratio;
            self.unit = unit;
        }
        let normalized = x / self.unit;
        // At the first tiny difference, accumulate deviations from the
        // common offset. Subtract in scaled units to avoid overflow.
        if self.count == 0 {
            self.first_low = low;
        } else if self.ssq == 0.
            && self.origin == 0.
            && (normalized != self.mean || low != 0. || self.first_low != 0.)
            && (normalized - self.mean).abs() < 1e-8 * self.mean.abs()
        {
            self.origin = self.mean;
            self.mean = self.first_low / self.unit;
        }
        let low = if self.origin == 0. || low == 0. {
            0.
        } else {
            low / self.unit
        };
        let d = ((normalized - self.origin) + low) - self.mean;
        let dm = d / next as f64;
        self.ssq += (self.count as f64 * dm) * d;
        self.mean += dm;
        self.count = next;
        Ok(())
    }
    fn mean(&self) -> f64 {
        self.unit * (self.origin + self.mean)
    }

    fn standard_error(&self) -> f64 {
        let n = self.count as f64;
        self.unit * ((n / (n - 1.)) * (self.ssq / n) / n).sqrt()
    }
}

// Keep the low part for both centering and cancellation across pair means.
// Halve first only when the unscaled sum cannot be represented.
#[inline]
fn pair_mean(a: f64, b: f64) -> (f64, f64) {
    if (a + b).is_finite() {
        let sum = dd_two_sum(a, b);
        (sum.0 * 0.5, sum.1 * 0.5)
    } else {
        let half = dd_two_sum(a * 0.5, b * 0.5);
        (half.0, half.1)
    }
}

/// Welford mean and dispersion in power-of-two units. No square of a
/// cash-denominated observation is needed. Supply independent path values,
/// independent antithetic-pair means, or independent scramble means.
#[derive(Clone, Copy, Debug, Default)]
pub struct MonteCarloMoments {
    values: Dispersion,
    ordered: OrderedSum<f64>,
    path_order: bool,
    common_size: usize,
    grouped_sum: OrderedSum<f64>,
}
impl MonteCarloMoments {
    /// Preserve the legacy path-order total divided by count for the mean.
    #[doc(hidden)]
    pub fn in_path_order() -> Self {
        Self {
            path_order: true,
            ..Self::default()
        }
    }

    #[inline]
    pub fn push(&mut self, x: f64) -> Result<(), SampleError> {
        self.push_split(x, 0.)
    }

    /// Treat a pair as one independent observation, retaining the
    /// midpoint rounding error where representable.
    pub fn push_pair(&mut self, first: f64, second: f64) -> Result<(), SampleError> {
        let (mean, low) = pair_mean(first, second);
        self.push_split(mean, low)
    }

    /// Apply a common discount after pairing. Scale the rounded midpoint
    /// and its residual separately to preserve the original reduction.
    #[doc(hidden)]
    pub fn push_discounted_pair(
        &mut self,
        first: f64,
        second: f64,
        discount: f64,
    ) -> Result<(), SampleError> {
        if discount == 1. {
            return self.push_pair(first, second);
        }
        if !first.is_finite() || !second.is_finite() || !discount.is_finite() {
            return Err(SampleError::NonFinite);
        }
        let (cash, low) = if discount.abs() > 1. && (first + second).is_finite() {
            // Halving a subnormal first can erase a payable amount.
            let sum = dd_two_sum(first, second);
            (sum.0 * (discount * 0.5), sum.1 * (discount * 0.5))
        } else {
            let (mean, low) = pair_mean(first, second);
            (mean * discount, low * discount)
        };
        if cash.is_finite() {
            return self.push_split(cash, low);
        }
        // Midpoint rounding alone can push a finite result over MAX.
        let of = ScaledJetCoeff::from_f64;
        let value = (of(first) + of(second)).scale_exp2(-1) * discount;
        let cash = value.to_f64();
        if !cash.is_finite() {
            return Err(SampleError::Numerical);
        }
        self.push_split(cash, (value - of(cash)).to_f64())
    }

    /// Treat the mean of a nonempty replicate as one independent observation.
    /// Each replicate has equal weight regardless of its observation count.
    pub fn push_replicate_mean(&mut self, replicate: &Self) -> Result<(), SampleError> {
        let (mean, low) = replicate.split_mean()?;
        let common = self.count() == 0 || self.common_size == replicate.count();
        self.push_split(mean, low)?;
        // For equal-size nets, the overall mean can be formed with a
        // single division. Keep the usual observation order for dispersion.
        if common {
            self.common_size = replicate.count();
            self.grouped_sum.accumulate_group(&replicate.ordered);
        }
        Ok(())
    }

    #[inline]
    fn push_split(&mut self, x: f64, low: f64) -> Result<(), SampleError> {
        self.values.push_split(x, low)?;
        self.common_size = 0;
        self.ordered.add(x);
        self.ordered.residual += low * self.ordered.scale;
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.values.count
    }

    /// Arithmetic mean of one or more observations, independent or not.
    pub fn sample_mean(&self) -> Result<f64, SampleError> {
        self.split_mean().map(|(mean, _)| mean)
    }

    #[inline]
    fn split_mean(&self) -> Result<(f64, f64), SampleError> {
        if self.count() == 0 {
            return Err(SampleError::TooFew);
        }
        let raw = &self.ordered;
        let n = raw.scale * self.count() as f64;
        let hidden_spread = raw.low == raw.high && self.values.origin != 0.;
        let (mean, low) = if raw.ill_conditioned() || hidden_spread {
            // Divide both parts before rounding. Rounding just the total
            // first can move the mean by an ulp on a large common position.
            let q = if self.common_size > 0 {
                self.grouped_sum.numerator()
                    / (self.grouped_sum.scale * self.common_size as f64 * self.count() as f64)
            } else {
                raw.numerator() / n
            };
            let mean = q.to_f64();
            (mean, (q - ScaledJetCoeff::from_f64(mean)).to_f64())
        } else {
            let mean = if self.path_order {
                raw.sum / n
            } else {
                self.values.mean()
            };
            (mean, ((-mean).mul_add(n, raw.sum) + raw.residual) / n)
        };
        mean.is_finite()
            .then_some((mean, low))
            .ok_or(SampleError::Numerical)
    }

    /// Sample mean and standard error of that mean, in the input units.
    pub fn estimate(&self) -> Result<(f64, f64), SampleError> {
        if self.count() < 2 {
            return Err(SampleError::TooFew);
        }
        let mean = self.sample_mean()?;
        let se = self.values.standard_error();
        se.is_finite()
            .then_some((mean, se))
            .ok_or(SampleError::Numerical)
    }
}

/// Ordered path mean for active scalars. Antithetic pairs are averaged before
/// accumulation, with a final singleton carrying half a pair's weight.
pub struct AntitheticMean<T: Real> {
    antithetic: bool,
    pending_first: Option<T>,
    count: usize,
    ordered: OrderedSum<T>,
}

impl<T: Real> AntitheticMean<T> {
    pub fn new(antithetic: bool) -> Self {
        Self {
            antithetic,
            pending_first: None,
            count: 0,
            ordered: OrderedSum::default(),
        }
    }

    /// Supply both members of a pair consecutively, in simulation order.
    #[inline]
    pub fn push(&mut self, value: T) {
        self.count += 1;
        if self.antithetic {
            // Detect common cash offsets before averaging the pairs and
            // assigning half weight to a trailing singleton.
            self.ordered.observe(value);
            let Some(first) = self.pending_first.take() else {
                self.pending_first = Some(value);
                return;
            };
            let pair = first + value;
            let term = if pair.all_lanes_finite() {
                let error = OrderedSum::error(first, value, pair);
                self.ordered.residual += error * (0.5 * self.ordered.scale);
                pair * 0.5
            } else {
                first * 0.5 + value * 0.5
            };
            self.ordered.accumulate(term);
        } else {
            self.ordered.add(value);
        }
    }

    /// Each path counts once, including a final singleton. Non-finite lanes
    /// propagate to the caller, which owns the model’s input validation.
    pub fn finish(self) -> Result<T, SampleError> {
        self.finish_ordered(|sum, n| sum.mean(n))
    }

    /// Normalize by multiplication with a rounded reciprocal, retaining
    /// the arithmetic order of engines using `sum * (1 / path_count)`.
    pub fn finish_with_reciprocal(self) -> Result<T, SampleError> {
        self.finish_by(|sum, n| sum * T::from_f64(1. / n))
    }

    /// Apply the engine's normalization to the sum and path count, both
    /// scaled by the same weight. This preserves its original AD operations.
    pub fn finish_by(self, normalize: impl FnOnce(T, f64) -> T) -> Result<T, SampleError> {
        self.finish_ordered(|sum, n| normalize(sum.total(), n))
    }

    fn finish_ordered(
        mut self,
        normalize: impl FnOnce(OrderedSum<T>, f64) -> T,
    ) -> Result<T, SampleError> {
        if self.count == 0 {
            return Err(SampleError::TooFew);
        }
        if let Some(last) = self.pending_first {
            if self.count == 1 {
                self.ordered.sum = last;
                return Ok(normalize(self.ordered, 1.));
            }
            self.ordered.accumulate(last * 0.5);
        }
        let weight = if self.antithetic { 0.5 } else { 1. };
        Ok(normalize(
            self.ordered,
            self.ordered.scale * weight * self.count as f64,
        ))
    }
}

/// Price and sampling error with optional antithetic draws. Supply each pair
/// consecutively. A final unpaired draw contributes to the price and variance.
#[derive(Default)]
pub struct AntitheticStats {
    antithetic: bool,
    raw_sum: OrderedSum<f64>,
    raw_count: usize,
    observations: Dispersion,
    half_diffs: Dispersion,
    pending_first: Option<f64>,
}

impl AntitheticStats {
    pub fn new(antithetic: bool) -> Self {
        Self {
            antithetic,
            ..Self::default()
        }
    }

    #[inline]
    pub fn push(&mut self, value: f64) -> Result<(), SampleError> {
        if !value.is_finite() {
            return Err(SampleError::NonFinite);
        }
        self.raw_count = self
            .raw_count
            .checked_add(1)
            .ok_or(SampleError::Numerical)?;
        self.raw_sum.add(value);
        if !self.antithetic {
            return self.observations.push(value);
        }
        if let Some(first) = self.pending_first.take() {
            self.half_diffs.push(first.midpoint(-value))?;
            let (pair, low) = pair_mean(first, value);
            self.observations.push_split(pair, low)?;
        } else {
            self.pending_first = Some(value);
        }
        Ok(())
    }

    /// Path-order mean and estimated standard error. One independent draw or
    /// a single antithetic pair uses the pricing convention of zero error.
    pub fn finish(self) -> Result<(f64, f64), SampleError> {
        if self.raw_count == 0 {
            return Err(SampleError::TooFew);
        }
        let n = self.raw_count as f64;
        let raw = self.raw_sum;
        let mean = raw.mean(raw.scale * n);
        let k = self.observations.count;
        let se = match (self.pending_first, k) {
            (Some(last), 1) => {
                // With one pair, estimate its variance from the singleton
                // contrast. Subtract first to retain small differences.
                let pair = self.observations.mean();
                let obs = self.observations;
                let contrast = (pair - last) + obs.first_low;
                let half_diff = self.half_diffs.mean();
                let scale = contrast
                    .abs()
                    .max(half_diff.abs())
                    .clamp(f64::MIN_POSITIVE, f64::MAX);
                let a = if contrast.is_finite() {
                    contrast / scale
                } else {
                    pair / scale - last / scale
                }
                .powi(2);
                let b = (half_diff / scale).powi(2);
                scale * ((2.5 * a - 1.5 * b).max(0.5 * (a + b)) / 9.0).sqrt()
            }
            (_, 0 | 1) => 0.0,
            (None, _) => self.observations.standard_error(),
            (Some(_), _) => {
                // For n = 2k + 1, n² Var(mean) = (4k + 1) Var(pair) + E[half_diff²].
                let k = k as f64;
                let pair_se = self.observations.standard_error();
                let diffs = self.half_diffs;
                let tail_se =
                    (diffs.unit / n) * (diffs.origin + diffs.mean).hypot((diffs.ssq / k).sqrt());
                (pair_se * (((4.0 * k + 1.0) * k).sqrt() / n)).hypot(tail_se)
            }
        };
        if !mean.is_finite() || !se.is_finite() {
            return Err(SampleError::Numerical);
        }
        Ok((mean, se))
    }
}
