//! Hazard-rate spread/factor curve adapters and unconditional default-density curves.

use crate::{CreditError, SurvivalProbabilityCurve, merge_knots};
use ql_ad::Real;
use ql_time::{Date, DayCounter};

/// Common query interface for single-name default-probability term structures.
pub trait DefaultProbabilityTermStructure<T: Real = f64>: Send + Sync {
    fn reference_date(&self) -> Date;
    fn survival_probability(&self, t: f64) -> T;
    fn hazard_rate(&self, t: f64) -> T;
    fn default_density(&self, t: f64) -> T {
        self.survival_probability(t) * self.hazard_rate(t)
    }
    fn default_probability(&self, t1: f64, t2: f64) -> T;
    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T;
}

impl<T: Real> DefaultProbabilityTermStructure<T> for SurvivalProbabilityCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn survival_probability(&self, t: f64) -> T {
        Self::survival_probability(self, t)
    }

    fn hazard_rate(&self, t: f64) -> T {
        Self::hazard_rate(self, t)
    }

    fn default_probability(&self, t1: f64, t2: f64) -> T {
        Self::default_probability(self, t1, t2)
    }

    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        Self::conditional_default_probability(self, lo, hi)
    }
}

/// Additive hazard-rate spread specification `s(t)` in `h(t) = h_0(t) + s(t)`.
#[derive(Clone, Debug, PartialEq)]
pub enum HazardSpread<T: Real = f64> {
    Constant(T),
    /// Backward-flat piecewise spread on strictly increasing positive `pillar_times`.
    Piecewise {
        pillar_times: Vec<f64>,
        spreads: Vec<T>,
    },
}

impl<T: Real> HazardSpread<T> {
    fn validate(&self) -> Result<(), CreditError> {
        match self {
            Self::Constant(s) => {
                if !s.all_lanes_finite() {
                    return Err(CreditError::InvalidInput);
                }
            }
            Self::Piecewise {
                pillar_times,
                spreads,
            } => {
                if pillar_times.is_empty()
                    || pillar_times.len() != spreads.len()
                    || !pillar_times.iter().all(|t| t.is_finite() && *t > 0.0)
                    || !pillar_times.windows(2).all(|w| w[1] > w[0])
                    || spreads.iter().any(|s| !s.all_lanes_finite())
                {
                    return Err(CreditError::InvalidInput);
                }
            }
        }
        Ok(())
    }

    fn at(&self, t: f64) -> T {
        match self {
            Self::Constant(s) => *s,
            Self::Piecewise {
                pillar_times,
                spreads,
            } => {
                let last = spreads.len() - 1;
                let idx = pillar_times.partition_point(|&x| x < t).min(last);
                spreads[idx]
            }
        }
    }

    fn knots(&self) -> &[f64] {
        match self {
            Self::Constant(_) => &[],
            Self::Piecewise { pillar_times, .. } => pillar_times,
        }
    }
}

/// Default-probability curve applying an additive constant or piecewise spread
/// `h(t) = h_0(t) + s(t)` to a base [`SurvivalProbabilityCurve`], enforcing `h(t) >= 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpreadedHazardRateCurve<T: Real = f64> {
    base: SurvivalProbabilityCurve<T>,
    spread: HazardSpread<T>,
    effective: SurvivalProbabilityCurve<T>,
}

impl<T: Real> SpreadedHazardRateCurve<T> {
    pub fn try_new(
        base: SurvivalProbabilityCurve<T>,
        spread: HazardSpread<T>,
    ) -> Result<Self, CreditError> {
        base.validate_nodes()?;
        spread.validate()?;
        let mut knots = Vec::with_capacity(base.pillar_times.len() + spread.knots().len());
        knots.extend_from_slice(&base.pillar_times);
        knots.extend_from_slice(spread.knots());
        knots.sort_by(f64::total_cmp);
        merge_knots(&mut knots);
        if knots.is_empty() {
            return Err(CreditError::InvalidInput);
        }
        let mut hazards = Vec::with_capacity(knots.len());
        let mut left = 0.0;
        for &right in &knots {
            let mid = left + 0.5 * (right - left);
            let h = base.hazard_rate(mid) + spread.at(mid);
            if !h.all_lanes_finite() || h.val() < 0.0 {
                return Err(CreditError::InvalidInput);
            }
            hazards.push(h);
            left = right;
        }
        let tail_probe = left + 1.0;
        let h_tail = base.hazard_rate(tail_probe) + spread.at(tail_probe);
        if !h_tail.all_lanes_finite() || h_tail.val() < 0.0 {
            return Err(CreditError::InvalidInput);
        }
        let effective = SurvivalProbabilityCurve::try_new(base.reference_date, knots, hazards)?;
        Ok(Self {
            base,
            spread,
            effective,
        })
    }

    pub fn try_new_constant(
        base: SurvivalProbabilityCurve<T>,
        spread: T,
    ) -> Result<Self, CreditError> {
        Self::try_new(base, HazardSpread::Constant(spread))
    }

    pub fn try_new_piecewise(
        base: SurvivalProbabilityCurve<T>,
        pillar_times: Vec<f64>,
        spreads: Vec<T>,
    ) -> Result<Self, CreditError> {
        Self::try_new(
            base,
            HazardSpread::Piecewise {
                pillar_times,
                spreads,
            },
        )
    }

    pub fn reference_date(&self) -> Date {
        self.effective.reference_date
    }

    pub fn base_curve(&self) -> &SurvivalProbabilityCurve<T> {
        &self.base
    }

    pub fn spread(&self) -> &HazardSpread<T> {
        &self.spread
    }

    pub fn as_survival_curve(&self) -> &SurvivalProbabilityCurve<T> {
        &self.effective
    }

    pub fn into_survival_curve(self) -> SurvivalProbabilityCurve<T> {
        self.effective
    }

    pub fn pillar_times(&self) -> &[f64] {
        &self.effective.pillar_times
    }

    pub fn hazard_rate(&self, t: f64) -> T {
        self.effective.hazard_rate(t)
    }

    pub fn survival_probability(&self, t: f64) -> T {
        self.effective.survival_probability(t)
    }

    pub fn default_density(&self, t: f64) -> T {
        self.survival_probability(t) * self.hazard_rate(t)
    }

    pub fn default_probability(&self, t1: f64, t2: f64) -> T {
        self.effective.default_probability(t1, t2)
    }

    pub fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        self.effective.conditional_default_probability(lo, hi)
    }
}

impl<T: Real> DefaultProbabilityTermStructure<T> for SpreadedHazardRateCurve<T> {
    fn reference_date(&self) -> Date {
        self.effective.reference_date
    }

    fn survival_probability(&self, t: f64) -> T {
        self.effective.survival_probability(t)
    }

    fn hazard_rate(&self, t: f64) -> T {
        self.effective.hazard_rate(t)
    }

    fn default_probability(&self, t1: f64, t2: f64) -> T {
        self.effective.default_probability(t1, t2)
    }

    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        self.effective.conditional_default_probability(lo, hi)
    }
}

/// Multiplicative hazard-rate scaling `alpha(t)` in `h(t) = alpha(t) * h_0(t)`.
#[derive(Clone, Debug, PartialEq)]
pub enum HazardFactor<T: Real = f64> {
    Constant(T),
    /// Backward-flat piecewise multiplier on strictly increasing positive `pillar_times`.
    Piecewise {
        pillar_times: Vec<f64>,
        factors: Vec<T>,
    },
}

impl<T: Real> HazardFactor<T> {
    fn validate(&self) -> Result<(), CreditError> {
        match self {
            Self::Constant(a) => {
                if !a.all_lanes_finite() || a.val() < 0.0 {
                    return Err(CreditError::InvalidInput);
                }
            }
            Self::Piecewise {
                pillar_times,
                factors,
            } => {
                if pillar_times.is_empty()
                    || pillar_times.len() != factors.len()
                    || !pillar_times.iter().all(|t| t.is_finite() && *t > 0.0)
                    || !pillar_times.windows(2).all(|w| w[1] > w[0])
                    || factors
                        .iter()
                        .any(|a| !a.all_lanes_finite() || a.val() < 0.0)
                {
                    return Err(CreditError::InvalidInput);
                }
            }
        }
        Ok(())
    }

    fn at(&self, t: f64) -> T {
        match self {
            Self::Constant(a) => *a,
            Self::Piecewise {
                pillar_times,
                factors,
            } => {
                let last = factors.len() - 1;
                let idx = pillar_times.partition_point(|&x| x < t).min(last);
                factors[idx]
            }
        }
    }

    fn knots(&self) -> &[f64] {
        match self {
            Self::Constant(_) => &[],
            Self::Piecewise { pillar_times, .. } => pillar_times,
        }
    }
}

/// Default-probability curve applying a nonnegative multiplicative factor
/// `h(t) = alpha(t) * h_0(t)` to a base [`SurvivalProbabilityCurve`].
#[derive(Clone, Debug, PartialEq)]
pub struct FactorSpreadedHazardRateCurve<T: Real = f64> {
    base: SurvivalProbabilityCurve<T>,
    factor: HazardFactor<T>,
    effective: SurvivalProbabilityCurve<T>,
}

impl<T: Real> FactorSpreadedHazardRateCurve<T> {
    pub fn try_new(
        base: SurvivalProbabilityCurve<T>,
        factor: HazardFactor<T>,
    ) -> Result<Self, CreditError> {
        base.validate_nodes()?;
        factor.validate()?;
        let mut knots = Vec::with_capacity(base.pillar_times.len() + factor.knots().len());
        knots.extend_from_slice(&base.pillar_times);
        knots.extend_from_slice(factor.knots());
        knots.sort_by(f64::total_cmp);
        merge_knots(&mut knots);
        if knots.is_empty() {
            return Err(CreditError::InvalidInput);
        }
        let mut hazards = Vec::with_capacity(knots.len());
        let mut left = 0.0;
        for &right in &knots {
            let mid = left + 0.5 * (right - left);
            let h = factor.at(mid) * base.hazard_rate(mid);
            if !h.all_lanes_finite() || h.val() < 0.0 {
                return Err(CreditError::InvalidInput);
            }
            hazards.push(h);
            left = right;
        }
        let tail_probe = left + 1.0;
        let h_tail = factor.at(tail_probe) * base.hazard_rate(tail_probe);
        if !h_tail.all_lanes_finite() || h_tail.val() < 0.0 {
            return Err(CreditError::InvalidInput);
        }
        let effective = SurvivalProbabilityCurve::try_new(base.reference_date, knots, hazards)?;
        Ok(Self {
            base,
            factor,
            effective,
        })
    }

    pub fn try_new_constant(
        base: SurvivalProbabilityCurve<T>,
        factor: T,
    ) -> Result<Self, CreditError> {
        Self::try_new(base, HazardFactor::Constant(factor))
    }

    /// Construct from QuantLib's relative spread convention `alpha = 1 + spread`.
    pub fn try_new_relative_spread(
        base: SurvivalProbabilityCurve<T>,
        relative_spread: T,
    ) -> Result<Self, CreditError> {
        Self::try_new_constant(base, T::one() + relative_spread)
    }

    pub fn try_new_piecewise(
        base: SurvivalProbabilityCurve<T>,
        pillar_times: Vec<f64>,
        factors: Vec<T>,
    ) -> Result<Self, CreditError> {
        Self::try_new(
            base,
            HazardFactor::Piecewise {
                pillar_times,
                factors,
            },
        )
    }

    pub fn reference_date(&self) -> Date {
        self.effective.reference_date
    }

    pub fn base_curve(&self) -> &SurvivalProbabilityCurve<T> {
        &self.base
    }

    pub fn factor(&self) -> &HazardFactor<T> {
        &self.factor
    }

    pub fn as_survival_curve(&self) -> &SurvivalProbabilityCurve<T> {
        &self.effective
    }

    pub fn into_survival_curve(self) -> SurvivalProbabilityCurve<T> {
        self.effective
    }

    pub fn pillar_times(&self) -> &[f64] {
        &self.effective.pillar_times
    }

    pub fn hazard_rate(&self, t: f64) -> T {
        self.effective.hazard_rate(t)
    }

    pub fn survival_probability(&self, t: f64) -> T {
        self.effective.survival_probability(t)
    }

    pub fn default_density(&self, t: f64) -> T {
        self.survival_probability(t) * self.hazard_rate(t)
    }

    pub fn default_probability(&self, t1: f64, t2: f64) -> T {
        self.effective.default_probability(t1, t2)
    }

    pub fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        self.effective.conditional_default_probability(lo, hi)
    }
}

impl<T: Real> DefaultProbabilityTermStructure<T> for FactorSpreadedHazardRateCurve<T> {
    fn reference_date(&self) -> Date {
        self.effective.reference_date
    }

    fn survival_probability(&self, t: f64) -> T {
        self.effective.survival_probability(t)
    }

    fn hazard_rate(&self, t: f64) -> T {
        self.effective.hazard_rate(t)
    }

    fn default_probability(&self, t1: f64, t2: f64) -> T {
        self.effective.default_probability(t1, t2)
    }

    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        self.effective.conditional_default_probability(lo, hi)
    }
}

/// Interpolation scheme for unconditional default density `p(t) = -S'(t)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultDensityInterpolation {
    /// Piecewise-constant backward-flat default density on each interval `(t_{i-1}, t_i]`.
    BackwardFlat,
    /// Piecewise-linear default density with exact trapezoidal cumulative default mass.
    Linear,
}

/// Unconditional default-density curve `p(t) = -S'(t)` with exact survival
/// `S(t) = 1 - \int_0^t p(u) du \in (0, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct InterpolatedDefaultDensityCurve<T: Real = f64> {
    reference_date: Date,
    /// Node times starting at `0.0` (`0 = t_0 < t_1 < ... < t_n`).
    times: Vec<f64>,
    densities: Vec<T>,
    interpolation: DefaultDensityInterpolation,
    /// Exact cumulative default probability `\int_0^{t_i} p(u) du` at each node `i`.
    cumulative_masses: Vec<T>,
}

impl<T: Real> InterpolatedDefaultDensityCurve<T> {
    /// Build from node times (either starting at `0.0 < t_1 < ... < t_n` or positive
    /// pillars `0 < t_1 < ... < t_n`, in which case `t_0 = 0.0` uses flat-left `p(0) = p_1`)
    /// and nonnegative unconditional default densities whose integral to `t_n` is `< 1`.
    pub fn try_new(
        reference_date: Date,
        times: Vec<f64>,
        densities: Vec<T>,
        interpolation: DefaultDensityInterpolation,
    ) -> Result<Self, CreditError> {
        if times.is_empty()
            || times.len() != densities.len()
            || times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || !times.windows(2).all(|w| w[1] > w[0])
            || densities
                .iter()
                .any(|d| !d.all_lanes_finite() || d.val() < 0.0)
        {
            return Err(CreditError::InvalidInput);
        }
        let (full_times, full_densities) = if times[0] == 0.0 {
            if times.len() < 2 {
                return Err(CreditError::InvalidInput);
            }
            (times, densities)
        } else {
            let mut ts = Vec::with_capacity(times.len() + 1);
            let mut ds = Vec::with_capacity(densities.len() + 1);
            ts.push(0.0);
            ts.extend_from_slice(&times);
            ds.push(densities[0]);
            ds.extend_from_slice(&densities);
            (ts, ds)
        };

        let m = full_times.len();
        let mut cumulative_masses = Vec::with_capacity(m);
        let mut acc = T::zero();
        cumulative_masses.push(acc);
        for i in 1..m {
            let dt = full_times[i] - full_times[i - 1];
            let seg = match interpolation {
                DefaultDensityInterpolation::BackwardFlat => full_densities[i] * dt,
                DefaultDensityInterpolation::Linear => {
                    (full_densities[i - 1] + full_densities[i]) * (0.5 * dt)
                }
            };
            acc += seg;
            if !acc.all_lanes_finite() || acc.val() < 0.0 || acc.val() >= 1.0 {
                return Err(CreditError::InvalidInput);
            }
            cumulative_masses.push(acc);
        }

        Ok(Self {
            reference_date,
            times: full_times,
            densities: full_densities,
            interpolation,
            cumulative_masses,
        })
    }

    /// Construct from explicit dates (`dates[0]` is `reference_date`) and `day_counter`.
    pub fn from_dates(
        dates: &[Date],
        densities: Vec<T>,
        day_counter: DayCounter,
        interpolation: DefaultDensityInterpolation,
    ) -> Result<Self, CreditError> {
        if dates.len() < 2
            || dates.len() != densities.len()
            || !dates.windows(2).all(|w| w[1] > w[0])
        {
            return Err(CreditError::InvalidInput);
        }
        let origin = dates[0];
        let mut times = Vec::with_capacity(dates.len());
        times.push(0.0);
        for &d in &dates[1..] {
            let yf = day_counter.year_fraction(origin, d, None, None);
            if !yf.is_finite() || yf <= 0.0 {
                return Err(CreditError::InvalidInput);
            }
            times.push(yf);
        }
        Self::try_new(origin, times, densities, interpolation)
    }

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }

    pub fn times(&self) -> &[f64] {
        &self.times
    }

    pub fn default_densities(&self) -> &[T] {
        &self.densities
    }

    pub fn interpolation(&self) -> DefaultDensityInterpolation {
        self.interpolation
    }

    pub fn max_time(&self) -> f64 {
        self.times[self.times.len() - 1]
    }

    /// Horizon `t*` up to which flat tail density keeps `S(t) = 1 - \int_0^t p(u) du > 0`
    /// (`f64::INFINITY` when the terminal density is zero).
    pub fn max_survivable_time(&self) -> f64 {
        let last = self.densities.len() - 1;
        let p_tail = self.densities[last].val();
        if p_tail == 0.0 {
            f64::INFINITY
        } else {
            let rem = 1.0 - self.cumulative_masses[last].val();
            self.times[last] + rem / p_tail
        }
    }

    /// Unconditional default density `p(t) = -S'(t)`.
    pub fn default_density(&self, t: f64) -> T {
        if t.is_nan() || t < 0.0 {
            return T::from_f64(f64::NAN);
        }
        if t == 0.0 {
            return self.densities[0];
        }
        let last = self.times.len() - 1;
        if t >= self.times[last] {
            return self.densities[last];
        }
        // Find segment `i >= 1` with `times[i - 1] < t <= times[i]`.
        let i = self.times.partition_point(|&x| x < t).clamp(1, last);
        match self.interpolation {
            DefaultDensityInterpolation::BackwardFlat => self.densities[i],
            DefaultDensityInterpolation::Linear => {
                let t0 = self.times[i - 1];
                let t1 = self.times[i];
                let w = (t - t0) / (t1 - t0);
                self.densities[i - 1] + (self.densities[i] - self.densities[i - 1]) * w
            }
        }
    }

    fn cumulative_default_integral(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let last = self.times.len() - 1;
        if t >= self.times[last] {
            return self.cumulative_masses[last] + self.densities[last] * (t - self.times[last]);
        }
        let i = self.times.partition_point(|&x| x < t).clamp(1, last);
        let t0 = self.times[i - 1];
        let dt = t - t0;
        let seg = match self.interpolation {
            DefaultDensityInterpolation::BackwardFlat => self.densities[i] * dt,
            DefaultDensityInterpolation::Linear => {
                let t1 = self.times[i];
                let slope = (self.densities[i] - self.densities[i - 1]) / (t1 - t0);
                (self.densities[i - 1] + slope * (0.5 * dt)) * dt
            }
        };
        self.cumulative_masses[i - 1] + seg
    }

    /// Checked survival probability `S(t) = 1 - \int_0^t p(u) du \in (0, 1]`.
    /// Rejects negative times or extrapolation beyond [`Self::max_survivable_time`] where
    /// flat tail density would violate `S(t) > 0`.
    pub fn try_survival_probability(&self, t: f64) -> Result<T, CreditError> {
        if !t.is_finite() || t < 0.0 {
            return Err(CreditError::InvalidInput);
        }
        if t == 0.0 {
            return Ok(T::one());
        }
        let s = T::one() - self.cumulative_default_integral(t);
        if !s.all_lanes_finite() || s.val() <= 0.0 || s.val() > 1.0 {
            return Err(CreditError::InvalidInput);
        }
        Ok(s)
    }

    /// Exact survival probability `S(t) = 1 - \int_0^t p(u) du \in (0, 1]` on valid times
    /// (`NaN` if queried past survival exhaustion where `S(t) <= 0`).
    pub fn survival_probability(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 {
            return T::one();
        }
        self.try_survival_probability(t)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }

    /// Instantaneous hazard rate `h(t) = p(t) / S(t)`.
    pub fn hazard_rate(&self, t: f64) -> T {
        if t.is_nan() || t < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let s = self.survival_probability(t);
        if !s.all_lanes_finite() || s.val() <= 0.0 {
            return T::from_f64(f64::NAN);
        }
        self.default_density(t) / s
    }

    /// Unconditional probability of default `\int_{t_1}^{t_2} p(u) du = S(t_1) - S(t_2)`.
    pub fn default_probability(&self, t1: f64, t2: f64) -> T {
        if t1.is_nan() || t2.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let lo = t1.min(t2).max(0.0);
        let hi = t1.max(t2).max(0.0);
        if lo == hi {
            return T::zero();
        }
        let s_hi = self.survival_probability(hi);
        if !s_hi.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let diff = self.cumulative_default_integral(hi) - self.cumulative_default_integral(lo);
        if t1 > t2 { -diff } else { diff }
    }

    /// Conditional probability of default in `(lo, hi]` given survival at `lo`.
    pub fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        if lo < 0.0 || hi < lo || lo.is_nan() || hi.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if hi == lo {
            return T::zero();
        }
        let s_lo = self.survival_probability(lo);
        let s_hi = self.survival_probability(hi);
        if !s_lo.all_lanes_finite() || !s_hi.all_lanes_finite() || s_lo.val() <= 0.0 {
            return T::from_f64(f64::NAN);
        }
        (self.cumulative_default_integral(hi) - self.cumulative_default_integral(lo)) / s_lo
    }
}

impl<T: Real> DefaultProbabilityTermStructure<T> for InterpolatedDefaultDensityCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn survival_probability(&self, t: f64) -> T {
        Self::survival_probability(self, t)
    }

    fn hazard_rate(&self, t: f64) -> T {
        Self::hazard_rate(self, t)
    }

    fn default_density(&self, t: f64) -> T {
        Self::default_density(self, t)
    }

    fn default_probability(&self, t1: f64, t2: f64) -> T {
        Self::default_probability(self, t1, t2)
    }

    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        Self::conditional_default_probability(self, lo, hi)
    }
}
