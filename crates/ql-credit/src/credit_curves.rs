//! Hazard-rate spread/factor curve adapters and unconditional default-density curves.

use crate::{CreditError, SurvivalProbabilityCurve, exact_curve_knots};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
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

    fn default_density(&self, t: f64) -> T {
        let hazard = self.hazard_rate(t);
        if t <= 0. {
            return hazard;
        }
        let log = -self.integrated_hazard(0., t);
        crate::dated_affine_survival::weighted_exp(log, hazard)
    }

    fn default_probability(&self, t1: f64, t2: f64) -> T {
        Self::default_probability(self, t1, t2)
    }

    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        Self::conditional_default_probability(self, lo, hi)
    }
}

pub(super) fn validate_piecewise_pillars<T: Real>(
    pillar_times: &[f64],
    values: &[T],
    require_nonneg: bool,
) -> Result<(), CreditError> {
    if pillar_times.is_empty()
        || pillar_times.len() != values.len()
        || !pillar_times.iter().all(|t| t.is_finite() && *t > 0.0)
        || !pillar_times.windows(2).all(|w| w[1] > w[0])
        || values
            .iter()
            .any(|v| !v.all_lanes_finite() || (require_nonneg && v.val() < 0.0))
    {
        return Err(CreditError::InvalidInput);
    }
    Ok(())
}

fn backward_flat_at<T: Real>(pillar_times: &[f64], values: &[T], t: f64) -> T {
    let last = values.len() - 1;
    let idx = pillar_times.partition_point(|&x| x < t).min(last);
    values[idx]
}

fn build_transformed_survival_curve<T: Real>(
    base: &SurvivalProbabilityCurve<T>,
    extra_knots: &[f64],
    mut transform: impl FnMut(f64, T) -> T,
) -> Result<SurvivalProbabilityCurve<T>, CreditError> {
    TapeScope::rollback_on_err(|| {
        let knots = exact_curve_knots(&base.pillar_times, extra_knots);
        // Both inputs are backward-flat, with the final rate continuing past maturity.
        let hazards = knots
            .iter()
            .map(|&right| transform(right, base.hazard_rate(right)))
            .collect();
        SurvivalProbabilityCurve::try_new(base.reference_date, knots, hazards)
    })
}

macro_rules! impl_delegating_hazard_curve {
    ($ty:ident) => {
        impl<T: Real> $ty<T> {
            pub fn reference_date(&self) -> Date {
                self.effective.reference_date
            }

            pub fn base_curve(&self) -> &SurvivalProbabilityCurve<T> {
                &self.base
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
                self.effective.default_density(t)
            }

            pub fn default_probability(&self, t1: f64, t2: f64) -> T {
                self.effective.default_probability(t1, t2)
            }

            pub fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
                self.effective.conditional_default_probability(lo, hi)
            }
        }

        impl<T: Real> DefaultProbabilityTermStructure<T> for $ty<T> {
            fn reference_date(&self) -> Date {
                self.effective.reference_date
            }

            fn survival_probability(&self, t: f64) -> T {
                self.effective.survival_probability(t)
            }

            fn hazard_rate(&self, t: f64) -> T {
                self.effective.hazard_rate(t)
            }

            fn default_density(&self, t: f64) -> T {
                self.effective.default_density(t)
            }

            fn default_probability(&self, t1: f64, t2: f64) -> T {
                self.effective.default_probability(t1, t2)
            }

            fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
                self.effective.conditional_default_probability(lo, hi)
            }
        }
    };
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
                Ok(())
            }
            Self::Piecewise {
                pillar_times,
                spreads,
            } => validate_piecewise_pillars(pillar_times, spreads, false),
        }
    }

    fn at(&self, t: f64) -> T {
        match self {
            Self::Constant(s) => *s,
            Self::Piecewise {
                pillar_times,
                spreads,
            } => backward_flat_at(pillar_times, spreads, t),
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
        let effective =
            build_transformed_survival_curve(&base, spread.knots(), |t, h| h + spread.at(t))?;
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

    pub fn spread(&self) -> &HazardSpread<T> {
        &self.spread
    }
}

impl_delegating_hazard_curve!(SpreadedHazardRateCurve);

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
                Ok(())
            }
            Self::Piecewise {
                pillar_times,
                factors,
            } => validate_piecewise_pillars(pillar_times, factors, true),
        }
    }

    fn at(&self, t: f64) -> T {
        match self {
            Self::Constant(a) => *a,
            Self::Piecewise {
                pillar_times,
                factors,
            } => backward_flat_at(pillar_times, factors, t),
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
        let effective =
            build_transformed_survival_curve(&base, factor.knots(), |t, h| factor.at(t) * h)?;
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
        TapeScope::rollback_on_err(|| Self::try_new_constant(base, T::one() + relative_spread))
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

    pub fn factor(&self) -> &HazardFactor<T> {
        &self.factor
    }
}

impl_delegating_hazard_curve!(FactorSpreadedHazardRateCurve);

/// Interpolation scheme for unconditional default density `p(t) = -S'(t)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultDensityInterpolation {
    /// Piecewise-constant backward-flat default density on each interval `(t_{i-1}, t_i]`.
    BackwardFlat,
    /// Piecewise-linear default density with exact trapezoidal cumulative default mass.
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RateIntegral<T> {
    pub(super) value: Wide,
    risk: T,
}

// Given delta = (dN − (N/D) dD)/D, recover the full centered change in
// N/D. Each multiplication by −dD/D contributes one further live order.
pub(super) fn quotient_change<T: Real>(delta: T, d_den: T, den: Wide) -> T {
    let unit = Wide::from_f64(1.);
    let minus_inv = -unit / den;
    let mut risk = delta;
    for _ in 1..T::derivative_order() {
        risk = T::sum_products(&[(unit, [delta, T::one()]), (minus_inv, [risk, d_den])]);
    }
    risk
}

impl<T: Real> RateIntegral<T> {
    pub(super) fn zero() -> Self {
        Self {
            value: Wide::ZERO,
            risk: T::zero(),
        }
    }

    // Survival can be just the residual of one rounded density × duration.
    // Carry the products through the subtraction from one. The density
    // integral is linear, so its live lanes use the same unrounded weights.
    pub(super) fn add(&mut self, density: T, duration: Wide) {
        self.value = self.value + duration * density.val();
        self.risk += T::lift_jet2_fn(&[density], 0., |_| duration, |_, _| Wide::ZERO);
    }

    // Integrate p/S directly. Rounding p·dt first can erase an entire
    // conditional probability. Keep the denominator derivatives scaled too.
    fn add_fraction(&mut self, density: T, weight: Wide, survival: T) {
        let s = survival.val();
        let delta = weight / s;
        if !survival.has_nonzero_derivative_lanes() {
            self.add(density, delta);
            return;
        }
        let value = delta * density.val();
        let slope = -value / s;
        self.value = self.value + value;
        if T::derivative_order() > 2 {
            let ds = survival - s;
            let first = T::sum_products(&[(delta, [density - density.val()]), (slope, [ds])]);
            self.risk += quotient_change(first, ds, Wide::from_f64(s));
            return;
        }
        self.risk += T::lift_jet2_fn(
            &[density, survival],
            0.,
            |i| if i == 0 { delta } else { slope },
            |i, j| match (i, j) {
                (0, 0) => Wide::ZERO,
                (1, 1) => -slope * 2. / s,
                _ => -delta / s,
            },
        );
    }

    pub(super) fn resolved(self) -> T {
        self.risk + self.value.to_f64()
    }

    fn remaining(self) -> f64 {
        (Wide::from_f64(1.) - self.value).to_f64()
    }

    pub(super) fn survival(self) -> T {
        T::from_f64(self.remaining()) - self.risk
    }

    pub(super) fn check(self) -> Result<Self, CreditError> {
        let s = self.remaining();
        if self.risk.all_lanes_finite() && s > 0. && s <= 1. {
            Ok(self)
        } else {
            Err(CreditError::InvalidInput)
        }
    }
}

// Borrowed by both the strict density curve and the clamped CDS bootstrap.
// A grid without an explicit time-zero node holds its first density flat.
pub(super) struct DensityGrid<'a, T> {
    pub(super) times: &'a [f64],
    pub(super) densities: &'a [T],
    pub(super) interpolation: DefaultDensityInterpolation,
}

impl<T: Real> DensityGrid<'_, T> {
    pub(super) fn at(&self, i: usize, t: f64) -> T {
        let [(left, wl), (right, wr)] = self.density_weights(i, t, t);
        if wr.is_zero() {
            left
        } else {
            T::sum_products(&[(wl, [left]), (wr, [right])])
        }
    }

    pub(super) fn hazard(&self, i: usize, t: f64, survival: T) -> T {
        let [(left, wl), (right, wr)] = self.density_weights(i, t, t);
        if wr.is_zero() {
            return left / survival;
        }
        let mut rate = RateIntegral::zero();
        rate.add_fraction(left, wl, survival);
        rate.add_fraction(right, wr, survival);
        rate.resolved()
    }

    // Both interpolants integrate exactly at the interval midpoint. Keep the
    // midpoint and weights scaled even between adjacent binary64 times.
    fn density_weights(&self, i: usize, lo: f64, hi: f64) -> [(T, Wide); 2] {
        let one = Wide::from_f64(1.);
        if i == self.times.len() {
            return [(self.densities[i - 1], one), (T::zero(), Wide::ZERO)];
        }
        if i == 0
            || self.interpolation == DefaultDensityInterpolation::BackwardFlat
            || (lo == hi && lo == self.times[i])
        {
            return [(self.densities[i], one), (T::zero(), Wide::ZERO)];
        }
        let a = Wide::from_f64(self.times[i - 1]);
        let b = Wide::from_f64(self.times[i]);
        let mid = (Wide::from_f64(lo) + Wide::from_f64(hi)) * 0.5;
        let width = b - a;
        [
            (self.densities[i - 1], (b - mid) / width),
            (self.densities[i], (mid - a) / width),
        ]
    }

    fn integrate_segment(
        &self,
        mass: &mut RateIntegral<T>,
        i: usize,
        from: f64,
        to: f64,
        survival: Option<T>,
    ) {
        let dt = Wide::from_f64(to) - Wide::from_f64(from);
        for (density, weight) in self.density_weights(i, from, to) {
            if !weight.is_zero() {
                if let Some(s) = survival {
                    mass.add_fraction(density, dt * weight, s);
                } else {
                    mass.add(density, dt * weight);
                }
            }
        }
    }

    pub(super) fn integral(&self, lo: f64, hi: f64) -> RateIntegral<T> {
        self.integrate(lo, hi, None)
    }

    pub(super) fn conditional_mass(&self, lo: f64, hi: f64, survival: T) -> T {
        self.integrate(lo, hi, Some(survival)).resolved()
    }

    fn integrate(&self, lo: f64, hi: f64, survival: Option<T>) -> RateIntegral<T> {
        let mut mass = RateIntegral::zero();
        let mut left = lo;
        let mut i = self.times.partition_point(|&x| x <= left);
        while left < hi {
            let right = self.times.get(i).copied().unwrap_or(hi).min(hi);
            self.integrate_segment(&mut mass, i, left, right, survival);
            left = right;
            i += 1;
        }
        mass
    }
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
    cumulative_masses: Vec<RateIntegral<T>>,
}

impl<T: Real> InterpolatedDefaultDensityCurve<T> {
    /// Build from node times (either starting at `0.0 < t_1 < ... < t_n` or positive
    /// pillars `0 < t_1 < ... < t_n`, in which case `t_0 = 0.0` uses flat-left `p(0) = p_1`)
    /// and nonnegative unconditional default densities whose integral to `t_n` is `< 1`.
    pub fn try_new(
        reference_date: Date,
        mut times: Vec<f64>,
        mut densities: Vec<T>,
        interpolation: DefaultDensityInterpolation,
    ) -> Result<Self, CreditError> {
        if times.first() == Some(&0.0) {
            if densities
                .first()
                .is_none_or(|d| !d.all_lanes_finite() || d.val() < 0.0)
            {
                return Err(CreditError::InvalidInput);
            }
            validate_piecewise_pillars(&times[1..], &densities[1..], true)?;
        } else {
            validate_piecewise_pillars(&times, &densities, true)?;
            times.insert(0, 0.0);
            densities.insert(0, densities[0]);
        }
        TapeScope::rollback_on_err(|| {
            let mut curve = Self {
                reference_date,
                cumulative_masses: Vec::with_capacity(times.len()),
                times,
                densities,
                interpolation,
            };
            let mut mass = RateIntegral::zero();
            curve.cumulative_masses.push(mass);
            for i in 1..curve.times.len() {
                let (a, b) = (curve.times[i - 1], curve.times[i]);
                curve.grid().integrate_segment(&mut mass, i, a, b, None);
                curve.cumulative_masses.push(mass.check()?);
            }
            Ok(curve)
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
            let rem = self.cumulative_masses[last].remaining();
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
        let i = self.times.partition_point(|&x| x < t);
        self.grid().at(i, t)
    }

    fn grid(&self) -> DensityGrid<'_, T> {
        DensityGrid {
            times: &self.times,
            densities: &self.densities,
            interpolation: self.interpolation,
        }
    }

    fn cumulative_mass(&self, t: f64) -> Result<RateIntegral<T>, CreditError> {
        if !t.is_finite() || t < 0.0 {
            return Err(CreditError::InvalidInput);
        }
        TapeScope::rollback_on_err(|| {
            let i = self.times.partition_point(|&x| x <= t);
            // Integrate from the nearer endpoint. Near exhaustion it is
            // safer to add the short remaining interval to survival at right.
            let node = if self
                .times
                .get(i)
                .is_some_and(|&right| right - t < t - self.times[i - 1])
            {
                i
            } else {
                i - 1
            };
            let start = self.times[node];
            let mut mass = self.cumulative_masses[node];
            if t != start {
                self.grid().integrate_segment(&mut mass, i, start, t, None);
            }
            mass.check()
        })
    }

    /// Checked survival probability `S(t) = 1 - \int_0^t p(u) du \in (0, 1]`.
    /// Rejects negative times or extrapolation beyond [`Self::max_survivable_time`] where
    /// flat tail density would violate `S(t) > 0`.
    pub fn try_survival_probability(&self, t: f64) -> Result<T, CreditError> {
        let mass = self.cumulative_mass(t)?;
        Ok(mass.survival())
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
        let i = self.times.partition_point(|&x| x < t);
        self.grid().hazard(i, t, s)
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
        let mass = if lo == 0.0 {
            let Ok(mass) = self.cumulative_mass(hi) else {
                return T::from_f64(f64::NAN);
            };
            mass
        } else {
            if hi > self.max_time() && !TapeScope::probe(|| self.cumulative_mass(hi).is_ok()) {
                return T::from_f64(f64::NAN);
            }
            // Integrate only the requested interval. Subtracting two cumulative
            // masses can erase all default risk in a low-density period.
            self.grid().integral(lo, hi)
        };
        let p = mass.resolved();
        if t1 > t2 { -p } else { p }
    }

    /// Conditional probability of default in `(lo, hi]` given survival at `lo`.
    pub fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        if lo < 0.0 || hi < lo || lo.is_nan() || hi.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if hi == lo {
            return T::zero();
        }
        if lo == 0. {
            return self.default_probability(lo, hi);
        }
        if hi > self.max_time() && !TapeScope::probe(|| self.cumulative_mass(hi).is_ok()) {
            return T::from_f64(f64::NAN);
        }
        let survival = self.survival_probability(lo);
        let mass = self.grid().conditional_mass(lo, hi, survival);
        if !mass.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        // Use the smaller of the two conditional probabilities. This keeps
        // near-certain default bounded even when the interval rounds upward.
        if mass.val() > 0.5 {
            T::one() - self.survival_probability(hi) / survival
        } else {
            mass
        }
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
