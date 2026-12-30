//! Cumulative CPI cap/floor term-volatility surface (`CpiCapFloorTermVolSurface`)
//! and surface pricing engine (`SurfaceCpiCapFloorEngine`).
//!
//! Supports displaced-Black (`R(T) + shift`) and Bachelier (`R(T)`) volatility
//! conventions on the cumulative gross CPI ratio $R(T) = I^{\text{obs}}(T) / I_{\text{base}}$
//! with gross strike $K_{\text{gross}} = (1 + k)^T$. Interpolates total variance
//! linearly in time at fixed moneyness (rejecting calendar arbitrage) and
//! monotone-cubically or linearly in moneyness within each slice.

use crate::dated_zciis::{CpiGrowth, CpiProjection};
use crate::{
    CappedFlooredCpiCoupon, CappedFlooredCpiCouponValue, CpiCouponPricer, CpiInterpolation,
    CpiObservation, CpiPremiumError, CpiPremiumSurface, DatedCpiCouponError, DatedCpiError,
    DatedCpiLeg, DatedCpiLegValue, DatedCpiOption, DatedCpiOptionError, DatedCpiOptionValue,
    DatedMultiplicativeSeasonality, DatedSeasonalityError, ForwardCpiLifecycleRegime,
    MonthlyCpiHistory, MonthlyCpiIndex, MonthlyZeroCurve, MonthlyZeroError, SeasonalityMode,
    StrippedCappedFlooredCpiLeg, StrippedCappedFlooredCpiLegValue, observation_is_fixed,
};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_math::scaled_math::{log_ratio, mul_ratio};
use ql_math::{Interpolator1D, LinearInterpolator, MonotoneCubicInterpolator};
use ql_time::{Date, DayCounter};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

/// Volatility convention on the cumulative gross CPI ratio $R(T) = I^{\text{obs}}(T) / I_{\text{base}}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiVolType {
    /// Displaced Black76 on $R(T) + \text{shift}$ (`shift >= 0.0`; `0.0` is standard Black76).
    DisplacedBlack { shift: f64 },
    /// Normal (Bachelier) volatility on $R(T)$.
    Bachelier,
}

impl CpiVolType {
    /// Standard undisplaced Black76 (`shift = 0.0`).
    #[inline]
    pub const fn black() -> Self {
        Self::DisplacedBlack { shift: 0.0 }
    }

    fn validate(self) -> Result<(), CpiVolSurfaceError> {
        match self {
            Self::DisplacedBlack { shift } if !shift.is_finite() || shift < 0.0 => {
                Err(CpiVolSurfaceError::InvalidInput)
            }
            _ => Ok(()),
        }
    }

    // Scale before displacement when either shifted level would
    // overflow. Black cash prices are homogeneous in the two levels.
    fn scale(self, f: f64, k: f64) -> f64 {
        match self {
            Self::DisplacedBlack { shift } if f.max(k) > f64::MAX - shift => 0.5,
            _ => 1.,
        }
    }

    fn model<T: Real>(self, scale: f64) -> OptionletModel<T> {
        match self {
            Self::DisplacedBlack { shift } => OptionletModel::ShiftedLognormal {
                shift: T::from_f64(shift * scale),
            },
            Self::Bachelier => OptionletModel::Normal,
        }
    }

    fn price<T: Real>(
        self,
        f: T,
        k: T,
        gap: Option<T>,
        expiry: f64,
        vol: T,
        call: bool,
    ) -> Result<T, OptionletError> {
        let scale = self.scale(f.val(), k.val());
        let rescale = |x: T| if scale == 1. { x } else { x * scale };
        self.model(scale).discounted_price(
            rescale(f),
            rescale(k),
            gap.map(rescale),
            expiry,
            vol,
            T::from_f64(1. / scale),
            call,
        )
    }

    /// Moneyness coordinate $m(K_{\text{gross}}, F_{\text{ratio}})$:
    /// - `DisplacedBlack { shift }`: $\ln((K_{\text{gross}} + \text{shift}) / (F_{\text{ratio}} + \text{shift}))$
    /// - `Bachelier`: $K_{\text{gross}} - F_{\text{ratio}}$
    pub fn moneyness<T: Real>(
        self,
        forward_ratio: T,
        gross_strike: T,
    ) -> Result<T, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if !forward_ratio.all_lanes_finite()
                || forward_ratio.val() <= 0.0
                || !gross_strike.all_lanes_finite()
                || gross_strike.val() <= 0.0
            {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            let m = match self {
                Self::DisplacedBlack { shift } => {
                    if !shift.is_finite() || shift < 0.0 {
                        return Err(CpiVolSurfaceError::InvalidInput);
                    }
                    let scale = self.scale(forward_ratio.val(), gross_strike.val());
                    let f_d = forward_ratio * scale + shift * scale;
                    let k_d = gross_strike * scale + shift * scale;
                    let diff = (gross_strike - forward_ratio) * scale;
                    if (diff.val() / f_d.val()).abs() <= 0.25 {
                        (diff / f_d).ln_1p()
                    } else {
                        ql_math::scaled_math::log_ratio(k_d, f_d)
                    }
                }
                Self::Bachelier => gross_strike - forward_ratio,
            };
            m.all_lanes_finite()
                .then_some(m)
                .ok_or(CpiVolSurfaceError::InvalidInput)
        })
    }

    // A common origin keeps log(K + shift) - log(F + shift)
    // representable even when the displaced levels round to equality.
    fn smile_coordinate<T: Real>(self, ratio: T) -> Result<T, CpiVolSurfaceError> {
        match self {
            Self::DisplacedBlack { .. } => self.moneyness(T::one(), ratio),
            Self::Bachelier if ratio.all_lanes_finite() && ratio.val() > 0. => Ok(ratio),
            Self::Bachelier => Err(CpiVolSurfaceError::InvalidInput),
        }
    }

    // Keep an annual strike in its own coordinates before translating the
    // smile to a different forward. The gross strike alone can round to one.
    fn strike_coordinate<T: Real>(
        self,
        log_k: T,
        net_normal: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        let gross = log_k.exp();
        if !gross.all_lanes_finite() || gross.val() <= 0. {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        let u = match self {
            Self::Bachelier if net_normal => log_k.exp_m1(),
            Self::Bachelier => gross,
            Self::DisplacedBlack { shift: 0. } => log_k,
            Self::DisplacedBlack { shift } if log_k.val().abs() <= 0.5 => {
                (log_k.exp_m1() / (1. + shift)).ln_1p()
            }
            Self::DisplacedBlack { .. } => return self.smile_coordinate(gross),
        };
        u.all_lanes_finite()
            .then_some(u)
            .ok_or(CpiVolSurfaceError::InvalidInput)
    }

    /// Undiscounted unit-notional price on the gross inflation ratio.
    /// Both gross levels must be positive for every volatility convention.
    pub fn unit_price<T: Real>(
        self,
        forward_ratio: T,
        gross_strike: T,
        expiry: f64,
        vol: T,
        is_cap: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if forward_ratio.val() <= 0. || gross_strike.val() <= 0. {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            Ok(self.price(forward_ratio, gross_strike, None, expiry, vol, is_cap)?)
        })
    }

    fn unit_price_from_total_variance<T: Real>(
        self,
        forward_ratio: T,
        gross_strike: T,
        diff: T,
        total_variance: T,
        is_cap: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        if !total_variance.all_lanes_finite() || total_variance.val() < 0.0 {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        if total_variance.val() == 0.0
            && (diff.val() != 0.0 || !total_variance.has_nonzero_derivative_lanes())
        {
            let intrinsic = (if is_cap { diff } else { -diff }).max_val(T::zero());
            return intrinsic
                .all_lanes_finite()
                .then_some(intrinsic)
                .ok_or(CpiVolSurfaceError::InvalidInput);
        }
        if total_variance.val() == 0.0 {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        self.price(
            forward_ratio,
            gross_strike,
            Some(diff),
            1.,
            total_variance.sqrt(),
            is_cap,
        )
        .map_err(|_| CpiVolSurfaceError::InvalidInput)
    }

    /// Invert an undiscounted CPI premium with first- and second-order quote risk.
    #[allow(clippy::too_many_arguments)]
    pub fn implied_vol_ift<T: Real>(
        self,
        maturity: Date,
        annual_strike: f64,
        forward_ratio: T,
        gross_strike: T,
        expiry: f64,
        undiscounted_price: T,
        is_cap: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            self.implied_vol_with_gap(
                maturity,
                annual_strike,
                forward_ratio,
                gross_strike,
                None,
                expiry,
                undiscounted_price,
                T::one(),
                is_cap,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn implied_vol_with_gap<T: Real>(
        self,
        maturity: Date,
        annual_strike: f64,
        forward_ratio: T,
        gross_strike: T,
        difference: Option<T>,
        expiry: f64,
        price: T,
        discount: T,
        is_cap: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        self.validate()?;
        if !annual_strike.is_finite()
            || annual_strike <= -1.
            || expiry <= 0.
            || forward_ratio.val() <= 0.
            || gross_strike.val() <= 0.
        {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        let scale = self.scale(forward_ratio.val(), gross_strike.val());
        let rescale = |x: T| if scale == 1. { x } else { x * scale };
        self.model(scale)
            .implied_from_discounted_price(
                rescale(forward_ratio),
                rescale(gross_strike),
                difference.map(rescale),
                expiry,
                price,
                discount / scale,
                is_cap,
            )
            .map_err(|e| match e {
                OptionletError::InvalidInput => CpiVolSurfaceError::InvalidInput,
                OptionletError::PriceBounds => CpiVolSurfaceError::PriceOutOfBounds {
                    maturity,
                    annual_strike,
                },
                _ => CpiVolSurfaceError::ImpliedVolFailed {
                    maturity,
                    annual_strike,
                },
            })
    }
}

/// Within-slice moneyness interpolation of total variance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CpiVolSmileInterpolation {
    Linear,
    #[default]
    MonotoneCubic,
}

/// Interpolation and extrapolation policy for [`CpiCapFloorTermVolSurface`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpiVolSurfaceConfig {
    pub smile_interpolation: CpiVolSmileInterpolation,
    pub flat_extrapolate_strike: bool,
    pub flat_extrapolate_time: bool,
}

impl Default for CpiVolSurfaceConfig {
    fn default() -> Self {
        Self {
            smile_interpolation: CpiVolSmileInterpolation::MonotoneCubic,
            flat_extrapolate_strike: true,
            flat_extrapolate_time: true,
        }
    }
}

impl CpiVolSurfaceConfig {
    pub const fn bounded(smile_interpolation: CpiVolSmileInterpolation) -> Self {
        Self {
            smile_interpolation,
            flat_extrapolate_strike: false,
            flat_extrapolate_time: false,
        }
    }
}

/// Date, index, lag, and clock conventions for [`CpiCapFloorTermVolSurface`].
#[derive(Clone, Debug)]
pub struct CpiVolBasis {
    pub reference_date: Date,
    pub start_date: Date,
    pub index: MonthlyCpiIndex,
    pub lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub clock: DayCounter,
}

impl CpiVolBasis {
    fn known_base<T: Real>(
        &self,
        history: &MonthlyCpiHistory,
        curve: &MonthlyZeroCurve<T>,
    ) -> Result<T, CpiVolSurfaceError> {
        let obs = CpiObservation::resolve(self.start_date, self.lag_months, self.interpolation)?;
        obs.level(&self.index, self.reference_date, history, |month| {
            // The curve anchor is historical. A later projection would
            // turn the spot denominator into a forward-starting fixing.
            let terms = curve.terms();
            if month == terms.base_month {
                Ok(T::from_f64(terms.base_cpi))
            } else {
                Err(DatedCpiOptionError::UnknownBase.into())
            }
        })
    }

    fn check_terminal(
        &self,
        maturity: Date,
        obs: CpiObservation,
    ) -> Result<(), CpiVolSurfaceError> {
        if CpiObservation::resolve(maturity, self.lag_months, self.interpolation)? != obs {
            return Err(CpiVolSurfaceError::IncompatibleTrade);
        }
        Ok(())
    }
}

/// Single strike volatility quote within a maturity slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpiVolQuote<T = f64> {
    pub annual_strike: f64,
    pub volatility: T,
}

/// Quoted CPI volatility smile at one `(maturity_date, payment_date)` pillar.
#[derive(Clone, Debug)]
pub struct CpiVolSlice<T = f64> {
    pub maturity_date: Date,
    pub payment_date: Date,
    pub forward_ratio: T,
    pub quotes: Vec<CpiVolQuote<T>>,
}

/// Flat/ragged tuple `(maturity_date, payment_date, annual_strike, vol)` for direct grid construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuotedCpiVolPoint<T = f64> {
    pub maturity_date: Date,
    pub payment_date: Date,
    pub annual_strike: f64,
    pub vol: T,
}

#[derive(Debug, Error)]
pub enum CpiVolSurfaceError {
    #[error("invalid CPI volatility surface basis, slice, strike, or volatility")]
    InvalidInput,
    #[error("duplicate CPI volatility maturity or strike")]
    Duplicate,
    #[error("missing CPI premium pillar at maturity {0}")]
    MissingPillar(Date),
    #[error(
        "CPI total variance decreases across calendar maturities ({earlier_maturity} -> {later_maturity}) at moneyness {moneyness:.6}"
    )]
    CalendarArbitrage {
        earlier_maturity: Date,
        later_maturity: Date,
        moneyness: f64,
    },
    #[error("CPI premium at maturity {maturity}, strike {annual_strike} violates model bounds")]
    PriceOutOfBounds { maturity: Date, annual_strike: f64 },
    #[error(
        "failed to invert CPI implied volatility at maturity {maturity}, strike {annual_strike}"
    )]
    ImpliedVolFailed { maturity: Date, annual_strike: f64 },
    #[error("queried maturity or moneyness lies outside the CPI volatility surface domain")]
    OutsideDomain,
    #[error(
        "CPI trade index, valuation dates, or seasonal conventions are incompatible with surface"
    )]
    IncompatibleTrade,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Premium(#[from] CpiPremiumError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
    #[error(transparent)]
    Seasonality(#[from] DatedSeasonalityError),
    #[error(transparent)]
    Option(#[from] DatedCpiOptionError),
    #[error(transparent)]
    Coupon(#[from] DatedCpiCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}

#[derive(Clone, Debug)]
enum VarianceSmileInterp<T: Real> {
    Constant(f64, T),
    Linear(LinearInterpolator<T>),
    MonotoneCubic(MonotoneCubicInterpolator<T>),
}

impl<T: Real> VarianceSmileInterp<T> {
    fn build(
        u_nodes: Vec<f64>,
        variances: Vec<T>,
        mode: CpiVolSmileInterpolation,
    ) -> Result<Self, CpiVolSurfaceError> {
        match (mode, u_nodes.len()) {
            (_, 0) => Err(CpiVolSurfaceError::InvalidInput),
            (_, 1) => Ok(Self::Constant(u_nodes[0], variances[0])),
            (_, 2) | (CpiVolSmileInterpolation::Linear, _) => {
                LinearInterpolator::try_new(u_nodes, variances)
                    .map(Self::Linear)
                    .map_err(|_| CpiVolSurfaceError::InvalidInput)
            }
            (CpiVolSmileInterpolation::MonotoneCubic, _) => {
                MonotoneCubicInterpolator::try_new(u_nodes, variances)
                    .map(Self::MonotoneCubic)
                    .map_err(|_| CpiVolSurfaceError::InvalidInput)
            }
        }
    }

    fn nodes(&self) -> (&[f64], &[T]) {
        match self {
            Self::Constant(u, v) => (std::slice::from_ref(u), std::slice::from_ref(v)),
            Self::Linear(l) => (&l.x, &l.y),
            Self::MonotoneCubic(c) => (&c.x, &c.y),
        }
    }

    fn eval_shifted(&self, z: T, center: f64, flat_wings: bool) -> Result<T, CpiVolSurfaceError> {
        if !z.all_lanes_finite() {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        let (nodes, values) = self.nodes();
        let last = nodes.len() - 1;
        let edge = z.val().clamp(nodes[0], nodes[last]);
        let tol = 64. * f64::EPSILON * edge.abs().max(center.abs());
        let outside = (z.val() - edge).abs() > tol;
        if outside || last == 0 {
            if !flat_wings && (outside || z.has_nonzero_derivative_lanes()) {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            return Ok(if edge == nodes[0] {
                values[0]
            } else {
                values[last]
            });
        }
        let z = if edge == z.val() {
            z
        } else {
            T::from_f64(edge) + (z - z.val())
        };
        let v = match self {
            Self::Constant(_, v) => *v,
            Self::Linear(lin) => lin.eval(z),
            Self::MonotoneCubic(cub) => cub.eval(z),
        };
        (v.all_lanes_finite() && v.val() >= -64.0 * f64::EPSILON)
            .then(|| v.max_val(T::zero()))
            .ok_or(CpiVolSurfaceError::InvalidInput)
    }
}

#[derive(Clone, Debug)]
struct CompiledCpiVolSlice<T: Real> {
    maturity_date: Date,
    expiry: f64,
    strike_years: f64,
    forward_ratio: T,
    forward_center: T,
    net_normal: bool,
    annual_strikes: Vec<f64>,
    vols: Vec<T>,
    interp: VarianceSmileInterp<T>,
}

// Four equally spaced ordinates determine a cubic. Its derivative in
// grid-step units is a*x² + 2*b*x + c. Only the root with positive
// second derivative can be an interior minimum.
pub(super) fn cubic_minimum(y: [f64; 4]) -> Option<f64> {
    let scale = y.into_iter().map(f64::abs).fold(0., f64::max);
    if scale == 0. {
        return None;
    }
    let [u, v, w, z] = y.map(|x| x / scale);
    let (d0, d1, d2) = (v - u, w - v, z - w);
    let a = (d0 - 2. * d1 + d2) * 0.5;
    let b = (d1 - d0) * 0.5 - a;
    let c = d0 - b - a / 3.;
    let disc = b.mul_add(b, -a * c);
    if disc <= 0. {
        return None;
    }
    let x = if b > 0. {
        -c / (b + disc.sqrt())
    } else if a != 0. {
        (disc.sqrt() - b) / a
    } else {
        return None;
    };
    (0. < x && x < 3.).then_some(x)
}

impl<T: Real> CompiledCpiVolSlice<T> {
    fn moneyness_nodes_primal(&self, origin: f64) -> Vec<f64> {
        let c0 = self.forward_center.val() - origin;
        self.interp.nodes().0.iter().map(|&u| u - c0).collect()
    }

    fn calendar_gap(
        &self,
        later: &Self,
        m: f64,
        a: f64,
        b: f64,
    ) -> Result<f64, CpiVolSurfaceError> {
        if b - a < -128. * f64::EPSILON * a.max(b) {
            return Err(CpiVolSurfaceError::CalendarArbitrage {
                earlier_maturity: self.maturity_date,
                later_maturity: later.maturity_date,
                moneyness: m,
            });
        }
        Ok(b - a)
    }

    fn check_calendar(&self, later: &Self, flat: bool) -> Result<(), CpiVolSurfaceError> {
        let origin = self.forward_center.val();
        let mut knots = self.moneyness_nodes_primal(origin);
        let other = later.moneyness_nodes_primal(origin);
        let lo = knots[0].max(other[0]);
        let hi = knots[knots.len() - 1].min(other[other.len() - 1]);
        knots.extend(other);
        if !flat {
            knots.retain(|&m| m >= lo && m <= hi);
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup();

        // On each interval of the merged grid the difference is at most
        // cubic. Sample its coefficients, then verify the actual minimum.
        let cubic = matches!(self.interp, VarianceSmileInterp::MonotoneCubic(_))
            || matches!(later.interp, VarianceSmileInterp::MonotoneCubic(_));
        let check = |m| {
            let at = |s: &Self| {
                let shift = s.forward_center.val() - origin;
                let z = T::from_f64(m + shift);
                s.interp.eval_shifted(z, shift, flat).map(Real::val)
            };
            self.calendar_gap(later, m - origin, at(self)?, at(later)?)
        };
        let mut previous = None;
        for m in knots {
            let end = check(m)?;
            if cubic && let Some((start, gap)) = previous {
                let h = (m - start) / 3.;
                let values = [gap, check(start + h)?, check(m - h)?, end];
                if let Some(x) = cubic_minimum(values) {
                    check(start + h * x)?;
                }
            }
            previous = Some((m, end));
        }
        Ok(())
    }

    // A quoted annual rate may not survive conversion to gross strike
    // and back. Snap only an exact, unambiguous gross representation.
    fn quoted_gross_index(&self, gross: f64) -> Option<usize> {
        let ks = &self.annual_strikes;
        let level = |k: f64| (k.ln_1p() * self.strike_years).exp();
        let i = ks.partition_point(|&k| level(k) < gross);
        if level(*ks.get(i)?) != gross || ks.get(i + 1).is_some_and(|&k| level(k) == gross) {
            return None;
        }
        Some(i)
    }

    fn eval_variance_at_moneyness(
        &self,
        moneyness: T,
        flat_wings: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        let z = moneyness + self.forward_center;
        self.interp
            .eval_shifted(z, self.forward_center.val(), flat_wings)
    }
}

pub(crate) fn project_cpi_month_with_seasonality<T: Real>(
    zero_curve: &MonthlyZeroCurve<T>,
    seasonality: Option<&DatedMultiplicativeSeasonality>,
    month: Date,
) -> Result<T, CpiVolSurfaceError> {
    let level = zero_curve.monthly_level(month)?;
    apply_cpi_seasonality(zero_curve, seasonality, month, level).map(|p| p.0)
}

pub(crate) fn apply_cpi_seasonality<T: Real>(
    zero_curve: &MonthlyZeroCurve<T>,
    seasonality: Option<&DatedMultiplicativeSeasonality>,
    month: Date,
    mut lvl: T,
) -> Result<(T, f64), CpiVolSurfaceError> {
    let mut factor = 1.;
    if let Some(s) = seasonality {
        if s.mode() != SeasonalityMode::PriceLevel
            || zero_curve.dated_seasonality().is_some()
            || zero_curve.terms().seasonality.is_some()
        {
            return Err(CpiVolSurfaceError::IncompatibleTrade);
        }
        let base_m = zero_curve.terms().base_month;
        if !s.is_consistent_with_zero_base(base_m)? {
            return Err(DatedSeasonalityError::InconsistentMultiYear.into());
        }
        factor = s.cpi_growth_ratio(base_m, month)?;
        lvl = lvl * factor;
    }
    (lvl.all_lanes_finite() && lvl.val() > 0.0)
        .then_some((lvl, factor))
        .ok_or(CpiVolSurfaceError::InvalidInput)
}

/// Term-volatility surface for cumulative zero-coupon CPI caps and floors,
/// interpolating total variance linearly in time at fixed moneyness and
/// monotone-cubically or linearly in moneyness within each slice.
#[derive(Clone, Debug)]
pub struct CpiCapFloorTermVolSurface<T: Real = f64> {
    basis: CpiVolBasis,
    vol_type: CpiVolType,
    config: CpiVolSurfaceConfig,
    slices: Vec<CompiledCpiVolSlice<T>>,
}

impl<T: Real> CpiCapFloorTermVolSurface<T> {
    /// Construct directly from rectangular or ragged `(maturity_date, payment_date, annual_strike, vol)` slices.
    /// Positive quotes require a representable positive total variance.
    pub fn from_slices(
        basis: CpiVolBasis,
        vol_type: CpiVolType,
        config: CpiVolSurfaceConfig,
        mut slices: Vec<CpiVolSlice<T>>,
    ) -> Result<Self, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            vol_type.validate()?;
            let start_obs =
                CpiObservation::resolve(basis.start_date, basis.lag_months, basis.interpolation)?;
            if slices.is_empty()
                || basis.start_date > basis.reference_date
                || start_obs.latest_month()
                    > basis.index.availability_month(basis.reference_date)?
            {
                return Err(CpiVolSurfaceError::InvalidInput);
            }

            slices.sort_by_key(|s| s.maturity_date);
            let mut compiled: Vec<CompiledCpiVolSlice<T>> = Vec::with_capacity(slices.len());

            for mut s in slices {
                let end_obs = CpiObservation::resolve(
                    s.maturity_date,
                    basis.lag_months,
                    basis.interpolation,
                )?;
                let expiry =
                    basis
                        .clock
                        .year_fraction(basis.reference_date, s.maturity_date, None, None);
                let strike_years =
                    basis
                        .clock
                        .year_fraction(basis.start_date, s.maturity_date, None, None);
                if s.maturity_date <= basis.reference_date
                    || s.payment_date <= basis.reference_date
                    || end_obs.latest_month() > basis.index.availability_month(s.payment_date)?
                    || !expiry.is_finite()
                    || expiry <= 0.0
                    || !strike_years.is_finite()
                    || strike_years <= 0.0
                    || !s.forward_ratio.all_lanes_finite()
                    || s.forward_ratio.val() <= 0.0
                    || s.quotes.is_empty()
                {
                    return Err(CpiVolSurfaceError::InvalidInput);
                }

                if let Some(prev) = compiled.last() {
                    if prev.maturity_date == s.maturity_date {
                        return Err(CpiVolSurfaceError::Duplicate);
                    }
                    if prev.expiry >= expiry || prev.strike_years >= strike_years {
                        return Err(CpiVolSurfaceError::InvalidInput);
                    }
                }

                s.quotes
                    .sort_by(|a, b| a.annual_strike.total_cmp(&b.annual_strike));
                if s.quotes
                    .windows(2)
                    .any(|w| w[1].annual_strike == w[0].annual_strike)
                {
                    return Err(CpiVolSurfaceError::Duplicate);
                }

                let mut u_nodes = Vec::with_capacity(s.quotes.len());
                let mut annual_strikes = Vec::with_capacity(s.quotes.len());
                let mut vols = Vec::with_capacity(s.quotes.len());
                let mut variances = Vec::with_capacity(s.quotes.len());
                // Translate a normal smile around one unless doing so would
                // lose resolution on a deeply deflated gross index.
                let net_normal = vol_type == CpiVolType::Bachelier
                    && s.quotes[0].annual_strike.ln_1p() * strike_years >= -std::f64::consts::LN_2;
                let forward_center =
                    vol_type.smile_coordinate(s.forward_ratio)? - f64::from(net_normal);

                for q in &s.quotes {
                    if !q.annual_strike.is_finite()
                        || q.annual_strike <= -1.0
                        || !q.volatility.all_lanes_finite()
                        || q.volatility.val() < 0.0
                    {
                        return Err(CpiVolSurfaceError::InvalidInput);
                    }
                    let u = vol_type
                        .strike_coordinate(q.annual_strike.ln_1p() * strike_years, net_normal)?;
                    let w = T::sum_products(&[(
                        ql_ad::ScaledJetCoeff::from_f64(expiry),
                        [q.volatility, q.volatility],
                    )]);
                    if !w.all_lanes_finite()
                        || w.val() < 0.0
                        || (w.val() == 0. && q.volatility.val() > 0.)
                    {
                        return Err(CpiVolSurfaceError::InvalidInput);
                    }
                    u_nodes.push(u);
                    annual_strikes.push(q.annual_strike);
                    vols.push(q.volatility);
                    variances.push(w);
                }

                let interp =
                    VarianceSmileInterp::build(u_nodes, variances, config.smile_interpolation)?;

                compiled.push(CompiledCpiVolSlice {
                    maturity_date: s.maturity_date,
                    expiry,
                    strike_years,
                    forward_ratio: s.forward_ratio,
                    forward_center,
                    net_normal,
                    annual_strikes,
                    vols,
                    interp,
                });
            }

            TapeScope::probe(|| {
                compiled.windows(2).try_for_each(|pair| {
                    pair[0].check_calendar(&pair[1], config.flat_extrapolate_strike)
                })
            })?;

            Ok(Self {
                basis,
                vol_type,
                config,
                slices: compiled,
            })
        })
    }

    /// Construct directly from a rectangular or ragged list of quoted
    /// `(maturity_date, payment_date, annual_strike, vol)` points, projecting
    /// slice forward CPI ratios from `zero_curve` (+ optional `seasonality`).
    /// The spot base must be known from the vintage or historical curve anchor.
    pub fn from_quoted_grid(
        basis: CpiVolBasis,
        vol_type: CpiVolType,
        config: CpiVolSurfaceConfig,
        quotes: &[QuotedCpiVolPoint<T>],
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
    ) -> Result<Self, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if quotes.is_empty() || zero_curve.terms().reference_date != basis.reference_date {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            let base_cpi = basis.known_base(history, zero_curve)?;

            let mut sorted = quotes.to_vec();
            sorted.sort_by(|a, b| {
                a.maturity_date
                    .cmp(&b.maturity_date)
                    .then_with(|| a.annual_strike.total_cmp(&b.annual_strike))
            });

            let mut slices = Vec::new();
            for group in sorted.chunk_by(|a, b| a.maturity_date == b.maturity_date) {
                let mat = group[0].maturity_date;
                let pay = group[0].payment_date;
                if group.iter().any(|g| g.payment_date != pay) {
                    return Err(CpiVolSurfaceError::InvalidInput);
                }
                let end_obs = CpiObservation::resolve(mat, basis.lag_months, basis.interpolation)?;
                let fwd_cpi = end_obs.level(&basis.index, basis.reference_date, history, |m| {
                    project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                })?;
                let forward_ratio = fwd_cpi / base_cpi;
                let slice_quotes = group
                    .iter()
                    .map(|g| CpiVolQuote {
                        annual_strike: g.annual_strike,
                        volatility: g.vol,
                    })
                    .collect();
                slices.push(CpiVolSlice {
                    maturity_date: mat,
                    payment_date: pay,
                    forward_ratio,
                    quotes: slice_quotes,
                });
            }

            Self::from_slices(basis, vol_type, config, slices)
        })
    }

    /// Strip implied volatilities from [`CpiPremiumSurface`] across the supplied
    /// rectangular or ragged `(maturity_date, strikes)` pillar specification.
    pub fn from_premium_surface<S: AsRef<[f64]>>(
        surface: &CpiPremiumSurface<T>,
        pillars: &[(Date, S)],
        vol_type: CpiVolType,
        config: CpiVolSurfaceConfig,
    ) -> Result<Self, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            vol_type.validate()?;
            if pillars.is_empty() {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            let pb = surface.basis();
            let basis = CpiVolBasis {
                reference_date: pb.reference_date,
                start_date: pb.start_date,
                index: pb.index.clone(),
                lag_months: pb.lag_months,
                interpolation: pb.interpolation,
                clock: pb.strike_clock.clone(),
            };

            let mut slices = Vec::with_capacity(pillars.len());
            for (maturity, strikes_ref) in pillars {
                let strikes = strikes_ref.as_ref();
                if strikes.is_empty() {
                    return Err(CpiVolSurfaceError::InvalidInput);
                }
                let term = surface
                    .pillar_term(*maturity)
                    .ok_or(CpiVolSurfaceError::MissingPillar(*maturity))?;
                let expiry =
                    basis
                        .clock
                        .year_fraction(basis.reference_date, term.maturity, None, None);
                let strike_years =
                    basis
                        .clock
                        .year_fraction(basis.start_date, term.maturity, None, None);
                if !expiry.is_finite()
                    || expiry <= 0.0
                    || !strike_years.is_finite()
                    || strike_years <= 0.0
                {
                    return Err(CpiVolSurfaceError::InvalidInput);
                }

                let mut vol_quotes = Vec::with_capacity(strikes.len());
                for &k in strikes {
                    if !k.is_finite() || k <= -1.0 {
                        return Err(CpiVolSurfaceError::InvalidInput);
                    }
                    let (unit, is_cap) = surface.unit_premiums_and_side(term, T::from_f64(k))?;
                    let (k_gross, gap) = crate::cpi_premium_surface::strike_terms(
                        term.forward_ratio,
                        k.ln_1p() * strike_years,
                    );
                    let iv = vol_type.implied_vol_with_gap(
                        term.maturity,
                        k,
                        term.forward_ratio,
                        k_gross,
                        gap,
                        expiry,
                        if is_cap { unit.cap } else { unit.floor },
                        term.payment_discount,
                        is_cap,
                    )?;
                    vol_quotes.push(CpiVolQuote {
                        annual_strike: k,
                        volatility: iv,
                    });
                }

                slices.push(CpiVolSlice {
                    maturity_date: term.maturity,
                    payment_date: term.payment,
                    forward_ratio: term.forward_ratio,
                    quotes: vol_quotes,
                });
            }

            Self::from_slices(basis, vol_type, config, slices)
        })
    }

    pub fn basis(&self) -> &CpiVolBasis {
        &self.basis
    }
    pub fn vol_type(&self) -> CpiVolType {
        self.vol_type
    }
    pub fn config(&self) -> CpiVolSurfaceConfig {
        self.config
    }
    pub fn maturity_dates(&self) -> Vec<Date> {
        self.slices.iter().map(|s| s.maturity_date).collect()
    }
    fn slice(&self, maturity: Date) -> Option<&CompiledCpiVolSlice<T>> {
        let idx = self
            .slices
            .binary_search_by_key(&maturity, |s| s.maturity_date)
            .ok()?;
        Some(&self.slices[idx])
    }

    // At a fixed quote coordinate, return the actual market volatility.
    // Taking the square root of its variance loses right risk at zero.
    fn quoted_volatility(&self, maturity: Date, f: T, k: T, gross: bool) -> Option<T> {
        if k.has_nonzero_derivative_lanes() || !k.all_lanes_finite() || !f.all_lanes_finite() {
            return None;
        }
        let s = self.slice(maturity)?;
        let i = if gross {
            s.quoted_gross_index(k.val())?
        } else {
            let i = s.annual_strikes.partition_point(|&x| x < k.val());
            if *s.annual_strikes.get(i)? != k.val() {
                return None;
            }
            i
        };
        s.forward_ratio.same_value_and_risk(&f).then_some(s.vols[i])
    }

    pub fn slice_forward_ratio(&self, maturity: Date) -> Option<T> {
        Some(self.slice(maturity)?.forward_ratio)
    }
    pub fn slice_quotes(&self, maturity: Date) -> Option<Vec<(f64, T)>> {
        let s = self.slice(maturity)?;
        Some(
            s.annual_strikes
                .iter()
                .copied()
                .zip(s.vols.iter().copied())
                .collect(),
        )
    }

    /// Interpolate total variance $w(T, m)$ linearly in time $T$ across adjacent slices
    /// at fixed moneyness $m$.
    pub fn total_variance_at_moneyness(
        &self,
        expiry: f64,
        moneyness: T,
    ) -> Result<T, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if !moneyness.all_lanes_finite() {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            self.interpolate_variance(expiry, moneyness.val(), |s, flat| {
                s.eval_variance_at_moneyness(moneyness, flat)
            })
        })
    }

    // Prices on a historical surface base use a translated absolute CPI
    // strike and the reciprocal adjustment to the cash payoff.
    #[allow(clippy::too_many_arguments)]
    fn price_on_basis(
        &self,
        maturity: Date,
        surface_forward: T,
        strike: T,
        log_strike: Option<T>,
        gap: T,
        base: T,
        anchor: T,
        is_cap: bool,
    ) -> Result<(T, T), CpiVolSurfaceError> {
        let same = base.same_value_and_risk(&anchor);
        let convert = |x| if same { x } else { mul_ratio(x, base, anchor) };
        let w = if same && log_strike.is_none() {
            self.total_variance(maturity, surface_forward, strike)?
        } else {
            let expiry = if maturity <= self.basis.reference_date {
                0.
            } else {
                ql_curves::curve_time(&self.basis.clock, self.basis.reference_date, maturity)
            };
            let mut k = log_strike.unwrap_or_else(|| strike.ln());
            if !same {
                k += log_ratio(base, anchor);
            }
            self.variance_at_log_strike(expiry, surface_forward, k)?
        };
        let unit = self.vol_type.unit_price_from_total_variance(
            surface_forward,
            convert(strike),
            convert(gap),
            w,
            is_cap,
        )?;
        let value = if same {
            unit
        } else {
            mul_ratio(unit, anchor, base)
        };
        Ok((value, w))
    }

    fn variance_at_log_strike(
        &self,
        expiry: f64,
        forward: T,
        log_k: T,
    ) -> Result<T, CpiVolSurfaceError> {
        let center = self.vol_type.smile_coordinate(forward)?;
        let strike = self.vol_type.strike_coordinate(log_k, false)?;
        self.interpolate_variance(expiry, strike.val() - center.val(), |s, flat| {
            let (k, c) = if s.net_normal {
                (log_k.exp_m1(), center - 1.)
            } else {
                (strike, center)
            };
            // Preserve exact cancellation on bounded one-point smiles.
            let shift = if s.forward_ratio.same_value_and_risk(&forward) {
                T::zero()
            } else {
                s.forward_center - c
            };
            s.interp.eval_shifted(k + shift, shift.val(), flat)
        })
    }

    fn interpolate_variance(
        &self,
        expiry: f64,
        moneyness: f64,
        eval: impl Fn(&CompiledCpiVolSlice<T>, bool) -> Result<T, CpiVolSurfaceError>,
    ) -> Result<T, CpiVolSurfaceError> {
        if !expiry.is_finite() || expiry < 0. {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        if expiry == 0.0 {
            return Ok(T::zero());
        }
        let first = &self.slices[0];
        let last = self.slices.last().unwrap();
        let flat_k = self.config.flat_extrapolate_strike;

        if expiry < first.expiry || expiry > last.expiry {
            if !self.config.flat_extrapolate_time {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            let anchor = if expiry < first.expiry { first } else { last };
            let v = eval(anchor, flat_k)?;
            let scale = ql_ad::ScaledJetCoeff::from_f64(expiry) / anchor.expiry;
            let w = T::sum_products(&[(scale, [v])]);
            return w
                .all_lanes_finite()
                .then_some(w)
                .ok_or(CpiVolSurfaceError::InvalidInput);
        }

        let idx = self.slices.partition_point(|s| s.expiry <= expiry) - 1;
        if self.slices[idx].expiry == expiry {
            return eval(&self.slices[idx], flat_k);
        }
        let (sa, sb) = (&self.slices[idx], &self.slices[idx + 1]);
        let wa = eval(sa, flat_k)?;
        let wb = eval(sb, flat_k)?;
        sa.calendar_gap(sb, moneyness, wa.val(), wb.val())?;
        let lam = (expiry - sa.expiry) / (sb.expiry - sa.expiry);
        let w = if lam > 0.5 {
            wb + (wa - wb) * (1.0 - lam)
        } else {
            wa + (wb - wa) * lam
        };
        (w.all_lanes_finite() && w.val() >= 0.0)
            .then_some(w)
            .ok_or(CpiVolSurfaceError::InvalidInput)
    }

    /// Total variance at `(maturity, forward_ratio, gross_strike)`.
    pub fn total_variance(
        &self,
        maturity: Date,
        forward_ratio: T,
        gross_strike: T,
    ) -> Result<T, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if maturity <= self.basis.reference_date {
                return Ok(T::zero());
            }
            let expiry =
                self.basis
                    .clock
                    .year_fraction(self.basis.reference_date, maturity, None, None);
            let m = self.vol_type.moneyness(forward_ratio, gross_strike)?;
            self.interpolate_variance(expiry, m.val(), |s, flat| {
                if s.forward_ratio.val() != forward_ratio.val() {
                    return s.eval_variance_at_moneyness(m, flat);
                }
                let mut z = if s.forward_ratio.same_value_and_risk(&forward_ratio) {
                    self.vol_type.smile_coordinate(gross_strike)? - f64::from(s.net_normal)
                } else {
                    m + s.forward_center
                };
                if let Some(i) = s.quoted_gross_index(gross_strike.val()) {
                    z = T::from_f64(s.interp.nodes().0[i]) + (z - z.val());
                }
                s.interp.eval_shifted(z, s.forward_center.val(), flat)
            })
        })
    }

    /// Implied volatility $\sigma(T, K_{\text{gross}}) = \sqrt{w(T, m) / T}$.
    pub fn volatility_for_gross_strike(
        &self,
        maturity: Date,
        forward_ratio: T,
        gross_strike: T,
    ) -> Result<T, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if maturity <= self.basis.reference_date {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            let expiry =
                self.basis
                    .clock
                    .year_fraction(self.basis.reference_date, maturity, None, None);
            if !expiry.is_finite() || expiry <= 0.0 {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            if let Some(v) = self.quoted_volatility(maturity, forward_ratio, gross_strike, true) {
                return Ok(v);
            }
            let w = self.total_variance(maturity, forward_ratio, gross_strike)?;
            Self::annual_volatility(w, expiry)
        })
    }

    fn annual_volatility(w: T, expiry: f64) -> Result<T, CpiVolSurfaceError> {
        if w.val() == 0. && !w.has_nonzero_derivative_lanes() {
            return Ok(T::zero());
        }
        if w.val() <= 0. {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        let vol = w.sqrt() / expiry.sqrt();
        vol.all_lanes_finite()
            .then_some(vol)
            .ok_or(CpiVolSurfaceError::InvalidInput)
    }

    /// Implied volatility $\sigma(T, k)$ at annual inflation strike $k$.
    pub fn volatility(
        &self,
        maturity: Date,
        forward_ratio: T,
        annual_strike: T,
    ) -> Result<T, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            if !annual_strike.all_lanes_finite() || annual_strike.val() <= -1.0 {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            let strike_years =
                self.basis
                    .clock
                    .year_fraction(self.basis.start_date, maturity, None, None);
            if !strike_years.is_finite() || strike_years <= 0.0 {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            if maturity <= self.basis.reference_date {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            let expiry =
                self.basis
                    .clock
                    .year_fraction(self.basis.reference_date, maturity, None, None);
            if expiry <= 0. {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            if let Some(v) = self.quoted_volatility(maturity, forward_ratio, annual_strike, false) {
                return Ok(v);
            }
            let w = self.variance_at_log_strike(
                expiry,
                forward_ratio,
                annual_strike.ln_1p() * strike_years,
            )?;
            Self::annual_volatility(w, expiry)
        })
    }
}

/// Pricing engine evaluating arbitrary-maturity/strike [`DatedCpiOption`]s and
/// cumulative [`CappedFlooredCpiCoupon`]s / [`DatedCpiLeg`]s on a
/// [`CpiCapFloorTermVolSurface`]. A live option must observe the same
/// weighted terminal CPI as the surface at its contractual maturity. A
/// different known trade base or payment date remains supported.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceCpiCapFloorEngine<'a, T: Real = f64> {
    surface: &'a CpiCapFloorTermVolSurface<T>,
}

impl<'a, T: Real> SurfaceCpiCapFloorEngine<'a, T> {
    pub fn new(surface: &'a CpiCapFloorTermVolSurface<T>) -> Self {
        Self { surface }
    }

    pub fn surface(&self) -> &'a CpiCapFloorTermVolSurface<T> {
        self.surface
    }

    /// Price a spot-base [`DatedCpiOption`] at arbitrary maturity and strike.
    #[allow(clippy::too_many_arguments)]
    pub fn price_cpi_option<D: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedCpiOption<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedCpiOptionValue<T>, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let b = self.surface.basis();
            if as_of != b.reference_date
                || zero_curve.terms().reference_date != as_of
                || !dates.valid(as_of, discount.reference_date())
                || option.index() != &b.index
            {
                return Err(CpiVolSurfaceError::IncompatibleTrade);
            }
            if !dates.entitled(option.payment()) {
                return Ok(DatedCpiOptionValue {
                    projection: None,
                    npv: T::zero(),
                });
            }

            let start = option.base_projection(as_of, history)?;
            let base = start.level;
            let log_strike = option.annual_strike().ln_1p() * option.years();
            let gross_strike = log_strike.exp();
            if !gross_strike.all_lanes_finite() || gross_strike.val() <= 0.0 {
                return Err(CpiVolSurfaceError::InvalidInput);
            }

            let end_obs = option.observation();
            let is_fixed = observation_is_fixed(end_obs, option.index(), as_of, history)?;
            if !is_fixed {
                b.check_terminal(option.maturity(), end_obs)?;
            }
            let end = CpiProjection::observe(end_obs, option.index(), as_of, history, |m| {
                zero_curve.projection_with_seasonality(m, seasonality)
            })?;
            let forward_cpi = end.level;
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(option.payment())?;

            let diff = start
                .growth_to(end)
                .strike_gap(gross_strike, log_strike.exp_m1());
            let option_rate = if is_fixed {
                (if option.is_cap() { diff } else { -diff }).max_val(T::zero())
            } else {
                let surf_base = b.known_base(history, zero_curve)?;
                self.surface
                    .price_on_basis(
                        option.maturity(),
                        forward_cpi / surf_base,
                        gross_strike,
                        Some(log_strike),
                        diff,
                        base,
                        surf_base,
                        option.is_cap(),
                    )?
                    .0
            };

            let cash = option.notional() * option_rate;
            let npv = df * cash;
            if ![base, forward_cpi, gross_strike, option_rate, cash, npv]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(CpiVolSurfaceError::InvalidInput);
            }

            Ok(DatedCpiOptionValue {
                projection: Some(crate::CpiOptionProjection {
                    base,
                    forward_cpi,
                    gross_strike,
                    option_rate,
                    cash,
                }),
                npv,
            })
        })
    }

    /// Price a cumulative [`CappedFlooredCpiCoupon`] using the volatility surface.
    #[allow(clippy::too_many_arguments)]
    pub fn price_capped_floored_coupon<D: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &CappedFlooredCpiCoupon<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<CappedFlooredCpiCouponValue<T>, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let b = self.surface.basis();
            if as_of != b.reference_date || zero_curve.terms().reference_date != as_of {
                return Err(CpiVolSurfaceError::IncompatibleTrade);
            }
            let pricer = self.coupon_pricer(history, zero_curve, dates)(coupon)?;
            Ok(coupon.price(
                &b.index,
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                &pricer,
                |m| {
                    project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                        .map_err(|_| DatedCpiCouponError::InvalidValue)
                },
            )?)
        })
    }

    /// Price a cumulative [`DatedCpiLeg`] (periodic coupons + optional indexed principal)
    /// using the volatility surface.
    #[allow(clippy::too_many_arguments)]
    pub fn price_cpi_leg<D: YieldTermStructure<T> + ?Sized>(
        &self,
        leg: &DatedCpiLeg<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedCpiLegValue<T>, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let b = self.surface.basis();
            if as_of != b.reference_date
                || zero_curve.terms().reference_date != as_of
                || leg.index() != &b.index
            {
                return Err(CpiVolSurfaceError::IncompatibleTrade);
            }
            let pricer = self.coupon_pricer(history, zero_curve, dates);
            let pricers = leg
                .coupons()
                .iter()
                .map(pricer)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(leg.price_each_with(
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                |idx| pricers[idx],
                |m| {
                    project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                        .map_err(|_| DatedCpiCouponError::InvalidValue)
                },
            )?)
        })
    }

    /// Price a [`StrippedCappedFlooredCpiLeg`] of embedded cumulative CPI options.
    #[allow(clippy::too_many_arguments)]
    pub fn price_stripped_cpi_leg<D: YieldTermStructure<T> + ?Sized>(
        &self,
        leg: &StrippedCappedFlooredCpiLeg<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<StrippedCappedFlooredCpiLegValue<T>, CpiVolSurfaceError> {
        TapeScope::rollback_on_err(|| {
            let b = self.surface.basis();
            if as_of != b.reference_date
                || zero_curve.terms().reference_date != as_of
                || leg.index() != &b.index
            {
                return Err(CpiVolSurfaceError::IncompatibleTrade);
            }
            let mut pricer = self.coupon_pricer(history, zero_curve, dates);
            let pricers = leg
                .coupons()
                .iter()
                .map(|coupon| pricer(coupon.underlying()))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(leg.price_each_with(
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                |idx| pricers[idx],
                |m| {
                    project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                        .map_err(|_| DatedCpiCouponError::InvalidValue)
                },
            )?)
        })
    }

    fn coupon_pricer(
        &self,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        dates: SwapValuationDates,
    ) -> impl FnMut(&CappedFlooredCpiCoupon<T>) -> Result<SurfaceCouponPricer<'a, T>, CpiVolSurfaceError>
    {
        let b = self.surface.basis();
        let as_of = b.reference_date;
        let index = &b.index;
        let mut start = None;
        move |coupon| {
            let u = coupon.underlying();
            // The coupon handles historical and skipped payments without an option model.
            let bases = if u.entitled_at(dates)
                && (coupon.is_capped() || coupon.is_floored())
                && !observation_is_fixed(u.end_observation(), index, as_of, history)?
            {
                b.check_terminal(u.accrual_end(), u.end_observation())?;
                let cpn_base = match (u.base(), u.start_observation()) {
                    (crate::CpiCouponBase::FixedBase(v), _) => v,
                    (_, Some(obs)) => obs.level(index, as_of, history, |_| {
                        Err(CpiVolSurfaceError::IncompatibleTrade)
                    })?,
                    _ => return Err(CpiVolSurfaceError::IncompatibleTrade),
                };
                let surf_base = match start {
                    Some(v) => v,
                    None => {
                        let v = b.known_base(history, zero_curve)?;
                        start = Some(v);
                        v
                    }
                };
                Some((surf_base, cpn_base))
            } else {
                None
            };
            Ok(SurfaceCouponPricer {
                surface: self.surface,
                maturity: u.accrual_end(),
                bases,
            })
        }
    }
}

#[derive(Clone, Copy)]
struct SurfaceCouponPricer<'a, T: Real> {
    surface: &'a CpiCapFloorTermVolSurface<T>,
    maturity: Date,
    bases: Option<(T, T)>,
}

impl<T: Real> CpiCouponPricer<T> for SurfaceCouponPricer<'_, T> {
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        self.price_ratio_option_with_growth(
            regime,
            (raw_forward_ratio, raw_forward_ratio - 1.),
            ratio_strike,
            is_call,
            vol_start_date,
            vol_end_date,
        )
    }

    fn price_ratio_option_with_growth(
        &self,
        regime: ForwardCpiLifecycleRegime,
        growth: (T, T),
        ratio_strike: T,
        is_call: bool,
        _vol_start_date: Option<Date>,
        _vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        let (raw_forward_ratio, net) = growth;
        let diff = CpiGrowth {
            gross: raw_forward_ratio,
            net,
        }
        .strike_gap(ratio_strike, ratio_strike - 1.);
        if regime == ForwardCpiLifecycleRegime::Historical {
            let opt = (if is_call { diff } else { -diff }).max_val(T::zero());
            return Ok((raw_forward_ratio, opt, T::zero()));
        }
        if regime == ForwardCpiLifecycleRegime::ForwardStarting {
            return Err(DatedCpiCouponError::InvalidTerms);
        }
        let (surf_base, cpn_base) = self.bases.ok_or(DatedCpiCouponError::InvalidTerms)?;
        let forward = if cpn_base.same_value_and_risk(&surf_base) {
            raw_forward_ratio
        } else if net.val().abs() <= 0.5 {
            // Recover the terminal CPI before changing the denominator.
            // Two rounded ratios can move a narrow smile by a full tick.
            net.mul_add(cpn_base, cpn_base) / surf_base
        } else {
            mul_ratio(raw_forward_ratio, cpn_base, surf_base)
        };
        let (unit, w) = self
            .surface
            .price_on_basis(
                self.maturity,
                forward,
                ratio_strike,
                None,
                diff,
                cpn_base,
                surf_base,
                is_call,
            )
            .map_err(|_| DatedCpiCouponError::InvalidValue)?;
        Ok((raw_forward_ratio, unit, w))
    }
}
