//! Cumulative CPI cap/floor term-volatility surface (`CpiCapFloorTermVolSurface`)
//! and surface pricing engine (`SurfaceCpiCapFloorEngine`).
//!
//! Supports displaced-Black (`R(T) + shift`) and Bachelier (`R(T)`) volatility
//! conventions on the cumulative gross CPI ratio $R(T) = I^{\text{obs}}(T) / I_{\text{base}}$
//! with gross strike $K_{\text{gross}} = (1 + k)^T$. Interpolates total variance
//! linearly in time at fixed moneyness (rejecting calendar arbitrage) and
//! monotone-cubically or linearly in moneyness within each slice.

use crate::{
    CappedFlooredCpiCoupon, CappedFlooredCpiCouponValue, CpiCouponPricer, CpiInterpolation,
    CpiObservation, CpiPremiumError, CpiPremiumSurface, DatedCpiCouponError, DatedCpiError,
    DatedCpiLeg, DatedCpiLegValue, DatedCpiOption, DatedCpiOptionError, DatedCpiOptionValue,
    DatedMultiplicativeSeasonality, DatedSeasonalityError, ForwardCpiLifecycleRegime,
    MonthlyCpiHistory, MonthlyCpiIndex, MonthlyZeroCurve, MonthlyZeroError, SeasonalityMode,
    StrippedCappedFlooredCpiLeg, StrippedCappedFlooredCpiLegValue, observation_is_fixed,
};
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_math::{Interpolator1D, LinearInterpolator, MonotoneCubicInterpolator, brent_solve};
use ql_time::{Date, DayCounter};
use ql_vol::{OptionletError, OptionletModel, bachelier_price, black::black76_with_difference};
use std::collections::BTreeMap;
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

    fn to_optionlet_model<T: Real>(self) -> OptionletModel<T> {
        match self {
            Self::DisplacedBlack { shift } => OptionletModel::ShiftedLognormal {
                shift: T::from_f64(shift),
            },
            Self::Bachelier => OptionletModel::Normal,
        }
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
                    let f_d = forward_ratio + shift;
                    let k_d = gross_strike + shift;
                    let diff = gross_strike - forward_ratio;
                    if (diff.val() / f_d.val()).abs() <= 0.25 {
                        (diff / f_d).ln_1p()
                    } else {
                        (k_d / f_d).ln()
                    }
                }
                Self::Bachelier => gross_strike - forward_ratio,
            };
            m.all_lanes_finite()
                .then_some(m)
                .ok_or(CpiVolSurfaceError::InvalidInput)
        })
    }

    fn strike_coord_and_forward_center<T: Real>(
        self,
        forward_ratio: T,
        gross_strike: f64,
    ) -> Result<(f64, T), CpiVolSurfaceError> {
        if !forward_ratio.all_lanes_finite()
            || forward_ratio.val() <= 0.0
            || !gross_strike.is_finite()
            || gross_strike <= 0.0
        {
            return Err(CpiVolSurfaceError::InvalidInput);
        }
        match self {
            Self::DisplacedBlack { shift } => {
                if !shift.is_finite() || shift < 0.0 {
                    return Err(CpiVolSurfaceError::InvalidInput);
                }
                let u = (gross_strike + shift).ln();
                let c = (forward_ratio + shift).ln();
                (u.is_finite() && c.all_lanes_finite())
                    .then_some((u, c))
                    .ok_or(CpiVolSurfaceError::InvalidInput)
            }
            Self::Bachelier => Ok((gross_strike, forward_ratio)),
        }
    }

    /// Undiscounted unit-notional price on the gross inflation ratio.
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
            Ok(self.to_optionlet_model().unit_price(
                forward_ratio,
                gross_strike,
                expiry,
                vol,
                is_cap,
            )?)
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
        let std_dev = total_variance.sqrt();
        match self {
            Self::DisplacedBlack { shift } => {
                let f_d = forward_ratio + shift;
                let k_d = gross_strike + shift;
                let p = black76_with_difference(f_d, k_d, diff, std_dev, T::one(), is_cap);
                (p.all_lanes_finite() && p.val() >= 0.0)
                    .then_some(p)
                    .ok_or(CpiVolSurfaceError::InvalidInput)
            }
            Self::Bachelier => {
                let p = bachelier_price(
                    forward_ratio,
                    gross_strike,
                    std_dev,
                    T::one(),
                    T::one(),
                    is_cap,
                );
                (p.all_lanes_finite() && p.val() >= 0.0)
                    .then_some(p)
                    .ok_or(CpiVolSurfaceError::InvalidInput)
            }
        }
    }

    /// Safeguarded Brent primal inversion lifted via `ql_ad::try_ift_lift_1d` so `Dual`,
    /// `Dual2`, and `TapeVar` sensitivities propagate analytically.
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
            self.validate()?;
            if !expiry.is_finite()
                || expiry <= 0.0
                || !forward_ratio.all_lanes_finite()
                || forward_ratio.val() <= 0.0
                || !gross_strike.all_lanes_finite()
                || gross_strike.val() <= 0.0
                || !undiscounted_price.all_lanes_finite()
            {
                return Err(CpiVolSurfaceError::InvalidInput);
            }

            let diff = forward_ratio - gross_strike;
            let d0 = diff.val();
            let intrinsic0 = (if is_cap { d0 } else { -d0 }).max(0.0);
            let p0 = undiscounted_price.val();
            let scale = forward_ratio.val().max(gross_strike.val()).max(1.0);
            let bound_tol = 64.0 * f64::EPSILON * scale;

            if p0 + bound_tol < intrinsic0 {
                return Err(CpiVolSurfaceError::PriceOutOfBounds {
                    maturity,
                    annual_strike,
                });
            }

            // Convert ITM price to OTM via exact put-call parity so root-finding never
            // loses digits to intrinsic subtraction.
            let (otm_call, otm_price) = if d0 <= 0.0 {
                let c_price = if is_cap {
                    undiscounted_price
                } else {
                    undiscounted_price + diff
                };
                (true, c_price)
            } else {
                let f_price = if is_cap {
                    undiscounted_price - diff
                } else {
                    undiscounted_price
                };
                (false, f_price)
            };

            let target = otm_price.val().max(0.0);
            if let Self::DisplacedBlack { shift } = self {
                let upper = if otm_call {
                    forward_ratio.val() + shift
                } else {
                    gross_strike.val() + shift
                };
                if target >= upper - bound_tol {
                    return Err(CpiVolSurfaceError::PriceOutOfBounds {
                        maturity,
                        annual_strike,
                    });
                }
            }

            if target == 0.0 {
                if d0 == 0.0 {
                    let sq = expiry.sqrt();
                    return match self {
                        Self::DisplacedBlack { shift } => {
                            let f_d = forward_ratio + shift;
                            let u = otm_price * std::f64::consts::TAU.sqrt() / (f_d * sq);
                            Ok(u + u * u * u * (expiry / 24.0))
                        }
                        Self::Bachelier => Ok(otm_price * (std::f64::consts::TAU / expiry).sqrt()),
                    };
                }
                if !otm_price.has_nonzero_derivative_lanes() {
                    return Ok(T::zero());
                }
                return Err(CpiVolSurfaceError::ImpliedVolFailed {
                    maturity,
                    annual_strike,
                });
            }

            let sq = expiry.sqrt();
            let f0 = forward_ratio.val();
            let k0 = gross_strike.val();
            let eval_primal = |sigma: f64| -> f64 {
                match self {
                    Self::DisplacedBlack { shift } => {
                        black76_with_difference(f0 + shift, k0 + shift, d0, sigma, expiry, otm_call)
                    }
                    Self::Bachelier => bachelier_price(f0, k0, sigma, expiry, 1.0, otm_call),
                }
            };

            let mut lo = 0.0_f64;
            let mut hi = match self {
                Self::DisplacedBlack { .. } => (0.25 / sq.max(0.1)).max(0.05),
                Self::Bachelier => ((target + d0.abs()) * 2.0 / sq.max(0.1)).max(0.02),
            };
            let max_hi = 256.0 / sq.max(1e-3);
            while eval_primal(hi) < target {
                lo = hi;
                hi *= 2.0;
                if hi > max_hi || !hi.is_finite() {
                    return Err(CpiVolSurfaceError::PriceOutOfBounds {
                        maturity,
                        annual_strike,
                    });
                }
            }

            let mut root =
                brent_solve(|v| eval_primal(v) - target, lo, hi, 1e-15, 200).map_err(|_| {
                    CpiVolSurfaceError::ImpliedVolFailed {
                        maturity,
                        annual_strike,
                    }
                })?;

            // Safeguarded Newton-Raphson polish to machine precision before 1D IFT lift.
            for _ in 0..4 {
                let err = eval_primal(root) - target;
                if err == 0.0 {
                    break;
                }
                let vega0 = match self {
                    Self::DisplacedBlack { shift } => {
                        let fd0 = f0 + shift;
                        let kd0 = k0 + shift;
                        let vs = root * sq;
                        let d1 = if (d0 / kd0).abs() <= 1e-4 {
                            (d0 / kd0).ln_1p() / vs + 0.5 * vs
                        } else {
                            ((fd0 / kd0).ln() + 0.5 * vs * vs) / vs
                        };
                        fd0 * d1.norm_pdf() * sq
                    }
                    Self::Bachelier => {
                        let z = d0 / (root * sq);
                        z.norm_pdf() * sq
                    }
                };
                if !vega0.is_finite() || vega0 <= 1e-28 {
                    break;
                }
                let cand = root - err / vega0;
                if !cand.is_finite() || cand <= lo || cand >= hi || cand == root {
                    break;
                }
                let cand_err = eval_primal(cand) - target;
                if cand_err.is_finite() && cand_err.abs() < err.abs() {
                    root = cand;
                } else {
                    break;
                }
            }

            if root <= 0.0 || !root.is_finite() {
                return Err(CpiVolSurfaceError::ImpliedVolFailed {
                    maturity,
                    annual_strike,
                });
            }

            let sigma_t = T::from_f64(root);
            let exp_t = T::from_f64(expiry);
            let lifted = match self {
                Self::DisplacedBlack { shift } => {
                    let f_d = forward_ratio + shift;
                    let k_d = gross_strike + shift;
                    let vs = sigma_t * sq;
                    let d1 = if (d0 / k_d.val()).abs() <= 1e-4 {
                        (diff / k_d).ln_1p() / vs + vs * 0.5
                    } else {
                        ((f_d / k_d).ln() + T::from_f64(0.5) * sigma_t * sigma_t * exp_t) / vs
                    };
                    let vega = f_d * d1.norm_pdf() * sq;
                    let d1_0 = d1.val();
                    let d2_0 = d1_0 - root * sq;
                    let volga = vega.val() * d1_0 * d2_0 / root;
                    try_ift_lift_1d(
                        root,
                        |v| black76_with_difference(f_d, k_d, diff, v, exp_t, otm_call) - otm_price,
                        vega,
                        volga,
                    )
                }
                Self::Bachelier => {
                    let z = diff / (sigma_t * sq);
                    let vega = z.norm_pdf() * sq;
                    let z0 = z.val();
                    let volga = vega.val() * z0 * z0 / root;
                    try_ift_lift_1d(
                        root,
                        |v| {
                            bachelier_price(
                                forward_ratio,
                                gross_strike,
                                v,
                                exp_t,
                                T::one(),
                                otm_call,
                            ) - otm_price
                        },
                        vega,
                        volga,
                    )
                }
            }
            .map_err(|_| CpiVolSurfaceError::ImpliedVolFailed {
                maturity,
                annual_strike,
            })?;

            (lifted.all_lanes_finite() && lifted.val() >= 0.0)
                .then_some(lifted)
                .ok_or(CpiVolSurfaceError::ImpliedVolFailed {
                    maturity,
                    annual_strike,
                })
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
    Constant(T),
    Linear(LinearInterpolator<T>),
    MonotoneCubic(MonotoneCubicInterpolator<T>),
}

impl<T: Real> VarianceSmileInterp<T> {
    fn build(
        u_nodes: Vec<f64>,
        variances: Vec<T>,
        mode: CpiVolSmileInterpolation,
    ) -> Result<Self, CpiVolSurfaceError> {
        match u_nodes.len() {
            0 => Err(CpiVolSurfaceError::InvalidInput),
            1 => Ok(Self::Constant(variances[0])),
            2 => Ok(Self::Linear(
                LinearInterpolator::try_new(u_nodes, variances)
                    .map_err(|_| CpiVolSurfaceError::InvalidInput)?,
            )),
            _ => match mode {
                CpiVolSmileInterpolation::Linear => Ok(Self::Linear(
                    LinearInterpolator::try_new(u_nodes, variances)
                        .map_err(|_| CpiVolSurfaceError::InvalidInput)?,
                )),
                CpiVolSmileInterpolation::MonotoneCubic => Ok(Self::MonotoneCubic(
                    MonotoneCubicInterpolator::try_new(u_nodes, variances)
                        .map_err(|_| CpiVolSurfaceError::InvalidInput)?,
                )),
            },
        }
    }

    fn eval_shifted(
        &self,
        u_nodes: &[f64],
        z: T,
        flat_wings: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        let n = u_nodes.len();
        if n == 1 {
            let dz = z - T::from_f64(u_nodes[0]);
            if !flat_wings && (dz.val().abs() > 1e-14 || dz.has_nonzero_derivative_lanes()) {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            return match self {
                Self::Constant(v) => Ok(*v),
                _ => unreachable!(),
            };
        }
        let z0 = z.val();
        if z0 < u_nodes[0] - 1e-14 {
            if !flat_wings {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            return Ok(self.first_val());
        }
        if z0 > u_nodes[n - 1] + 1e-14 {
            if !flat_wings {
                return Err(CpiVolSurfaceError::OutsideDomain);
            }
            return Ok(self.last_val());
        }
        let z_clamped = if z0 < u_nodes[0] {
            T::from_f64(u_nodes[0]) + (z - T::from_f64(z0))
        } else if z0 > u_nodes[n - 1] {
            T::from_f64(u_nodes[n - 1]) + (z - T::from_f64(z0))
        } else {
            z
        };
        let v = match self {
            Self::Constant(v) => *v,
            Self::Linear(lin) => lin.eval(z_clamped),
            Self::MonotoneCubic(cub) => cub.eval(z_clamped),
        };
        (v.all_lanes_finite() && v.val() >= -64.0 * f64::EPSILON)
            .then(|| v.max_val(T::zero()))
            .ok_or(CpiVolSurfaceError::InvalidInput)
    }

    fn first_val(&self) -> T {
        match self {
            Self::Constant(v) => *v,
            Self::Linear(l) => l.y[0],
            Self::MonotoneCubic(c) => c.y[0],
        }
    }

    fn last_val(&self) -> T {
        match self {
            Self::Constant(v) => *v,
            Self::Linear(l) => *l.y.last().unwrap(),
            Self::MonotoneCubic(c) => *c.y.last().unwrap(),
        }
    }
}

#[derive(Clone, Debug)]
struct CompiledCpiVolSlice<T: Real> {
    maturity_date: Date,
    payment_date: Date,
    expiry: f64,
    strike_years: f64,
    forward_ratio: T,
    forward_center: T,
    u_nodes: Vec<f64>,
    annual_strikes: Vec<f64>,
    vols: Vec<T>,
    interp: VarianceSmileInterp<T>,
}

impl<T: Real> CompiledCpiVolSlice<T> {
    fn moneyness_nodes_primal(&self) -> Vec<f64> {
        let c0 = self.forward_center.val();
        self.u_nodes.iter().map(|&u| u - c0).collect()
    }

    fn eval_variance_at_moneyness(
        &self,
        moneyness: T,
        flat_wings: bool,
    ) -> Result<T, CpiVolSurfaceError> {
        let z = moneyness + self.forward_center;
        self.interp.eval_shifted(&self.u_nodes, z, flat_wings)
    }
}

pub(crate) fn project_cpi_month_with_seasonality<T: Real>(
    zero_curve: &MonthlyZeroCurve<T>,
    seasonality: Option<&DatedMultiplicativeSeasonality>,
    month: Date,
) -> Result<T, CpiVolSurfaceError> {
    let mut lvl = zero_curve.monthly_level(month)?;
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
        lvl = lvl * s.cpi_growth_ratio(base_m, month)?;
    }
    (lvl.all_lanes_finite() && lvl.val() > 0.0)
        .then_some(lvl)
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
                    .any(|w| (w[1].annual_strike - w[0].annual_strike).abs() <= 1e-14)
                {
                    return Err(CpiVolSurfaceError::Duplicate);
                }

                let mut u_nodes = Vec::with_capacity(s.quotes.len());
                let mut annual_strikes = Vec::with_capacity(s.quotes.len());
                let mut vols = Vec::with_capacity(s.quotes.len());
                let mut variances = Vec::with_capacity(s.quotes.len());
                let mut forward_center = T::zero();

                for (idx, q) in s.quotes.iter().enumerate() {
                    if !q.annual_strike.is_finite()
                        || q.annual_strike <= -1.0
                        || !q.volatility.all_lanes_finite()
                        || q.volatility.val() < 0.0
                    {
                        return Err(CpiVolSurfaceError::InvalidInput);
                    }
                    let k_gross = (q.annual_strike.ln_1p() * strike_years).exp();
                    let (u, c) =
                        vol_type.strike_coord_and_forward_center(s.forward_ratio, k_gross)?;
                    if idx == 0 {
                        forward_center = c;
                    }
                    let w = q.volatility * q.volatility * expiry;
                    if !w.all_lanes_finite() || w.val() < 0.0 {
                        return Err(CpiVolSurfaceError::InvalidInput);
                    }
                    u_nodes.push(u);
                    annual_strikes.push(q.annual_strike);
                    vols.push(q.volatility);
                    variances.push(w);
                }

                if u_nodes.windows(2).any(|w| w[1] <= w[0]) {
                    return Err(CpiVolSurfaceError::InvalidInput);
                }

                let interp = VarianceSmileInterp::build(
                    u_nodes.clone(),
                    variances,
                    config.smile_interpolation,
                )?;

                compiled.push(CompiledCpiVolSlice {
                    maturity_date: s.maturity_date,
                    payment_date: s.payment_date,
                    expiry,
                    strike_years,
                    forward_ratio: s.forward_ratio,
                    forward_center,
                    u_nodes,
                    annual_strikes,
                    vols,
                    interp,
                });
            }

            // Enforce calendar non-decreasing total variance across every adjacent pair of slices
            // at all quoted moneyness coordinates and a dense interior grid.
            for pair in compiled.windows(2) {
                let (prev, curr) = (&pair[0], &pair[1]);
                let prev_ms = prev.moneyness_nodes_primal();
                let curr_ms = curr.moneyness_nodes_primal();

                let (lo_m, hi_m) = if config.flat_extrapolate_strike {
                    (
                        prev_ms[0].min(curr_ms[0]),
                        (*prev_ms.last().unwrap()).max(*curr_ms.last().unwrap()),
                    )
                } else {
                    (
                        prev_ms[0].max(curr_ms[0]),
                        (*prev_ms.last().unwrap()).min(*curr_ms.last().unwrap()),
                    )
                };

                let mut test_ms = Vec::with_capacity(prev_ms.len() + curr_ms.len() + 65);
                for &m in prev_ms.iter().chain(&curr_ms) {
                    if config.flat_extrapolate_strike || (m >= lo_m - 1e-14 && m <= hi_m + 1e-14) {
                        test_ms.push(m);
                    }
                }
                if lo_m <= hi_m {
                    for k in 0..=64 {
                        let frac = f64::from(k) / 64.0;
                        test_ms.push(lo_m + (hi_m - lo_m) * frac);
                    }
                }

                for m in test_ms {
                    let mt = T::from_f64(m);
                    let w_prev = prev
                        .eval_variance_at_moneyness(mt, config.flat_extrapolate_strike)?
                        .val();
                    let w_curr = curr
                        .eval_variance_at_moneyness(mt, config.flat_extrapolate_strike)?
                        .val();
                    let tol = 128.0 * f64::EPSILON * (1.0 + w_prev.max(w_curr));
                    if w_curr + tol < w_prev {
                        return Err(CpiVolSurfaceError::CalendarArbitrage {
                            earlier_maturity: prev.maturity_date,
                            later_maturity: curr.maturity_date,
                            moneyness: m,
                        });
                    }
                }
            }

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
            let start_obs =
                CpiObservation::resolve(basis.start_date, basis.lag_months, basis.interpolation)?;
            let base_cpi = start_obs.level(&basis.index, basis.reference_date, history, |m| {
                project_cpi_month_with_seasonality(zero_curve, seasonality, m)
            })?;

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
    /// rectangular or ragged `(maturity_date, strikes)` pillar specification using
    /// safeguarded Brent + [`ql_ad::try_ift_lift_1d`].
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
                    let unit = surface.unit_premiums(term, T::from_f64(k))?;
                    let k_gross = T::from_f64((k.ln_1p() * strike_years).exp());
                    let is_cap = term.forward_ratio.val() <= k_gross.val();
                    let prem = if is_cap { unit.cap } else { unit.floor };
                    let undisc = prem / term.payment_discount;
                    let iv = vol_type.implied_vol_ift(
                        term.maturity,
                        k,
                        term.forward_ratio,
                        k_gross,
                        expiry,
                        undisc,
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
    pub fn slice_forward_ratio(&self, maturity: Date) -> Option<T> {
        let idx = self
            .slices
            .binary_search_by_key(&maturity, |s| s.maturity_date)
            .ok()?;
        Some(self.slices[idx].forward_ratio)
    }
    pub fn slice_quotes(&self, maturity: Date) -> Option<Vec<(f64, T)>> {
        let idx = self
            .slices
            .binary_search_by_key(&maturity, |s| s.maturity_date)
            .ok()?;
        let s = &self.slices[idx];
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
            if !expiry.is_finite() || expiry < 0.0 || !moneyness.all_lanes_finite() {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            if expiry == 0.0 {
                return Ok(T::zero());
            }
            let first = &self.slices[0];
            let last = self.slices.last().unwrap();
            let flat_k = self.config.flat_extrapolate_strike;

            if expiry < first.expiry - 1e-14 {
                if !self.config.flat_extrapolate_time {
                    return Err(CpiVolSurfaceError::OutsideDomain);
                }
                let w0 = first.eval_variance_at_moneyness(moneyness, flat_k)?;
                return Ok(w0 * (expiry / first.expiry));
            }
            if expiry > last.expiry + 1e-14 {
                if !self.config.flat_extrapolate_time {
                    return Err(CpiVolSurfaceError::OutsideDomain);
                }
                let wn = last.eval_variance_at_moneyness(moneyness, flat_k)?;
                return Ok(wn * (expiry / last.expiry));
            }

            if let Some(exact) = self
                .slices
                .iter()
                .find(|s| (s.expiry - expiry).abs() <= 1e-14)
            {
                return exact.eval_variance_at_moneyness(moneyness, flat_k);
            }

            let idx = self
                .slices
                .partition_point(|s| s.expiry <= expiry)
                .clamp(1, self.slices.len() - 1)
                - 1;
            let (sa, sb) = (&self.slices[idx], &self.slices[idx + 1]);
            let wa = sa.eval_variance_at_moneyness(moneyness, flat_k)?;
            let wb = sb.eval_variance_at_moneyness(moneyness, flat_k)?;
            let tol = 128.0 * f64::EPSILON * (1.0 + wa.val().max(wb.val()));
            if wb.val() + tol < wa.val() {
                return Err(CpiVolSurfaceError::CalendarArbitrage {
                    earlier_maturity: sa.maturity_date,
                    later_maturity: sb.maturity_date,
                    moneyness: moneyness.val(),
                });
            }
            let lam = (expiry - sa.expiry) / (sb.expiry - sa.expiry);
            let w = if lam > 0.5 {
                wb + (wa - wb) * (1.0 - lam)
            } else {
                wa + (wb - wa) * lam
            };
            (w.all_lanes_finite() && w.val() >= 0.0)
                .then_some(w)
                .ok_or(CpiVolSurfaceError::InvalidInput)
        })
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
            self.total_variance_at_moneyness(expiry, m)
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
            let w = self.total_variance(maturity, forward_ratio, gross_strike)?;
            if w.val() == 0.0 && !w.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            if w.val() <= 0.0 {
                return Err(CpiVolSurfaceError::InvalidInput);
            }
            let vol = (w / expiry).sqrt();
            vol.all_lanes_finite()
                .then_some(vol)
                .ok_or(CpiVolSurfaceError::InvalidInput)
        })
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
            let k_gross = (annual_strike.ln_1p() * strike_years).exp();
            self.volatility_for_gross_strike(maturity, forward_ratio, k_gross)
        })
    }
}

/// Pricing engine evaluating arbitrary-maturity/strike [`DatedCpiOption`]s and
/// cumulative [`CappedFlooredCpiCoupon`]s / [`DatedCpiLeg`]s on a
/// [`CpiCapFloorTermVolSurface`].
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

    fn resolve_surface_start_cpi(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
    ) -> Result<T, CpiVolSurfaceError> {
        let b = self.surface.basis();
        let start_obs = CpiObservation::resolve(b.start_date, b.lag_months, b.interpolation)?;
        start_obs.level(&b.index, as_of, history, |m| {
            project_cpi_month_with_seasonality(zero_curve, seasonality, m)
        })
    }

    fn contractual_maturity_for_observation(
        &self,
        end_obs: CpiObservation,
        payment: Date,
    ) -> Result<Date, CpiVolSurfaceError> {
        let b = self.surface.basis();
        let lag_i32 = i32::try_from(b.lag_months).map_err(|_| CpiVolSurfaceError::InvalidInput)?;
        if let Some(exact) = self
            .surface
            .slices
            .iter()
            .find(|s| {
                s.payment_date == payment
                    && CpiObservation::resolve(s.maturity_date, b.lag_months, b.interpolation).ok()
                        == Some(end_obs)
            })
            .map(|s| s.maturity_date)
        {
            return Ok(exact);
        }
        let first = end_obs.first_month();
        match end_obs.second_month() {
            None => Ok(first.add_months(lag_i32, false)),
            Some((_, w)) => {
                let unlagged_first = first.add_months(lag_i32, false);
                let (y, m, _) = unlagged_first.ymd();
                let dim = ql_time::days_in_month(y, m);
                let day = ((w * f64::from(dim)).round() as u8)
                    .saturating_add(1)
                    .clamp(1, dim);
                Ok(Date::from_ymd(y, m, day).map_err(DatedCpiError::from)?)
            }
        }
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

            let base = option.known_base(as_of, history)?;
            let log_strike = option.annual_strike().ln_1p() * option.years();
            let gross_strike = log_strike.exp();
            if !gross_strike.all_lanes_finite() || gross_strike.val() <= 0.0 {
                return Err(CpiVolSurfaceError::InvalidInput);
            }

            let end_obs = option.observation();
            let is_fixed = observation_is_fixed(end_obs, option.index(), as_of, history)?;
            let forward_cpi = if is_fixed {
                end_obs.level(option.index(), as_of, history, |_| {
                    Err(CpiVolSurfaceError::InvalidInput)
                })?
            } else {
                end_obs.level(option.index(), as_of, history, |m| {
                    project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                })?
            };

            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(option.payment())?;

            let option_rate = if is_fixed {
                let diff = forward_cpi / base - gross_strike;
                (if option.is_cap() { diff } else { -diff }).max_val(T::zero())
            } else {
                let surf_base =
                    self.resolve_surface_start_cpi(as_of, history, zero_curve, seasonality)?;
                let base_diff = base - surf_base;
                let same_base = base_diff.val().abs() <= 32.0 * f64::EPSILON * surf_base.val()
                    && !base_diff.has_nonzero_derivative_lanes();

                let (f_surf, k_surf, diff_surf, scale) = if same_base {
                    let f_ratio = forward_cpi / base;
                    (f_ratio, gross_strike, f_ratio - gross_strike, T::one())
                } else {
                    let f_s = forward_cpi / surf_base;
                    let k_s = gross_strike * (base / surf_base);
                    (f_s, k_s, f_s - k_s, surf_base / base)
                };

                let mat = self.contractual_maturity_for_observation(end_obs, option.payment())?;
                let w = self.surface.total_variance(mat, f_surf, k_surf)?;
                let unit_surf = self.surface.vol_type().unit_price_from_total_variance(
                    f_surf,
                    k_surf,
                    diff_surf,
                    w,
                    option.is_cap(),
                )?;
                unit_surf * scale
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
            let surf_base =
                self.resolve_surface_start_cpi(as_of, history, zero_curve, seasonality)?;
            let u = coupon.underlying();
            let cpn_base =
                self.resolve_coupon_known_base(u, as_of, history, zero_curve, seasonality)?;
            let mut mat_map = BTreeMap::new();
            mat_map.insert(u.vol_end_date(), (u.accrual_end(), cpn_base));
            let pricer = SurfaceCouponPricer {
                surface: self.surface,
                surf_base,
                mat_map,
            };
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
            let surf_base =
                self.resolve_surface_start_cpi(as_of, history, zero_curve, seasonality)?;
            let mut mat_map = BTreeMap::new();
            for cpn in leg.coupons() {
                let u = cpn.underlying();
                let cpn_base =
                    self.resolve_coupon_known_base(u, as_of, history, zero_curve, seasonality)?;
                mat_map.insert(u.vol_end_date(), (u.accrual_end(), cpn_base));
            }
            let pricer = SurfaceCouponPricer {
                surface: self.surface,
                surf_base,
                mat_map,
            };
            Ok(leg.price(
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
            let surf_base =
                self.resolve_surface_start_cpi(as_of, history, zero_curve, seasonality)?;
            let mut mat_map = BTreeMap::new();
            for sc in leg.coupons() {
                let u = sc.underlying().underlying();
                let cpn_base =
                    self.resolve_coupon_known_base(u, as_of, history, zero_curve, seasonality)?;
                mat_map.insert(u.vol_end_date(), (u.accrual_end(), cpn_base));
            }
            let pricer = SurfaceCouponPricer {
                surface: self.surface,
                surf_base,
                mat_map,
            };
            Ok(leg.price(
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

    fn resolve_coupon_known_base(
        &self,
        u: &crate::DatedCpiCoupon<T>,
        as_of: Date,
        history: &MonthlyCpiHistory,
        zero_curve: &MonthlyZeroCurve<T>,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
    ) -> Result<T, CpiVolSurfaceError> {
        let b = self.surface.basis();
        match (u.base(), u.start_observation()) {
            (crate::CpiCouponBase::FixedBase(v), _) => Ok(v),
            (_, Some(obs)) => {
                if !observation_is_fixed(obs, &b.index, as_of, history)? {
                    return Err(CpiVolSurfaceError::IncompatibleTrade);
                }
                obs.level(&b.index, as_of, history, |m| {
                    project_cpi_month_with_seasonality(zero_curve, seasonality, m)
                })
            }
            _ => Err(CpiVolSurfaceError::IncompatibleTrade),
        }
    }
}

struct SurfaceCouponPricer<'a, T: Real> {
    surface: &'a CpiCapFloorTermVolSurface<T>,
    surf_base: T,
    mat_map: BTreeMap<Date, (Date, T)>,
}

impl<T: Real> CpiCouponPricer<T> for SurfaceCouponPricer<'_, T> {
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        _vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        if regime == ForwardCpiLifecycleRegime::Historical {
            let diff = raw_forward_ratio - ratio_strike;
            let opt = (if is_call { diff } else { -diff }).max_val(T::zero());
            return Ok((raw_forward_ratio, opt, T::zero()));
        }
        if regime == ForwardCpiLifecycleRegime::ForwardStarting {
            return Err(DatedCpiCouponError::InvalidTerms);
        }
        let &(maturity, cpn_base) = self
            .mat_map
            .get(&vol_end_date)
            .ok_or(DatedCpiCouponError::InvalidDates)?;
        let base_diff = cpn_base - self.surf_base;
        let same_base = base_diff.val().abs() <= 32.0 * f64::EPSILON * self.surf_base.val()
            && !base_diff.has_nonzero_derivative_lanes();
        let (f_surf, k_surf, diff_surf, scale) = if same_base {
            (
                raw_forward_ratio,
                ratio_strike,
                raw_forward_ratio - ratio_strike,
                T::one(),
            )
        } else {
            let f_s = raw_forward_ratio * (cpn_base / self.surf_base);
            let k_s = ratio_strike * (cpn_base / self.surf_base);
            (f_s, k_s, f_s - k_s, self.surf_base / cpn_base)
        };
        let w = self
            .surface
            .total_variance(maturity, f_surf, k_surf)
            .map_err(|_| DatedCpiCouponError::InvalidValue)?;
        let unit = self
            .surface
            .vol_type()
            .unit_price_from_total_variance(f_surf, k_surf, diff_surf, w, is_call)
            .map_err(|_| DatedCpiCouponError::InvalidValue)?;
        Ok((raw_forward_ratio, unit * scale, w))
    }
}
