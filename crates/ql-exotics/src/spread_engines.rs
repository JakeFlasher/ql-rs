//! Multi-Asset Spread Option Engine Suite (`max(±(S_1 - S_2 - K), 0)`) matching QuantLib `156c70ecb`,
//! with both scalar and dated term-structure ([`DatedEquityMarket`]) entry points generic over `T: Real`:
//! - [`BjerksundStenslandSpreadEngine`]: Bjerksund & Stensland (2014) closed-form curved-boundary
//!   spread option formula (`bjerksundstenslandspreadengine.cpp`).
//! - [`OperatorSplittingSpreadEngine`]: Chi-Fai Lo / Li, Deng & Zhou first- and second-order
//!   operator-splitting analytical approximation (`operatorsplittingspreadengine.cpp`).
//! - [`PearsonSpreadEngine`]: Exact 1D conditional Black76 quadrature (`pearsonspreadengine.cpp`).
//! - [`GaussianCopulaSpreadEngine`]: Nested Gauss–Hermite Gaussian copula quadrature over flat
//!   or marginal implied-volatility smile slices (SVI, SABR, or tabulated Black smile via
//!   Breeden–Litzenberger quantile spline with IFT AD lifting, `gaussiancopulaspreadengine.cpp`).

use ql_ad::{Real, TapeScope};
use ql_instruments::{DatedEquityMarket, DatedEquityMarketError, OptionType};
use ql_math::quadrature::gauss_legendre;
use ql_math::{inv_norm_cdf_f64, probabilist_gauss_hermite};
use ql_time::Date;
use ql_vol::black76_price;
use thiserror::Error;

const INV_SQRT_2PI_F64: f64 = 0.398_942_280_401_432_7;
const SQRT_TWO_PI_F64: f64 = 2.506_628_274_631_000_7;

/// Errors returned by the multi-asset spread option engine suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SpreadEngineError {
    #[error("invalid spread option input: {0}")]
    InvalidInput(&'static str),
    #[error("smile marginal risk-neutral quantile inversion failed: {0}")]
    SmileQuantile(&'static str),
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
}

/// Scalar two-asset Black–Scholes spread option specification (`max(±(S_1(T) - S_2(T) - K), 0)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadOptionScalarSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub spot1: T,
    pub spot2: T,
    pub strike: T,
    pub rate: T,
    pub div_yield1: T,
    pub div_yield2: T,
    pub vol1: T,
    pub vol2: T,
    pub correlation: T,
    pub expiry: T,
}

/// Forward-measure spread inputs `(f1, f2, strike, variance1, variance2, correlation, df)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadForwardInputs<T: Real = f64> {
    pub option_type: OptionType,
    pub forward1: T,
    pub forward2: T,
    pub strike: T,
    pub variance1: T,
    pub variance2: T,
    pub correlation: T,
    pub discount: T,
}

impl<T: Real> SpreadOptionScalarSpec<T> {
    pub fn to_forward_inputs(&self) -> Result<SpreadForwardInputs<T>, SpreadEngineError> {
        let vals = [
            self.spot1,
            self.spot2,
            self.strike,
            self.rate,
            self.div_yield1,
            self.div_yield2,
            self.vol1,
            self.vol2,
            self.correlation,
            self.expiry,
        ];
        if vals.iter().any(|v| !v.all_lanes_finite()) {
            return Err(SpreadEngineError::InvalidInput(
                "all scalar spread option parameters must be finite",
            ));
        }
        if self.spot1.val() <= 0.0
            || self.spot2.val() <= 0.0
            || self.vol1.val() < 0.0
            || self.vol2.val() < 0.0
            || self.correlation.val().abs() > 1.0
            || self.expiry.val() < 0.0
        {
            return Err(SpreadEngineError::InvalidInput(
                "spread option requires positive spots, non-negative vols/expiry, and |correlation| <= 1",
            ));
        }
        let df = (-self.rate * self.expiry).exp();
        let f1 = self.spot1 * ((self.rate - self.div_yield1) * self.expiry).exp();
        let f2 = self.spot2 * ((self.rate - self.div_yield2) * self.expiry).exp();
        let v1 = self.vol1 * self.vol1 * self.expiry;
        let v2 = self.vol2 * self.vol2 * self.expiry;
        Ok(SpreadForwardInputs {
            option_type: self.option_type,
            forward1: f1,
            forward2: f2,
            strike: self.strike,
            variance1: v1,
            variance2: v2,
            correlation: self.correlation,
            discount: df,
        })
    }
}

/// Dated two-asset spread option specification over paired [`DatedEquityMarket`] curves
/// sharing the discounting curve, with `as_of`, `expiry`, and delayed `payment` date.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedSpreadOptionSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub strike: T,
    pub correlation: T,
    pub expiry: Date,
    pub payment: Date,
}

impl<T: Real> DatedSpreadOptionSpec<T> {
    pub fn new(
        option_type: OptionType,
        strike: T,
        correlation: T,
        expiry: Date,
        payment: Date,
    ) -> Result<Self, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite()
                || !correlation.all_lanes_finite()
                || correlation.val().abs() > 1.0
                || expiry > payment
            {
                return Err(SpreadEngineError::InvalidInput(
                    "invalid DatedSpreadOptionSpec strike, correlation, or dates",
                ));
            }
            Ok(Self {
                option_type,
                strike,
                correlation,
                expiry,
                payment,
            })
        })
    }

    pub(crate) fn extract_forward_inputs(
        &self,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<Option<SpreadForwardInputs<T>>, SpreadEngineError> {
        if ![spot1, spot2, self.strike, self.correlation]
            .iter()
            .all(|v| v.all_lanes_finite())
            || spot1.val() <= 0.0
            || spot2.val() <= 0.0
            || self.correlation.val().abs() > 1.0
            || self.expiry > self.payment
        {
            return Err(SpreadEngineError::InvalidInput(
                "invalid dated spread valuation inputs",
            ));
        }
        if as_of > self.payment {
            return Ok(None);
        }
        let log_df1 = market1.risk_free.log_discount_change(as_of, self.payment)?;
        let log_df2 = market2.risk_free.log_discount_change(as_of, self.payment)?;
        if (log_df1.val() - log_df2.val()).abs() > 1e-10 {
            return Err(SpreadEngineError::InvalidInput(
                "market1 and market2 must share the risk-free discount curve",
            ));
        }
        let df_pay = log_df1.exp();
        if as_of >= self.expiry {
            return Ok(Some(SpreadForwardInputs {
                option_type: self.option_type,
                forward1: spot1,
                forward2: spot2,
                strike: self.strike,
                variance1: T::zero(),
                variance2: T::zero(),
                correlation: self.correlation,
                discount: df_pay,
            }));
        }
        let df_exp1 = market1.risk_free.relative_discount(as_of, self.expiry)?;
        let df_exp2 = market2.risk_free.relative_discount(as_of, self.expiry)?;
        if (df_exp1.val() - df_exp2.val()).abs() > 1e-10 * df_exp1.val().max(1.0) {
            return Err(SpreadEngineError::InvalidInput(
                "market1 and market2 must share the risk-free discount curve at expiry",
            ));
        }
        let f1 = spot1 * (market1.carry.relative_discount(as_of, self.expiry)? / df_exp1);
        let f2 = spot2 * (market2.carry.relative_discount(as_of, self.expiry)? / df_exp2);
        let v1 = market1.variance.variance_increment(as_of, self.expiry)?;
        let v2 = market2.variance.variance_increment(as_of, self.expiry)?;
        Ok(Some(SpreadForwardInputs {
            option_type: self.option_type,
            forward1: f1,
            forward2: f2,
            strike: self.strike,
            variance1: v1,
            variance2: v2,
            correlation: self.correlation,
            discount: df_pay,
        }))
    }
}

fn validate_forward_inputs<T: Real>(inp: &SpreadForwardInputs<T>) -> Result<(), SpreadEngineError> {
    if ![
        inp.forward1,
        inp.forward2,
        inp.strike,
        inp.variance1,
        inp.variance2,
        inp.correlation,
        inp.discount,
    ]
    .iter()
    .all(|v| v.all_lanes_finite())
        || inp.forward1.val() <= 0.0
        || inp.forward2.val() <= 0.0
        || inp.variance1.val() < 0.0
        || inp.variance2.val() < 0.0
        || inp.correlation.val().abs() > 1.0
        || inp.discount.val() <= 0.0
    {
        return Err(SpreadEngineError::InvalidInput(
            "invalid SpreadForwardInputs",
        ));
    }
    Ok(())
}

#[inline]
fn degenerate_zero_var_spread<T: Real>(inp: &SpreadForwardInputs<T>) -> Option<T> {
    if inp.variance1.val() <= 1e-30 && inp.variance2.val() <= 1e-30 {
        let diff = inp.forward1 - inp.forward2 - inp.strike;
        let pay = if inp.option_type.is_call() {
            diff.max_val(T::zero())
        } else {
            (-diff).max_val(T::zero())
        };
        return Some(inp.discount * pay);
    }
    if inp.variance2.val() <= 1e-30 && !inp.variance2.has_nonzero_derivative_lanes() {
        let eff_k = inp.forward2 + inp.strike;
        if eff_k.val() <= 0.0 {
            return Some(if inp.option_type.is_call() {
                inp.discount * (inp.forward1 - eff_k)
            } else {
                T::zero()
            });
        }
        return Some(black76_price(
            inp.forward1,
            eff_k,
            inp.variance1.sqrt(),
            T::one(),
            inp.discount,
            inp.option_type.is_call(),
        ));
    }
    if inp.variance1.val() <= 1e-30 && !inp.variance1.has_nonzero_derivative_lanes() {
        // S_1 = f_1 deterministic -> max(±(f_1 - k - S_2), 0) = Put/Call on S_2 struck at f_1 - k!
        let eff_k = inp.forward1 - inp.strike;
        if eff_k.val() <= 0.0 {
            return Some(if inp.option_type.is_call() {
                T::zero()
            } else {
                inp.discount * (inp.forward2 - eff_k)
            });
        }
        return Some(black76_price(
            inp.forward2,
            eff_k,
            inp.variance2.sqrt(),
            T::one(),
            inp.discount,
            !inp.option_type.is_call(),
        ));
    }
    None
}

#[inline]
fn is_collinear_or_zero_var_spread<T: Real>(inp: &SpreadForwardInputs<T>) -> bool {
    if inp.variance1.val() <= 1e-30 || inp.variance2.val() <= 1e-30 {
        return true;
    }
    if (T::one() - inp.correlation * inp.correlation).val() <= 1e-12 {
        let vol1 = inp.variance1.sqrt();
        let vol2 = inp.variance2.sqrt();
        let v_sum = (inp.variance1 + inp.variance2).val();
        let neg_k_over_f2 = (-inp.strike / inp.forward2).val();
        if neg_k_over_f2 < 0.35 {
            let r2 = inp.forward2 + inp.strike;
            let sig2 = vol2 * inp.forward2 / r2;
            let sig_m2 = inp.variance1 + sig2 * (sig2 - inp.correlation * vol1 * 2.0);
            if sig_m2.val() <= 1e-4 * v_sum {
                return true;
            }
        }
        if neg_k_over_f2 > 0.15 {
            let r2_s = inp.forward1 - inp.strike;
            if r2_s.val() > 0.0 {
                let sig2_s = vol1 * inp.forward1 / r2_s;
                let sig_m2_s = inp.variance2 + sig2_s * (sig2_s - inp.correlation * vol2 * 2.0);
                if sig_m2_s.val() <= 1e-4 * v_sum {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn blend_negative_strike_smootherstep<T: Real, F>(inp: &SpreadForwardInputs<T>, eval_anchor: F) -> T
where
    F: Fn(T, T, T, OptionType, T, T, T, T) -> T,
{
    let (f1, f2, k, option_type, variance1, variance2, rho, df) = (
        inp.forward1,
        inp.forward2,
        inp.strike,
        inp.option_type,
        inp.variance1,
        inp.variance2,
        inp.correlation,
        inp.discount,
    );
    let neg_k_over_f2 = -k / f2;
    if neg_k_over_f2.val() <= 0.15 {
        return eval_anchor(f1, f2, k, option_type, variance1, variance2, rho, df);
    }
    let eval_swapped = || -> T {
        let swapped_call = eval_anchor(f2, f1, -k, OptionType::Call, variance2, variance1, rho, df);
        if option_type.is_call() {
            (swapped_call + df * (f1 - f2 - k)).max_val(T::zero())
        } else {
            swapped_call
        }
    };
    if neg_k_over_f2.val() >= 0.35 {
        return eval_swapped();
    }
    let u = ((neg_k_over_f2 - 0.15) / 0.20)
        .max_val(T::zero())
        .min_val(T::one());
    let u2 = u * u;
    let w = u2 * u * (T::from_f64(10.0) - u * 15.0 + u2 * 6.0);
    let unswapped = eval_anchor(f1, f2, k, option_type, variance1, variance2, rho, df);
    let swapped = eval_swapped();
    unswapped * (T::one() - w) + swapped * w
}

#[inline]
fn scalar_has_active_single_zero_vol<T: Real>(spec: &SpreadOptionScalarSpec<T>) -> bool {
    spec.expiry.val() > 0.0
        && ((spec.vol1.val() <= 1e-15 && spec.vol2.val() > 1e-15)
            || (spec.vol2.val() <= 1e-15 && spec.vol1.val() > 1e-15))
        && (spec.vol1.has_nonzero_derivative_lanes() || spec.vol2.has_nonzero_derivative_lanes())
}

// =============================================================================
// 1. BjerksundStenslandSpreadEngine (`bjerksundstenslandspreadengine.cpp`)
// =============================================================================

/// Bjerksund & Stensland (2014) closed-form curved-boundary spread option engine
/// (`QuantLib::BjerksundStenslandSpreadEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BjerksundStenslandSpreadEngine;

impl BjerksundStenslandSpreadEngine {
    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            validate_forward_inputs(inp)?;
            if let Some(v) = degenerate_zero_var_spread(inp) {
                return Ok(v);
            }
            if is_collinear_or_zero_var_spread(inp) {
                return PearsonSpreadEngine::new(PearsonQuadrature::GaussHermite { order: 32 })
                    .price_forwards(inp);
            }
            Ok(Self::calc_core(inp))
        })
    }

    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let inp = spec.to_forward_inputs()?;
            if scalar_has_active_single_zero_vol(spec) {
                let sqrt_t = spec.expiry.sqrt();
                return PearsonSpreadEngine::new(PearsonQuadrature::GaussHermite { order: 32 })
                    .integrate_conditional_stdevs(&inp, spec.vol1 * sqrt_t, spec.vol2 * sqrt_t);
            }
            self.price_forwards(&inp)
        })
    }

    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let Some(inp) = spec.extract_forward_inputs(as_of, spot1, spot2, market1, market2)?
            else {
                return Ok(T::zero());
            };
            self.price_forwards(&inp)
        })
    }

    fn calc_core<T: Real>(inp: &SpreadForwardInputs<T>) -> T {
        blend_negative_strike_smootherstep(inp, Self::calc_positive_anchor)
    }

    #[allow(clippy::too_many_arguments)]
    fn calc_positive_anchor<T: Real>(
        f1: T,
        f2: T,
        k: T,
        option_type: OptionType,
        variance1: T,
        variance2: T,
        rho: T,
        df: T,
    ) -> T {
        let cp = if option_type.is_call() { 1.0 } else { -1.0 };
        let a = f2 + k;
        let b = f2 / a;
        let sigma1 = variance1.sqrt();
        let sigma2 = variance2.sqrt();
        let var_eff = (variance1 + b * b * variance2 - rho * b * sigma1 * sigma2 * 2.0)
            .max_val(T::from_f64(1e-30));
        let stdev = var_eff.sqrt();
        let lfa = (f1 / a).ln();

        let d1 =
            (lfa + variance1 * 0.5 + b * b * variance2 * 0.5 - b * rho * sigma1 * sigma2) / stdev;
        let d2 = (lfa - variance1 * 0.5 + variance2 * b * (b * 0.5 - 1.0) + rho * sigma1 * sigma2)
            / stdev;
        let d3 = (lfa - variance1 * 0.5 + b * b * variance2 * 0.5) / stdev;

        (df * cp
            * (f1 * (d1 * cp).norm_cdf() - f2 * (d2 * cp).norm_cdf() - k * (d3 * cp).norm_cdf()))
        .max_val(T::zero())
    }
}

// =============================================================================
// 2. OperatorSplittingSpreadEngine (`operatorsplittingspreadengine.cpp`)
// =============================================================================

/// Order of the operator-splitting analytical expansion (`OperatorSplittingSpreadEngine::Order`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OperatorSplittingOrder {
    First,
    #[default]
    Second,
}

/// Chi-Fai Lo (2015) / Li, Deng & Zhou (2008) analytical operator-splitting spread option engine
/// (`QuantLib::OperatorSplittingSpreadEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperatorSplittingSpreadEngine {
    pub order: OperatorSplittingOrder,
}

impl OperatorSplittingSpreadEngine {
    pub fn new(order: OperatorSplittingOrder) -> Self {
        Self { order }
    }

    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            validate_forward_inputs(inp)?;
            if let Some(v) = degenerate_zero_var_spread(inp) {
                return Ok(v);
            }
            if is_collinear_or_zero_var_spread(inp) {
                return PearsonSpreadEngine::new(PearsonQuadrature::GaussHermite { order: 32 })
                    .price_forwards(inp);
            }
            Ok(self.calc_core(inp))
        })
    }

    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let inp = spec.to_forward_inputs()?;
            if scalar_has_active_single_zero_vol(spec) {
                let sqrt_t = spec.expiry.sqrt();
                return PearsonSpreadEngine::new(PearsonQuadrature::GaussHermite { order: 32 })
                    .integrate_conditional_stdevs(&inp, spec.vol1 * sqrt_t, spec.vol2 * sqrt_t);
            }
            self.price_forwards(&inp)
        })
    }

    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let Some(inp) = spec.extract_forward_inputs(as_of, spot1, spot2, market1, market2)?
            else {
                return Ok(T::zero());
            };
            self.price_forwards(&inp)
        })
    }

    fn calc_core<T: Real>(&self, inp: &SpreadForwardInputs<T>) -> T {
        blend_negative_strike_smootherstep(inp, |af1, af2, ak, aopt, av1, av2, arho, adf| {
            self.calc_positive_anchor(af1, af2, ak, aopt, av1, av2, arho, adf)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn calc_positive_anchor<T: Real>(
        &self,
        f1: T,
        f2: T,
        k: T,
        option_type: OptionType,
        variance1: T,
        variance2: T,
        rho: T,
        df: T,
    ) -> T {
        let parity_price = |call_price: T| -> T {
            let raw = if option_type.is_call() {
                call_price
            } else {
                call_price - df * (f1 - f2 - k)
            };
            raw.max_val(T::zero())
        };

        let r2 = f2 + k;
        let vol1 = variance1.sqrt();
        let vol2 = variance2.sqrt();
        let sig2 = vol2 * f2 / r2;
        let sig_m2 = (variance1 + sig2 * (sig2 - rho * vol1 * 2.0)).max_val(T::from_f64(1e-30));
        let sig_m = sig_m2.sqrt();

        let d1 = (f1.ln() - r2.ln()) / sig_m + sig_m * 0.5;
        let d2 = d1 - sig_m;
        let kirk_call = df * (f1 * d1.norm_cdf() - r2 * d2.norm_cdf());

        if k.val().abs() <= 1e-15 && !k.has_nonzero_derivative_lanes() {
            return parity_price(kirk_call);
        }

        let vs = vol2 / sig_m2;
        let e = rho * vol1 - sig2;
        let rs = e * e;
        let one_minus_rho2 = T::one() - rho * rho;

        // Avoid sig2 == 0 division in `-d2 * rs / sig2` by writing `-(d2 * rs * r2) / (vol2 * f2)` = `-d2 * rs / sig2`
        // and noting `sig2 * vs = f2 * vol2^2 / (r2 * sig_m2)`:
        let o_plt = -sig2
            * k
            * df
            * d2.norm_pdf()
            * vs
            * (-d2 * rs
                - vs * sig_m * sig2 * (k / r2) * (rs * d1 * d2 + one_minus_rho2 * variance1) * 0.5);

        if self.order == OperatorSplittingOrder::First {
            return parity_price(kirk_call + o_plt * 0.5);
        }

        let r1 = f1 / r2;
        let vol12 = variance1;
        let vol22 = variance2;
        let vol23 = vol22 * vol2;

        // Removable-singularity threshold `rs < QL_EPSILON^(5/8)` (~1.778e-10) from `operatorsplittingspreadengine.cpp` line 95:
        if rs.val() < f64::EPSILON.powf(0.625) {
            let vol24 = vol22 * vol22;
            let vol26 = vol22 * vol24;
            let k2 = k * k;
            let r22 = r2 * r2;
            let r24 = r22 * r22;
            let km_r2 = k - r2;
            let km_r22 = km_r2 * km_r2;
            let ln_r1 = r1.ln();

            let num_inner = -r22 * r24 * (k2 * 7.0 - k * r2 * 7.0 + r22) * vol12 * vol12 * 8.0
                + km_r22
                    * r24
                    * vol12
                    * (-k * r2 * 112.0 + r22 * 16.0 + k2 * (vol12 * 3.0 + 124.0))
                    * vol22
                - km_r22
                    * km_r22
                    * r22
                    * (-k * r2 * 28.0 + r22 * 4.0 + k2 * (vol12 * 3.0 + 34.0))
                    * vol24
                    * 2.0
                + k2 * km_r22 * km_r22 * km_r22 * vol26 * 3.0
                - k * km_r2
                    * r24
                    * ln_r1
                    * (-r22 * vol12 * 4.0 + km_r22 * vol22 * 4.0 + k * km_r2 * vol22 * ln_r1 * 3.0)
                    * 4.0;
            let exp_arg_num = -r22 * vol12 + km_r22 * vol22 + r22 * ln_r1 * 2.0;
            let exp_arg =
                (exp_arg_num * exp_arg_num) / (r24 * vol12 * 8.0 - km_r22 * r22 * vol22 * 8.0);
            let diff_sq = r22 * vol12 - km_r22 * vol22;
            // Note: include `df` factor on ooPlt (in C++ line 104, `df` multiplies the discounted density `o`;
            // let's check C++ line 104 vs line 140!).
            // Wait: in `operatorsplittingspreadengine.cpp` line 104, C++ forgot `df` on the `rs < eps^0.625` branch
            // (`ooPlt` has `df` via `o = df * exp(-0.5 * f^2)` on line 140, whereas line 104 divided by `exp(...)` without `df`!).
            // Including `df` makes put-call parity and discounting exact when `r != 0`, and coincides with C++ when `r == 0`!
            let den = exp_arg.exp()
                * SQRT_TWO_PI_F64
                * r22
                * r24
                * r2
                * (diff_sq * diff_sq)
                * (vol12 - km_r22 * vol22 / r22)
                    .max_val(T::from_f64(1e-30))
                    .sqrt();
            let oo_plt = -df * (k2 * km_r22 * vol26 * num_inner) * 0.0625 / den;
            return parity_price(kirk_call + o_plt * 0.5 + oo_plt * 0.125);
        }

        let f2_v = f2;
        let f22 = f2_v * f2_v;
        let f23 = f22 * f2_v;
        let f24 = f22 * f22;

        let ir2 = T::one() / r2;
        let ir22 = ir2 * ir2;
        let ir23 = ir22 * ir2;
        let ir24 = ir22 * ir22;

        let a = vol12 - f2_v * ir2 * rho * vol1 * vol2 * 2.0 + f22 * ir22 * vol22;
        let a2 = a * a;
        let b = a * 0.5 + r1.ln();
        let b2 = b * b;
        let c = a.sqrt();
        let d = b / c;
        let e2 = e * e;
        let f = d - c;
        let g = -ir2 * rho * vol1 * vol2 * 2.0
            + f2_v * ir22 * rho * vol1 * vol2 * 2.0
            + f2_v * ir22 * vol22 * 2.0
            - f22 * ir23 * vol22 * 2.0;
        let j = one_minus_rho2;
        let iat = T::one() / c;
        let l = b * iat - c;
        let m = f * (T::one() - (r2 * rho * vol1) / (f2_v * vol2))
            - (e * ir2 * k * (d * l + (j * vol12) / e2) * vol2) / (c * 2.0);
        let n = (iat * (T::one() - (r2 * rho * vol1) / (f2_v * vol2))) / r1
            - (e * ir2 * k * ((f * iat) / r1 + b / (a * r1)) * vol2) / (c * 2.0);
        let o = df * (-f * f * 0.5).exp();
        let p = d * l + (j * vol12) / e2;
        let q = (-j * vol12 * 2.0 * (-ir2 * vol2 + f2_v * ir22 * vol2)) / (e2 * e);
        let s = q - (b2 * g) / (a2 * 2.0) - (b * f * g) / (a * c * 2.0) + (f * g) / (c * 2.0);
        let u = f * (-(rho * vol1) / (f2_v * vol2) + (r2 * rho * vol1) / (f22 * vol2));
        let v = -(b * g * (T::one() - (r2 * rho * vol1) / (f2_v * vol2))) / (a * c) * 0.5;
        let z = ir22 * rho * vol1 * vol2 * 4.0 - f2_v * ir23 * rho * vol1 * vol2 * 4.0
            + ir22 * vol22 * 2.0
            - f2_v * ir23 * vol22 * 8.0
            + f22 * ir24 * vol22 * 6.0;
        let y = z;
        let w = (g * g * 3.0) / (a2 * c * 4.0) - z / (a * c * 2.0);
        let x = u
            + v
            + (e * g * ir2 * k * p * vol2) / (a * c * 4.0)
            + (e * ir22 * k * p * vol2) / (c * 2.0)
            - (e * ir2 * k * s * vol2) / (c * 2.0)
            - (ir2 * k * p * vol2 * (-ir2 * vol2 + f2_v * ir22 * vol2)) / (c * 2.0);

        let f_sq_m1 = f * f - 1.0;
        let term1 = -c * b2 * e2 * e * f_sq_m1 * f23 * f24 * g * g * ir22 * m * vol23 * 2.0;
        let term2 = b2 * e2 * e2 * f23 * f24 * g * g * ir2 * ir22 * k * vol22 * vol22 * 2.0;
        let term3 = a
            * b
            * e2
            * e
            * f23
            * f22
            * g
            * ir22
            * vol2
            * (-e2 * f2_v * ir2 * k * vol22 * 8.0 + f * f22 * g * m * vol22 * 7.0)
            * 2.0;
        let term4 = -a
            * c
            * e2
            * e
            * f23
            * f22
            * g
            * ir22
            * vol2
            * (e * f2_v * vol2 * (-b * f_sq_m1 * m * 2.0 + e * f * ir2 * k * vol2) * 4.0
                + f22 * g * (m * 16.0 + e * (f * 2.0 + b * iat * 3.0) * ir2 * k * vol2) * vol22);

        let sub5a = e2
            * f22
            * vol2
            * (f22 * iat * ir22 * r2 * rho * vol1 * 4.0 + f23 * ir22 * n * r1 * vol2 * 8.0
                - f24 * ir23 * n * r1 * vol2 * 12.0
                - f23 * ir22 * (iat * rho * vol1 * 4.0 + f22 * ir2 * k * p * vol23 * w));
        let sub5b = f23
            * f22
            * vol22
            * vol22
            * (ir22 * (-f2_v * ir2 * 2.0 + f22 * ir22 * 3.0) * m
                + f22 * (ir2 * 2.0 - f2_v * ir22 * 3.0) * ir23 * m
                + f22 * ir22 * (-ir2 + f2_v * ir22) * x)
            * 4.0;
        let sub5c = e
            * f22
            * (f24 * f2_v * ir24 * n * r1 * vol23 * 2.0
                + f * f2_v * f22 * ir22 * rho * vol1 * vol22 * 2.0
                - f * f22 * ir22 * r2 * rho * vol1 * vol22 * 2.0
                - b * f24 * ir22 * r2 * rho * vol1 * vol22 * w
                - f24
                    * vol2
                    * (ir23 * n * r1 * vol22 + ir23 * m * vol22 * 4.0 - ir22 * vol22 * x * 2.0)
                    * 2.0
                + f23
                    * (ir22 * m * vol23 * 2.0
                        + f22 * ir24 * m * vol23 * 6.0
                        + b * f22 * ir22 * vol23 * w
                        - f22 * ir23 * vol23 * x * 4.0))
            * 2.0;
        let term5 = -a2 * a * c * e2 * (sub5a + sub5b + sub5c) * 4.0;

        let term6 = a2
            * c
            * e2
            * f23
            * f22
            * vol2
            * (f22 * g * ir22 * (-ir2 + f2_v * ir22) * m * vol23 * 8.0
                + e2 * ir22
                    * vol2
                    * (f2_v * g * n * r1 * 8.0 + b * f22 * iat * ir2 * k * vol22 * (y - z))
                + e * vol22
                    * (f2_v * g * ir22 * m * 4.0
                        + f22 * (-g * ir23 * m * 4.0 + g * ir22 * x * 2.0 + ir22 * m * z))
                    * 4.0)
            * 2.0;

        let diff_ir = ir2 - f2_v * ir22;
        let sub7a = -e2 * e2 * e * f * f24 * iat * ir24 * k * vol23 * 4.0
            + e * f2_v * f24 * ir23 * (-ir22 + f2_v * ir23) * j * k * vol12 * vol23 * vol22 * 8.0
            + f2_v * f24 * ir23 * (diff_ir * diff_ir) * j * k * vol12 * vol23 * vol23 * 12.0;
        let sub7b = e2
            * e2
            * f2_v
            * vol22
            * (f24 * ir22 * k * vol22 * ((ir23 * p - ir22 * s) * 2.0 + b2 * iat * ir2 * w) * 2.0
                + f * (f22 * ir22 * (m * 4.0 + f22 * iat * ir2 * ir22 * k * vol22) * 4.0
                    - f23 * (ir23 * m * 6.0 + iat * ir24 * k * vol22 - ir22 * x * 2.0) * 4.0
                    + f24 * ir23 * k * vol22 * (b * w * 2.0 + iat * y)));
        let sub7c = -e2
            * e
            * f22
            * ir22
            * (f * f22 * diff_ir * m * vol23 * 4.0
                + f22
                    * vol22
                    * (f2_v
                        * vol2
                        * (k * (f2_v * ir24 * p * 2.0 + ir22 * s - ir23 * (p * 2.0 + f2_v * s))
                            * vol22
                            * 2.0
                            + y
                            - z)
                        + r2 * rho * vol1 * (-y + z)))
            * 2.0;
        let term7 = a2 * a * f22 * (sub7a + sub7b + sub7c) * 2.0;

        let sub8 =
            e2 * e * f23 * ir22 * k * (b * ir22 * 2.0 + g * (f * iat - 1.0) * ir2) * vol23 * 2.0
                + b * f * f22 * f22 * g * ir22 * (-diff_ir) * m * vol22 * vol22 * 4.0
                + e2 * f22
                    * ir22
                    * vol2
                    * (b * f2_v * ir2 * diff_ir * k * vol23 * 2.0
                        + g * (r2 * rho * vol1 * 2.0
                            + f2_v * (-T::one() + f * m * 3.0 + b * f * n * r1) * vol2 * 2.0
                            + f22 * k * (-ir22 * p + ir2 * s) * vol23))
                    * 2.0
                + e * vol22
                    * (f2_v
                        * f22
                        * g
                        * ir22
                        * (g * r2 * rho * vol1
                            + f2_v * g * (f * m - 1.0) * vol2
                            + f2_v * ir2 * (-diff_ir) * k * p * vol23 * 2.0)
                        + b * (f2_v * f22 * g * ir22 * rho * vol1 * 2.0
                            - f22 * g * ir22 * r2 * rho * vol1 * 2.0
                            + f * f23 * g * ir22 * m * vol2 * 4.0
                            + f * f24
                                * vol2
                                * (-g * ir23 * m * 4.0 + g * ir22 * x * 2.0 + ir22 * m * z))
                            * 2.0);
        let term8 = -a2 * e2 * f23 * sub8 * 2.0;

        let denom = a2 * a2 * c * e2 * f23 * vol2 * (16.0 * SQRT_TWO_PI_F64);
        let oo_plt =
            (k * o * vol23 * (term1 + term2 + term3 + term4 + term5 + term6 + term7 + term8))
                / denom;

        parity_price(kirk_call + o_plt * 0.5 + oo_plt * 0.125)
    }
}

// =============================================================================
// 3. PearsonSpreadEngine (`pearsonspreadengine.cpp`)
// =============================================================================

/// Quadrature rule selection for [`PearsonSpreadEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PearsonQuadrature {
    /// Adaptive 4/7-point Gauss–Lobatto–Kronrod over $[-n_{\text{std}}, n_{\text{std}}]$
    /// matching QuantLib `PearsonSpreadEngine` (`pearsonspreadengine.cpp`).
    AdaptiveGaussLobatto {
        tolerance: f64,
        max_evaluations: usize,
        n_std: f64,
    },
    /// Fixed $N$-point Gauss–Legendre over $[-n_{\text{std}}, n_{\text{std}}]$.
    GaussLegendre { order: usize, n_std: f64 },
    /// Fixed $N$-point probabilist Gauss–Hermite over $(-\infty, \infty)$.
    GaussHermite { order: usize },
}

impl Default for PearsonQuadrature {
    fn default() -> Self {
        Self::AdaptiveGaussLobatto {
            tolerance: 1e-10,
            max_evaluations: 1000,
            n_std: 8.0,
        }
    }
}

/// Pearson (1995) exact 1D conditional Black76 spread option engine (`QuantLib::PearsonSpreadEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PearsonSpreadEngine {
    pub quadrature: PearsonQuadrature,
}

impl PearsonSpreadEngine {
    pub fn new(quadrature: PearsonQuadrature) -> Self {
        Self { quadrature }
    }

    pub fn with_gauss_legendre(order: usize, n_std: f64) -> Self {
        Self {
            quadrature: PearsonQuadrature::GaussLegendre { order, n_std },
        }
    }

    pub fn with_gauss_hermite(order: usize) -> Self {
        Self {
            quadrature: PearsonQuadrature::GaussHermite { order },
        }
    }

    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            validate_forward_inputs(inp)?;
            if let Some(v) = degenerate_zero_var_spread(inp) {
                return Ok(v);
            }
            self.integrate_conditional(inp)
        })
    }

    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let inp = spec.to_forward_inputs()?;
            if scalar_has_active_single_zero_vol(spec) {
                let sqrt_t = spec.expiry.sqrt();
                return self.integrate_conditional_stdevs(
                    &inp,
                    spec.vol1 * sqrt_t,
                    spec.vol2 * sqrt_t,
                );
            }
            self.price_forwards(&inp)
        })
    }

    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let Some(inp) = spec.extract_forward_inputs(as_of, spot1, spot2, market1, market2)?
            else {
                return Ok(T::zero());
            };
            self.price_forwards(&inp)
        })
    }

    fn integrate_conditional<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        self.integrate_conditional_stdevs(inp, inp.variance1.sqrt(), inp.variance2.sqrt())
    }

    fn integrate_conditional_stdevs<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
        sigma1: T,
        sigma2: T,
    ) -> Result<T, SpreadEngineError> {
        // When leg 1 has zero variance and leg 2 has positive variance (`|rho| < 1`), swap legs
        // via exact call-put parity so the analytically conditioned Black76 leg retains strictly
        // positive conditional volatility `sigma2 * sqrt(1 - rho^2) > 0` (preserving C^infty AD!).
        if inp.variance1.val() <= 1e-30
            && inp.variance2.val() > 1e-30
            && (T::one() - inp.correlation * inp.correlation).val() > 1e-12
        {
            let swapped_inp = SpreadForwardInputs {
                option_type: OptionType::Call,
                forward1: inp.forward2,
                forward2: inp.forward1,
                strike: -inp.strike,
                variance1: inp.variance2,
                variance2: inp.variance1,
                correlation: inp.correlation,
                discount: inp.discount,
            };
            let swapped_call = self.integrate_conditional_stdevs(&swapped_inp, sigma2, sigma1)?;
            return Ok(if inp.option_type.is_call() {
                (swapped_call + inp.discount * (inp.forward1 - inp.forward2 - inp.strike))
                    .max_val(T::zero())
            } else {
                swapped_call
            });
        }

        let f1 = inp.forward1;
        let f2 = inp.forward2;
        let strike = inp.strike;
        let v1 = inp.variance1;
        let v2 = inp.variance2;
        let rho = inp.correlation;
        let one_minus_rho2 = (T::one() - rho * rho).max_val(T::zero());
        let sigma1_cond = sigma1 * one_minus_rho2.sqrt();
        let half_rho2_v1 = rho * rho * v1 * 0.5;
        let half_v2 = v2 * 0.5;
        let is_call = inp.option_type.is_call();

        let cond_payoff = |z: f64| -> T {
            let f2z = f2 * (-half_v2 + sigma2 * z).exp();
            let eff_k = f2z + strike;
            let f1_cond = f1 * (rho * sigma1 * z - half_rho2_v1).exp();
            if eff_k.val() <= 0.0 {
                return if is_call {
                    (f1_cond - eff_k).max_val(T::zero())
                } else {
                    T::zero()
                };
            }
            if sigma1_cond.val() <= 1e-14 && !sigma1_cond.has_nonzero_derivative_lanes() {
                return if is_call {
                    (f1_cond - eff_k).max_val(T::zero())
                } else {
                    (eff_k - f1_cond).max_val(T::zero())
                };
            }
            black76_price(f1_cond, eff_k, sigma1_cond, T::one(), T::one(), is_call)
        };

        let undiscounted = match self.quadrature {
            PearsonQuadrature::AdaptiveGaussLobatto {
                tolerance,
                max_evaluations,
                n_std,
            } => {
                if !tolerance.is_finite()
                    || tolerance <= 0.0
                    || !n_std.is_finite()
                    || n_std <= 0.0
                    || max_evaluations < 16
                {
                    return Err(SpreadEngineError::InvalidInput(
                        "invalid AdaptiveGaussLobatto parameters in PearsonSpreadEngine",
                    ));
                }
                let f_phi = |z: f64| -> T {
                    let phi_z = INV_SQRT_2PI_F64 * (-0.5 * z * z).exp();
                    cond_payoff(z) * phi_z
                };
                adaptive_gauss_lobatto_generic(&f_phi, -n_std, n_std, tolerance, max_evaluations)
            }
            PearsonQuadrature::GaussLegendre { order, n_std } => {
                if order < 4 || !n_std.is_finite() || n_std <= 0.0 {
                    return Err(SpreadEngineError::InvalidInput(
                        "invalid GaussLegendre parameters in PearsonSpreadEngine",
                    ));
                }
                let rule = gauss_legendre(order);
                let mut acc = T::zero();
                for (&xi, &wi) in rule.nodes().iter().zip(rule.weights().iter()) {
                    let z = n_std * xi;
                    let phi_z = INV_SQRT_2PI_F64 * (-0.5 * z * z).exp();
                    acc += cond_payoff(z) * (n_std * wi * phi_z);
                }
                acc
            }
            PearsonQuadrature::GaussHermite { order } => {
                if order < 4 {
                    return Err(SpreadEngineError::InvalidInput(
                        "invalid GaussHermite order in PearsonSpreadEngine",
                    ));
                }
                let rule = probabilist_gauss_hermite(order)
                    .map_err(|_| SpreadEngineError::InvalidInput("GaussHermite rule failed"))?;
                let mut acc = T::zero();
                for (&zi, &wi) in rule.nodes().iter().zip(rule.weights().iter()) {
                    acc += cond_payoff(zi) * wi;
                }
                acc
            }
        };

        Ok((inp.discount * undiscounted).max_val(T::zero()))
    }
}

fn adaptive_gauss_lobatto_generic<T: Real, F: Fn(f64) -> T>(
    f: &F,
    a: f64,
    b: f64,
    abs_tol: f64,
    max_evals: usize,
) -> T {
    const ALPHA: f64 = 0.816_496_580_927_726;
    const BETA: f64 = 0.447_213_595_499_957_9;
    const X1: f64 = 0.942_882_415_695_479_7;
    const X2: f64 = 0.641_853_342_345_781_3;
    const X3: f64 = 0.236_383_199_662_149_88;

    #[allow(clippy::too_many_arguments)]
    fn step<T: Real, F: Fn(f64) -> T>(
        f: &F,
        a: f64,
        b: f64,
        fa: T,
        fb: T,
        acc_scale: f64,
        evals: &mut usize,
        max_evals: usize,
        depth: usize,
    ) -> T {
        let h = 0.5 * (b - a);
        let m = 0.5 * (a + b);
        let mll = m - ALPHA * h;
        let ml = m - BETA * h;
        let mr = m + BETA * h;
        let mrr = m + ALPHA * h;
        let fmll = f(mll);
        let fml = f(ml);
        let fm = f(m);
        let fmr = f(mr);
        let fmrr = f(mrr);
        *evals += 5;

        let i2 = (h / 6.0) * (fa.val() + fb.val() + 5.0 * (fml.val() + fmr.val()));
        let i1 = ((fa + fb) * 77.0 + (fmll + fmrr) * 432.0 + (fml + fmr) * 625.0 + fm * 672.0)
            * (h / 1470.0);

        let dist = std::hint::black_box(acc_scale + (i1.val() - i2));
        if dist == acc_scale || mll <= a || b <= mrr || *evals >= max_evals || depth >= 28 {
            return i1;
        }
        step(f, a, mll, fa, fmll, acc_scale, evals, max_evals, depth + 1)
            + step(
                f,
                mll,
                ml,
                fmll,
                fml,
                acc_scale,
                evals,
                max_evals,
                depth + 1,
            )
            + step(f, ml, m, fml, fm, acc_scale, evals, max_evals, depth + 1)
            + step(f, m, mr, fm, fmr, acc_scale, evals, max_evals, depth + 1)
            + step(
                f,
                mr,
                mrr,
                fmr,
                fmrr,
                acc_scale,
                evals,
                max_evals,
                depth + 1,
            )
            + step(f, mrr, b, fmrr, fb, acc_scale, evals, max_evals, depth + 1)
    }

    if b == a {
        return T::zero();
    }
    // Gander & Gautschi (2000) / QuantLib `GaussLobattoIntegral::calculateAbsTolerance`
    // 13-point Kronrod convergence estimate on [a, b]:
    let m = 0.5 * (a + b);
    let h = 0.5 * (b - a);
    let fa = f(a);
    let fb = f(b);
    let y1 = fa.val();
    let y3 = f(m - ALPHA * h).val();
    let y5 = f(m - BETA * h).val();
    let y7 = f(m).val();
    let y9 = f(m + BETA * h).val();
    let y11 = f(m + ALPHA * h).val();
    let y13 = fb.val();
    let f1 = f(m - X1 * h).val();
    let f2 = f(m + X1 * h).val();
    let f3 = f(m - X2 * h).val();
    let f4 = f(m + X2 * h).val();
    let f5 = f(m - X3 * h).val();
    let f6 = f(m + X3 * h).val();

    let kron13 = h
        * (0.015_827_191_973_480_183 * (y1 + y13)
            + 0.094_273_840_218_850_05 * (f1 + f2)
            + 0.155_071_987_336_585_4 * (y3 + y11)
            + 0.188_821_573_960_182_45 * (f3 + f4)
            + 0.199_773_405_226_858_53 * (y5 + y9)
            + 0.224_926_465_333_339_53 * (f5 + f6)
            + 0.242_611_071_901_407_73 * y7);
    let i2_0 = (h / 6.0) * (y1 + y13 + 5.0 * (y5 + y9));
    let i1_0 =
        (h / 1470.0) * (77.0 * (y1 + y13) + 432.0 * (y3 + y11) + 625.0 * (y5 + y9) + 672.0 * y7);
    let mut r = if (i2_0 - kron13).abs() != 0.0 {
        (i1_0 - kron13).abs() / (i2_0 - kron13).abs()
    } else {
        1.0
    };
    if r == 0.0 || r > 1.0 || !r.is_finite() {
        r = 1.0;
    }
    let acc_scale = abs_tol.max(1e-15) / (r * f64::EPSILON);
    let mut evals = 15usize;
    step(f, a, b, fa, fb, acc_scale, &mut evals, max_evals, 0)
}

// =============================================================================
// 4. GaussianCopulaSpreadEngine (`gaussiancopulaspreadengine.cpp`)
// =============================================================================

/// Marginal smile parameterization for [`GaussianCopulaSpreadEngine`].
#[derive(Clone, Debug, PartialEq)]
pub enum SpreadMarginalSmile<T: Real = f64> {
    /// Flat Black total variance $w = \sigma^2 T$ (`AtmSmileSection` with constant vol).
    FlatVariance { total_variance: T },
    /// Gatheral SVI total-variance parameterization in log-moneyness $k = \ln(K / F)$:
    /// $w(k) = a + b \left(\rho_{\text{svi}} (k - m) + \sqrt{(k - m)^2 + \sigma_{\text{svi}}^2}\right)$
    /// (matching `QuantLib::SviSmileSection`).
    Svi { a: T, b: T, sigma: T, rho: T, m: T },
    /// Hagan (2002) lognormal SABR implied volatility slice over horizon `expiry`
    /// (`alpha > 0`, `0 <= beta <= 1`, `|rho| < 1`, `nu >= 0`, `expiry > 0`).
    /// Note: [`Self::total_variance_at`] evaluates the normalized unit-forward slice (`F = 1.0`),
    /// whereas [`GaussianCopulaSpreadEngine`] evaluates each leg's SABR slice at its actual forward `F`.
    Sabr {
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
        expiry: T,
    },
    /// Tabulated `(log_moneyness_k, total_variance_w)` slice interpolated smoothly via piecewise linear knots.
    TabulatedTotalVariance {
        log_moneyness: Vec<f64>,
        total_variance: Vec<T>,
    },
}

impl<T: Real> SpreadMarginalSmile<T> {
    /// Evaluate Black total variance $w(x) = \sigma_{\text{BS}}(F e^x)^2 T$ at log-moneyness $x = \ln(K / F)$
    /// (using normalized unit forward $F = 1$ for [`Self::Sabr`]).
    pub fn total_variance_at(&self, x: T) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            if !x.all_lanes_finite() {
                return Err(SpreadEngineError::InvalidInput(
                    "non-finite log-moneyness in SpreadMarginalSmile::total_variance_at",
                ));
            }
            let w = match self {
                Self::FlatVariance { total_variance } => *total_variance,
                Self::Svi {
                    a,
                    b,
                    sigma,
                    rho,
                    m,
                } => {
                    if ![*a, *b, *sigma, *rho, *m]
                        .iter()
                        .all(|v| v.all_lanes_finite())
                    {
                        return Err(SpreadEngineError::InvalidInput(
                            "non-finite SVI smile parameters",
                        ));
                    }
                    let dx = x - *m;
                    *a + *b * (*rho * dx + (dx * dx + *sigma * *sigma).sqrt())
                }
                Self::Sabr {
                    alpha,
                    beta,
                    rho,
                    nu,
                    expiry,
                } => {
                    validate_sabr_params(T::one(), *alpha, *beta, *rho, *nu, *expiry)?;
                    let vol = hagan_sabr_vol_log_moneyness(
                        T::one(),
                        x,
                        *alpha,
                        *beta,
                        *rho,
                        *nu,
                        *expiry,
                    );
                    vol * vol * *expiry
                }
                Self::TabulatedTotalVariance {
                    log_moneyness,
                    total_variance,
                } => {
                    if log_moneyness.len() < 2
                        || log_moneyness.len() != total_variance.len()
                        || log_moneyness.iter().any(|k| !k.is_finite())
                        || log_moneyness.windows(2).any(|w| w[1] <= w[0])
                        || total_variance.iter().any(|v| !v.all_lanes_finite())
                    {
                        return Err(SpreadEngineError::InvalidInput(
                            "invalid TabulatedTotalVariance knots",
                        ));
                    }
                    eval_tabulated_generic(log_moneyness, total_variance, x)
                }
            };
            if !w.all_lanes_finite() || w.val() < 0.0 {
                return Err(SpreadEngineError::InvalidInput(
                    "negative or non-finite smile total variance",
                ));
            }
            Ok(w)
        })
    }

    fn total_variance_with_forward(&self, forward: T, x: T) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            if let Self::Sabr {
                alpha,
                beta,
                rho,
                nu,
                expiry,
            } = self
            {
                if !x.all_lanes_finite() {
                    return Err(SpreadEngineError::InvalidInput(
                        "non-finite log-moneyness in SABR smile",
                    ));
                }
                validate_sabr_params(forward, *alpha, *beta, *rho, *nu, *expiry)?;
                let vol =
                    hagan_sabr_vol_log_moneyness(forward, x, *alpha, *beta, *rho, *nu, *expiry);
                let w = vol * vol * *expiry;
                if !w.all_lanes_finite() || w.val() < 0.0 {
                    return Err(SpreadEngineError::InvalidInput(
                        "negative or non-finite SABR total variance",
                    ));
                }
                return Ok(w);
            }
            self.total_variance_at(x)
        })
    }
}

fn validate_sabr_params<T: Real>(
    forward: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    expiry: T,
) -> Result<(), SpreadEngineError> {
    if ![forward, alpha, beta, rho, nu, expiry]
        .iter()
        .all(|v| v.all_lanes_finite())
        || forward.val() <= 0.0
        || alpha.val() <= 0.0
        || beta.val() < 0.0
        || beta.val() > 1.0
        || rho.val().abs() >= 1.0
        || nu.val() < 0.0
        || expiry.val() <= 0.0
    {
        return Err(SpreadEngineError::InvalidInput(
            "invalid Sabr parameters (requires forward > 0, alpha > 0, 0 <= beta <= 1, |rho| < 1, nu >= 0, expiry > 0)",
        ));
    }
    Ok(())
}

fn hagan_sabr_vol_log_moneyness<T: Real>(
    forward: T,
    log_k_over_f: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    expiry: T,
) -> T {
    let one_m_beta = T::one() - beta;
    let fk_pow = forward.pow(one_m_beta) * (one_m_beta * log_k_over_f * 0.5).exp();
    let fk_pow2 = fk_pow * fk_pow;
    let log_fk = -log_k_over_f; // ln(F / K)
    let log2 = log_fk * log_fk;
    let log4 = log2 * log2;
    let omb2 = one_m_beta * one_m_beta;
    let denom_corr = T::one() + omb2 * log2 / 24.0 + omb2 * omb2 * log4 / 1920.0;

    let z = (nu / alpha) * fk_pow * log_fk;
    let z_over_chi = if z.val().abs() < 1e-4 {
        // Exact Hagan / QuantLib `sabr.cpp:73` small-z expansion `z / chi(z)`:
        let z2 = z * z;
        T::one() - rho * z * 0.5 - (rho * rho * 3.0 - 2.0) * z2 / 12.0
            + rho * (T::from_f64(5.0) - rho * rho * 6.0) * (z2 * z) / 24.0
    } else {
        let numerator = z * (z - rho * 2.0);
        let d = (T::one() + numerator).max_val(T::from_f64(1e-30)).sqrt();
        let dm1 = numerator / (d + 1.0);
        let chi = if z.val() >= rho.val() {
            ((dm1 + z) / (T::one() - rho)).ln_1p()
        } else {
            -((dm1 - z) / (T::one() + rho)).ln_1p()
        };
        z / chi
    };
    // Hagan (2002) Eq. (2.17a) / QuantLib `sabr.cpp:61-64` O(T) expansion factor:
    let time_corr = T::one()
        + expiry
            * (omb2 * alpha * alpha / (fk_pow2 * 24.0)
                + rho * beta * nu * alpha / (fk_pow * 4.0)
                + (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0);
    (alpha / (fk_pow * denom_corr)) * z_over_chi * time_corr
}

fn eval_tabulated_generic<T: Real>(xs: &[f64], ys: &[T], x: T) -> T {
    let n = xs.len();
    let xv = x.val();
    if xv <= xs[0] {
        let s = (ys[1] - ys[0]) / (xs[1] - xs[0]);
        return ys[0] + s * (x - xs[0]);
    }
    if xv >= xs[n - 1] {
        let s = (ys[n - 1] - ys[n - 2]) / (xs[n - 1] - xs[n - 2]);
        return ys[n - 1] + s * (x - xs[n - 1]);
    }
    let idx = xs.partition_point(|&xi| xi <= xv).clamp(1, n - 1) - 1;
    let w = (x - xs[idx]) / (xs[idx + 1] - xs[idx]);
    ys[idx] + (ys[idx + 1] - ys[idx]) * w
}

/// Smile-aware Gaussian copula spread option specification.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianCopulaSpreadSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub forward1: T,
    pub forward2: T,
    pub strike: T,
    pub smile1: SpreadMarginalSmile<T>,
    pub smile2: SpreadMarginalSmile<T>,
    pub correlation: T,
    pub discount: T,
}

/// Gaussian copula spread option engine with smile-implied marginals
/// (`QuantLib::GaussianCopulaSpreadEngine` in `gaussiancopulaspreadengine.cpp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCopulaSpreadEngine {
    pub n_points: usize,
    pub n_smile_strikes: usize,
    pub smile_n_std: f64,
}

impl Default for GaussianCopulaSpreadEngine {
    fn default() -> Self {
        Self {
            n_points: 64,
            n_smile_strikes: 201,
            smile_n_std: 6.0,
        }
    }
}

impl GaussianCopulaSpreadEngine {
    pub fn new(n_points: usize) -> Self {
        Self {
            n_points: n_points.max(4),
            ..Self::default()
        }
    }

    pub fn with_smile_grid(mut self, n_smile_strikes: usize, smile_n_std: f64) -> Self {
        self.n_smile_strikes = n_smile_strikes.max(16);
        self.smile_n_std = smile_n_std.max(2.5);
        self
    }

    /// Price from explicit marginal smiles (`FlatVariance`, `Svi`, `Sabr`, or `TabulatedTotalVariance`).
    pub fn price<T: Real>(
        &self,
        spec: &GaussianCopulaSpreadSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| self.price_inner(spec))
    }

    /// Price from forward-measure flat-variance inputs.
    pub fn price_forwards<T: Real>(
        &self,
        inp: &SpreadForwardInputs<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            validate_forward_inputs(inp)?;
            if let Some(v) = degenerate_zero_var_spread(inp) {
                return Ok(v);
            }
            self.price_inner(&GaussianCopulaSpreadSpec {
                option_type: inp.option_type,
                forward1: inp.forward1,
                forward2: inp.forward2,
                strike: inp.strike,
                smile1: SpreadMarginalSmile::FlatVariance {
                    total_variance: inp.variance1,
                },
                smile2: SpreadMarginalSmile::FlatVariance {
                    total_variance: inp.variance2,
                },
                correlation: inp.correlation,
                discount: inp.discount,
            })
        })
    }

    /// Price from scalar Black–Scholes inputs.
    pub fn price_scalar<T: Real>(
        &self,
        spec: &SpreadOptionScalarSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let inp = spec.to_forward_inputs()?;
            self.price_forwards(&inp)
        })
    }

    /// Price over paired [`DatedEquityMarket`] term structures (with optional marginal smile overrides).
    pub fn price_dated<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let Some(inp) = spec.extract_forward_inputs(as_of, spot1, spot2, market1, market2)?
            else {
                return Ok(T::zero());
            };
            self.price_forwards(&inp)
        })
    }

    /// Price over paired [`DatedEquityMarket`] curves with explicit marginal volatility smiles at `expiry`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_dated_with_smiles<T: Real>(
        &self,
        spec: &DatedSpreadOptionSpec<T>,
        as_of: Date,
        spot1: T,
        spot2: T,
        market1: &DatedEquityMarket<T>,
        market2: &DatedEquityMarket<T>,
        smile1: SpreadMarginalSmile<T>,
        smile2: SpreadMarginalSmile<T>,
    ) -> Result<T, SpreadEngineError> {
        TapeScope::rollback_on_err(|| {
            let Some(inp) = spec.extract_forward_inputs(as_of, spot1, spot2, market1, market2)?
            else {
                return Ok(T::zero());
            };
            if as_of >= spec.expiry {
                return self.price_forwards(&inp);
            }
            self.price_inner(&GaussianCopulaSpreadSpec {
                option_type: spec.option_type,
                forward1: inp.forward1,
                forward2: inp.forward2,
                strike: inp.strike,
                smile1,
                smile2,
                correlation: spec.correlation,
                discount: inp.discount,
            })
        })
    }

    fn price_inner<T: Real>(
        &self,
        spec: &GaussianCopulaSpreadSpec<T>,
    ) -> Result<T, SpreadEngineError> {
        if ![
            spec.forward1,
            spec.forward2,
            spec.strike,
            spec.correlation,
            spec.discount,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || spec.forward1.val() <= 0.0
            || spec.forward2.val() <= 0.0
            || spec.correlation.val().abs() > 1.0
            || spec.discount.val() <= 0.0
        {
            return Err(SpreadEngineError::InvalidInput(
                "invalid GaussianCopulaSpreadSpec inputs",
            ));
        }

        let rule = probabilist_gauss_hermite(self.n_points)
            .map_err(|_| SpreadEngineError::InvalidInput("GaussHermite quadrature failed"))?;
        let z_nodes = rule.nodes();
        let w_nodes = rule.weights();

        let qmap1 = MarginalQuantileMap::build(
            spec.forward1,
            &spec.smile1,
            self.n_smile_strikes,
            self.smile_n_std,
        )?;
        let qmap2 = MarginalQuantileMap::build(
            spec.forward2,
            &spec.smile2,
            self.n_smile_strikes,
            self.smile_n_std,
        )?;

        let rho = spec.correlation;
        let rho_comp = (T::one() - rho * rho).max_val(T::zero()).sqrt();
        let is_call = spec.option_type.is_call();

        // Precompute S_1(z_1) at outer Gauss-Hermite nodes:
        let s1_vals: Vec<T> = z_nodes
            .iter()
            .map(|&z1| qmap1.spot_at_normal_z(T::from_f64(z1)))
            .collect();

        let mut sum = T::zero();
        for (i, &z1) in z_nodes.iter().enumerate() {
            let s1 = s1_vals[i];
            let mut inner = T::zero();
            for (j, &z2_perp) in z_nodes.iter().enumerate() {
                let z2 = rho * z1 + rho_comp * z2_perp;
                let s2 = qmap2.spot_at_normal_z(z2);
                let diff = s1 - s2 - spec.strike;
                let pay = if is_call {
                    diff.max_val(T::zero())
                } else {
                    (-diff).max_val(T::zero())
                };
                inner += pay * w_nodes[j];
            }
            sum += inner * w_nodes[i];
        }

        Ok((spec.discount * sum).max_val(T::zero()))
    }
}

/// Marginal quantile representation $z \sim \mathcal{N}(0, 1) \mapsto S(z) = F \exp(x(z))$
/// generic over `T: Real` (closed-form for `FlatVariance`, and Breeden–Litzenberger monotone
/// cubic spline with IFT AD knot lifting for general implied-volatility smiles, matching
/// `SmileSectionRNDCalculator` in `smilesectionrndcalculator.cpp`).
enum MarginalQuantileMap<T: Real> {
    Flat {
        forward: T,
        half_var: T,
        std: T,
    },
    SmileSpline {
        forward: T,
        z_knots: Vec<f64>,
        x_knots: Vec<T>,
        m_slopes: Vec<T>,
    },
}

impl<T: Real> MarginalQuantileMap<T> {
    fn build(
        forward: T,
        smile: &SpreadMarginalSmile<T>,
        n_strikes: usize,
        n_std: f64,
    ) -> Result<Self, SpreadEngineError> {
        if let SpreadMarginalSmile::FlatVariance { total_variance } = smile {
            if !total_variance.all_lanes_finite() || total_variance.val() < 0.0 {
                return Err(SpreadEngineError::InvalidInput(
                    "negative FlatVariance in MarginalQuantileMap",
                ));
            }
            return Ok(Self::Flat {
                forward,
                half_var: *total_variance * 0.5,
                std: total_variance.sqrt(),
            });
        }

        let w_atm = smile.total_variance_with_forward(forward, T::zero())?;
        if w_atm.val() <= 0.0 {
            return Err(SpreadEngineError::SmileQuantile(
                "smile ATM variance must be strictly positive",
            ));
        }
        let log_std = w_atm.val().sqrt();

        // Primal digital tail probability and normal quantile `z(x)` matching `smilesectionrndcalculator.cpp`:
        // Normalized to F = 1 (`K_norm = exp(x)`), digital call/put via centered strike difference `gap = 2e-6 * K_norm`.
        let rel_gap = 5.0e-5_f64;
        let raw_tail_prob_f64 = |x: f64| -> Option<(f64, bool)> {
            let k_norm = x.exp();
            if !k_norm.is_finite() || k_norm <= 0.0 {
                return None;
            }
            let gap = (k_norm * rel_gap).max(f64::EPSILON);
            let k_lo = (k_norm - 0.5 * gap).max(f64::MIN_POSITIVE);
            let k_hi = k_norm + 0.5 * gap;
            let w_lo = smile
                .total_variance_with_forward(forward, T::from_f64(k_lo.ln()))
                .ok()?
                .val();
            let w_hi = smile
                .total_variance_with_forward(forward, T::from_f64(k_hi.ln()))
                .ok()?
                .val();
            let is_left = x <= 0.0;
            let raw_p = if is_left {
                // Put digital P(S <= K) = (Put(K + gap/2) - Put(K - gap/2)) / gap
                let p_hi = black76_price(1.0, k_hi, w_hi.sqrt(), 1.0, 1.0, false);
                let p_lo = black76_price(1.0, k_lo, w_lo.sqrt(), 1.0, 1.0, false);
                (p_hi - p_lo) / (k_hi - k_lo)
            } else {
                // Call digital P(S > K) = (Call(K - gap/2) - Call(K + gap/2)) / gap
                let c_lo = black76_price(1.0, k_lo, w_lo.sqrt(), 1.0, 1.0, true);
                let c_hi = black76_price(1.0, k_hi, w_hi.sqrt(), 1.0, 1.0, true);
                (c_lo - c_hi) / (k_hi - k_lo)
            };
            raw_p.is_finite().then_some((raw_p, is_left))
        };

        let tail_prob_f64 = |x: f64| -> Option<(f64, bool)> {
            let (raw_p, is_left) = raw_tail_prob_f64(x)?;
            if raw_p <= 0.0 || raw_p >= 1.0 {
                return None;
            }
            Some((raw_p, is_left))
        };

        let normal_z_f64 = |x: f64| -> Option<f64> {
            let (p, is_left) = tail_prob_f64(x)?;
            let z = if is_left {
                inv_norm_cdf_f64(p)
            } else {
                -inv_norm_cdf_f64(p)
            };
            z.is_finite().then_some(z)
        };

        if let Some((raw_atm, _)) = raw_tail_prob_f64(0.0)
            && (raw_atm < -1e-6 || raw_atm > 1.0 + 1e-6)
        {
            return Err(SpreadEngineError::SmileQuantile(
                "negative Breeden-Litzenberger density (butterfly arbitrage)",
            ));
        }
        let z_atm =
            normal_z_f64(0.0).ok_or(SpreadEngineError::SmileQuantile("unusable ATM quantile"))?;

        // Bracket xMin and xMax corresponding to -n_std and +n_std (`smilesectionrndcalculator.cpp` lines 117-162):
        let find_edge = |target_z: f64| -> Result<f64, SpreadEngineError> {
            let mut x = 0.0_f64;
            let mut cur_z = z_atm;
            let mut step = 0.5 * log_std;
            let dir = if target_z > z_atm { 1.0 } else { -1.0 };
            for _ in 0..200 {
                let trial = x + dir * step;
                if let Some((raw_p, _)) = raw_tail_prob_f64(trial)
                    && (raw_p < -1e-6 || raw_p > 1.0 + 1e-6)
                {
                    return Err(SpreadEngineError::SmileQuantile(
                        "negative Breeden-Litzenberger density (butterfly arbitrage)",
                    ));
                }
                let Some(tz) = normal_z_f64(trial) else {
                    step *= 0.5;
                    if step < 1e-12 {
                        break;
                    }
                    continue;
                };
                if cur_z.abs() < 5.0
                    && ((dir > 0.0 && tz < cur_z - 1e-5) || (dir < 0.0 && tz > cur_z + 1e-5))
                {
                    return Err(SpreadEngineError::SmileQuantile(
                        "negative Breeden-Litzenberger density (butterfly arbitrage)",
                    ));
                }
                let bracketed = if dir > 0.0 {
                    tz >= target_z
                } else {
                    tz <= target_z
                };
                if bracketed {
                    let mut x_lo = x.min(trial);
                    let mut x_hi = x.max(trial);
                    while x_hi - x_lo > 1e-12 {
                        let mid = 0.5 * (x_lo + x_hi);
                        if mid <= x_lo || mid >= x_hi {
                            break;
                        }
                        if let Some(zm) = normal_z_f64(mid) {
                            if zm < target_z {
                                x_lo = mid;
                            } else {
                                x_hi = mid;
                            }
                        } else {
                            break;
                        }
                    }
                    return Ok(0.5 * (x_lo + x_hi));
                }
                x = trial;
                cur_z = tz;
                step *= 2.0;
            }
            Ok(x)
        };

        let x_max = find_edge(n_std)?;
        let x_min = find_edge(-n_std)?;
        if x_max <= x_min {
            return Err(SpreadEngineError::SmileQuantile(
                "could not bracket smile quantile range",
            ));
        }

        // Coarse pass in log-moneyness, then uniform placement in z + Newton refinement + 1-step IFT AD lift!
        let n_coarse = n_strikes.clamp(101, 201);
        let mut x_probes: Vec<f64> = (0..n_coarse)
            .map(|i| x_min + (x_max - x_min) * (i as f64 / (n_coarse - 1) as f64))
            .collect();
        if let SpreadMarginalSmile::TabulatedTotalVariance { log_moneyness, .. } = smile {
            let dk_probe = 2.0 * rel_gap;
            for &xk in &log_moneyness[1..log_moneyness.len().saturating_sub(1)] {
                if xk - dk_probe > x_min && xk + dk_probe < x_max {
                    x_probes.push(xk - dk_probe);
                    x_probes.push(xk + dk_probe);
                }
            }
            x_probes.sort_by(f64::total_cmp);
        }
        let mut z_coarse = Vec::with_capacity(x_probes.len());
        let mut x_coarse = Vec::with_capacity(x_probes.len());
        let mut last_z = f64::NEG_INFINITY;
        for x in x_probes {
            if let Some((raw_p, _)) = raw_tail_prob_f64(x)
                && (raw_p < -1e-6 || raw_p > 1.0 + 1e-6)
            {
                return Err(SpreadEngineError::SmileQuantile(
                    "negative Breeden-Litzenberger density (butterfly arbitrage)",
                ));
            }
            if let Some(z) = normal_z_f64(x) {
                if last_z.abs() < 5.0 && z < last_z - 1e-5 {
                    return Err(SpreadEngineError::SmileQuantile(
                        "negative Breeden-Litzenberger density (butterfly arbitrage)",
                    ));
                }
                if z > last_z + 1e-11 {
                    z_coarse.push(z);
                    x_coarse.push(x);
                    last_z = z;
                }
            }
        }
        if z_coarse.len() < 4 {
            return Err(SpreadEngineError::SmileQuantile(
                "too few usable quantile points in smile locating pass",
            ));
        }

        let z_lo = z_coarse[0];
        let z_hi = *z_coarse.last().unwrap();
        let mut z_knots = Vec::with_capacity(n_strikes);
        let mut x_knots = Vec::with_capacity(n_strikes);

        for k in 0..n_strikes {
            let zk = z_lo + (z_hi - z_lo) * (k as f64 / (n_strikes - 1) as f64);
            // Warm-start from piecewise linear inverse on coarse map, then 6 secant/bisection refinements:
            let idx_c = z_coarse
                .partition_point(|&zc| zc <= zk)
                .clamp(1, z_coarse.len() - 1)
                - 1;
            let wc = (zk - z_coarse[idx_c]) / (z_coarse[idx_c + 1] - z_coarse[idx_c]).max(1e-30);
            let mut x_star = x_coarse[idx_c] + wc * (x_coarse[idx_c + 1] - x_coarse[idx_c]);
            let mut b_lo = (x_coarse[idx_c] - 0.5 * log_std).max(x_min - log_std);
            let mut b_hi = (x_coarse[idx_c + 1] + 0.5 * log_std).min(x_max + log_std);
            for _ in 0..16 {
                let Some(z_cur) = normal_z_f64(x_star) else {
                    break;
                };
                let err = z_cur - zk;
                if err.abs() <= 1e-12 {
                    break;
                }
                if err < 0.0 {
                    b_lo = b_lo.max(x_star);
                } else {
                    b_hi = b_hi.min(x_star);
                }
                let h_fd = 1e-5 * log_std.max(1e-3);
                if let (Some(zp), Some(zm)) =
                    (normal_z_f64(x_star + h_fd), normal_z_f64(x_star - h_fd))
                {
                    let dz_dx = (zp - zm) / (2.0 * h_fd);
                    if dz_dx > 1e-12 {
                        let cand = x_star - err / dz_dx;
                        x_star = if cand > b_lo && cand < b_hi {
                            cand
                        } else {
                            0.5 * (b_lo + b_hi)
                        };
                        continue;
                    }
                }
                x_star = 0.5 * (b_lo + b_hi);
            }

            // Lift primal root `x_star` to `T: Real` via 1-step implicit function theorem on
            // `tail_prob_T(x) == target_tail_prob(zk)` so smile/forward AD derivatives propagate!
            let x_t = lift_quantile_knot_to_real(forward, smile, x_star, zk)?;
            if let Some(&prev_z) = z_knots.last()
                && zk <= prev_z + 1e-12
            {
                continue;
            }
            z_knots.push(zk);
            x_knots.push(x_t);
        }

        if z_knots.len() < 4 {
            return Err(SpreadEngineError::SmileQuantile(
                "too few monotone smile quantile knots",
            ));
        }

        let m_slopes = build_monotone_slopes_generic(&z_knots, &x_knots);
        Ok(Self::SmileSpline {
            forward,
            z_knots,
            x_knots,
            m_slopes,
        })
    }

    #[inline]
    fn spot_at_normal_z(&self, z: T) -> T {
        match self {
            Self::Flat {
                forward,
                half_var,
                std,
            } => {
                // Note: matching `gaussiancopulaspreadengine.cpp` line 107 where `u = clamp(Phi(z), eps, 1-eps)`:
                // in exact flat-vol RND, invcdf(Phi(z)) = ln(F) - 0.5*V + sqrt(V)*z without spline truncation!
                *forward * (-*half_var + *std * z).exp()
            }
            Self::SmileSpline {
                forward,
                z_knots,
                x_knots,
                m_slopes,
            } => {
                let n = z_knots.len();
                let z_clamped = z
                    .max_val(T::from_f64(z_knots[0]))
                    .min_val(T::from_f64(z_knots[n - 1]));
                let zv = z_clamped.val();
                let idx = z_knots.partition_point(|&zk| zk <= zv).clamp(1, n - 1) - 1;
                let h = z_knots[idx + 1] - z_knots[idx];
                let t = (z_clamped - z_knots[idx]) / h;
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = t3 * 2.0 - t2 * 3.0 + 1.0;
                let h10 = t3 - t2 * 2.0 + t;
                let h01 = -t3 * 2.0 + t2 * 3.0;
                let h11 = t3 - t2;
                let log_m = h00 * x_knots[idx]
                    + h10 * m_slopes[idx] * h
                    + h01 * x_knots[idx + 1]
                    + h11 * m_slopes[idx + 1] * h;
                *forward * log_m.exp()
            }
        }
    }
}

fn lift_quantile_knot_to_real<T: Real>(
    forward: T,
    smile: &SpreadMarginalSmile<T>,
    x_star: f64,
    target_z: f64,
) -> Result<T, SpreadEngineError> {
    let rel_gap = 5.0e-5_f64;
    let is_left = x_star <= 0.0;
    let target_tail = if is_left {
        T::from_f64(target_z).norm_cdf().val()
    } else {
        T::from_f64(-target_z).norm_cdf().val()
    };

    let strike_bounds = |x_val: f64| -> (f64, f64, f64) {
        let k_norm = x_val.exp();
        let gap = (k_norm * rel_gap).max(f64::EPSILON);
        let k_lo = (k_norm - gap * 0.5).max(f64::MIN_POSITIVE);
        let k_hi = k_norm + gap * 0.5;
        (k_lo, k_hi, k_hi - k_lo)
    };

    let tail_at_t = |x_val: f64| -> Result<T, SpreadEngineError> {
        let (k_lo, k_hi, dk) = strike_bounds(x_val);
        let w_lo = smile.total_variance_with_forward(forward, T::from_f64(k_lo.ln()))?;
        let w_hi = smile.total_variance_with_forward(forward, T::from_f64(k_hi.ln()))?;
        let k_lo_t = T::from_f64(k_lo);
        let k_hi_t = T::from_f64(k_hi);
        Ok(if is_left {
            let p_hi = black76_price(T::one(), k_hi_t, w_hi.sqrt(), T::one(), T::one(), false);
            let p_lo = black76_price(T::one(), k_lo_t, w_lo.sqrt(), T::one(), T::one(), false);
            (p_hi - p_lo) / dk
        } else {
            let c_lo = black76_price(T::one(), k_lo_t, w_lo.sqrt(), T::one(), T::one(), true);
            let c_hi = black76_price(T::one(), k_hi_t, w_hi.sqrt(), T::one(), T::one(), true);
            (c_lo - c_hi) / dk
        })
    };

    let tail_at_f64 = |x_val: f64| -> Result<f64, SpreadEngineError> {
        let (k_lo, k_hi, dk) = strike_bounds(x_val);
        let w_lo = smile
            .total_variance_with_forward(forward, T::from_f64(k_lo.ln()))?
            .val();
        let w_hi = smile
            .total_variance_with_forward(forward, T::from_f64(k_hi.ln()))?
            .val();
        Ok(if is_left {
            let p_hi = black76_price(1.0, k_hi, w_hi.sqrt(), 1.0, 1.0, false);
            let p_lo = black76_price(1.0, k_lo, w_lo.sqrt(), 1.0, 1.0, false);
            (p_hi - p_lo) / dk
        } else {
            let c_lo = black76_price(1.0, k_lo, w_lo.sqrt(), 1.0, 1.0, true);
            let c_hi = black76_price(1.0, k_hi, w_hi.sqrt(), 1.0, 1.0, true);
            (c_lo - c_hi) / dk
        })
    };

    let r0 = tail_at_t(x_star)? - target_tail;
    let r_centered = r0 - r0.val();
    if !r_centered.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(x_star));
    }

    let h_x1 = 1e-3_f64;
    let f_x = (tail_at_t(x_star + h_x1)? - tail_at_t(x_star - h_x1)?) / (2.0 * h_x1);
    if f_x.val().abs() <= 1e-6 {
        return Ok(T::from_f64(x_star));
    }

    let h_x2 = 3e-3_f64;
    let f0_val = tail_at_f64(x_star)?;
    let f_xx =
        (tail_at_f64(x_star + h_x2)? - 2.0 * f0_val + tail_at_f64(x_star - h_x2)?) / (h_x2 * h_x2);

    ql_ad::try_ift_lift_1d(x_star, |_| r_centered, f_x, f_xx)
        .map_err(|_| SpreadEngineError::SmileQuantile("IFT quantile knot lift failed"))
}

fn build_monotone_slopes_generic<T: Real>(zs: &[f64], xs: &[T]) -> Vec<T> {
    let n = zs.len();
    let mut h = vec![0.0; n - 1];
    let mut sec = vec![T::zero(); n - 1];
    for i in 0..n - 1 {
        h[i] = (zs[i + 1] - zs[i]).max(1e-30);
        sec[i] = (xs[i + 1] - xs[i]) / h[i];
    }

    let mut m = vec![T::zero(); n];
    m[0] = sec[0];
    m[n - 1] = sec[n - 2];
    for i in 1..n - 1 {
        if sec[i - 1].val() * sec[i].val() <= 0.0 {
            m[i] = T::zero();
        } else {
            // Brodlie / Steffen harmonic weighted mean: C^1 monotone AND smooth in `T: Real`!
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            m[i] = (sec[i - 1] * sec[i] * (w1 + w2)) / (sec[i] * w1 + sec[i - 1] * w2);
        }
    }
    m
}
