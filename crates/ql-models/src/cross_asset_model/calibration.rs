//! Closed-form Coupled Cross-Currency LGM FX Option Engine (`AnalyticCcLgmFxOptionEngine`)
//! and sequential `LGM1F` swaption, `FX`, and `Commodity` volatility strip calibration
//! with exact `<T: Real>` AD and 1D IFT lifts.

use super::fx_eq_com::{ComSchwartzComponent, FxBsComponent, normalized_width};
use super::lgm1f::{IrLgm1fParametrization, merge_sorted_knots};
use super::{
    CrossAssetError, CrossAssetModel, integrate_clamped_1d, integrate_piecewise_1d, ir_rate_scale,
    validate_correlation_matrix,
};
use crate::hull_white::{
    FixedSwaptionBasket, FixedSwaptionLeg,
    forward_bond_option::{GaussianTerm, single_boundary},
};
use ql_ad::{Real, ScaledJetCoeff as Wide, try_ift_lift_1d_fallible, try_ift_lift_1d_iterated};
use ql_curves::YieldTermStructure;
use ql_math::scaled_math::scaled_sqrt;
use ql_math::{brent_solve, normal_mills_ratio};
use ql_vol::gaussian_exposure::positive_basket_option;
use ql_vol::{bachelier_price, black76_price_with_difference, black76_undiscounted};

pub(super) fn validate_fx_correlations<T: Real>(a: T, b: T, c: T) -> Result<(), CrossAssetError> {
    for rho in [a, b, c] {
        if !rho.all_lanes_finite() {
            return Err(CrossAssetError::NonFiniteInput("correlation entry"));
        }
        if rho.val().abs() > 1. {
            return Err(CrossAssetError::InvalidCorrelationMatrix(
                "off-diagonal correlations must lie in [-1, 1]",
            ));
        }
    }
    super::req(
        ql_math::is_psd_correlation3(a.val(), b.val(), c.val()),
        CrossAssetError::NonPsdCorrelation,
    )
}

pub(super) fn collect_cc_lgm_fx_knots<T: Real>(
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
    fx_knots: &[f64],
) -> Vec<f64> {
    let ir_merged = merge_sorted_knots(ir_dom.knot_times(), ir_for.knot_times());
    merge_sorted_knots(&ir_merged, fx_knots)
}

pub(super) fn max_pair_rate_scale<T: Real>(
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
) -> f64 {
    ir_rate_scale(ir_dom).max(ir_rate_scale(ir_for))
}

// Both par-vol converters use forward substitution on a lower triangular Jacobian.
pub(super) fn inverse_vega_jacobian<T: Real>(
    dpardzero: &[Vec<T>],
    diagonal_error: &'static str,
    entry_error: &'static str,
) -> Result<Vec<Vec<T>>, CrossAssetError> {
    let n = dpardzero.len();
    let mut dzerodpar = vec![vec![T::zero(); n]; n];
    for j in 0..n {
        let diag_inv = T::one() / dpardzero[j][j];
        if !diag_inv.all_lanes_finite() {
            return Err(CrossAssetError::CalibrationFailed {
                step: j,
                reason: diagonal_error,
            });
        }
        dzerodpar[j][j] = diag_inv;
        for i in (j + 1)..n {
            let mut acc = T::zero();
            for k in j..i {
                acc += dpardzero[i][k] * dzerodpar[k][j];
            }
            let inv_ij = -acc / dpardzero[i][i];
            if !inv_ij.all_lanes_finite() {
                return Err(CrossAssetError::CalibrationFailed {
                    step: i,
                    reason: entry_error,
                });
            }
            dzerodpar[i][j] = inv_ij;
        }
    }

    Ok(dzerodpar)
}

pub(super) fn vega_pullback<T: Real>(
    jacobian: &[Vec<T>],
    option_times: &[f64],
    vector: &[T],
    length_error: &'static str,
    input_error: &'static str,
    output_error: &'static str,
) -> Result<Vec<T>, CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = option_times.len();
        if n == 0 {
            return Err(CrossAssetError::InvalidKnotTimes("empty vega-par grid"));
        }
        super::lgm1f::validate_knot_times(option_times)?;
        if vector.len() != n {
            return Err(CrossAssetError::ParameterLengthMismatch(length_error));
        }
        // Public converter fields can be edited after construction.
        if jacobian.len() != n || jacobian.iter().any(|row| row.len() != n) {
            return Err(CrossAssetError::ParameterLengthMismatch(
                "invalid vega-par Jacobian dimensions",
            ));
        }
        if vector.iter().any(|v| !v.all_lanes_finite()) {
            return Err(CrossAssetError::NonFiniteInput(input_error));
        }
        if jacobian.iter().enumerate().any(|(i, row)| {
            row.iter().enumerate().any(|(j, v)| {
                !v.all_lanes_finite()
                    || (j > i && (v.val() != 0. || v.has_nonzero_derivative_lanes()))
            })
        }) {
            return Err(CrossAssetError::NonFiniteInput(
                "expected a finite lower triangular vega-par Jacobian",
            ));
        }
        if let Some(step) = (0..n).find(|&i| jacobian[i][i].val() == 0.) {
            return Err(CrossAssetError::CalibrationFailed {
                step,
                reason: "singular vega-par Jacobian",
            });
        }
        let mut result = vec![T::zero(); n];
        let one = ql_ad::ScaledJetCoeff::from_f64(1.);
        let mut terms = Vec::with_capacity(n);
        for (j, out) in result.iter_mut().enumerate() {
            terms.clear();
            terms.extend((j..n).map(|k| (one, [jacobian[k][j], vector[k]])));
            *out = ql_ad::sum_products(&terms);
            if !out.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput(output_error));
            }
        }
        Ok(result)
    })
}

/// Analytic European FX option pricing engine under coupled domestic `LGM1F`, foreign `LGM1F`,
/// and piecewise-constant Black-Scholes `FX` volatility (`AnalyticCcLgmFxOptionEngine`).
#[derive(Clone, Copy, Debug)]
pub struct AnalyticCcLgmFxOptionEngine<'a, T: Real = f64> {
    pub ir_dom: &'a IrLgm1fParametrization<T>,
    pub ir_for: &'a IrLgm1fParametrization<T>,
    pub fx: &'a FxBsComponent<T>,
    pub rho_dom_for: T,
    pub rho_dom_fx: T,
    pub rho_for_fx: T,
}

impl<'a, T: Real> AnalyticCcLgmFxOptionEngine<'a, T> {
    /// Constructs a validated coupled cross-currency LGM FX option engine.
    pub fn try_new(
        ir_dom: &'a IrLgm1fParametrization<T>,
        ir_for: &'a IrLgm1fParametrization<T>,
        fx: &'a FxBsComponent<T>,
        rho_dom_for: T,
        rho_dom_fx: T,
        rho_for_fx: T,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_fx_correlations(rho_dom_for, rho_dom_fx, rho_for_fx)?;
            Ok(Self {
                ir_dom,
                ir_for,
                fx,
                rho_dom_for,
                rho_dom_fx,
                rho_for_fx,
            })
        })
    }

    /// Extracts the coupled `(ir[0], ir[fx_idx + 1], fx[fx_idx])` engine from a [`CrossAssetModel`].
    pub fn from_cam(cam: &'a CrossAssetModel<T>, fx_idx: usize) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            cam.validate()?;
            if fx_idx >= cam.fx.len() {
                return Err(CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: cam.fx.len(),
                });
            }
            let ccy = fx_idx + 1;
            let f0 = cam.ir_factor_idx(0);
            let fi = cam.ir_factor_idx(ccy);
            let fx_f = cam.fx_factor_idx(fx_idx);
            Ok(Self {
                ir_dom: &cam.ir[0],
                ir_for: &cam.ir[ccy],
                fx: &cam.fx[fx_idx],
                rho_dom_for: cam.corr[f0][fi],
                rho_dom_fx: cam.corr[f0][fx_f],
                rho_for_fx: cam.corr[fi][fx_f],
            })
        })
    }

    /// Coupled Black76 integrated variance $V_{\mathrm{FX}}(t_0, T)$ over $[t_0, T]$ ($0 \le t_0 \le T$):
    /// $$V_{\mathrm{FX}}(t_0, T) = \int_{t_0}^T \left\|\sigma_x(u)e_x + (H_0(T)-H_0(u))\alpha_0(u)e_{z_0} - (H_i(T)-H_i(u))\alpha_i(u)e_{z_i}\right\|_{\Sigma}^2 du.$$
    pub fn forward_implied_variance(&self, t0: f64, expiry: f64) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t0.is_finite() || !expiry.is_finite() || t0 < 0.0 || expiry < t0 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "FX implied variance requires 0 <= t0 <= expiry",
                ));
            }
            if expiry == t0 {
                return Ok(T::zero());
            }
            validate_fx_correlations(self.rho_dom_for, self.rho_dom_fx, self.rho_for_fx)?;
            if self.ir_dom.is_passive_zero_on(t0, expiry)
                && self.ir_for.is_passive_zero_on(t0, expiry)
            {
                return super::checked_variance(self.fx.variance_between(t0, expiry));
            }
            if let Some(var) = super::hw_fx_variance(self, t0, expiry) {
                return super::checked_variance(var);
            }
            let knots = collect_cc_lgm_fx_knots(self.ir_dom, self.ir_for, self.fx.knot_times());
            let rate = max_pair_rate_scale(self.ir_dom, self.ir_for);
            let fx_var = self.fx.variance_between(t0, expiry);
            let ir_and_cross =
                integrate_piecewise_1d(t0, expiry, &knots, rate, self.ir_adjustment(expiry));
            super::checked_variance(fx_var + ir_and_cross)
        })
    }

    pub(super) fn ir_adjustment(&self, expiry: f64) -> impl Fn(super::IntegrationNode) -> T + '_ {
        let dom = self.ir_dom.bond_loading(expiry);
        let foreign = self.ir_for.bond_loading(expiry);
        move |u| {
            let (g0, gi) = (dom(u), foreign(u));
            let sx = self.fx.sigma(u.time);
            super::rate_spread_variance(g0, gi, self.rho_dom_for)
                + T::from_f64(2.0) * sx * (self.rho_dom_fx * g0 - self.rho_for_fx * gi)
        }
    }

    /// Total coupled Black76 variance $V_{\mathrm{FX}}(0, T)$ from $t = 0$ to `expiry`.
    pub fn implied_variance(&self, expiry: f64) -> Result<T, CrossAssetError> {
        self.forward_implied_variance(0.0, expiry)
    }

    /// Annualized Black76 implied volatility $\sqrt{V_{\mathrm{FX}}(0, T) / T}$ for `expiry > 0`.
    pub fn implied_volatility(&self, expiry: f64) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !expiry.is_finite() || expiry <= 0.0 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "FX implied_volatility requires finite expiry > 0",
                ));
            }
            if self.ir_dom.is_passive_zero_on(0., expiry)
                && self.ir_for.is_passive_zero_on(0., expiry)
            {
                validate_fx_correlations(self.rho_dom_for, self.rho_dom_fx, self.rho_for_fx)?;
                return super::cfin(
                    super::fx_eq_com::piecewise_rms(
                        self.fx.knot_times(),
                        self.fx.vols(),
                        0.,
                        expiry,
                    ),
                    "annualized FX volatility",
                );
            }
            let var = self.implied_variance(expiry)?;
            if var.val() > 0.0 {
                return Ok((var / expiry).sqrt());
            }
            // Preserve right-hand FX volatility tangent when all primals vanish on a single strip.
            if self.fx.knot_times().first().is_none_or(|&t1| expiry <= t1)
                && self.ir_dom.zeta(expiry).val() == 0.0
                && !self.ir_dom.zeta(expiry).has_nonzero_derivative_lanes()
                && self.ir_for.zeta(expiry).val() == 0.0
                && !self.ir_for.zeta(expiry).has_nonzero_derivative_lanes()
            {
                return Ok(self.fx.sigma(0.0));
            }
            Ok(T::zero())
        })
    }

    /// Domestic-currency present value of a European FX call/put on 1 unit of foreign currency
    /// struck at `strike` (domestic units per 1 foreign unit).
    pub fn price(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strike: T,
        is_call: bool,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !expiry.is_finite() || expiry < 0.0 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "FX option expiry must be finite and >= 0",
                ));
            }
            if !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput(
                    "FX option strike must be finite and strictly positive",
                ));
            }
            if expiry == 0.0 {
                let diff = if is_call {
                    self.fx.spot0() - strike
                } else {
                    strike - self.fx.spot0()
                };
                return Ok(diff.max_val(T::zero()));
            }
            let dom_df = dom_curve.discount_factor(expiry);
            let for_df = for_curve.discount_factor(expiry);
            if !dom_df.all_lanes_finite()
                || dom_df.val() <= 0.0
                || !for_df.all_lanes_finite()
                || for_df.val() <= 0.0
            {
                return Err(CrossAssetError::NonFiniteInput(
                    "FX option discount factors",
                ));
            }
            let spot = self.fx.spot0();
            let fx_fwd = ql_math::scaled_math::mul_ratio(spot, for_df, dom_df);
            let gap = if (spot.val() - strike.val()).abs() <= 1e-4 * strike.val()
                && (dom_df.val() - for_df.val()).abs() <= 1e-8 * dom_df.val()
            {
                let growth = ql_curves::log_discount_ratio(dom_curve, 0., T::one(), expiry, dom_df)
                    - ql_curves::log_discount_ratio(for_curve, 0., T::one(), expiry, for_df);
                ql_math::scaled_math::forward_gap(spot, strike, growth, fx_fwd)
            } else {
                fx_fwd - strike
            };
            let vol = self.implied_volatility(expiry)?;
            super::cfin(
                black76_price_with_difference(
                    fx_fwd,
                    strike,
                    gap,
                    vol,
                    T::from_f64(expiry),
                    dom_df,
                    is_call,
                ),
                "FX option price",
            )
        })
    }
}

/// Market quote convention for [`LgmSwaptionQuote`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SwaptionQuoteKind<T: Real = f64> {
    /// Bachelier (normal) swaption volatility $\sigma_N > 0$.
    NormalVol(T),
    /// Black76 (lognormal) swaption volatility $\sigma_B > 0$.
    BlackVol(T),
    /// Direct discounted present value of the swaption.
    Price(T),
}

/// Calibration European swaption specification for [`calibrate_cam_ir_lgm1f_swaptions`].
#[derive(Clone, Debug, PartialEq)]
pub struct LgmSwaptionQuote<T: Real = f64> {
    pub expiry: f64,
    pub swap_start: f64,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    /// Optional fixed swap rate; `None` denotes ATM par swap rate.
    pub strike: Option<T>,
    pub is_payer: bool,
    pub quote: SwaptionQuoteKind<T>,
}

impl<T: Real> LgmSwaptionQuote<T> {
    /// ATM payer European swaption quoted in Bachelier normal volatility.
    pub fn atm_normal_vol(
        expiry: f64,
        payment_times: Vec<f64>,
        accruals: Vec<f64>,
        normal_vol: T,
    ) -> Self {
        Self {
            expiry,
            swap_start: expiry,
            payment_times,
            accruals,
            strike: None,
            is_payer: true,
            quote: SwaptionQuoteKind::NormalVol(normal_vol),
        }
    }

    /// ATM payer European swaption quoted in Black76 lognormal volatility.
    pub fn atm_black_vol(
        expiry: f64,
        payment_times: Vec<f64>,
        accruals: Vec<f64>,
        black_vol: T,
    ) -> Self {
        Self {
            expiry,
            swap_start: expiry,
            payment_times,
            accruals,
            strike: None,
            is_payer: true,
            quote: SwaptionQuoteKind::BlackVol(black_vol),
        }
    }
}

// One discounted snapshot for pricing, calibration and the vega converter.
// The basket stores unit-width H increments in the selected numeraire.
pub(super) struct SwaptionInputs<T: Real> {
    pub annuity: T,
    pub par: T,
    pub fixed: T,
    basket: FixedSwaptionBasket<T>,
}

impl<T: Real> SwaptionInputs<T> {
    pub fn new(
        ir: &IrLgm1fParametrization<T>,
        curve: &impl YieldTermStructure<T>,
        start: f64,
        payments: &[f64],
        accruals: &[f64],
        strike: Option<T>,
        payer: bool,
    ) -> Result<Self, CrossAssetError> {
        let leg = FixedSwaptionLeg::sample(curve, start, payments, accruals)
            .map_err(|_| CrossAssetError::NonFiniteInput("swaption discount factor"))?;
        let annuity = super::cpos(leg.annuity(), "swaption annuity")?;
        let par = super::cfin(leg.floating / annuity, "swaption par rate")?;
        let fixed = super::cfin(strike.unwrap_or(par), "swaption strike")?;
        let mut basket = leg.basket(fixed, payer, |a, b| ir.h_increment(a, b))?;
        if strike.is_none() {
            // A floating par strike tracks the curve on every derivative lane.
            basket.diff = T::zero();
        }
        Ok(Self {
            annuity,
            par,
            fixed,
            basket,
        })
    }

    fn terms(&self, nu: T) -> Vec<GaussianTerm<T>> {
        self.basket
            .terms
            .iter()
            .map(|p| GaussianTerm {
                pv: p.pv,
                vol: p.vol * nu,
            })
            .collect()
    }

    pub fn price(&self, nu: T) -> Result<T, CrossAssetError> {
        let b = &self.basket;
        Ok(positive_basket_option(
            self.terms(nu),
            b.strike,
            b.diff,
            b.is_call,
        )?)
    }

    fn trial(&self, nu: f64, target: f64, room: f64) -> Result<f64, CrossAssetError> {
        let b = &self.basket;
        let mut terms = b
            .terms
            .iter()
            .map(|p| GaussianTerm {
                pv: p.pv.val(),
                vol: p.vol.val() * nu,
            })
            .collect::<Vec<_>>();
        let (strike, diff) = (b.strike.val(), b.diff.val());
        if nu > 0. && room < target * 0.01 {
            // At either upper bound the missing value is the same sum of
            // two tails. A rounded PV can already equal its bound.
            terms.push(GaussianTerm {
                pv: -strike,
                vol: 0.,
            });
            if let Some((z, _)) = single_boundary(&terms, diff)? {
                let tail = terms[..terms.len() - 1]
                    .iter()
                    .fold(strike * z.norm_cdf(), |sum, p| {
                        p.pv.mul_add((-z - p.vol).norm_cdf(), sum)
                    });
                return Ok(room - tail);
            }
            terms.pop();
        }
        Ok(positive_basket_option(terms, strike, diff, b.is_call)? - target)
    }

    // Envelope derivative Σ pv_i b_i φ(z+v_i), where v_i=b_i ν.
    pub fn vega(&self, nu: T, step: usize) -> Result<T, CrossAssetError> {
        let b = &self.basket;
        let singular = || CrossAssetError::CalibrationFailed {
            step,
            reason: "singular Jamshidian critical-state Jacobian",
        };
        if nu.val() <= 0. || b.strike.val() <= 0. {
            return Err(singular());
        }
        let mut terms = self.terms(nu);
        let z = if let [p] = terms.as_slice() {
            let log = if b.diff.val().abs() <= 0.5 * b.strike.val() {
                (b.diff / b.strike).ln_1p()
            } else {
                ql_math::scaled_math::log_ratio(p.pv, b.strike)
            };
            log / p.vol - p.vol * 0.5
        } else {
            terms.push(GaussianTerm {
                pv: -b.strike,
                vol: T::zero(),
            });
            single_boundary(&terms, b.diff)?.ok_or_else(singular)?.0
        };
        let mut slopes = Vec::with_capacity(b.terms.len());
        for (flow, exposure) in terms.iter().zip(&b.terms) {
            let v = flow.vol;
            let x = z + v;
            let density = Wide::from_log_product(
                std::f64::consts::TAU.sqrt().recip(),
                -0.5 * x.val() * x.val(),
            );
            let local = (-(x - x.val()) * (x + x.val()) * 0.5).exp();
            slopes.push((density, [flow.pv, exposure.vol, local]));
        }
        let slope = T::sum_products(&slopes);
        if !slope.all_lanes_finite() || slope.val() <= 0. {
            return Err(singular());
        }
        Ok(slope)
    }

    pub fn market_vega(&self, width: T, black: bool) -> T {
        if black {
            let d1 = ql_math::scaled_math::log_ratio(self.par, self.fixed) / width + width * 0.5;
            self.annuity * self.par * d1.norm_pdf()
        } else {
            self.annuity * ((self.par - self.fixed) / width).norm_pdf()
        }
    }

    // On the same underlying swap, ΔPV equals Δν times the average
    // Jamshidian vega. Near-coincident expiries can give identical rounded
    // widths even though the next instantaneous volatility is positive.
    fn adjacent_increment(
        &self,
        previous: &LgmSwaptionQuote<T>,
        current: &LgmSwaptionQuote<T>,
        prior_nu: T,
        nu: T,
        step: usize,
    ) -> Result<Option<T>, CrossAssetError> {
        let (s, t) = (previous.expiry, current.expiry);
        if t - s > 1e-5 * t
            || (nu.val() - prior_nu.val()).abs() > 1e-4 * nu.val()
            || previous.swap_start != current.swap_start
            || previous.payment_times != current.payment_times
            || previous.accruals != current.accruals
            || previous.is_payer != current.is_payer
        {
            return Ok(None);
        }
        match (previous.strike, current.strike) {
            (None, None) => {}
            (Some(a), Some(b)) if a.same_value_and_risk(&b) => {}
            _ => return Ok(None),
        }
        use SwaptionQuoteKind::*;
        let (u, v, black) = match (previous.quote, current.quote) {
            (NormalVol(u), NormalVol(v)) => (u, v, false),
            (BlackVol(u), BlackVol(v)) => (u, v, true),
            _ => return Ok(None),
        };
        let dw = (v - u) * t.sqrt() + u * ((t - s) / (s.sqrt() + t.sqrt()));
        let width = u * s.sqrt();
        if dw.val().abs() > 1e-4 * width.val() {
            return Ok(None);
        }
        let rule = ql_math::quadrature::gauss_legendre(3);
        let (mut market, mut lgm) = (T::zero(), T::zero());
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let x = (1. + node) * 0.5;
            market += self.market_vega(width + dw * x, black) * weight;
            lgm += self.vega(prior_nu + (nu - prior_nu) * x, step)? * weight;
        }
        Ok(Some(ql_math::scaled_math::mul_ratio(dw, market, lgm)))
    }

    fn fit(&self, target: T, step: usize) -> Result<T, CrossAssetError> {
        let b = &self.basket;
        let intrinsic = if b.is_call {
            b.diff.val()
        } else {
            -b.diff.val()
        }
        .max(0.);
        if !target.all_lanes_finite() || target.val() <= intrinsic {
            return Err(CrossAssetError::CalibrationFailed {
                step,
                reason: "target swaption PV is at or below intrinsic value",
            });
        }
        let cap = if b.is_call {
            ql_ad::TapeScope::probe(|| ql_vol::gaussian_exposure::net_value(&b.terms).val())
        } else {
            b.strike.val()
        };
        let room = cap - target.val();
        if room <= 0. {
            return Err(CrossAssetError::CalibrationFailed {
                step,
                reason: "target swaption PV reaches the upper bound",
            });
        }
        if let [p] = b.terms.as_slice()
            && p.vol.val() > 0.
        {
            let width = ql_vol::implied_black_with_difference(
                p.pv,
                b.strike,
                b.diff,
                T::one(),
                target,
                b.is_call,
            )
            .map_err(|_| CrossAssetError::CalibrationFailed {
                step,
                reason: "failed to invert swaption bond option",
            })?;
            return super::cfin(width / p.vol, "swaption LGM width");
        }
        let residual = |nu| self.trial(nu, target.val(), room);
        // ATM time value is linear in ν to first order. Choose the bracket
        // in these units so very small positive quotes retain relative accuracy.
        let exposure = b
            .terms
            .iter()
            .fold(0., |sum, p| p.pv.val().mul_add(p.vol.val(), sum));
        let scale = target.val().max(b.diff.val().abs()) / exposure;
        let mut hi = (scale * std::f64::consts::TAU.sqrt()).max(f64::MIN_POSITIVE);
        let mut bracketed = false;
        for _ in 0..30 {
            if !hi.is_finite() {
                break;
            }
            if residual(hi)? >= 0. {
                bracketed = true;
                break;
            }
            hi *= 2.;
        }
        if !bracketed {
            return Err(CrossAssetError::CalibrationFailed {
                step,
                reason: "failed to bracket swaption volatility in LGM1F bootstrap",
            });
        }
        let root = ql_math::try_brent_solve(
            residual,
            0.,
            hi,
            f64::MIN_POSITIVE,
            200,
            CrossAssetError::from,
        )?;
        let slope = ql_ad::TapeScope::probe(|| self.vega(T::from_f64(root), step).map(Real::val))?;
        try_ift_lift_1d_fallible(
            root,
            slope,
            |nu| Ok(self.price(nu)? - target),
            |_| CrossAssetError::CalibrationFailed {
                step,
                reason: "IFT lift failed in LGM1F swaption bootstrap",
            },
        )
    }
}

/// Sequential step bootstrap of `IrLgm1fParametrization` piecewise-constant $\alpha_k$
/// from European swaptions at strictly increasing expiries $0 < T_1 < \dots < T_N$,
/// preserving exact `Dual`, `Dual2`, and `TapeVar` sensitivities via `IFT`.
pub fn calibrate_cam_ir_lgm1f_swaptions<T: Real>(
    curve: &impl YieldTermStructure<T>,
    reversion_times: &[f64],
    reversions: &[T],
    quotes: &[LgmSwaptionQuote<T>],
) -> Result<IrLgm1fParametrization<T>, CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if quotes.is_empty() {
            return Err(CrossAssetError::InvalidKnotTimes(
                "swaption calibration requires at least one quote",
            ));
        }
        for (k, q) in quotes.iter().enumerate() {
            if !q.expiry.is_finite() || q.expiry <= 0.0 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "swaption quote expiry must be finite and > 0",
                ));
            }
            if k > 0 && q.expiry <= quotes[k - 1].expiry {
                return Err(CrossAssetError::InvalidKnotTimes(
                    "swaption quote expiries must be strictly increasing",
                ));
            }
            if !q.swap_start.is_finite()
                || q.swap_start < q.expiry
                || q.payment_times.is_empty()
                || q.payment_times.len() != q.accruals.len()
                || q.payment_times
                    .iter()
                    .any(|&t| !t.is_finite() || t <= q.swap_start)
                || q.payment_times.windows(2).any(|w| w[1] <= w[0])
                || q.accruals.iter().any(|&tau| !tau.is_finite() || tau <= 0.0)
            {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "invalid swaption schedule in calibration quote",
                ));
            }
        }

        // Base H(t) model (independent of alpha).
        let h_model = IrLgm1fParametrization::from_lgm_grids(
            reversion_times,
            reversions.to_vec(),
            &[],
            vec![T::one()],
        )?;
        let mut nu_prev = T::zero();
        let mut t_prev = 0.0;
        let mut alphas = Vec::with_capacity(quotes.len());

        for (k, q) in quotes.iter().enumerate() {
            let inputs = SwaptionInputs::new(
                &h_model,
                curve,
                q.swap_start,
                &q.payment_times,
                &q.accruals,
                q.strike,
                q.is_payer,
            )?;
            let (annuity, par_rate, fixed_rate) = (inputs.annuity, inputs.par, inputs.fixed);
            let target_pv = match q.quote {
                SwaptionQuoteKind::NormalVol(vol_n) => {
                    if !vol_n.all_lanes_finite() || vol_n.val() <= 0.0 {
                        return Err(CrossAssetError::NegativeVolatility(
                            "swaption normal vol must be strictly positive",
                        ));
                    }
                    annuity
                        * bachelier_price(
                            par_rate,
                            fixed_rate,
                            vol_n,
                            T::from_f64(q.expiry),
                            T::one(),
                            q.is_payer,
                        )
                }
                SwaptionQuoteKind::BlackVol(vol_b) => {
                    if !vol_b.all_lanes_finite() || vol_b.val() <= 0.0 {
                        return Err(CrossAssetError::NegativeVolatility(
                            "swaption Black vol must be strictly positive",
                        ));
                    }
                    if par_rate.val() <= 0.0 || fixed_rate.val() <= 0.0 {
                        return Err(CrossAssetError::CalibrationFailed {
                            step: k,
                            reason: "Black76 swaption quote requires positive par rate and strike",
                        });
                    }
                    annuity
                        * black76_undiscounted(
                            par_rate,
                            fixed_rate,
                            vol_b,
                            T::from_f64(q.expiry),
                            q.is_payer,
                        )
                }
                SwaptionQuoteKind::Price(pv) => {
                    if !pv.all_lanes_finite() || pv.val() <= 0.0 {
                        return Err(CrossAssetError::NonFiniteInput(
                            "swaption price quote must be finite and positive",
                        ));
                    }
                    pv
                }
            };

            let nu = inputs.fit(target_pv, k)?;
            let narrow = if k > 0 {
                inputs.adjacent_increment(&quotes[k - 1], q, nu_prev, nu, k)?
            } else {
                None
            };
            let increment = narrow.unwrap_or_else(|| nu - nu_prev);
            let tolerance = if narrow.is_some() {
                0.
            } else {
                1e-14 * nu.val().max(nu_prev.val())
            };
            if increment.val() < -tolerance {
                return Err(CrossAssetError::CalendarArbitrage {
                    step: k,
                    expiry: q.expiry,
                });
            }
            // √(ν²−ν_prev²), without first squaring a tiny width.
            let alpha = if increment.val() <= 0. {
                T::zero()
            } else if k == 0 {
                nu / q.expiry.sqrt()
            } else {
                nu * ((increment / nu) * (T::one() + nu_prev / nu)).sqrt()
                    / (q.expiry - t_prev).sqrt()
            };
            alphas.push(alpha);
            nu_prev = nu;
            t_prev = q.expiry;
        }

        let alpha_knots: Vec<f64> = quotes[..quotes.len() - 1]
            .iter()
            .map(|q| q.expiry)
            .collect();
        IrLgm1fParametrization::from_lgm_grids(
            reversion_times,
            reversions.to_vec(),
            &alpha_knots,
            alphas,
        )
    })
}

// √((t v² − s u²)/(t−s)), directly from successive market quotes.
// The difference of squares retains adjacent quote increments. Differentiate
// the factored expression before contracting active parallel shifts.
fn black_strip<T: Real>(
    s: f64,
    t: f64,
    prior: T,
    shift: T,
    current: T,
    step: usize,
) -> super::CamResult<T> {
    // Changing the commodity delivery multiplies its old exposure by
    // exp(shift). Keep the low limb at adjacent maturities.
    let u =
        Wide::from_f64(prior.val()) * ql_math::scaled_math::scaled_exp(Wide::from_f64(shift.val()));
    let v = Wide::from_f64(current.val());
    let w = Wide::from_f64(s) / (t - s);
    let c = w + Wide::from_f64(1.);
    let variance = v * v + w * (v - u) * (v + u);
    if variance.hi < 0. {
        if t - s < 1e-6 * t || (variance + c * v * v * 1e-14).hi < 0. {
            return Err(CrossAssetError::CalendarArbitrage { step, expiry: t });
        }
        return Ok(T::zero());
    }
    if variance.is_zero() {
        return Ok(T::zero());
    }
    let vol = scaled_sqrt(variance);
    // In coordinates d = v − u and v, the quadratic is
    // v² + w d (2v − d). A parallel quote shift cancels in d before
    // multiplication by w, even when w is of order 1/epsilon.
    let d = v - u;
    let delta = if shift.val().abs() <= 0.5 {
        (current - prior) - prior * shift.exp_m1()
    } else {
        current - super::apply_log_growth(prior, shift)
    };
    let root = if T::has_nested_derivatives() {
        normalized_width(
            &[
                (Wide::from_f64(1.) / variance, [current, current]),
                (w * 2. / variance, [delta, current]),
                (-w / variance, [delta, delta]),
            ],
            vol.to_f64(),
        )
    } else {
        let h = w * c / (vol * variance);
        let mixed = h * d * v;
        T::lift_jet2(
            &[delta, current],
            vol.to_f64(),
            &ql_ad::Jet2Term {
                grad: [w * u / vol, (v + w * d) / vol],
                hess: [[-h * v * v, mixed], [mixed, -h * d * d]],
            },
        )
    };
    super::cfin(root, "calibrated volatility")
}

/// Market FX option Black76 volatility quote at `expiry` for [`calibrate_cam_fx_vols`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxOptionQuote<T: Real = f64> {
    pub expiry: f64,
    pub market_vol: T,
}

impl<T: Real> FxOptionQuote<T> {
    pub fn new(expiry: f64, market_vol: T) -> Self {
        Self { expiry, market_vol }
    }
}

// The discriminant of dt*sigma² + 2*b*sigma + d has units of
// variance times time. Use the same variance-scale error in both tests.
pub(super) fn solve_strip_quad<T: Real>(
    dt: f64,
    b: T,
    d: T,
    target: f64,
    step: usize,
    expiry: f64,
) -> super::CamResult<T> {
    let tol = 1e-14 * target.abs();
    let arb = CrossAssetError::CalendarArbitrage { step, expiry };
    if !d.all_lanes_finite() || !b.all_lanes_finite() || !target.is_finite() {
        return Err(CrossAssetError::NonFiniteInput(
            "strip variance coefficients",
        ));
    }
    if b.val() >= 0. && d.val() > tol {
        return Err(arb);
    }
    if b.val() == 0. && !b.has_nonzero_derivative_lanes() {
        let root = if d.val() < 0. {
            (-d / dt).sqrt()
        } else {
            T::zero()
        };
        return super::cfin(root, "calibrated volatility");
    }
    let disc = b * b - d * dt;
    if disc.val() < -tol * dt {
        return Err(arb);
    }
    let sd = if disc.val() > 0. {
        disc.sqrt()
    } else {
        T::zero()
    };
    let root = if b.val() > 0. {
        // Keep the right-hand sensitivity when the exact root is zero.
        if d.val() > 0. {
            T::zero()
        } else {
            -d / (b + sd)
        }
    } else {
        (-b + sd) / dt
    };
    super::cfin(root, "calibrated volatility")
}

// Avoid subtracting the rounded accumulated variances of adjacent quotes.
fn black_variance_increment<T: Real>(s: f64, t: f64, prior: T, current: T) -> T {
    current * current * (t - s) + (current - prior) * (current + prior) * s
}

/// Sequential quadratic strip bootstrap of [`FxBsComponent`] piecewise-constant volatilities
/// $\sigma_{x, k} \ge 0$ from market FX Black76 option volatilities at $0 < T_1 < \dots < T_M$.
///
/// Rejects calendar/IR-floor arbitrage with [`CrossAssetError::CalendarArbitrage`] when IR variance
/// and correlation cross-terms leave no non-negative root on $[T_{k-1}, T_k]$, and preserves exact
/// analytical `Dual`, `Dual2`, and `TapeVar` sensitivities wrt all inputs.
pub fn calibrate_cam_fx_vols<T: Real>(
    spot0: T,
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
    rho_dom_for: T,
    rho_dom_fx: T,
    rho_for_fx: T,
    quotes: &[FxOptionQuote<T>],
) -> Result<FxBsComponent<T>, CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !spot0.all_lanes_finite() || spot0.val() <= 0.0 {
            return Err(CrossAssetError::NonFiniteInput(
                "FX spot0 must be finite and strictly positive",
            ));
        }
        if quotes.is_empty() {
            return Err(CrossAssetError::InvalidKnotTimes(
                "FX vol bootstrap requires at least one quote",
            ));
        }
        validate_fx_correlations(rho_dom_for, rho_dom_fx, rho_for_fx)?;

        for (k, q) in quotes.iter().enumerate() {
            if !q.expiry.is_finite() || q.expiry <= 0.0 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "FX option quote expiry must be finite and > 0",
                ));
            }
            if k > 0 && q.expiry <= quotes[k - 1].expiry {
                return Err(CrossAssetError::InvalidKnotTimes(
                    "FX option quote expiries must be strictly increasing",
                ));
            }
            if !q.market_vol.all_lanes_finite() || q.market_vol.val() <= 0.0 {
                return Err(CrossAssetError::NegativeVolatility(
                    "FX market_vol must be finite and strictly positive",
                ));
            }
        }

        let ir_knots = merge_sorted_knots(ir_dom.knot_times(), ir_for.knot_times());
        let rate = max_pair_rate_scale(ir_dom, ir_for);
        let mut calibrated_vols: Vec<T> = Vec::with_capacity(quotes.len());

        for (k, q) in quotes.iter().enumerate() {
            let tk = q.expiry;
            let t_prev = if k == 0 { 0.0 } else { quotes[k - 1].expiry };
            let dt = tk - t_prev;
            if ir_dom.is_passive_zero_on(0., tk) && ir_for.is_passive_zero_on(0., tk) {
                calibrated_vols.push(if k == 0 {
                    q.market_vol
                } else {
                    black_strip(
                        t_prev,
                        tk,
                        quotes[k - 1].market_vol,
                        T::zero(),
                        q.market_vol,
                        k,
                    )?
                });
                continue;
            }
            let dom = ir_dom.bond_loading(tk);
            let foreign = ir_for.bond_loading(tk);

            // For a short new strip retain the previous exact fit and add
            // only the change in its interest-rate loadings. The prior FX
            // variance itself cancels between the two maturities.
            let close = dt < 1e-6 * tk;
            let target = if close {
                black_variance_increment(t_prev, tk, quotes[k - 1].market_vol, q.market_vol)
            } else {
                q.market_vol * q.market_vol * tk
            };
            let hw = super::HwProjection::fx(
                (ir_dom, rho_dom_fx, T::zero()),
                (ir_for, rho_for_fx, T::zero()),
                rho_dom_for,
                0.,
                tk,
            );
            let mut v_prior = T::zero();
            let delta = close.then(|| {
                (
                    ir_dom.h_increment(t_prev, tk),
                    ir_for.h_increment(t_prev, tk),
                )
            });
            for m in 0..k {
                let a = if m == 0 { 0.0 } else { quotes[m - 1].expiry };
                let b = quotes[m].expiry;
                let sx = calibrated_vols[m];
                if let Some(hw) = hw {
                    v_prior += if close {
                        hw.variance_change(a, b, t_prev, sx)
                    } else {
                        hw.moments(a, b).total(sx, b - a)
                    };
                    continue;
                }
                let strip = integrate_piecewise_1d(a, b, &ir_knots, rate, |u| {
                    let (g0, gi) = (dom(u), foreign(u));
                    if let Some((dh0, dhi)) = delta {
                        let d0 = dh0 * ir_dom.alpha(u.time);
                        let di = dhi * ir_for.alpha(u.time);
                        let (s0, si) = (g0 * 2. - d0, gi * 2. - di);
                        d0 * (s0 - rho_dom_for * si)
                            + di * (si - rho_dom_for * s0)
                            + sx * (rho_dom_fx * d0 - rho_for_fx * di) * 2.
                    } else {
                        super::rate_spread_variance(g0, gi, rho_dom_for)
                            + T::from_f64(2.0) * sx * (rho_dom_fx * g0 - rho_for_fx * gi)
                    }
                });
                v_prior += if close {
                    strip
                } else {
                    sx * sx * (b - a) + strip
                };
            }

            if let Some(hw) = hw {
                calibrated_vols.push(hw.moments(t_prev, tk).fit(dt, v_prior, target, k, tk)?);
                continue;
            }

            // Quadratic coefficients on [T_{k-1}, T_k]: dt * s^2 + 2 * b_coeff * s + c_coeff
            let (mut b_coeff, mut c_coeff) = (T::zero(), T::zero());
            super::for_each_piecewise_gl16_node(t_prev, tk, &ir_knots, rate, |u, w| {
                let (g0, gi) = (dom(u), foreign(u));
                b_coeff += (rho_dom_fx * g0 - rho_for_fx * gi) * w;
                c_coeff += super::rate_spread_variance(g0, gi, rho_dom_for) * w;
            });

            let s_k =
                solve_strip_quad(dt, b_coeff, v_prior + c_coeff - target, target.val(), k, tk)?;
            calibrated_vols.push(s_k);
        }

        let fx_knots: Vec<f64> = quotes[..quotes.len() - 1]
            .iter()
            .map(|q| q.expiry)
            .collect();
        FxBsComponent::piecewise(spot0, fx_knots, calibrated_vols)
    })
}

/// Convenience wrapper updating `cam.fx[fx_idx]` in place using [`calibrate_cam_fx_vols`].
pub fn calibrate_cam_fx_vols_in_place<T: Real>(
    cam: &mut CrossAssetModel<T>,
    fx_idx: usize,
    quotes: &[FxOptionQuote<T>],
) -> Result<(), CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        cam.validate()?;
        if fx_idx >= cam.fx.len() {
            return Err(CrossAssetError::InvalidComponentIndex {
                index: fx_idx,
                count: cam.fx.len(),
            });
        }
        let ccy = fx_idx + 1;
        let f0 = cam.ir_factor_idx(0);
        let fi = cam.ir_factor_idx(ccy);
        let fx_f = cam.fx_factor_idx(fx_idx);
        let calibrated = calibrate_cam_fx_vols(
            cam.fx[fx_idx].spot0(),
            &cam.ir[0],
            &cam.ir[ccy],
            cam.corr[f0][fi],
            cam.corr[f0][fx_f],
            cam.corr[fi][fx_f],
            quotes,
        )?;
        cam.fx[fx_idx] = calibrated;
        Ok(())
    })
}

/// Market quote convention for [`ComOptionQuote`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ComOptionQuoteKind<T: Real = f64> {
    /// Black76 implied volatility $\sigma_B > 0$ on $F_{\mathrm{com}}(0, T_f)$.
    BlackVol(T),
    /// Direct discounted present value in the commodity currency $i$.
    Price(T),
}

/// Calibration European commodity forward/futures option quote for [`calibrate_cam_com_vols`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComOptionQuote<T: Real = f64> {
    /// Option expiry $T_e > 0$ (strictly increasing across quotes).
    pub expiry: f64,
    /// Underlying forward/futures delivery maturity $T_f \ge T_e$.
    pub delivery: f64,
    /// Initial commodity forward price $F_{\mathrm{com}}(0, T_f) > 0$.
    pub forward: T,
    /// Optional option strike $K > 0$; `None` denotes ATM ($K = F_{\mathrm{com}}(0, T_f)$).
    pub strike: Option<T>,
    /// `true` for a call option, `false` for a put option.
    pub is_call: bool,
    /// Market quote (Black76 implied volatility or discounted PV).
    pub quote: ComOptionQuoteKind<T>,
}

impl<T: Real> ComOptionQuote<T> {
    /// ATM call commodity forward/futures option quoted in Black76 volatility.
    pub fn atm_black_vol(expiry: f64, delivery: f64, forward: T, black_vol: T) -> Self {
        Self {
            expiry,
            delivery,
            forward,
            strike: None,
            is_call: true,
            quote: ComOptionQuoteKind::BlackVol(black_vol),
        }
    }

    /// Explicit-strike commodity forward/futures option quoted in Black76 volatility.
    pub fn black_vol(
        expiry: f64,
        delivery: f64,
        forward: T,
        strike: T,
        is_call: bool,
        black_vol: T,
    ) -> Self {
        Self {
            expiry,
            delivery,
            forward,
            strike: Some(strike),
            is_call,
            quote: ComOptionQuoteKind::BlackVol(black_vol),
        }
    }

    /// Commodity forward/futures option quoted in discounted currency-$i$ present value.
    pub fn price(
        expiry: f64,
        delivery: f64,
        forward: T,
        strike: Option<T>,
        is_call: bool,
        price: T,
    ) -> Self {
        Self {
            expiry,
            delivery,
            forward,
            strike,
            is_call,
            quote: ComOptionQuoteKind::Price(price),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn com_step_price_and_slope<S: Real>(
    s: S,
    forward: S,
    strike: S,
    is_call: bool,
    prior_width: S,
    a_k: S,
    mu_prior: S,
    b_k: S,
) -> (S, f64) {
    let drift = mu_prior + b_k * s;
    let f_eff = super::apply_log_growth(forward, drift);
    let gap = ql_math::scaled_math::forward_gap(forward, strike, drift, f_eff);
    let scaled = a_k * s;
    let width = if crate::cos::passive_zero(prior_width) {
        scaled
    } else {
        ql_math::scaled_math::hypot(prior_width, scaled)
    };
    let price = ql_vol::black76_with_difference(f_eff, strike, gap, width, S::one(), is_call);
    let w = width.val();
    if w <= 0. {
        return (price, 0.);
    }
    let d1 = ql_math::scaled_math::forward_log_ratio(forward.val(), strike.val(), drift.val()) / w
        + w * 0.5;
    let delta = if is_call {
        d1.norm_cdf()
    } else {
        -(-d1).norm_cdf()
    };
    let derivative = a_k.val() * (scaled.val() / w);
    let slope = delta * b_k.val() * f_eff.val() + f_eff.val() * d1.norm_pdf() * derivative;
    (price, slope)
}

#[inline]
fn inv_normal_mills(x: f64) -> f64 {
    normal_mills_ratio(-x).recip()
}

/// Evaluates `x + phi(x) / Phi(x) > 0` without catastrophic cancellation for large negative `x`.
#[inline]
fn x_plus_inv_mills(x: f64) -> f64 {
    if x < -30.0 {
        let inv_x = -1.0 / x;
        let v = inv_x * inv_x;
        inv_x * (1.0 - v * (2.0 - v * (10.0 - v * (74.0 - v * 706.0))))
    } else {
        x + inv_normal_mills(x)
    }
}

/// Returns `Some((s_floor, s_max_opt))` describing the canonical positive-vega domain
/// `(s_floor, s_max)` of the Branch-2 commodity option price as a function of strip vol `s >= 0`,
/// or `None` when a negatively coupled call (`is_call && b0 < 0`) has `P'(s) <= 0` for all `s >= 0`.
#[allow(clippy::too_many_arguments)]
fn com_step_positive_vega_bounds(
    f0: f64,
    k0: f64,
    is_call: bool,
    wp0: f64,
    a0: f64,
    mu0: f64,
    b0: f64,
) -> Option<(f64, Option<f64>)> {
    let omega = if is_call { 1.0_f64 } else { -1.0_f64 };
    let log_mny = ql_math::scaled_math::log_ratio(f0, k0) + mu0;
    let has_initial_dip = omega * b0 < 0.0 && (wp0 > 0.0 || omega * log_mny > 0.0);

    if !has_initial_dip && !(is_call && b0 < 0.0) {
        return Some((0.0, None));
    }

    let drift_per_width = b0 / a0;
    let m = (-omega * b0) / a0;

    let d1_of_u = |u: f64| -> f64 {
        if wp0 == 0.0 {
            let mny_term = if log_mny == 0.0 { 0.0 } else { log_mny / u };
            mny_term + drift_per_width + 0.5 * u
        } else {
            let w = wp0.hypot(u);
            (log_mny + drift_per_width * u) / w + 0.5 * w
        }
    };
    let h_of_u = |u: f64| -> f64 {
        if u <= 0.0 {
            if has_initial_dip {
                return -m;
            }
            return inv_normal_mills(omega * d1_of_u(0.0)) - m;
        }
        let frac = if wp0 == 0.0 { 1.0 } else { u / wp0.hypot(u) };
        inv_normal_mills(omega * d1_of_u(u)) * frac - m
    };

    // Find a sign change above a known lower endpoint. A relative
    // tolerance on the *upper* bracket can exceed the small first root.
    let increasing_root = |f: &dyn Fn(f64) -> f64, lo: f64, mut hi: f64| {
        for _ in 0..200 {
            if !hi.is_finite() || hi <= lo {
                return None;
            }
            if f(hi) >= 0. {
                return brent_solve(f, lo, hi, f64::MIN_POSITIVE, 200).ok();
            }
            hi *= 2.;
        }
        None
    };
    let solve_call_upper_peak =
        |u_pos: f64| increasing_root(&|x| -h_of_u(x), u_pos, u_pos.max(1.) * 2.);

    if !has_initial_dip {
        // Call with b0 < 0, wp0 == 0, log_mny <= 0: strictly positive slope on (0, s_max).
        let u_pos = if log_mny < 0.0 {
            (-2.0 * log_mny).sqrt()
        } else {
            0.0
        };
        let h_pos = h_of_u(u_pos);
        if !h_pos.is_finite() || h_pos <= 0.0 {
            return Some((0.0, None));
        }
        let s_max_opt = solve_call_upper_peak(u_pos).map(|u_max| u_max / a0);
        return Some((0.0, s_max_opt));
    }

    if !is_call {
        // With b0 > 0 the put has one minimum.
        let hi = if wp0 > 0. && h_of_u(wp0) > 0. {
            wp0
        } else {
            (2. * m).max(wp0).max((-2. * log_mny).max(0.).sqrt())
        };
        let u_min = increasing_root(&h_of_u, 0., hi)?;
        return Some((u_min / a0, None));
    }

    // Negative timing drift can give the call both a minimum and a maximum.
    // Normalize the cubic for d1' by width² so its sign survives even when
    // the prior variance rounds to zero. The same factor cancels in h'.
    let q = |u: f64| {
        let w = wp0.hypot(u);
        let x = u / w;
        x * (0.5 * w - log_mny / w) - m * (wp0 / w).powi(2)
    };
    let (u_lo, u_mid) = if wp0 > 0. && h_of_u(wp0) > 0. {
        (0., wp0)
    } else {
        let d_min = if wp0 == 0. {
            (2. * log_mny).sqrt()
        } else {
            let mut hi = (2. * log_mny.max(0.))
                .sqrt()
                .max((2. * m).cbrt() * wp0.cbrt().powi(2));
            if log_mny < 0. {
                hi = hi.min(wp0 * (wp0 / -log_mny) * m);
            }
            increasing_root(&q, 0., hi.max(f64::MIN_POSITIVE))?
        };
        if h_of_u(d_min) > 0. {
            (0., d_min)
        } else if wp0 > 0. && inv_normal_mills(d1_of_u(d_min)) > m {
            // h reaches its unique maximum above d_min.
            let psi = |u: f64| {
                let w = wp0.hypot(u);
                x_plus_inv_mills(d1_of_u(u)) * (u / w) * q(u) - (wp0 / w).powi(2)
            };
            let peak = increasing_root(&psi, d_min, d_min.max(wp0) * 2.)?;
            if h_of_u(peak) <= 0. {
                return None;
            }
            (d_min, peak)
        } else {
            return None;
        }
    };
    let u_min = brent_solve(h_of_u, u_lo, u_mid, f64::MIN_POSITIVE, 200).ok()?;
    let u_max = solve_call_upper_peak(u_mid)?;
    Some((u_min / a0, Some(u_max / a0)))
}

/// Sequential piecewise-constant volatility bootstrap of [`ComSchwartzComponent`]
/// ($\sigma_{c, k} \ge 0$ on $[T_{e, k-1}, T_{e, k})$) to ATM or explicit-strike commodity
/// forward/futures option quotes at strictly increasing expiries $0 < T_{e, 1} < \dots < T_{e, M}$.
///
/// Accounts for exact Schwartz mean-reversion decay and IR-COM payment-timing convexity when
/// $T_{f, k} > T_{e, k}$, rejects calendar/variance-floor arbitrage with
/// [`CrossAssetError::CalendarArbitrage`]. Black quotes without timing drift use the
/// variance identity. Otherwise the price solve selects the positive-vega branch
/// and differentiates the same pricing equation at the selected root.
pub fn calibrate_cam_com_vols<T: Real>(
    currency_idx: usize,
    kappa: T,
    com_ccy_curve: &impl YieldTermStructure<T>,
    ir_com_ccy: &IrLgm1fParametrization<T>,
    rho_ir_com: T,
    quotes: &[ComOptionQuote<T>],
) -> Result<ComSchwartzComponent<T>, CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !kappa.all_lanes_finite() {
            return Err(CrossAssetError::NonFiniteInput(
                "commodity mean reversion kappa",
            ));
        }
        let corr2 = vec![vec![T::one(), rho_ir_com], vec![rho_ir_com, T::one()]];
        validate_correlation_matrix(&corr2, 2)?;
        if quotes.is_empty() {
            return Err(CrossAssetError::InvalidKnotTimes(
                "commodity vol bootstrap requires at least one quote",
            ));
        }
        for (k, q) in quotes.iter().enumerate() {
            if !q.expiry.is_finite() || q.expiry <= 0.0 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "commodity option quote expiry must be finite and > 0",
                ));
            }
            if k > 0 && q.expiry <= quotes[k - 1].expiry {
                return Err(CrossAssetError::InvalidKnotTimes(
                    "commodity option quote expiries must be strictly increasing",
                ));
            }
            if !q.delivery.is_finite() || q.delivery < q.expiry {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "commodity option quote delivery must be finite and >= expiry",
                ));
            }
            if !q.forward.all_lanes_finite() || q.forward.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput(
                    "commodity option forward must be finite and > 0",
                ));
            }
            if let Some(strike) = q.strike
                && (!strike.all_lanes_finite() || strike.val() <= 0.0)
            {
                return Err(CrossAssetError::NonFiniteInput(
                    "commodity option strike must be finite and > 0",
                ));
            }
            match q.quote {
                ComOptionQuoteKind::BlackVol(v) => {
                    if !v.all_lanes_finite() || v.val() <= 0.0 {
                        return Err(CrossAssetError::NegativeVolatility(
                            "commodity Black vol quote must be finite and > 0",
                        ));
                    }
                }
                ComOptionQuoteKind::Price(p) => {
                    if !p.all_lanes_finite() || p.val() <= 0.0 {
                        return Err(CrossAssetError::NonFiniteInput(
                            "commodity option price quote must be finite and > 0",
                        ));
                    }
                }
            }
        }

        let com_knots: Vec<f64> = quotes[..quotes.len() - 1]
            .iter()
            .map(|q| q.expiry)
            .collect();
        let ir_knots = ir_com_ccy.knot_times();
        let rate = ir_rate_scale(ir_com_ccy).max(kappa.val().abs() * 2.0);
        let rho_active = rho_ir_com.val() != 0.0 || rho_ir_com.has_nonzero_derivative_lanes();
        let mut calibrated_vols: Vec<T> = Vec::with_capacity(quotes.len());

        for (k, q) in quotes.iter().enumerate() {
            let te = q.expiry;
            let tf = q.delivery;
            let t_prev = if k == 0 { 0.0 } else { quotes[k - 1].expiry };
            let dt = te - t_prev;
            let df = com_ccy_curve.discount_factor(te);
            if !df.all_lanes_finite() || df.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput(
                    "commodity option discount factor must be finite and > 0",
                ));
            }
            let strike = q.strike.unwrap_or(q.forward);

            let prior_vol = || {
                super::com_implied_and_engine::com_forward_vol(
                    kappa,
                    &com_knots,
                    &calibrated_vols,
                    0.,
                    t_prev,
                    tf,
                )
            };
            let timing =
                |te: f64, tf: f64| tf > te && rho_active && !ir_com_ccy.is_passive_zero_on(0., te);
            // Without a timing drift Black volatility fixes the integrated
            // variance directly, independently of strike or discounting.
            let (log_shift, decay) = super::com_implied_and_engine::com_slab(kappa, t_prev, te, tf);
            if !timing(te, tf)
                && let ComOptionQuoteKind::BlackVol(vol) = q.quote
            {
                let exposure = if k == 0 {
                    vol
                } else {
                    let old = quotes[k - 1];
                    let (prior, shift) = if !timing(t_prev, old.delivery)
                        && let ComOptionQuoteKind::BlackVol(prev) = old.quote
                    {
                        (prev, -kappa * (tf - old.delivery))
                    } else {
                        (prior_vol()?, T::zero())
                    };
                    black_strip(t_prev, te, prior, shift, vol, k)?
                };
                let sigma = super::apply_log_growth(exposure, -log_shift) / decay;
                calibrated_vols.push(super::cfin(sigma, "calibrated commodity volatility")?);
                continue;
            }

            let prior_width = prior_vol()? * t_prev.sqrt();
            let a_k = super::apply_log_growth(decay, log_shift) * dt.sqrt();
            if !a_k.all_lanes_finite() || a_k.val() <= 0. {
                return Err(CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "non-positive commodity strip width",
                });
            }

            // Branch 2: general Black76 undiscounted price solve (handles delivery > expiry
            // with IR-COM timing convexity and Price quotes) + exact 1D IFT lift.
            let (mu_prior, b_k) = if timing(te, tf) {
                let coeff = rho_ir_com * ir_com_ccy.h_increment(te, tf);
                let mut mu_acc = T::zero();
                for m in 0..k {
                    let a = if m == 0 { 0.0 } else { quotes[m - 1].expiry };
                    let b = quotes[m].expiry;
                    let int_m = integrate_clamped_1d(a, b, ir_knots, rate, |u| {
                        ir_com_ccy.alpha(u.time) * (-kappa * u.until(tf)).exp()
                    });
                    mu_acc += calibrated_vols[m] * int_m;
                }
                let int_k = integrate_clamped_1d(t_prev, te, ir_knots, rate, |u| {
                    ir_com_ccy.alpha(u.time) * (-kappa * u.until(tf)).exp()
                });
                (coeff * mu_acc, coeff * int_k)
            } else {
                (T::zero(), T::zero())
            };

            // The equation is homogeneous in commodity price. Measure
            // both sides in the same fixed units before testing a residual.
            let scale = q.forward.val().max(f64::MIN_POSITIVE);
            let forward = q.forward / scale;
            let strike = strike / scale;
            let target_undisc = match q.quote {
                ComOptionQuoteKind::BlackVol(v_mkt) => {
                    black76_undiscounted(forward, strike, v_mkt, T::from_f64(te), q.is_call)
                }
                ComOptionQuoteKind::Price(pv) => {
                    ql_math::scaled_math::mul_ratio(pv, T::from_f64(scale.recip()), df)
                }
            };

            let (f0, k0, wp0, a0, mu0, b0, tgt0) = (
                forward.val(),
                strike.val(),
                prior_width.val().max(0.0),
                a_k.val(),
                mu_prior.val(),
                b_k.val(),
                target_undisc.val(),
            );
            let primal = |s| com_step_price_and_slope(s, f0, k0, q.is_call, wp0, a0, mu0, b0);
            let primal_res = |s: f64| primal(s).0 - tgt0;

            let vol_scale = te.sqrt() / a0;
            let arb_tol = 1e-14 * tgt0.abs();
            let omega = if q.is_call { 1.0_f64 } else { -1.0_f64 };
            let log_mny = ql_math::scaled_math::log_ratio(f0, k0) + mu0;
            let has_initial_dip = omega * b0 < 0.0 && (wp0 > 0.0 || omega * log_mny > 0.0);

            let (s_floor, s_max_opt) = if !has_initial_dip {
                let res0 = primal_res(0.0);
                if !res0.is_finite() {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: k,
                        reason: "failed to bracket commodity volatility in bootstrap",
                    });
                }
                if res0 > arb_tol {
                    return Err(CrossAssetError::CalendarArbitrage {
                        step: k,
                        expiry: te,
                    });
                }
                if res0.abs() <= arb_tol {
                    calibrated_vols.push(T::zero());
                    continue;
                }
                com_step_positive_vega_bounds(f0, k0, q.is_call, wp0, a0, mu0, b0)
                    .unwrap_or((0.0, None))
            } else {
                let Some((s_min, s_max_opt)) =
                    com_step_positive_vega_bounds(f0, k0, q.is_call, wp0, a0, mu0, b0)
                else {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: k,
                        reason: "failed to bracket commodity volatility in bootstrap",
                    });
                };
                let res_min = primal_res(s_min);
                if !res_min.is_finite() {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: k,
                        reason: "failed to bracket commodity volatility in bootstrap",
                    });
                }
                if res_min > arb_tol {
                    return Err(CrossAssetError::CalendarArbitrage {
                        step: k,
                        expiry: te,
                    });
                }
                if res_min.abs() <= arb_tol {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: k,
                        reason: "degenerate commodity option vega at calibrated root",
                    });
                }
                (s_min, s_max_opt)
            };

            let base_guess = match q.quote {
                ComOptionQuoteKind::BlackVol(v) => v.val().clamp(0.05, 100.0) * vol_scale,
                ComOptionQuoteKind::Price(_) => 0.25 * vol_scale,
            };
            let raw_max_hi = match q.quote {
                ComOptionQuoteKind::BlackVol(v) => v.val().max(1.0) * 100.0,
                ComOptionQuoteKind::Price(_) => 100.0,
            } * vol_scale;
            let mut max_hi = if b0 > 0.0 {
                raw_max_hi.min((650.0 - mu0).max(1.0) / b0)
            } else {
                raw_max_hi
            };
            if let Some(s_max) = s_max_opt {
                max_hi = max_hi.min(s_max);
            }
            if !(max_hi.is_finite() && max_hi > s_floor) {
                return Err(CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "failed to bracket commodity volatility in bootstrap",
                });
            }

            let mut guess = base_guess.max(s_floor * 1.25 + 1e-6 * vol_scale);
            if guess >= max_hi {
                guess = 0.5 * (s_floor + max_hi);
            }
            let guess_val = primal_res(guess);
            let (lo, hi) = if guess_val.is_finite() && guess_val >= 0.0 {
                (s_floor, guess)
            } else {
                let mut cur_lo = if guess_val.is_finite() {
                    guess
                } else {
                    s_floor
                };
                let mut prev_val = if guess_val.is_finite() {
                    guess_val
                } else {
                    primal_res(s_floor)
                };
                let mut cur_hi = cur_lo;
                let mut bracketed = false;
                while cur_lo < max_hi {
                    let next_hi = if cur_lo > 0.0 {
                        (cur_lo * 1.5).max(cur_lo + 1e-6 * vol_scale)
                    } else {
                        1e-6 * vol_scale
                    }
                    .min(max_hi);
                    if next_hi <= cur_lo {
                        break;
                    }
                    cur_hi = next_hi;
                    let v = primal_res(cur_hi);
                    if !v.is_finite() {
                        break;
                    }
                    if v >= 0.0 {
                        bracketed = true;
                        break;
                    }
                    if q.is_call && b0 < 0.0 && v < prev_val && primal(cur_hi).1 <= 0.0 {
                        break;
                    }
                    if cur_hi >= max_hi {
                        break;
                    }
                    cur_lo = cur_hi;
                    prev_val = v;
                }
                if !bracketed {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: k,
                        reason: "failed to bracket commodity volatility in bootstrap",
                    });
                }
                (cur_lo, cur_hi)
            };

            let s_tol = f64::MIN_POSITIVE;
            let vega_tol = 1e-15 * f0 / vol_scale;
            let mut s_root = brent_solve(primal_res, lo, hi, s_tol, 200).map_err(|_| {
                CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "commodity volatility root solve failed",
                }
            })?;
            // Up to 2 damped primal Newton polish iterations to drive |res(s_root)| ~ 1e-16.
            for _ in 0..2 {
                if s_root <= s_floor {
                    break;
                }
                let (p_val, fx_val) = primal(s_root);
                let r_val = p_val - tgt0;
                if !fx_val.is_finite() || fx_val <= vega_tol {
                    break;
                }
                let step_s = r_val / fx_val;
                let cand = s_root - step_s;
                if cand > s_floor
                    && s_max_opt.is_none_or(|s_max| cand < s_max)
                    && primal_res(cand).abs() < r_val.abs()
                {
                    s_root = cand;
                } else {
                    break;
                }
            }

            if s_root <= s_floor || !s_root.is_finite() {
                return Err(CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: if s_floor > 0.0 {
                        "degenerate commodity option vega at calibrated root"
                    } else {
                        "non-positive commodity volatility root"
                    },
                });
            }

            let slope = primal(s_root).1;
            if !slope.is_finite() || slope <= vega_tol {
                return Err(CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "degenerate commodity option vega at calibrated root",
                });
            }
            let s_k = try_ift_lift_1d_iterated(s_root, slope, |s| {
                com_step_price_and_slope(
                    s,
                    forward,
                    strike,
                    q.is_call,
                    prior_width,
                    a_k,
                    mu_prior,
                    b_k,
                )
                .0 - target_undisc
            })
            .map_err(|_| CrossAssetError::CalibrationFailed {
                step: k,
                reason: "IFT lift failed in commodity volatility bootstrap",
            })?;

            if !s_k.all_lanes_finite() || s_k.val() < 0.0 {
                return Err(CrossAssetError::NonFiniteInput(
                    "non-finite or negative calibrated commodity volatility",
                ));
            }
            calibrated_vols.push(s_k);
        }

        ComSchwartzComponent::piecewise(currency_idx, kappa, com_knots, calibrated_vols)
    })
}

/// Convenience wrapper updating `cam.com[com_idx]` in place using [`calibrate_cam_com_vols`].
pub fn calibrate_cam_com_vols_in_place<T: Real>(
    cam: &mut CrossAssetModel<T>,
    com_idx: usize,
    com_ccy_curve: &impl YieldTermStructure<T>,
    quotes: &[ComOptionQuote<T>],
) -> Result<(), CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        cam.validate()?;
        if com_idx >= cam.com.len() {
            return Err(CrossAssetError::InvalidComponentIndex {
                index: com_idx,
                count: cam.com.len(),
            });
        }
        let ccy = cam.com[com_idx].currency_idx();
        let rho_ir_com = cam.corr[cam.ir_factor_idx(ccy)][cam.com_factor_idx(com_idx)];
        let calibrated = calibrate_cam_com_vols(
            ccy,
            cam.com[com_idx].kappa(),
            com_ccy_curve,
            &cam.ir[ccy],
            rho_ir_com,
            quotes,
        )?;
        cam.com[com_idx] = calibrated;
        Ok(())
    })
}
