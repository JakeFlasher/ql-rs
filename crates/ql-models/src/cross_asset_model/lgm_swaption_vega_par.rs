//! Interest-Rate LGM1F Swaption Vega-Par Surface Conversion (`LgmSwaptionVegaParConverter`).
//!
//! Computes exact analytical/AD lower-triangular Jamshidian swaption implied-volatility Jacobians
//! $J_{mn} = \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}}(T_m) / \partial \alpha_n$
//! and their exact forward-substituted inverse
//! $J^{-1} = \partial \alpha / \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}}$
//! for piecewise step volatilities $\alpha(t_k)$ under [`IrLgm1fParametrization`],
//! converting between model step-volatility sensitivities $v_\alpha$ and par market swaption
//! implied-volatility vegas $v_{\mathrm{par}} = J^{-\top} v_\alpha$.

use super::calibration::LgmSwaptionQuote;
use super::lgm1f::{IrLgm1fParametrization, price_swaption_with_sqrt_zeta};
use super::{CrossAssetError, CrossAssetModel};
use nalgebra::DMatrix;
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
use ql_math::ou_moments::decay_ratio;
use ql_vol::{implied_black_vol, implied_normal_vol};

/// Implied volatility convention for [`LgmSwaptionVegaParConverter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwaptionImpliedVolKind {
    /// Bachelier (normal) swaption implied volatility $\sigma_N$.
    Normal,
    /// Black76 (lognormal) swaption implied volatility $\sigma_B$.
    Black,
}

/// European swaption pillar specification for [`LgmSwaptionVegaParConverter`].
#[derive(Clone, Debug, PartialEq)]
pub struct LgmSwaptionPillar<T: Real = f64> {
    pub expiry: f64,
    pub swap_start: f64,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    /// Optional fixed swap rate; `None` denotes the ATM par swap rate.
    pub strike: Option<T>,
    pub is_payer: bool,
}

impl<T: Real> LgmSwaptionPillar<T> {
    /// ATM payer European swaption starting at `expiry`.
    pub fn atm(expiry: f64, payment_times: Vec<f64>, accruals: Vec<f64>) -> Self {
        Self {
            expiry,
            swap_start: expiry,
            payment_times,
            accruals,
            strike: None,
            is_payer: true,
        }
    }

    /// Builds an ATM co-terminal payer swaption strip sharing `final_maturity` across `expiries`
    /// with regular fixed-leg accrual spacing `step`.
    pub fn coterminal_atm_strip(expiries: &[f64], final_maturity: f64, step: f64) -> Vec<Self> {
        expiries
            .iter()
            .map(|&expiry| {
                let mut payment_times = Vec::new();
                let mut accruals = Vec::new();
                let mut prev = expiry;
                if step > 0.0 && final_maturity > expiry {
                    let mut next = expiry + step;
                    while next < final_maturity - 1e-12 {
                        payment_times.push(next);
                        accruals.push(next - prev);
                        prev = next;
                        next += step;
                    }
                    payment_times.push(final_maturity);
                    accruals.push(final_maturity - prev);
                }
                Self::atm(expiry, payment_times, accruals)
            })
            .collect()
    }

    /// Extracts the swaption schedule and strike from a [`LgmSwaptionQuote`].
    pub fn from_quote(quote: &LgmSwaptionQuote<T>) -> Self {
        Self {
            expiry: quote.expiry,
            swap_start: quote.swap_start,
            payment_times: quote.payment_times.clone(),
            accruals: quote.accruals.clone(),
            strike: quote.strike,
            is_payer: quote.is_payer,
        }
    }
}

/// Computes the exact integral $\int_{t_0}^{t_1} \alpha(u)\,du$ over `ir`'s piecewise segments
/// (reducing to $\alpha_n (t_1 - t_0)$ for piecewise-constant LGM $\alpha$).
fn integrate_lgm_alpha<T: Real>(ir: &IrLgm1fParametrization<T>, t0: f64, t1: f64) -> T {
    if t1 <= t0 {
        return T::zero();
    }
    let mut acc = T::zero();
    for seg in &ir.segments {
        let a = t0.max(seg.start);
        let b = t1.min(seg.end);
        if b > a {
            let dt = b - a;
            let shift = a - seg.start;
            let alpha_a = if shift == 0.0
                || (seg.alpha_rate.val() == 0.0 && !seg.alpha_rate.has_nonzero_derivative_lanes())
            {
                seg.alpha_start
            } else {
                seg.alpha_start * (seg.alpha_rate * shift).exp()
            };
            let integral =
                if seg.alpha_rate.val() == 0.0 && !seg.alpha_rate.has_nonzero_derivative_lanes() {
                    alpha_a * dt
                } else {
                    alpha_a * decay_ratio(-seg.alpha_rate * dt) * dt
                };
            acc += integral;
        }
    }
    acc
}

/// Exact Jamshidian envelope-theorem vega $\partial P / \partial \nu$ at $\nu = \sqrt{\zeta(T_m)}$,
/// with full `<T: Real>` IFT root lifting for `f64`, `Dual`, `Dual2`, and `TapeVar`.
fn jamshidian_swaption_vega_dnu<T: Real>(
    pvs: &[T],
    b_factors: &[T],
    start_discount: T,
    nu: T,
) -> Result<T, CrossAssetError> {
    let vols: Vec<T> = b_factors.iter().map(|&b| b * nu).collect();
    let diff = pvs.iter().fold(-start_discount, |acc, &pv| acc + pv);
    let scale = |z: f64| -> f64 {
        pvs.iter()
            .zip(vols.iter())
            .filter(|(pv, _)| pv.val() != 0.0)
            .map(|(_, vol)| {
                let v = vol.val();
                -v * (z + 0.5 * v)
            })
            .fold(0.0_f64, f64::max)
    };
    let f_z_primal = |z: f64| -> f64 {
        let sc = scale(z);
        if sc < 0.25 {
            pvs.iter()
                .zip(vols.iter())
                .fold(diff.val(), |acc, (pv, vol)| {
                    let v = vol.val();
                    pv.val().mul_add((-v * (z + 0.5 * v)).exp_m1(), acc)
                })
                * (-sc).exp()
        } else {
            let mut sum = -start_discount.val() * (-sc).exp();
            for (pv, vol) in pvs.iter().zip(vols.iter()) {
                let p = pv.val();
                if p != 0.0 {
                    let v = vol.val();
                    sum += p * (-v * (z + 0.5 * v) - sc).exp();
                }
            }
            sum
        }
    };

    let v_max = vols.iter().map(|v| v.val().abs()).fold(0.0_f64, f64::max);
    let bound = (56.0 + 2.0 * v_max).max(128.0);
    let f0 = f_z_primal(0.0);
    let z_star_0 = if f0 == 0.0 {
        0.0
    } else {
        let sign = f0.signum();
        let mut prev = 0.0_f64;
        let mut edge = 1.0_f64.min(bound);
        while f_z_primal(edge * sign) * sign > 0.0 && edge < bound {
            prev = edge;
            edge = (edge * 2.0).min(bound);
        }
        let a = (prev * sign).min(edge * sign);
        let b = (prev * sign).max(edge * sign);
        brent_solve(f_z_primal, a, b, 1e-14, 200)?
    };

    let sc0 = scale(z_star_0);
    let z0_t = T::from_f64(z_star_0);
    let mut fz_slope = T::zero();
    let mut fz_curv = 0.0_f64;
    for (pv, vol) in pvs.iter().zip(vols.iter()) {
        let w = *pv * (-*vol * (z0_t + *vol * 0.5) - sc0).exp();
        fz_slope -= w * *vol;
        fz_curv += w.val() * vol.val() * vol.val();
    }
    let residual = |z: T| {
        if sc0 < 0.25 {
            pvs.iter().zip(vols.iter()).fold(diff, |acc, (&pv, &vol)| {
                pv.mul_add((-vol * (z + vol * 0.5)).exp_m1(), acc)
            }) * (-sc0).exp()
        } else {
            pvs.iter()
                .zip(vols.iter())
                .fold(-start_discount * (-sc0).exp(), |acc, (&pv, &vol)| {
                    acc + pv * (-vol * (z + vol * 0.5) - sc0).exp()
                })
        }
    };
    let z_star = try_ift_lift_1d(z_star_0, residual, fz_slope, fz_curv).map_err(|_| {
        CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "singular Jamshidian critical-state Jacobian in swaption vega-par converter",
        }
    })?;

    let mut d_price_d_nu = T::zero();
    for ((pv, b), vol) in pvs.iter().zip(b_factors.iter()).zip(vols.iter()) {
        d_price_d_nu += *pv * *b * (z_star + *vol).norm_pdf();
    }
    Ok(d_price_d_nu)
}

/// Interest-Rate LGM1F swaption vega-par converter (`QuantExt::LgmSwaptionVegaParConverter`).
///
/// For strictly increasing swaption expiries $0 < T_0 < \dots < T_{n-1}$ with volatility buckets
/// $[0, T_0], [T_0, T_1], \dots, [T_{n-2}, T_{n-1}]$:
/// - `base_prices[m]` is the exact Jamshidian LGM1F European swaption present value.
/// - `base_implied_vols[m]` is the corresponding Normal (Bachelier) or Black76 implied volatility.
/// - `dpardzero[m][k]` is the exact analytical lower-triangular Jacobian
///   $$J_{mk} = \frac{\partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}}(T_m)}{\partial \alpha_k}
///   = \frac{\partial P_m / \partial \nu_m}{\mathcal{V}_m^{\mathrm{mkt}} \, \nu_m} \int_{T_{k-1}}^{T_k} \alpha(u)\,du$$
///   for $k \le m$ (and $0$ for $k > m$, with $T_{-1} = 0$).
/// - `dzerodpar` is the exact lower-triangular forward-substituted inverse $J^{-1}$.
#[derive(Clone, Debug, PartialEq)]
pub struct LgmSwaptionVegaParConverter<T: Real = f64> {
    pub option_times: Vec<f64>,
    pub vol_kind: SwaptionImpliedVolKind,
    pub base_prices: Vec<T>,
    pub base_implied_vols: Vec<T>,
    /// Row-major $n \times n$ lower-triangular Jacobian $J = \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}} / \partial \alpha$.
    pub dpardzero: Vec<Vec<T>>,
    /// Row-major $n \times n$ lower-triangular inverse $J^{-1} = \partial \alpha / \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}}$.
    pub dzerodpar: Vec<Vec<T>>,
}

impl<T: Real> LgmSwaptionVegaParConverter<T> {
    /// Builds the exact analytical/AD lower-triangular swaption vega-par Jacobian $J$ and its
    /// forward-substituted inverse $J^{-1}$ for `ir`, `curve`, and strictly increasing `pillars`.
    pub fn try_new(
        ir: &IrLgm1fParametrization<T>,
        curve: &impl YieldTermStructure<T>,
        pillars: &[LgmSwaptionPillar<T>],
        vol_kind: SwaptionImpliedVolKind,
    ) -> Result<Self, CrossAssetError> {
        TapeScope::rollback_on_err(|| {
            if pillars.is_empty() {
                return Err(CrossAssetError::InvalidKnotTimes(
                    "LgmSwaptionVegaParConverter requires at least one swaption pillar",
                ));
            }
            for (m, p) in pillars.iter().enumerate() {
                if !p.expiry.is_finite() || p.expiry <= 0.0 {
                    return Err(CrossAssetError::InvalidTimeWindow(
                        "swaption pillar expiry must be finite and strictly positive",
                    ));
                }
                if m > 0 && p.expiry <= pillars[m - 1].expiry {
                    return Err(CrossAssetError::InvalidKnotTimes(
                        "swaption pillar expiries must be strictly increasing",
                    ));
                }
                if !p.swap_start.is_finite()
                    || p.swap_start < p.expiry
                    || p.payment_times.is_empty()
                    || p.payment_times.len() != p.accruals.len()
                    || p.payment_times
                        .iter()
                        .any(|&t| !t.is_finite() || t <= p.swap_start)
                    || p.payment_times.windows(2).any(|w| w[1] <= w[0])
                    || p.accruals.iter().any(|&tau| !tau.is_finite() || tau <= 0.0)
                {
                    return Err(CrossAssetError::InvalidTimeWindow(
                        "invalid swaption schedule in LgmSwaptionVegaParConverter",
                    ));
                }
            }

            let n = pillars.len();
            let option_times: Vec<f64> = pillars.iter().map(|p| p.expiry).collect();
            let bucket_alpha_ints: Vec<T> = (0..n)
                .map(|k| {
                    let t_start = if k == 0 { 0.0 } else { option_times[k - 1] };
                    integrate_lgm_alpha(ir, t_start, option_times[k])
                })
                .collect();
            if bucket_alpha_ints.iter().any(|a| !a.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput(
                    "non-finite LGM alpha bucket integral",
                ));
            }

            let mut base_prices = Vec::with_capacity(n);
            let mut base_implied_vols = Vec::with_capacity(n);
            let mut dpardzero = vec![vec![T::zero(); n]; n];

            for (m, p) in pillars.iter().enumerate() {
                let n_cf = p.payment_times.len();
                let p_start = curve.discount_factor(p.swap_start);
                let p_end = curve.discount_factor(p.payment_times[n_cf - 1]);
                if !p_start.all_lanes_finite() || p_start.val() <= 0.0 {
                    return Err(CrossAssetError::NonFiniteInput(
                        "swaption start discount factor",
                    ));
                }

                let mut annuity = T::zero();
                let mut disc_vec = Vec::with_capacity(n_cf);
                for i in 0..n_cf {
                    let df = curve.discount_factor(p.payment_times[i]);
                    if !df.all_lanes_finite() || df.val() <= 0.0 {
                        return Err(CrossAssetError::NonFiniteInput("swaption discount factor"));
                    }
                    annuity += df * p.accruals[i];
                    disc_vec.push(df);
                }
                if !annuity.all_lanes_finite() || annuity.val() <= 0.0 {
                    return Err(CrossAssetError::NonFiniteInput("swaption annuity"));
                }

                let par_rate = (p_start - p_end) / annuity;
                let fixed_rate = p.strike.unwrap_or(par_rate);
                if !par_rate.all_lanes_finite() || !fixed_rate.all_lanes_finite() {
                    return Err(CrossAssetError::NonFiniteInput("swaption swap rate"));
                }

                let nu = ir.sqrt_zeta(p.expiry);
                if !nu.all_lanes_finite() || nu.val() <= 0.0 {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "zero or non-positive LGM sqrt_zeta in swaption vega-par converter",
                    });
                }

                let price = price_swaption_with_sqrt_zeta(
                    ir,
                    curve,
                    p.swap_start,
                    &p.payment_times,
                    &p.accruals,
                    fixed_rate,
                    p.is_payer,
                    nu,
                )?;
                if !price.all_lanes_finite() || price.val() <= 0.0 {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "non-positive or non-finite Jamshidian swaption price",
                    });
                }

                let undisc = price / annuity;
                let t_exp = T::from_f64(p.expiry);
                let sqrt_t = p.expiry.sqrt();
                let (imp_vol, mkt_vega) = match vol_kind {
                    SwaptionImpliedVolKind::Normal => {
                        let iv = implied_normal_vol(
                            par_rate, fixed_rate, t_exp, undisc, p.is_payer,
                        )
                        .map_err(|_| {
                            CrossAssetError::CalibrationFailed {
                                step: m,
                                reason: "failed to invert Bachelier swaption implied volatility",
                            }
                        })?;
                        if !iv.all_lanes_finite() || iv.val() <= 0.0 {
                            return Err(CrossAssetError::CalibrationFailed {
                                step: m,
                                reason: "non-positive Bachelier swaption implied volatility",
                            });
                        }
                        let d = (par_rate - fixed_rate) / (iv * sqrt_t);
                        let vega = annuity * sqrt_t * d.norm_pdf();
                        (iv, vega)
                    }
                    SwaptionImpliedVolKind::Black => {
                        if par_rate.val() <= 0.0 || fixed_rate.val() <= 0.0 {
                            return Err(CrossAssetError::CalibrationFailed {
                                step: m,
                                reason: "Black76 swaption implied vol requires positive par rate and strike",
                            });
                        }
                        let iv = implied_black_vol(par_rate, fixed_rate, t_exp, undisc, p.is_payer)
                            .map_err(|_| CrossAssetError::CalibrationFailed {
                                step: m,
                                reason: "failed to invert Black76 swaption implied volatility",
                            })?;
                        if !iv.all_lanes_finite() || iv.val() <= 0.0 {
                            return Err(CrossAssetError::CalibrationFailed {
                                step: m,
                                reason: "non-positive Black76 swaption implied volatility",
                            });
                        }
                        let std = iv * sqrt_t;
                        let d1 = ((par_rate / fixed_rate).ln() + iv * iv * (0.5 * p.expiry)) / std;
                        let vega = annuity * par_rate * sqrt_t * d1.norm_pdf();
                        (iv, vega)
                    }
                };
                if !mkt_vega.all_lanes_finite() || mkt_vega.val() <= 0.0 {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "non-positive market swaption vega",
                    });
                }

                let h_start = ir.h(p.swap_start);
                let mut pvs = Vec::with_capacity(n_cf);
                let mut b_factors = Vec::with_capacity(n_cf);
                for i in 0..n_cf {
                    let ci = if i + 1 == n_cf {
                        fixed_rate * p.accruals[i] + T::one()
                    } else {
                        fixed_rate * p.accruals[i]
                    };
                    pvs.push(ci * disc_vec[i]);
                    b_factors.push(ir.h(p.payment_times[i]) - h_start);
                }
                let lgm_vega = jamshidian_swaption_vega_dnu(&pvs, &b_factors, p_start, nu)?;
                if !lgm_vega.all_lanes_finite() || lgm_vega.val() <= 0.0 {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "non-positive LGM Jamshidian vega",
                    });
                }

                let row_scale = lgm_vega / (mkt_vega * nu);
                if !row_scale.all_lanes_finite() {
                    return Err(CrossAssetError::NonFiniteInput(
                        "non-finite swaption vega-par row scale",
                    ));
                }
                let mut row_max = 0.0_f64;
                for k in 0..=m {
                    let entry = row_scale * bucket_alpha_ints[k];
                    if !entry.all_lanes_finite() {
                        return Err(CrossAssetError::NonFiniteInput(
                            "non-finite swaption vega-par Jacobian entry",
                        ));
                    }
                    row_max = row_max.max(entry.val().abs());
                    dpardzero[m][k] = entry;
                }
                if dpardzero[m][m].val().abs() <= 1e-14 * row_max.max(1.0) {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "singular lower-triangular swaption vega-par Jacobian",
                    });
                }

                base_prices.push(price);
                base_implied_vols.push(imp_vol);
            }

            // Exact lower-triangular inversion by forward substitution: L * M = I.
            let mut dzerodpar = vec![vec![T::zero(); n]; n];
            for j in 0..n {
                let diag_inv = T::one() / dpardzero[j][j];
                if !diag_inv.all_lanes_finite() {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: j,
                        reason: "non-finite inverse diagonal in swaption vega-par Jacobian",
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
                            reason: "non-finite inverse entry in swaption vega-par Jacobian",
                        });
                    }
                    dzerodpar[i][j] = inv_ij;
                }
            }

            Ok(Self {
                option_times,
                vol_kind,
                base_prices,
                base_implied_vols,
                dpardzero,
                dzerodpar,
            })
        })
    }

    /// Convenience constructor extracting `cam.ir[ccy_idx]` from a [`CrossAssetModel`].
    pub fn from_cam(
        cam: &CrossAssetModel<T>,
        ccy_idx: usize,
        curve: &impl YieldTermStructure<T>,
        pillars: &[LgmSwaptionPillar<T>],
        vol_kind: SwaptionImpliedVolKind,
    ) -> Result<Self, CrossAssetError> {
        TapeScope::rollback_on_err(|| {
            cam.validate()?;
            if ccy_idx >= cam.ir.len() {
                return Err(CrossAssetError::InvalidCurrencyIndex {
                    index: ccy_idx,
                    count: cam.ir.len(),
                });
            }
            Self::try_new(&cam.ir[ccy_idx], curve, pillars, vol_kind)
        })
    }

    /// Swaption expiry pillar times $0 < T_0 < \dots < T_{n-1}$.
    #[inline]
    pub fn option_times(&self) -> &[f64] {
        &self.option_times
    }

    /// Implied volatility convention (`Normal` or `Black`).
    #[inline]
    pub fn vol_kind(&self) -> SwaptionImpliedVolKind {
        self.vol_kind
    }

    /// Base Jamshidian LGM1F European swaption present values.
    #[inline]
    pub fn base_prices(&self) -> &[T] {
        &self.base_prices
    }

    /// Base market swaption implied volatilities $\sigma_{\mathrm{swpn}}^{\mathrm{imp}}(T_m)$.
    #[inline]
    pub fn base_implied_vols(&self) -> &[T] {
        &self.base_implied_vols
    }

    /// Lower-triangular Jacobian $J = \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}} / \partial \alpha$.
    #[inline]
    pub fn dpardzero(&self) -> &[Vec<T>] {
        &self.dpardzero
    }

    /// Exact lower-triangular inverse $J^{-1} = \partial \alpha / \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}}$.
    #[inline]
    pub fn dzerodpar(&self) -> &[Vec<T>] {
        &self.dzerodpar
    }

    /// Primal `nalgebra::DMatrix<f64>` view of `dpardzero`.
    pub fn dpardzero_f64(&self) -> DMatrix<f64> {
        let n = self.option_times.len();
        DMatrix::from_fn(n, n, |i, j| self.dpardzero[i][j].val())
    }

    /// Primal `nalgebra::DMatrix<f64>` view of `dzerodpar`.
    pub fn dzerodpar_f64(&self) -> DMatrix<f64> {
        let n = self.option_times.len();
        DMatrix::from_fn(n, n, |i, j| self.dzerodpar[i][j].val())
    }

    /// Converts model step-volatility sensitivities $v_\alpha = \nabla_\alpha V$
    /// into par market swaption implied-volatility vegas $v_{\mathrm{par}} = J^{-\top} v_\alpha$.
    pub fn convert_model_alpha_sensi_to_par_vega(
        &self,
        model_alpha_sensi: &[T],
    ) -> Result<Vec<T>, CrossAssetError> {
        TapeScope::rollback_on_err(|| {
            let n = self.option_times.len();
            if model_alpha_sensi.len() != n {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "model_alpha_sensi length must equal option_times.len()",
                ));
            }
            if model_alpha_sensi.iter().any(|v| !v.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput("model_alpha_sensi"));
            }
            let mut par_vega = vec![T::zero(); n];
            for (j, out) in par_vega.iter_mut().enumerate() {
                let mut acc = T::zero();
                for (k, &sens) in model_alpha_sensi.iter().enumerate().skip(j) {
                    acc += self.dzerodpar[k][j] * sens;
                }
                if !acc.all_lanes_finite() {
                    return Err(CrossAssetError::NonFiniteInput("par_vega output"));
                }
                *out = acc;
            }
            Ok(par_vega)
        })
    }

    /// Converts par market swaption implied-volatility vegas $v_{\mathrm{par}} = \nabla_{\sigma_{\mathrm{par}}} V$
    /// into model step-volatility sensitivities $v_\alpha = J^\top v_{\mathrm{par}}$.
    pub fn convert_par_vega_to_model_alpha_sensi(
        &self,
        par_vega: &[T],
    ) -> Result<Vec<T>, CrossAssetError> {
        TapeScope::rollback_on_err(|| {
            let n = self.option_times.len();
            if par_vega.len() != n {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "par_vega length must equal option_times.len()",
                ));
            }
            if par_vega.iter().any(|v| !v.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput("par_vega"));
            }
            let mut alpha_sensi = vec![T::zero(); n];
            for (k, out) in alpha_sensi.iter_mut().enumerate() {
                let mut acc = T::zero();
                for (i, &vega) in par_vega.iter().enumerate().skip(k) {
                    acc += self.dpardzero[i][k] * vega;
                }
                if !acc.all_lanes_finite() {
                    return Err(CrossAssetError::NonFiniteInput("model_alpha_sensi output"));
                }
                *out = acc;
            }
            Ok(alpha_sensi)
        })
    }
}
