//! Closed-form Coupled Cross-Currency LGM FX Option Engine (`AnalyticCcLgmFxOptionEngine`)
//! and sequential `LGM1F` swaption & `FX` volatility strip calibration with exact `<T: Real>` AD.

use super::fx_eq_com::FxBsComponent;
use super::lgm1f::{IrLgm1fParametrization, merge_sorted_knots, price_swaption_with_sqrt_zeta};
use super::{
    CrossAssetError, CrossAssetModel, integrate_piecewise_1d, validate_correlation_matrix,
};
use ql_ad::{Dual2, Real, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
use ql_vol::{bachelier_price, black76_price, black76_undiscounted};

fn collect_cc_lgm_fx_knots<T: Real>(
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
    fx_knots: &[f64],
) -> Vec<f64> {
    let ir_merged = merge_sorted_knots(ir_dom.knot_times(), ir_for.knot_times());
    merge_sorted_knots(&ir_merged, fx_knots)
}

fn max_pair_rate_scale<T: Real>(
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
) -> f64 {
    let mut rate = 1.0_f64;
    for seg in ir_dom.segments.iter().chain(ir_for.segments.iter()) {
        rate = rate
            .max(seg.kappa.val().abs() * 2.0)
            .max(seg.alpha_rate.val().abs() * 2.0);
    }
    rate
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
            let corr3 = vec![
                vec![T::one(), rho_dom_for, rho_dom_fx],
                vec![rho_dom_for, T::one(), rho_for_fx],
                vec![rho_dom_fx, rho_for_fx, T::one()],
            ];
            validate_correlation_matrix(&corr3, 3)?;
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
            if (expiry - t0).abs() <= 1e-15 {
                return Ok(T::zero());
            }
            let knots = collect_cc_lgm_fx_knots(self.ir_dom, self.ir_for, self.fx.knot_times());
            let rate = max_pair_rate_scale(self.ir_dom, self.ir_for);
            let h0_big_t = self.ir_dom.h(expiry);
            let hi_big_t = self.ir_for.h(expiry);

            let fx_var = self.fx.variance(expiry) - self.fx.variance(t0);
            let ir_and_cross = integrate_piecewise_1d(t0, expiry, &knots, rate, |u| {
                let g0 = (h0_big_t - self.ir_dom.h(u)) * self.ir_dom.alpha(u);
                let gi = (hi_big_t - self.ir_for.h(u)) * self.ir_for.alpha(u);
                let sx = self.fx.sigma(u);
                g0 * g0 + gi * gi - T::from_f64(2.0) * self.rho_dom_for * g0 * gi
                    + T::from_f64(2.0) * sx * (self.rho_dom_fx * g0 - self.rho_for_fx * gi)
            });

            let total_var = fx_var + ir_and_cross;
            if total_var.val() < 0.0 && total_var.val() > -1e-14 {
                return Ok(T::zero());
            }
            Ok(total_var)
        })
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
            let fx_fwd = self.fx.spot0() * for_df / dom_df;
            let vol = self.implied_volatility(expiry)?;
            Ok(black76_price(
                fx_fwd,
                strike,
                vol,
                T::from_f64(expiry),
                dom_df,
                is_call,
            ))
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

fn jamshidian_critical_root_and_vega<T: Real>(
    pvs: &[T],
    b_factors: &[T],
    start_discount: T,
    nu_root: f64,
) -> Result<(T, f64), CrossAssetError> {
    // 1. Lift critical Jamshidian state z*(nu_root) in T so f_nu carries exact mixed partials.
    let nu_t = T::from_f64(nu_root);
    let vols: Vec<T> = b_factors.iter().map(|&b| b * nu_t).collect();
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
    let mut fz_slope = T::zero();
    let mut fz_curv = 0.0;
    let z0_t = T::from_f64(z_star_0);
    let res_z = if sc0 < 0.25 {
        for (pv, vol) in pvs.iter().zip(vols.iter()) {
            let w = *pv * (-*vol * (z0_t + *vol * 0.5) - sc0).exp();
            fz_slope -= w * *vol;
            fz_curv += w.val() * vol.val() * vol.val();
        }
        pvs.iter().zip(vols.iter()).fold(diff, |acc, (&pv, &vol)| {
            pv.mul_add((-vol * (z0_t + vol * 0.5)).exp_m1(), acc)
        }) * (-sc0).exp()
    } else {
        let mut res = -start_discount * (-sc0).exp();
        for (pv, vol) in pvs.iter().zip(vols.iter()) {
            let w = *pv * (-*vol * (z0_t + *vol * 0.5) - sc0).exp();
            res += w;
            fz_slope -= w * *vol;
            fz_curv += w.val() * vol.val() * vol.val();
        }
        res
    };
    let z_star = try_ift_lift_1d(z_star_0, |_| res_z, fz_slope, fz_curv).map_err(|_| {
        CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "singular Jamshidian critical-state Jacobian",
        }
    })?;

    // Envelope theorem: dP/dnu = sum_j pv_j * b_j * phi(z*(nu) + b_j * nu) > 0 (identical for payer & receiver).
    let mut f_nu = T::zero();
    for ((pv, b), vol) in pvs.iter().zip(b_factors.iter()).zip(vols.iter()) {
        f_nu += *pv * *b * (z_star + *vol).norm_pdf();
    }

    // Exact scalar second derivative d^2 P / dnu^2 via Dual2<1> around nu_root.
    let nu_d2 = Dual2::<1>::variable(nu_root, 0);
    let dz_dnu = {
        let mut num = 0.0;
        let mut den = 0.0;
        for (pv, b) in pvs.iter().zip(b_factors.iter()) {
            let bv = b.val();
            let v = bv * nu_root;
            let w = pv.val() * (-v * (z_star_0 + 0.5 * v) - sc0).exp();
            num += w * bv * (z_star_0 + v);
            den += w * bv * nu_root;
        }
        -num / den
    };
    let z_d2 = Dual2 {
        val: z_star_0,
        d1: [dz_dnu],
        d2: [[0.0]],
    };
    let mut vega_d2 = Dual2::from_value(0.0);
    for (pv, b) in pvs.iter().zip(b_factors.iter()) {
        let pv_c = Dual2::from_value(pv.val());
        let b_c = Dual2::from_value(b.val());
        vega_d2 += pv_c * b_c * (z_d2 + b_c * nu_d2).norm_pdf();
    }
    let f_nunu = vega_d2.d1[0];

    Ok((f_nu, f_nunu))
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
        let h_model_f64 = IrLgm1fParametrization::from_lgm_grids(
            reversion_times,
            reversions.iter().map(|r| r.val()).collect(),
            &[],
            vec![1.0_f64],
        )?;

        let mut zeta_prev = T::zero();
        let mut t_prev = 0.0;
        let mut alphas = Vec::with_capacity(quotes.len());

        for (k, q) in quotes.iter().enumerate() {
            let n = q.payment_times.len();
            let p_start = curve.discount_factor(q.swap_start);
            let p_end = curve.discount_factor(q.payment_times[n - 1]);
            let mut annuity = T::zero();
            let mut disc_vec = Vec::with_capacity(n);
            for i in 0..n {
                let df = curve.discount_factor(q.payment_times[i]);
                if !df.all_lanes_finite() || df.val() <= 0.0 {
                    return Err(CrossAssetError::NonFiniteInput("swaption discount factor"));
                }
                annuity += df * q.accruals[i];
                disc_vec.push(df);
            }
            if !p_start.all_lanes_finite() || p_start.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput("swaption start discount"));
            }

            let par_rate = (p_start - p_end) / annuity;
            let fixed_rate = q.strike.unwrap_or(par_rate);
            if !fixed_rate.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("swaption strike"));
            }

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

            let h_start = h_model.h(q.swap_start);
            let mut pvs = Vec::with_capacity(n);
            let mut b_factors = Vec::with_capacity(n);
            let mut bond_pv_sum = T::zero();
            for i in 0..n {
                let ci = if i + 1 == n {
                    fixed_rate * q.accruals[i] + T::one()
                } else {
                    fixed_rate * q.accruals[i]
                };
                let pv_i = ci * disc_vec[i];
                bond_pv_sum += pv_i;
                pvs.push(pv_i);
                b_factors.push(h_model.h(q.payment_times[i]) - h_start);
            }

            let intrinsic0 = if q.is_payer {
                (p_start.val() - bond_pv_sum.val()).max(0.0)
            } else {
                (bond_pv_sum.val() - p_start.val()).max(0.0)
            };
            if target_pv.val() <= intrinsic0 {
                return Err(CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "target swaption PV is at or below intrinsic value",
                });
            }

            // Primal 1D bracket & Brent solve for nu = sqrt(zeta(expiry)):
            struct SampledCurve<'c> {
                swap_start: f64,
                p_start: f64,
                times: &'c [f64],
                dfs: Vec<f64>,
            }
            impl YieldTermStructure<f64> for SampledCurve<'_> {
                fn reference_date(&self) -> ql_time::Date {
                    ql_time::Date(0)
                }
                fn discount_factor(&self, t: f64) -> f64 {
                    if (t - self.swap_start).abs() <= 1e-14 {
                        return self.p_start;
                    }
                    let idx = self
                        .times
                        .iter()
                        .position(|&ti| (ti - t).abs() <= 1e-14)
                        .expect("sampled payment time");
                    self.dfs[idx]
                }
                fn zero_rate(&self, t: f64) -> f64 {
                    -self.discount_factor(t).ln() / t.max(1e-12)
                }
                fn instantaneous_forward(&self, _t: f64) -> f64 {
                    0.0
                }
            }
            let sampled_curve = SampledCurve {
                swap_start: q.swap_start,
                p_start: p_start.val(),
                times: &q.payment_times,
                dfs: disc_vec.iter().map(|d| d.val()).collect(),
            };

            let primal_price = |nu: f64| -> Result<f64, CrossAssetError> {
                price_swaption_with_sqrt_zeta(
                    &h_model_f64,
                    &sampled_curve,
                    q.swap_start,
                    &q.payment_times,
                    &q.accruals,
                    fixed_rate.val(),
                    q.is_payer,
                    nu,
                )
            };

            let target0 = target_pv.val();
            let mut hi = 0.02_f64;
            let mut bracketed = false;
            for _ in 0..30 {
                if primal_price(hi)? > target0 {
                    bracketed = true;
                    break;
                }
                hi *= 2.0;
            }
            if !bracketed {
                return Err(CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "failed to bracket swaption volatility in LGM1F bootstrap",
                });
            }
            let nu_root = brent_solve(
                |nu| primal_price(nu).unwrap_or(f64::NAN) - target0,
                0.0,
                hi,
                1e-14,
                200,
            )?;

            let res_at_root = price_swaption_with_sqrt_zeta(
                &h_model,
                curve,
                q.swap_start,
                &q.payment_times,
                &q.accruals,
                fixed_rate,
                q.is_payer,
                T::from_f64(nu_root),
            )? - target_pv;

            let (f_nu, f_nunu) =
                jamshidian_critical_root_and_vega(&pvs, &b_factors, p_start, nu_root)?;
            if f_nu.val() <= 0.0 {
                return Err(CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "non-positive Jamshidian vega at calibrated root",
                });
            }
            // Ensure non-degenerate scaling in IFT lift:
            let scale = f_nu.val();
            let f_nu = f_nu / scale;
            let nu_lifted = try_ift_lift_1d(nu_root, |_| res_at_root / scale, f_nu, f_nunu / scale)
                .map_err(|_| CrossAssetError::CalibrationFailed {
                    step: k,
                    reason: "IFT lift failed in LGM1F swaption bootstrap",
                })?;

            let zeta_next = nu_lifted * nu_lifted;
            let zeta_inc = zeta_next - zeta_prev;
            let dt = q.expiry - t_prev;
            if zeta_inc.val() < -1e-14 * zeta_next.val().max(1.0) {
                return Err(CrossAssetError::CalendarArbitrage {
                    step: k,
                    expiry: q.expiry,
                });
            }
            let alpha_k = if zeta_inc.val() <= 0.0 {
                T::zero()
            } else {
                (zeta_inc / dt).sqrt()
            };
            alphas.push(alpha_k);
            zeta_prev = zeta_next;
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
        let corr3 = vec![
            vec![T::one(), rho_dom_for, rho_dom_fx],
            vec![rho_dom_for, T::one(), rho_for_fx],
            vec![rho_dom_fx, rho_for_fx, T::one()],
        ];
        validate_correlation_matrix(&corr3, 3)?;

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
            let h0_tk = ir_dom.h(tk);
            let hi_tk = ir_for.h(tk);

            // 1. Variance accumulated on prior calibrated strips [0, T_{k-1}] evaluated with H(T_k):
            let mut v_prior = T::zero();
            for m in 0..k {
                let a = if m == 0 { 0.0 } else { quotes[m - 1].expiry };
                let b = quotes[m].expiry;
                let s_m = calibrated_vols[m];
                let strip_ir_cross = integrate_piecewise_1d(a, b, &ir_knots, rate, |u| {
                    let g0 = (h0_tk - ir_dom.h(u)) * ir_dom.alpha(u);
                    let gi = (hi_tk - ir_for.h(u)) * ir_for.alpha(u);
                    g0 * g0 + gi * gi - T::from_f64(2.0) * rho_dom_for * g0 * gi
                        + T::from_f64(2.0) * s_m * (rho_dom_fx * g0 - rho_for_fx * gi)
                });
                v_prior += s_m * s_m * (b - a) + strip_ir_cross;
            }

            // 2. Quadratic coefficients on [T_{k-1}, T_k]: dt * s^2 + 2 * b_coeff * s + c_coeff
            let b_coeff = integrate_piecewise_1d(t_prev, tk, &ir_knots, rate, |u| {
                let g0 = (h0_tk - ir_dom.h(u)) * ir_dom.alpha(u);
                let gi = (hi_tk - ir_for.h(u)) * ir_for.alpha(u);
                rho_dom_fx * g0 - rho_for_fx * gi
            });
            let c_coeff = integrate_piecewise_1d(t_prev, tk, &ir_knots, rate, |u| {
                let g0 = (h0_tk - ir_dom.h(u)) * ir_dom.alpha(u);
                let gi = (hi_tk - ir_for.h(u)) * ir_for.alpha(u);
                g0 * g0 + gi * gi - T::from_f64(2.0) * rho_dom_for * g0 * gi
            });

            let target_var = q.market_vol * q.market_vol * tk;
            let d_const = v_prior + c_coeff - target_var;
            let disc = b_coeff * b_coeff - d_const * dt;

            let arb_tol = 1e-14 * target_var.val().max(1.0);
            if disc.val() < -arb_tol {
                return Err(CrossAssetError::CalendarArbitrage {
                    step: k,
                    expiry: tk,
                });
            }
            let sqrt_disc = if disc.val() <= 0.0 {
                T::zero()
            } else {
                disc.sqrt()
            };

            let s_k = if b_coeff.val() > 0.0 {
                if d_const.val() > arb_tol {
                    return Err(CrossAssetError::CalendarArbitrage {
                        step: k,
                        expiry: tk,
                    });
                }
                if d_const.val() > 0.0 {
                    T::zero()
                } else {
                    (T::zero() - d_const) / (b_coeff + sqrt_disc)
                }
            } else {
                let root = (-b_coeff + sqrt_disc) / dt;
                if root.val() < -1e-14 {
                    return Err(CrossAssetError::CalendarArbitrage {
                        step: k,
                        expiry: tk,
                    });
                }
                if root.val() < 0.0 { T::zero() } else { root }
            };

            if !s_k.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput(
                    "non-finite calibrated FX volatility",
                ));
            }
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
