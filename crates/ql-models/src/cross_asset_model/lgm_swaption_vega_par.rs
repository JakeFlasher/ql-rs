//! Interest-Rate LGM1F Swaption Vega-Par Surface Conversion (`LgmSwaptionVegaParConverter`).
//!
//! Computes exact analytical/AD lower-triangular Jamshidian swaption implied-volatility Jacobians
//! $J_{mn} = \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}}(T_m) / \partial \alpha_n$
//! and their exact forward-substituted inverse
//! $J^{-1} = \partial \alpha / \partial \sigma_{\mathrm{swpn}}^{\mathrm{imp}}$
//! for piecewise step volatilities $\alpha(t_k)$ under [`IrLgm1fParametrization`],
//! converting between model step-volatility sensitivities $v_\alpha$ and par market swaption
//! implied-volatility vegas $v_{\mathrm{par}} = J^{-\top} v_\alpha$.

use super::calibration::{LgmSwaptionQuote, SwaptionInputs, inverse_vega_jacobian, vega_pullback};
use super::lgm1f::IrLgm1fParametrization;
use super::{CrossAssetError, CrossAssetModel};
use nalgebra::DMatrix;
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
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
    /// with regular fixed-leg accrual spacing `step`. Invalid or non-advancing
    /// time steps yield empty schedules for the converter to reject.
    pub fn coterminal_atm_strip(expiries: &[f64], final_maturity: f64, step: f64) -> Vec<Self> {
        expiries
            .iter()
            .map(|&expiry| {
                let mut payment_times = Vec::new();
                let mut accruals = Vec::new();
                let mut prev = expiry;
                if step.is_finite()
                    && step > 0.0
                    && expiry.is_finite()
                    && final_maturity.is_finite()
                    && final_maturity > expiry
                {
                    let mut next = expiry + step;
                    while next < final_maturity - 1e-12 {
                        if next <= prev {
                            return Self::atm(expiry, Vec::new(), Vec::new());
                        }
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

// Keep ∫α du / √Δt on the scale of the model width ν. The raw
// integral may round to zero even with a well-conditioned Jacobian.
fn alpha_bucket<T: Real>(ir: &IrLgm1fParametrization<T>, t0: f64, t1: f64) -> (T, f64) {
    let root_dt = (t1 - t0).sqrt();
    let first = ir.knot_times().partition_point(|&t| t <= t0);
    let mut total = T::zero();
    for seg in &ir.segments[first..] {
        let (a, b) = (t0.max(seg.start), t1.min(seg.end));
        let dt = b - a;
        let rate = seg.alpha_rate;
        if crate::cos::passive_zero(rate) {
            total += seg.alpha_start * (dt / root_dt);
        } else {
            // Factor out the larger endpoint of the exponential segment.
            let (at, k) = if rate.val() > 0. {
                (b, rate)
            } else {
                (a, -rate)
            };
            let growth = rate * (at - seg.start);
            let scale = ql_ad::ScaledJetCoeff::from_log_product(1., growth.val()) * dt / root_dt;
            let local = (growth - growth.val()).exp();
            total += T::sum_products(&[(scale, [seg.alpha_start, local, decay_ratio(k * dt)])]);
        }
        if t1 <= seg.end {
            break;
        }
    }
    (total, root_dt)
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
            let buckets: Vec<_> = (0..n)
                .map(|k| {
                    let t_start = if k == 0 { 0.0 } else { option_times[k - 1] };
                    alpha_bucket(ir, t_start, option_times[k])
                })
                .collect();
            if buckets.iter().any(|(a, _)| !a.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput(
                    "non-finite LGM alpha bucket integral",
                ));
            }

            let mut base_prices = Vec::with_capacity(n);
            let mut base_implied_vols = Vec::with_capacity(n);
            let mut dpardzero = vec![vec![T::zero(); n]; n];

            for (m, p) in pillars.iter().enumerate() {
                let inputs = SwaptionInputs::new(
                    ir,
                    curve,
                    p.swap_start,
                    &p.payment_times,
                    &p.accruals,
                    p.strike,
                    p.is_payer,
                )?;
                let (annuity, par_rate, fixed_rate) = (inputs.annuity, inputs.par, inputs.fixed);

                let nu = ir.sqrt_zeta(p.expiry);
                if !nu.all_lanes_finite() || nu.val() <= 0.0 {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "zero or non-positive LGM sqrt_zeta in swaption vega-par converter",
                    });
                }

                let price = inputs.price(nu)?;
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
                        let vega = inputs.market_vega(iv * sqrt_t, false);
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
                        let vega = inputs.market_vega(iv * sqrt_t, true);
                        (iv, vega)
                    }
                };
                if !mkt_vega.all_lanes_finite() || mkt_vega.val() <= 0.0 {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "non-positive market swaption vega",
                    });
                }

                let lgm_vega = inputs.vega(nu, m)?;
                let row_scale = lgm_vega / mkt_vega;
                for (k, &(loading, root_dt)) in buckets[..=m].iter().enumerate() {
                    let entry = row_scale * (loading / nu) * (root_dt / sqrt_t);
                    if !entry.all_lanes_finite() {
                        return Err(CrossAssetError::NonFiniteInput(
                            "non-finite swaption vega-par Jacobian entry",
                        ));
                    }
                    dpardzero[m][k] = entry;
                }
                if dpardzero[m][m].val() == 0. {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: m,
                        reason: "singular lower-triangular swaption vega-par Jacobian",
                    });
                }

                base_prices.push(price);
                base_implied_vols.push(imp_vol);
            }

            let dzerodpar = inverse_vega_jacobian(
                &dpardzero,
                "non-finite inverse diagonal in swaption vega-par Jacobian",
                "non-finite inverse entry in swaption vega-par Jacobian",
            )?;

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
        vega_pullback(
            &self.dzerodpar,
            &self.option_times,
            model_alpha_sensi,
            "model_alpha_sensi length must equal option_times.len()",
            "model_alpha_sensi",
            "par_vega output",
        )
    }

    /// Converts par market swaption implied-volatility vegas $v_{\mathrm{par}} = \nabla_{\sigma_{\mathrm{par}}} V$
    /// into model step-volatility sensitivities $v_\alpha = J^\top v_{\mathrm{par}}$.
    pub fn convert_par_vega_to_model_alpha_sensi(
        &self,
        par_vega: &[T],
    ) -> Result<Vec<T>, CrossAssetError> {
        vega_pullback(
            &self.dpardzero,
            &self.option_times,
            par_vega,
            "par_vega length must equal option_times.len()",
            "par_vega",
            "model_alpha_sensi output",
        )
    }
}
