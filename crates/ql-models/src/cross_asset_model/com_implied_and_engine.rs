//! State-conditional Cross-Asset Model commodity term structures
//! (`CommodityForwardCurve`, `CamImpliedComForwardCurve`, `CamImpliedComVol`)
//! and closed-form cross-asset LGM commodity option pricing
//! (`AnalyticCrossAssetLgmComEngine`: `Native`, `Composite`, and `Quanto`).

use super::fx_eq_com::ComSchwartzComponent;
use super::implied_ts_and_lgm_eq::CrossAssetImpliedTermStructures;
use super::lgm1f::{IrLgm1fParametrization, merge_sorted_knots};
use super::{
    CommodityForwardCurve, CrossAssetCurveProvider, CrossAssetError, CrossAssetModel,
    integrate_avg_clamped_1d, integrate_clamped_1d, ir_rate_scale,
};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::decay_ratio;
use ql_vol::black76_undiscounted;

type CamResult<R> = Result<R, CrossAssetError>;

#[inline]
fn req(ok: bool, err: CrossAssetError) -> CamResult<()> {
    if ok { Ok(()) } else { Err(err) }
}
#[inline]
fn cfin<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(x.all_lanes_finite(), CrossAssetError::NonFiniteInput(label)).map(|()| x)
}
#[inline]
fn cpos<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    let ok = x.all_lanes_finite() && x.val() > 0.0;
    req(ok, CrossAssetError::NonFiniteInput(label)).map(|()| x)
}
#[inline]
fn cwin(t0: f64, t1: f64, msg: &'static str) -> CamResult<()> {
    let ok = t0.is_finite() && t1.is_finite() && t0 >= 0.0 && t1 >= t0;
    req(ok, CrossAssetError::InvalidTimeWindow(msg))
}
#[inline]
fn cwin3(t0: f64, te: f64, tf: f64, msg: &'static str) -> CamResult<()> {
    let ok =
        t0.is_finite() && te.is_finite() && tf.is_finite() && t0 >= 0.0 && te >= t0 && tf >= te;
    req(ok, CrossAssetError::InvalidTimeWindow(msg))
}
#[inline]
fn check_ccy<T: Real>(m: &CrossAssetModel<T>, index: usize) -> CamResult<()> {
    let count = m.num_currencies();
    let e = CrossAssetError::InvalidCurrencyIndex { index, count };
    req(index < count, e)
}
#[inline]
fn check_com<T: Real>(m: &CrossAssetModel<T>, index: usize) -> CamResult<()> {
    let count = m.com.len();
    let e = CrossAssetError::InvalidComponentIndex { index, count };
    req(index < count, e)
}
fn checked_var<T: Real>(v: T) -> CamResult<T> {
    let ok = v.all_lanes_finite() && v.val() > -1e-14;
    req(ok, CrossAssetError::NonFiniteInput("invalid com variance"))?;
    Ok(if v.val() < 0.0 { T::zero() } else { v })
}
fn scaled_var<T: Real>(avg: T, dt: f64) -> CamResult<T> {
    if dt <= 0.0 {
        Ok(T::zero())
    } else {
        checked_var(avg * dt)
    }
}

/// Closed-form time-averaged Schwartz forward variance on `[t0, te]` for delivery `tf`.
fn avg_com_forward_var<T: Real>(com: &ComSchwartzComponent<T>, t0: f64, te: f64, tf: f64) -> T {
    let (kappa, dt_tot) = (com.kappa(), te - t0);
    if dt_tot <= 0.0 {
        let s = (-kappa * (tf - t0)).exp() * com.sigma(t0);
        return s * s;
    }
    let (times, vols) = (com.knot_times(), com.vols());
    let mut total = T::zero();
    for m in times.partition_point(|&k| k <= t0)..=times.len() {
        let a = t0.max(if m == 0 { 0.0 } else { times[m - 1] });
        let b = te.min(times.get(m).copied().unwrap_or(f64::INFINITY));
        if b > a {
            let (dt, sig) = (b - a, vols[m]);
            let dec = (-kappa * (2.0 * (tf - b))).exp();
            total += sig * sig * dec * decay_ratio(kappa * (2.0 * dt)) * (dt / dt_tot);
        }
        if b == te {
            break;
        }
    }
    total
}

fn com_vol_and_avg<T: Real>(
    com: &ComSchwartzComponent<T>,
    t0: f64,
    te: f64,
    tf: f64,
) -> CamResult<(T, T)> {
    let avg = checked_var(avg_com_forward_var(com, t0, te, tf))?;
    let kappa = com.kappa();
    if te == t0 {
        return Ok((
            cfin((-kappa * (tf - t0)).exp() * com.sigma(t0), "com vol")?,
            avg,
        ));
    }
    if avg.val() > 0.0 {
        return Ok((cfin(avg.sqrt(), "com implied vol")?, avg));
    }
    let kt = com.knot_times();
    let vol = if kt.partition_point(|&k| k <= t0) == kt.partition_point(|&k| k < te) {
        let fac = (-kappa * (2.0 * (tf - te))).exp() * decay_ratio(kappa * (2.0 * (te - t0)));
        com.sigma(t0) * fac.sqrt()
    } else {
        T::zero()
    };
    Ok((cfin(vol, "com implied vol")?, avg))
}

fn ir_com_integral<T: Real>(
    model: &CrossAssetModel<T>,
    com_idx: usize,
    t0: f64,
    t1: f64,
    delivery: f64,
    mut weight: impl FnMut(&IrLgm1fParametrization<T>, f64) -> T,
) -> T {
    if t1 <= t0 {
        return T::zero();
    }
    let com = &model.com[com_idx];
    let ccy = com.currency_idx();
    let rho = model.corr[model.ir_factor_idx(ccy)][model.com_factor_idx(com_idx)];
    if rho.val() == 0.0 && !rho.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let (ir, kappa) = (&model.ir[ccy], com.kappa());
    let knots = merge_sorted_knots(ir.knot_times(), com.knot_times());
    let rate = ir_rate_scale(ir).max(kappa.val().abs() * 2.0);
    rho * integrate_clamped_1d(t0, t1, &knots, rate, |u| {
        weight(ir, u) * ir.alpha(u) * (-kappa * (delivery - u)).exp() * com.sigma(u)
    })
}

fn com_ir_convexity_drift<T: Real>(m: &CrossAssetModel<T>, k: usize, t: f64, mat: f64) -> T {
    let hc_mat = m.ir[m.com[k].currency_idx()].h(mat);
    ir_com_integral(m, k, 0.0, t, mat, |ir, u| hc_mat - ir.h(u))
}

fn com_timing_adj_log<T: Real>(m: &CrossAssetModel<T>, k: usize, t0: f64, te: f64, tf: f64) -> T {
    if tf <= te {
        return T::zero();
    }
    let ir = &m.ir[m.com[k].currency_idx()];
    (ir.h(tf) - ir.h(te)) * ir_com_integral(m, k, t0, te, tf, |_, _| T::one())
}

fn com_numeraire_state_mean<T: Real>(m: &CrossAssetModel<T>, k: usize, t: f64) -> T {
    if t <= 0.0 {
        return T::zero();
    }
    let com = &m.com[k];
    let (ccy, fc) = (com.currency_idx(), m.com_factor_idx(k));
    let rho_z0 = m.corr[m.ir_factor_idx(0)][fc];
    let rho_fx = if ccy > 0 {
        m.corr[m.fx_factor_idx(ccy - 1)][fc]
    } else {
        T::zero()
    };
    let z0_z = rho_z0.val() == 0.0 && !rho_z0.has_nonzero_derivative_lanes();
    let fx_z = ccy == 0 || (rho_fx.val() == 0.0 && !rho_fx.has_nonzero_derivative_lanes());
    if z0_z && fx_z {
        return T::zero();
    }
    let (ir0, kappa) = (&m.ir[0], com.kappa());
    let mut knots = merge_sorted_knots(ir0.knot_times(), com.knot_times());
    if ccy > 0 {
        knots = merge_sorted_knots(&knots, m.fx[ccy - 1].knot_times());
    }
    let rate = ir_rate_scale(ir0).max(kappa.val().abs() * 2.0);
    integrate_clamped_1d(0.0, t, &knots, rate, |u| {
        let g = (-kappa * (t - u)).exp() * com.sigma(u);
        let fx = if ccy > 0 {
            rho_fx * m.fx[ccy - 1].sigma(u)
        } else {
            T::zero()
        };
        g * (rho_z0 * ir0.h(u) * ir0.alpha(u) - fx)
    })
}

fn com_forward_exp<T: Real>(m: &CrossAssetModel<T>, k: usize, t: f64, mat: f64, z_com: T) -> T {
    let com = &m.com[k];
    let beta = (-com.kappa() * (mat - t)).exp();
    let var_0_t = com.integrated_forward_variance(0.0, t, mat);
    beta * z_com - var_0_t * 0.5 + com_ir_convexity_drift(m, k, t, mat)
}

fn com_cond_forward<T: Real>(
    m: &CrossAssetModel<T>,
    k: usize,
    f0: T,
    t: f64,
    mat: f64,
    z: T,
) -> CamResult<T> {
    cwin(t, mat, "requires 0 <= t <= T")?;
    let f0 = cpos(f0, "F(0, T) > 0")?;
    if t == 0.0 && z.val() == 0.0 && !z.has_nonzero_derivative_lanes() {
        return Ok(f0);
    }
    let e = cfin(com_forward_exp(m, k, t, mat, z), "com forward exponent")?;
    cpos(f0 * e.exp(), "conditional com forward > 0")
}

// =============================================================================
// 1. State-Conditional Commodity Forward Curve & Implied Volatility
// =============================================================================

/// State-conditional CAM Schwartz 1F commodity forward curve at `(t, z_com(t))`:
/// $F(t, T \mid z_{\mathrm{com}}(t)) = F(0, T)\exp(\beta(t, T)z_{\mathrm{com}}(t) - \tfrac{1}{2}\beta(t, T)^2 v_z(t) + \mu_{\mathrm{ir}}(t, T))$,
/// where $z_{\mathrm{com}}(t)$ under [`super::CrossAssetStepPropagator`] carries the $\mathbb{Q}^{N_0}$
/// domestic numeraire and FX quanto drift $\mu_z(t)$, so $X_i(t)P_i(t, T)F(t, T)/N_0(t)$ is an exact
/// $\mathbb{Q}^{N_0}$-martingale. Implements [`CommodityForwardCurve`] in relative tenor $\tau = T - t \ge 0$.
#[derive(Debug)]
pub struct CamImpliedComForwardCurve<'a, T: Real, C: CommodityForwardCurve<T>> {
    model: &'a CrossAssetModel<T>,
    com_idx: usize,
    initial_curve: &'a C,
    horizon: f64,
    state_z: T,
}

impl<T: Real, C: CommodityForwardCurve<T>> Copy for CamImpliedComForwardCurve<'_, T, C> {}
impl<T: Real, C: CommodityForwardCurve<T>> Clone for CamImpliedComForwardCurve<'_, T, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: Real, C: CommodityForwardCurve<T>> CamImpliedComForwardCurve<'a, T, C> {
    pub fn try_new(
        model: &'a CrossAssetModel<T>,
        com_idx: usize,
        initial_curve: &'a C,
        horizon: f64,
        state_z: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_com(model, com_idx)?;
            cwin(0.0, horizon, "horizon t >= 0")?;
            cfin(state_z, "z_com(t)")?;
            cpos(initial_curve.forward(horizon), "F(0, t) > 0")?;
            Ok(Self {
                model,
                com_idx,
                initial_curve,
                horizon,
                state_z,
            })
        })
    }

    pub fn move_state(&mut self, horizon: f64, state_z: T) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, "horizon t >= 0")?;
            cfin(state_z, "z_com(t)")?;
            cpos(self.initial_curve.forward(horizon), "F(0, t) > 0")?;
            (self.horizon, self.state_z) = (horizon, state_z);
            Ok(())
        })
    }

    #[inline]
    pub fn com_idx(&self) -> usize {
        self.com_idx
    }
    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.model.com[self.com_idx].currency_idx()
    }
    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn state_z(&self) -> T {
        self.state_z
    }

    /// Schwartz decay loading $\beta(t, T) = e^{-\kappa_c(T - t)}$ for $T \ge t$.
    pub fn beta(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, maturity, "requires 0 <= t <= T")?;
            let k = self.model.com[self.com_idx].kappa();
            cpos((-k * (maturity - self.horizon)).exp(), "beta > 0")
        })
    }

    /// Unconditional variance $v_z(t) = \int_0^t e^{-2\kappa_c(t - u)}\sigma_c(u)^2\,du$.
    #[inline]
    pub fn state_variance(&self) -> T {
        let t = self.horizon;
        self.model.com[self.com_idx].integrated_forward_variance(0.0, t, t)
    }

    /// Maturity-dependent commodity-currency IR convexity drift $\mu_{\mathrm{ir}}(t, T)$.
    pub fn ir_convexity_drift(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, maturity, "requires 0 <= t <= T")?;
            let mu = com_ir_convexity_drift(self.model, self.com_idx, self.horizon, maturity);
            cfin(mu, "IR convexity drift")
        })
    }

    /// Deterministic $\mathbb{Q}^{N_0}$ mean $\mu_z(t) = \mathbb{E}^{\mathbb{Q}^{N_0}}[z_{\mathrm{com}}(t)]$.
    pub fn numeraire_state_mean(&self) -> T {
        com_numeraire_state_mean(self.model, self.com_idx, self.horizon)
    }

    /// Total $\mathbb{Q}^{N_0}$ log-forward drift $\beta(t, T)\mu_z(t) + \mu_{\mathrm{ir}}(t, T)$.
    pub fn total_numeraire_drift(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let tot = self.beta(maturity)? * self.numeraire_state_mean()
                + self.ir_convexity_drift(maturity)?;
            cfin(tot, "total numeraire drift")
        })
    }

    pub fn forward_price_from_initial(&self, initial_forward: T, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let (t, z) = (self.horizon, self.state_z);
            com_cond_forward(self.model, self.com_idx, initial_forward, t, maturity, z)
        })
    }

    fn eval_curve_at(&self, maturity: f64, z: T) -> CamResult<T> {
        cwin(self.horizon, maturity, "requires 0 <= t <= T")?;
        let f0 = cpos(self.initial_curve.forward(maturity), "F(0, T) > 0")?;
        com_cond_forward(self.model, self.com_idx, f0, self.horizon, maturity, z)
    }

    pub fn forward_price(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| self.eval_curve_at(maturity, self.state_z))
    }

    /// Evaluates $F(t, T)$ from a zero-mean $\mathbb{Q}^{N_0}$ OU state $\tilde{z}_{\mathrm{com}}(t) = z_{\mathrm{com}}(t) - \mu_z(t)$.
    pub fn forward_price_from_zero_mean_state(
        &self,
        maturity: f64,
        z_zero_mean: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let z = cfin(z_zero_mean, "zero-mean z_com")? + self.numeraire_state_mean();
            self.eval_curve_at(maturity, z)
        })
    }

    pub fn spot_price(&self) -> CamResult<T> {
        self.forward_price(self.horizon)
    }
}

impl<T: Real, C: CommodityForwardCurve<T>> CommodityForwardCurve<T>
    for CamImpliedComForwardCurve<'_, T, C>
{
    fn forward(&self, tau: f64) -> T {
        if !tau.is_finite() {
            return T::from_f64(f64::NAN);
        }
        let big_t = self.horizon + tau.max(0.0);
        let e = com_forward_exp(self.model, self.com_idx, self.horizon, big_t, self.state_z);
        self.initial_curve.forward(big_t) * e.exp()
    }
}

/// Forward-start implied Black volatility evaluator for a CAM [`ComSchwartzComponent`]
/// over $[t, T_e]$ on delivery $T_f \ge T_e$, with smooth $T_e \to t^+$ limit $\beta(t, T_f)\sigma_c(t)$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedComVol<'a, T: Real = f64> {
    model: &'a CrossAssetModel<T>,
    com_idx: usize,
    horizon: f64,
}

impl<'a, T: Real> CamImpliedComVol<'a, T> {
    pub fn try_new(model: &'a CrossAssetModel<T>, com_idx: usize, horizon: f64) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_com(model, com_idx)?;
            cwin(0.0, horizon, "horizon t >= 0")?;
            Ok(Self {
                model,
                com_idx,
                horizon,
            })
        })
    }

    pub fn move_time(&mut self, horizon: f64) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, "horizon t >= 0")?;
            self.horizon = horizon;
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn com_idx(&self) -> usize {
        self.com_idx
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.com[self.com_idx].sigma(self.horizon)
    }

    pub fn forward_instantaneous_vol(&self, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, delivery, "0 <= t <= delivery")?;
            let com = &self.model.com[self.com_idx];
            let v = (-com.kappa() * (delivery - self.horizon)).exp() * com.sigma(self.horizon);
            cfin(v, "com inst vol")
        })
    }

    pub fn average_variance_for_delivery(&self, expiry: f64, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin3(self.horizon, expiry, delivery, "0 <= t <= expiry <= del")?;
            let com = &self.model.com[self.com_idx];
            checked_var(avg_com_forward_var(com, self.horizon, expiry, delivery))
        })
    }

    pub fn average_variance(&self, maturity: f64) -> CamResult<T> {
        self.average_variance_for_delivery(maturity, maturity)
    }

    pub fn forward_variance_for_delivery(&self, expiry: f64, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            scaled_var(
                self.average_variance_for_delivery(expiry, delivery)?,
                expiry - self.horizon,
            )
        })
    }

    pub fn forward_variance(&self, maturity: f64) -> CamResult<T> {
        self.forward_variance_for_delivery(maturity, maturity)
    }

    pub fn implied_vol_for_delivery(&self, expiry: f64, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin3(self.horizon, expiry, delivery, "0 <= t <= expiry <= del")?;
            let com = &self.model.com[self.com_idx];
            Ok(com_vol_and_avg(com, self.horizon, expiry, delivery)?.0)
        })
    }

    pub fn implied_vol(&self, maturity: f64) -> CamResult<T> {
        self.implied_vol_for_delivery(maturity, maturity)
    }

    pub fn conditional_forward(&self, initial_forward: T, maturity: f64, z_com: T) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cfin(z_com, "z_com")?;
            com_cond_forward(
                self.model,
                self.com_idx,
                initial_forward,
                self.horizon,
                maturity,
                z_com,
            )
        })
    }
}

impl<T: Real> CrossAssetImpliedTermStructures<T> {
    pub fn com_forward_curve<'a, C: CommodityForwardCurve<T>>(
        &'a self,
        com_idx: usize,
        initial_curve: &'a C,
        t: f64,
        z_com: T,
    ) -> CamResult<CamImpliedComForwardCurve<'a, T, C>> {
        CamImpliedComForwardCurve::try_new(self.model(), com_idx, initial_curve, t, z_com)
    }

    pub fn com_vol(&self, com_idx: usize, t: f64) -> CamResult<CamImpliedComVol<'_, T>> {
        CamImpliedComVol::try_new(self.model(), com_idx, t)
    }
}

// =============================================================================
// 2. Closed-Form Cross-Asset LGM Commodity Option Engine (`AnalyticCrossAssetLgmComEngine`)
// =============================================================================

/// Cross-currency payoff convention for [`AnalyticCrossAssetLgmComEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossAssetLgmComPayoffMode<T: Real = f64> {
    /// Payoff in commodity ccy $i$ at $T_e$, converted at spot FX $X_{i \to d}(t_0)$ into ccy $d$.
    Native,
    /// Composite settlement-ccy payoff on $X_{i \to d}(T_e) F(T_e, T_f)$ with strike in ccy $d$.
    Composite,
    /// Quanto settlement-ccy payoff $\bar{X}\max(\omega(F(T_e, T_f) - K_i), 0)$ in ccy $d$.
    Quanto { fx_conversion_rate: T },
}

/// Complete closed-form valuation breakdown returned by [`AnalyticCrossAssetLgmComEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossAssetLgmComValuation<T: Real = f64> {
    pub price: T,
    pub effective_forward: T,
    pub discount_factor: T,
    pub total_variance: T,
    pub implied_vol: T,
    pub quanto_adjustment: T,
    pub timing_adjustment: T,
}

/// Closed-form European commodity forward/futures option engine under [`CrossAssetModel`],
/// supporting `Native`, `Composite`, and `Quanto` settlement with exact IR-COM timing convexity.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalyticCrossAssetLgmComEngine<T: Real = f64> {
    model: CrossAssetModel<T>,
    com_idx: usize,
    settlement_ccy_idx: usize,
}

impl<T: Real> AnalyticCrossAssetLgmComEngine<T> {
    pub fn try_new(
        model: CrossAssetModel<T>,
        com_idx: usize,
        settlement_ccy_idx: usize,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_com(&model, com_idx)?;
            check_ccy(&model, settlement_ccy_idx)?;
            Ok(Self {
                model,
                com_idx,
                settlement_ccy_idx,
            })
        })
    }

    pub fn try_native(model: CrossAssetModel<T>, com_idx: usize) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_com(&model, com_idx)?;
            let settlement_ccy_idx = model.com[com_idx].currency_idx();
            Ok(Self {
                model,
                com_idx,
                settlement_ccy_idx,
            })
        })
    }

    #[inline]
    pub fn model(&self) -> &CrossAssetModel<T> {
        &self.model
    }
    #[inline]
    pub fn com_idx(&self) -> usize {
        self.com_idx
    }
    #[inline]
    pub fn commodity_ccy_idx(&self) -> usize {
        self.model.com[self.com_idx].currency_idx()
    }
    #[inline]
    pub fn settlement_ccy_idx(&self) -> usize {
        self.settlement_ccy_idx
    }

    #[inline]
    fn sparse_inner(&self, a: &[(usize, T)], b: &[(usize, T)]) -> T {
        let mut acc = T::zero();
        for &(fa, va) in a {
            for &(fb, vb) in b {
                acc += va * self.model.corr[fa][fb] * vb;
            }
        }
        acc
    }

    fn push_fx_fwd(&self, u: f64, hi_te: T, hd_te: T, out: &mut [(usize, T); 5], len: &mut usize) {
        let (i, d) = (self.commodity_ccy_idx(), self.settlement_ccy_idx);
        if i == d {
            return;
        }
        if i > 0 {
            out[*len] = (
                self.model.fx_factor_idx(i - 1),
                self.model.fx[i - 1].sigma(u),
            );
            *len += 1;
        }
        if d > 0 {
            out[*len] = (
                self.model.fx_factor_idx(d - 1),
                -self.model.fx[d - 1].sigma(u),
            );
            *len += 1;
        }
        let gd = (hd_te - self.model.ir[d].h(u)) * self.model.ir[d].alpha(u);
        let gi = (hi_te - self.model.ir[i].h(u)) * self.model.ir[i].alpha(u);
        out[*len] = (self.model.ir_factor_idx(d), gd);
        out[*len + 1] = (self.model.ir_factor_idx(i), -gi);
        *len += 2;
    }

    fn composite_loadings(&self, u: f64, hi_te: T, hd_te: T, del: f64) -> (usize, [(usize, T); 5]) {
        let com = &self.model.com[self.com_idx];
        let mut out = [(0usize, T::zero()); 5];
        let cl = (-com.kappa() * (del - u)).exp() * com.sigma(u);
        out[0] = (self.model.com_factor_idx(self.com_idx), cl);
        let mut len = 1;
        self.push_fx_fwd(u, hi_te, hd_te, &mut out, &mut len);
        (len, out)
    }

    fn com_vol(&self, horizon: f64) -> CamImpliedComVol<'_, T> {
        CamImpliedComVol {
            model: &self.model,
            com_idx: self.com_idx,
            horizon,
        }
    }

    pub fn average_commodity_variance(&self, t0: f64, expiry: f64, delivery: f64) -> CamResult<T> {
        self.com_vol(t0)
            .average_variance_for_delivery(expiry, delivery)
    }

    pub fn forward_commodity_variance(&self, t0: f64, expiry: f64, delivery: f64) -> CamResult<T> {
        self.com_vol(t0)
            .forward_variance_for_delivery(expiry, delivery)
    }

    pub fn average_composite_variance(&self, t0: f64, expiry: f64, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin3(t0, expiry, delivery, "0 <= t0 <= expiry <= delivery")?;
            let (i, d) = (self.commodity_ccy_idx(), self.settlement_ccy_idx);
            if i == d {
                return self.average_commodity_variance(t0, expiry, delivery);
            }
            let (hi_te, hd_te) = (self.model.ir[i].h(expiry), self.model.ir[d].h(expiry));
            let v = if expiry == t0 {
                let (len, load) = self.composite_loadings(t0, hi_te, hd_te, delivery);
                self.sparse_inner(&load[..len], &load[..len])
            } else {
                let (knots, rate) = (self.model.collect_all_knots(), self.model.max_rate_scale());
                integrate_avg_clamped_1d(t0, expiry, &knots, rate, |u| {
                    let (len, load) = self.composite_loadings(u, hi_te, hd_te, delivery);
                    self.sparse_inner(&load[..len], &load[..len])
                })
            };
            checked_var(v)
        })
    }

    pub fn composite_variance(&self, t0: f64, expiry: f64, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            scaled_var(
                self.average_composite_variance(t0, expiry, delivery)?,
                expiry - t0,
            )
        })
    }

    pub fn quanto_covariance(&self, t0: f64, expiry: f64, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin3(t0, expiry, delivery, "0 <= t0 <= expiry <= delivery")?;
            let (i, d, dt) = (
                self.commodity_ccy_idx(),
                self.settlement_ccy_idx,
                expiry - t0,
            );
            if i == d || dt == 0.0 {
                return Ok(T::zero());
            }
            let com = &self.model.com[self.com_idx];
            let (hi_te, hd_te) = (self.model.ir[i].h(expiry), self.model.ir[d].h(expiry));
            let (knots, rate) = (self.model.collect_all_knots(), self.model.max_rate_scale());
            let avg = integrate_avg_clamped_1d(t0, expiry, &knots, rate, |u| {
                let cl = (-com.kappa() * (delivery - u)).exp() * com.sigma(u);
                let c_load = [(self.model.com_factor_idx(self.com_idx), cl)];
                let (mut x_load, mut x_len) = ([(0usize, T::zero()); 5], 0);
                self.push_fx_fwd(u, hi_te, hd_te, &mut x_load, &mut x_len);
                self.sparse_inner(&c_load, &x_load[..x_len])
            });
            cfin(avg * dt, "com quanto covariance")
        })
    }

    pub fn timing_adjustment_log(&self, t0: f64, expiry: f64, delivery: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin3(t0, expiry, delivery, "0 <= t0 <= expiry <= delivery")?;
            let adj = com_timing_adj_log(&self.model, self.com_idx, t0, expiry, delivery);
            cfin(adj, "com timing adj")
        })
    }

    pub fn implied_volatility(
        &self,
        t0: f64,
        expiry: f64,
        delivery: f64,
        mode: CrossAssetLgmComPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| Ok(self.vol_and_avg(t0, expiry, delivery, mode)?.0))
    }

    fn vol_and_avg(
        &self,
        t0: f64,
        te: f64,
        tf: f64,
        mode: CrossAssetLgmComPayoffMode<T>,
    ) -> CamResult<(T, T)> {
        if let CrossAssetLgmComPayoffMode::Quanto { fx_conversion_rate } = mode {
            cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
        }
        if matches!(mode, CrossAssetLgmComPayoffMode::Composite)
            && self.commodity_ccy_idx() != self.settlement_ccy_idx
        {
            let avg = self.average_composite_variance(t0, te, tf)?;
            let vol = if avg.val() > 0.0 {
                avg.sqrt()
            } else {
                T::zero()
            };
            Ok((cfin(vol, "com composite vol")?, avg))
        } else {
            cwin3(t0, te, tf, "0 <= t0 <= expiry <= delivery")?;
            com_vol_and_avg(&self.model.com[self.com_idx], t0, te, tf)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_from_forward(
        &self,
        t0: f64,
        expiry: f64,
        delivery: f64,
        com_forward: T,
        discount: T,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin3(t0, expiry, delivery, "0 <= t0 <= expiry <= delivery")?;
            cpos(com_forward, "com forward > 0")?;
            cpos(discount, "discount > 0")?;
            cpos(strike, "strike > 0")?;
            let vol = com_vol_and_avg(&self.model.com[self.com_idx], t0, expiry, delivery)?.0;
            let t_adj = com_timing_adj_log(&self.model, self.com_idx, t0, expiry, delivery).exp();
            let eff_fwd = cpos(com_forward * t_adj, "eff fwd > 0")?;
            let p = discount
                * black76_undiscounted(eff_fwd, strike, vol, T::from_f64(expiry - t0), is_call);
            cfin(p, "com option price")
        })
    }

    fn fx_spot_i_to_d(&self, state: &[T]) -> CamResult<T> {
        let (i, d) = (self.commodity_ccy_idx(), self.settlement_ccy_idx);
        if i == d {
            return Ok(T::one());
        }
        let mut lx = T::zero();
        if i > 0 {
            lx += cfin(state[self.model.fx_state_idx(i - 1)], "com-ccy log FX")?;
        }
        if d > 0 {
            lx -= cfin(state[self.model.fx_state_idx(d - 1)], "settle log FX")?;
        }
        cpos(lx.exp(), "FX spot > 0")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn valuation_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        fwd0: T,
        t0: f64,
        expiry: f64,
        delivery: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmComPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmComValuation<T>> {
        TapeScope::rollback_on_err(|| {
            cwin3(t0, expiry, delivery, "0 <= t0 <= expiry <= delivery")?;
            let c_ok = curves.num_ir_curves() == self.model.num_currencies();
            req(c_ok, CrossAssetError::ComponentCountMismatch("curves"))?;
            let s_ok = state.len() == self.model.state_dim();
            req(s_ok, CrossAssetError::ParameterLengthMismatch("state"))?;
            cpos(strike, "strike > 0")?;

            let (i, d) = (self.commodity_ccy_idx(), self.settlement_ccy_idx);
            let dt = expiry - t0;
            let z_i = cfin(state[self.model.ir_state_idx(i)], "com-ccy z_ir")?;
            let z_d = cfin(state[self.model.ir_state_idx(d)], "settle z_ir")?;
            let z_com = cfin(state[self.model.com_state_idx(self.com_idx)], "z_com")?;
            let fx_spot = self.fx_spot_i_to_d(state)?;

            let cond_df = |ccy: usize, zc: T| -> CamResult<T> {
                let pt = cpos(curves.ir_discount_factor(ccy, t0), "P(0, t0) > 0")?;
                let pm = cpos(curves.ir_discount_factor(ccy, expiry), "P(0, T) > 0")?;
                if dt == 0.0 {
                    return Ok(T::one());
                }
                let ir = &self.model.ir[ccy];
                let (ht, hm) = (ir.h(t0), ir.h(expiry));
                let dh = hm - ht;
                let df = (pm / pt) * (-dh * zc - dh * (hm + ht) * ir.zeta(t0) * 0.5).exp();
                cpos(df, "cond df > 0")
            };

            let p_i = cond_df(i, z_i)?;
            let p_d = if d == i { p_i } else { cond_df(d, z_d)? };
            let f_t0 = com_cond_forward(&self.model, self.com_idx, fwd0, t0, delivery, z_com)?;
            let t_log = com_timing_adj_log(&self.model, self.com_idx, t0, expiry, delivery);
            let t_adj = cpos(t_log.exp(), "timing adj > 0")?;
            let (vol, avg) = self.vol_and_avg(t0, expiry, delivery, mode)?;

            let (eff_fwd, df, q_adj, scale) = match mode {
                CrossAssetLgmComPayoffMode::Native => (f_t0 * t_adj, p_i, T::one(), fx_spot),
                CrossAssetLgmComPayoffMode::Composite => {
                    let cf = fx_spot * (p_i / p_d) * f_t0 * t_adj;
                    (cf, p_d, T::one(), T::one())
                }
                CrossAssetLgmComPayoffMode::Quanto { fx_conversion_rate } => {
                    let qc = self.quanto_covariance(t0, expiry, delivery)?;
                    let q_adj = cpos((-qc).exp(), "quanto adj > 0")?;
                    (f_t0 * t_adj * q_adj, p_d, q_adj, fx_conversion_rate)
                }
            };

            cpos(eff_fwd, "effective com forward > 0")?;
            let undisc = black76_undiscounted(eff_fwd, strike, vol, T::from_f64(dt), is_call);
            Ok(CrossAssetLgmComValuation {
                price: cfin(scale * df * undisc, "com option price")?,
                effective_forward: eff_fwd,
                discount_factor: df,
                total_variance: cfin(avg * dt, "com total variance")?,
                implied_vol: cfin(vol, "com implied vol")?,
                quanto_adjustment: q_adj,
                timing_adjustment: t_adj,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn valuation(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        fwd0: T,
        expiry: f64,
        delivery: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmComPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmComValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            self.valuation_conditional(
                curves, fwd0, 0.0, expiry, delivery, &x0, strike, is_call, mode,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn valuation_from_curve(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        forward_curve: &impl CommodityForwardCurve<T>,
        expiry: f64,
        delivery: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmComPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmComValuation<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, delivery, "delivery >= 0")?;
            let f0 = cpos(forward_curve.forward(delivery), "F(0, delivery) > 0")?;
            self.valuation(curves, f0, expiry, delivery, strike, is_call, mode)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        fwd0: T,
        expiry: f64,
        delivery: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmComPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self
            .valuation(curves, fwd0, expiry, delivery, strike, is_call, mode)?
            .price)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        fwd0: T,
        t0: f64,
        expiry: f64,
        delivery: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmComPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self
            .valuation_conditional(
                curves, fwd0, t0, expiry, delivery, state, strike, is_call, mode,
            )?
            .price)
    }
}
