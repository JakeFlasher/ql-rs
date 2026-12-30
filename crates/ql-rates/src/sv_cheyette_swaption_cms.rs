//! Displaced-skew Stochastic-Volatility Cheyette (`SV-Cheyette` / `Cheyette-Heston`)
//! swaption smile, calibration, Bermudan HV-ADI PDE, CMS / CMS-spread, and
//! Andersen-QE Monte Carlo / LSMC engines (Andersen & Piterbarg 2010, Vol. II Ch. 13–14).
//!
//! State dynamics under the risk-neutral measure `Q` with initial state `(x_0, y_0, V_0) = (0, 0, v0)`:
//! - `dx_t = (y_t - kappa * x_t) dt + sqrt(V_t) * sigma_r(t) * (1 + b_r(t) * x_t) dW_t^x`
//! - `dy_t = (V_t * sigma_r(t)^2 * (1 + b_r(t) * x_t)^2 - 2 * kappa * y_t) dt`
//! - `dV_t = theta_v * (1 - V_t) dt + epsilon_v * sqrt(V_t) dW_t^V`, `Corr(dW^x, dW^V) = rho_xv`
//!
//! Exact affine zero-coupon bond reconstruction:
//! - `P(t, T; x_t, y_t) = (P(0, T) / P(0, t)) * exp(-G(t, T) * x_t - 0.5 * G(t, T)^2 * y_t)`
//!
//! where `G(t, T) = (1 - exp(-kappa * (T - t))) / kappa`.

use crate::capfloor::RatesError;
use crate::smile_calibration::{Calibration, PriceJet, bachelier_cash};
use crate::sv_cheyette::projection::{ProjectionMoments, lyapunov_increment, projection_intervals};
use crate::sv_cheyette::{
    Jet1, JetCurve, PrimalCurveRef, ProjectedHeston, ProjectedSegment, cheyette_g,
    displaced_black_option, real_decay_ratio,
};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};
use ql_curves::YieldTermStructure;

use crate::sv_cheyette::grid::{
    NonUniformGrid1D, TridiagOp, build_time_grid, event_steps, interp_weights_1d_ad, quantize,
};
mod qe_mc;
pub use qe_mc::*;

// ---------------------------------------------------------------------------
// 1. SV-Cheyette Model Specification & Exact Affine Bond Reconstruction
// ---------------------------------------------------------------------------

/// Piecewise-constant volatility and linear skew pillar active on `(t_{k-1}, t_k]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyettePillar<T: Real = f64> {
    pub time: f64,
    pub sigma: T,
    pub skew_b: T,
}

/// Displaced-skew Stochastic-Volatility Cheyette (`SV-Cheyette` / `Cheyette-Heston`) model.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteModel<T: Real = f64> {
    /// Short-rate mean reversion `kappa >= 0`.
    pub kappa: T,
    /// CIR variance mean-reversion speed `theta_v > 0`.
    pub theta_v: T,
    /// CIR vol-of-vol `epsilon_v >= 0` (`epsilon_v == 0` reduces to deterministic local-vol Cheyette / Hull-White).
    pub epsilon_v: T,
    /// Correlation `rho_xv in (-1, 1)` between short-rate and variance Brownian motions.
    pub rho_xv: T,
    /// Initial stochastic variance level `V_0 > 0` (typically `1.0`).
    pub v0: T,
    /// Strictly increasing piecewise-constant `(time, sigma, skew_b)` pillars.
    pub pillars: Vec<SvCheyettePillar<T>>,
}

impl<T: Real> SvCheyetteModel<T> {
    /// Constructs an `SvCheyetteModel` with default initial variance `V_0 = 1.0`.
    pub fn new(
        kappa: T,
        theta_v: T,
        epsilon_v: T,
        rho_xv: T,
        pillars: Vec<SvCheyettePillar<T>>,
    ) -> Self {
        Self {
            kappa,
            theta_v,
            epsilon_v,
            rho_xv,
            v0: T::one(),
            pillars,
        }
    }

    /// Constructs a single-pillar constant-parameter `SvCheyetteModel` with `V_0 = 1.0`.
    pub fn new_constant(
        kappa: T,
        sigma: T,
        skew_b: T,
        theta_v: T,
        epsilon_v: T,
        rho_xv: T,
        horizon: f64,
    ) -> Self {
        Self::new(
            kappa,
            theta_v,
            epsilon_v,
            rho_xv,
            vec![SvCheyettePillar {
                time: horizon.max(1.0),
                sigma,
                skew_b,
            }],
        )
    }

    /// Overrides the initial stochastic variance `V_0 > 0`.
    pub fn with_initial_variance(mut self, v0: T) -> Self {
        self.v0 = v0;
        self
    }

    /// Validates parameter finiteness, positivity, correlation bounds, and strictly increasing pillars.
    pub fn validate(&self) -> Result<(), RatesError> {
        if ![
            self.kappa,
            self.theta_v,
            self.epsilon_v,
            self.rho_xv,
            self.v0,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite scalar parameter in SvCheyetteModel".into(),
            ));
        }
        if self.kappa.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires kappa >= 0".into(),
            ));
        }
        if self.theta_v.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires theta_v > 0".into(),
            ));
        }
        if self.epsilon_v.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires epsilon_v >= 0".into(),
            ));
        }
        if self.rho_xv.val() <= -1.0 || self.rho_xv.val() >= 1.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires rho_xv in (-1, 1)".into(),
            ));
        }
        if self.v0.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires initial variance v0 > 0".into(),
            ));
        }
        if self.pillars.is_empty()
            || self.pillars.iter().any(|p| {
                !p.time.is_finite()
                    || p.time <= 0.0
                    || !p.sigma.all_lanes_finite()
                    || p.sigma.val() <= 0.0
                    || !p.skew_b.all_lanes_finite()
            })
            || self.pillars.windows(2).any(|w| w[1].time <= w[0].time)
        {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel pillars must be non-empty, strictly increasing in time, with sigma > 0 and finite skew_b".into(),
            ));
        }
        Ok(())
    }

    /// Evaluates `G(t, T) = (1 - exp(-kappa * (T - t))) / kappa` smoothly at `kappa -> 0`.
    #[inline]
    pub fn g_factor(&self, t: f64, maturity: f64) -> T {
        cheyette_g(self.kappa, (maturity - t).max(0.0))
    }

    /// Evaluates piecewise-constant `(sigma_r(t), b_r(t))` on `(t_{k-1}, t_k]`, extrapolating flat beyond the last pillar.
    pub fn sigma_and_skew_at(&self, t: f64) -> (T, T) {
        for p in &self.pillars {
            if t <= p.time {
                return (p.sigma, p.skew_b);
            }
        }
        let last = self.pillars.last().expect("validated non-empty pillars");
        (last.sigma, last.skew_b)
    }

    /// Exact deterministic expected auxiliary variance under `Q`:
    /// `y_bar(t) = int_0^t exp(-2*kappa*(t-s)) * sigma_r(s)^2 * (1 + (V_0 - 1) * exp(-theta_v * s)) ds`.
    pub fn deterministic_y_bar(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let mut y = T::zero();
        let mut prev_t = 0.0;
        let mut add_seg = |ta: f64, tb: f64, sigma: T| {
            let dt = tb - ta;
            if dt <= 0.0 {
                return;
            }
            let sig2 = sigma * sigma;
            let decay = (-self.kappa * (2.0 * dt)).exp();
            y = y * decay
                + sig2 * lyapunov_increment(self.kappa * 2., self.theta_v, self.v0, ta, dt);
        };
        for p in &self.pillars {
            if prev_t >= t {
                break;
            }
            let seg_end = t.min(p.time);
            add_seg(prev_t, seg_end, p.sigma);
            prev_t = seg_end;
        }
        if prev_t < t {
            let last_sig = self.pillars.last().expect("validated non-empty").sigma;
            add_seg(prev_t, t, last_sig);
        }
        y
    }

    /// Exact affine zero-coupon bond reconstruction
    /// `P(t, T; x, y) = (P(0, T) / P(0, t)) * exp(-G(t, T) * x - 0.5 * G(t, T)^2 * y)`.
    pub fn zero_coupon_bond<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        maturity: f64,
        x: T,
        y: T,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite()
                || !maturity.is_finite()
                || t < 0.0
                || maturity < 0.
                || maturity < t - 1e-12
                || !x.all_lanes_finite()
                || !y.all_lanes_finite()
            {
                return Err(RatesError::InvalidInput(
                    "invalid arguments to SvCheyetteModel::zero_coupon_bond".into(),
                ));
            }
            if maturity <= t {
                return Ok(T::one());
            }
            let p_t = curve.discount_factor(t);
            let p_u = curve.discount_factor(maturity);
            if !p_t.all_lanes_finite()
                || !p_u.all_lanes_finite()
                || p_t.val() <= 0.0
                || p_u.val() <= 0.0
            {
                return Err(RatesError::InvalidInput(
                    "non-positive discount factor in SvCheyetteModel::zero_coupon_bond".into(),
                ));
            }
            let g = self.g_factor(t, maturity);
            crate::sv_cheyette::affine_bond(p_t, p_u, -g * x - g * g * y * 0.5)
                .ok_or_else(|| RatesError::InvalidInput("unrepresentable SV-Cheyette bond".into()))
        })
    }

    /// Evaluates the time-`t` forward swap rate `S(t, x, y)` and time-`t` annuity `A(t, x, y)`
    /// for a swap with schedule `swap_times` (`swap_times[0] >= t`).
    pub fn swap_rate_and_annuity<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        swap_times: &[f64],
        x: T,
        y: T,
    ) -> Result<(T, T), RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            validate_swap_schedule(t, swap_times)?;
            if !x.all_lanes_finite() || !y.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite state (x, y) in swap_rate_and_annuity".into(),
                ));
            }
            let p0 = self.zero_coupon_bond(curve, t, swap_times[0], x, y)?;
            let mut ann = T::zero();
            let mut p_last = p0;
            for w in swap_times.windows(2) {
                let tau = w[1] - w[0];
                let pj = self.zero_coupon_bond(curve, t, w[1], x, y)?;
                ann += pj * tau;
                p_last = pj;
            }
            if !ann.all_lanes_finite() || ann.val() <= 0. {
                return Err(RatesError::InvalidInput(
                    "non-positive swap annuity in swap_rate_and_annuity".into(),
                ));
            }
            let rate = (p0 - p_last) / ann;
            if !rate.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite SV-Cheyette swap rate".into(),
                ));
            }
            Ok((rate, ann))
        })
    }
}

fn validate_swap_schedule(min_time: f64, swap_times: &[f64]) -> Result<(), RatesError> {
    if !min_time.is_finite()
        || min_time < 0.0
        || swap_times.len() < 2
        || swap_times.iter().any(|t| !t.is_finite())
        || swap_times.windows(2).any(|w| w[1] <= w[0])
        || swap_times[0] < min_time - 1e-12
    {
        return Err(RatesError::InvalidInput(
            "swap_times must be finite, strictly increasing, with at least 2 dates and swap_times[0] >= expiry".into(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Piterbarg Markovian Projection + Complex Riccati Lewis Swaption Engine
// ---------------------------------------------------------------------------

/// Piterbarg Markovian projection parameters mapping a European swaption under
/// `SvCheyetteModel` onto an effective time-dependent displaced-Heston swap-rate SDE
/// `dS_t = sqrt(V_t) * sigma_S(t) * (1 + alpha_eff * (S_t - S_0)) dW_t^A`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteSwapProjection<T: Real = f64> {
    pub forward_swap_rate: T,
    pub annuity: T,
    /// First swap-rate loading `q(T_0) = dS/dx|_{x=0,y=0}` at swap start `T_0`.
    pub swap_rate_slope_q0: T,
    /// Second swap-rate convexity `q_2(T_0) = d^2 S/dx^2|_{x=0,y=0}` at swap start `T_0`.
    pub swap_rate_convexity_q2: T,
    /// Pure bond-convexity linear skew `q_2(T_0) / q(T_0)^2`.
    pub bond_convexity_skew: T,
    /// Piterbarg variance-averaged effective linear swap-rate skew `alpha_bar`.
    pub effective_skew_alpha: T,
    /// Equivalent displaced-Heston beta `beta_bar = alpha_bar * S_0`.
    pub effective_beta: T,
    /// Equivalent ATM normal volatility `sqrt(total_normal_variance / T_e)`.
    pub effective_normal_vol: T,
    /// Equivalent ATM lognormal volatility `effective_normal_vol / S_0` (0 when `S_0 <= 0`).
    pub effective_lognormal_vol: T,
    /// Integrated annuity-measure swap-rate normal variance `w_tot = int_0^{T_e} E^A[V_t] sigma_S(t)^2 dt`.
    pub total_normal_variance: T,
}

struct BuiltProjection<T: Real> {
    projection: SvCheyetteSwapProjection<T>,
    segments: Vec<ProjectedSegment<T>>,
}

pub(super) fn swap_discount<T: Real>(
    curve: &impl YieldTermStructure<T>,
    t: f64,
) -> Result<T, RatesError> {
    let df = curve.discount_factor(t);
    if !df.all_lanes_finite() || df.val() <= 0.0 {
        return Err(RatesError::InvalidInput(
            "invalid discount factor on swap schedule".into(),
        ));
    }
    Ok(df)
}

/// Builds the Piterbarg Markovian projection and piecewise-constant Riccati segments over `[0, expiry]`.
fn build_swap_projection<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    expiry: f64,
    swap_times: &[f64],
) -> Result<BuiltProjection<T>, RatesError> {
    model.validate()?;
    if !expiry.is_finite() || expiry <= 0.0 {
        return Err(RatesError::InvalidInput(
            "swaption expiry must be finite and strictly positive".into(),
        ));
    }
    validate_swap_schedule(expiry, swap_times)?;

    let t0 = swap_times[0];
    let p_t0 = swap_discount(curve, t0)?;

    let m = swap_times.len() - 1;
    let mut ann = T::zero();
    let mut p_dates = Vec::with_capacity(m);
    let mut taus = Vec::with_capacity(m);
    let mut delta_g = Vec::with_capacity(m);
    for j in 0..m {
        let tau = swap_times[j + 1] - swap_times[j];
        let pj = swap_discount(curve, swap_times[j + 1])?;
        ann += pj * tau;
        p_dates.push(pj);
        taus.push(tau);
        delta_g.push(model.g_factor(t0, swap_times[j + 1]));
    }
    if !ann.all_lanes_finite() || ann.val() <= 0. {
        return Err(RatesError::InvalidInput(
            "non-positive initial swap annuity".into(),
        ));
    }

    let p_tm = p_dates[m - 1];
    let s0 = (p_t0 - p_tm) / ann;

    let mut d1_bar = T::zero();
    let mut d2_bar = T::zero();
    for j in 0..m {
        let wj = (p_dates[j] * taus[j]) / ann;
        let dg = delta_g[j];
        d1_bar += wj * dg;
        d2_bar += wj * dg * dg;
    }

    let dm = delta_g[m - 1];
    // Exact derivatives of S(T_0, x, 0) at x = 0:
    //   q(T_0)   = (G(T_0, T_m) * P(0, T_m)) / A_0 + S_0 * sum_j w_j G(T_0, T_j)
    //   q_2(T_0) = -(G(T_0, T_m)^2 * P(0, T_m)) / A_0 - S_0 * sum_j w_j G(T_0, T_j)^2 + 2 q(T_0) d1_bar
    // For any t <= T_0, q(t) = exp(-kappa*(T_0 - t)) * q(T_0) and q_2(t)/q(t)^2 = q_2(T_0)/q(T_0)^2.
    let q0 = (dm * p_tm) / ann + s0 * d1_bar;
    if !q0.all_lanes_finite() || q0.val() <= 1e-14 {
        return Err(RatesError::InvalidInput(
            "degenerate non-positive swap-rate slope q(T_0)".into(),
        ));
    }
    let q2 = -(dm * dm * p_tm) / ann - s0 * d2_bar + q0 * d1_bar * 2.0;
    let gamma_bond = q2 / (q0 * q0);

    let mut moments = ProjectionMoments::new(model.theta_v, model.epsilon_v, model.v0);
    for (seg_start, seg_end, n_sub, dt) in
        projection_intervals(expiry, model.pillars.iter().map(|p| p.time))
    {
        moments
            .segments
            .try_reserve(n_sub)
            .map_err(|_| RatesError::InvalidInput("Cheyette projection grid too large".into()))?;
        let (sig_r, b_r) = model.sigma_and_skew_at(seg_end);

        for sub in 0..n_sub {
            let ta = seg_start + sub as f64 * dt;
            let tb = seg_start + (sub + 1) as f64 * dt;
            let tm = 0.5 * (ta + tb);

            // Freeze the annuity drift at the midpoint. Integrate the product of
            // the two bond loadings and the expected CIR variance on the segment.
            let decay_mid = (-model.kappa * (t0 - tm)).exp();
            let g_bar_mid = model.g_factor(tm, t0) + decay_mid * d1_bar;
            let tilde_theta = model.theta_v + model.rho_xv * model.epsilon_v * g_bar_mid * sig_r;
            let step = moments.interval(dt, tilde_theta);
            let loading = sig_r * q0 * (-model.kappa * (t0 - tb)).exp();
            let var_s = loading * loading * step.weight(model.kappa * 2.);
            let alpha_mid =
                if var_s.val() == 0. || (b_r.val() == 0. && !b_r.has_nonzero_derivative_lanes()) {
                    gamma_bond
                } else {
                    b_r / (q0 * decay_mid) + gamma_bond
                };
            moments.advance(step, var_s, alpha_mid, model.rho_xv);
        }
    }

    let ProjectionMoments {
        segments,
        w_cum,
        skew_num,
        skew_den,
        ..
    } = moments;
    if !w_cum.all_lanes_finite()
        || w_cum.val() <= 0.0
        || !skew_den.all_lanes_finite()
        || !skew_num.all_lanes_finite()
    {
        return Err(RatesError::InvalidInput(
            "degenerate projected swap-rate variance in SV-Cheyette projection".into(),
        ));
    }
    let effective_skew_alpha = if skew_den.val() > 0. {
        skew_num / skew_den
    } else {
        gamma_bond
    };
    let effective_normal_vol = (w_cum / expiry).sqrt();
    let effective_beta = effective_skew_alpha * s0;
    let effective_lognormal_vol = if s0.val() > 0. {
        effective_normal_vol / s0
    } else {
        T::zero()
    };
    if ![
        s0,
        q2,
        gamma_bond,
        effective_skew_alpha,
        effective_beta,
        effective_normal_vol,
        effective_lognormal_vol,
    ]
    .iter()
    .all(Real::all_lanes_finite)
    {
        return Err(RatesError::InvalidInput(
            "non-finite SV-Cheyette swap projection".into(),
        ));
    }

    Ok(BuiltProjection {
        projection: SvCheyetteSwapProjection {
            forward_swap_rate: s0,
            annuity: ann,
            swap_rate_slope_q0: q0,
            swap_rate_convexity_q2: q2,
            bond_convexity_skew: gamma_bond,
            effective_skew_alpha,
            effective_beta,
            effective_normal_vol,
            effective_lognormal_vol,
            total_normal_variance: w_cum,
        },
        segments,
    })
}

/// Computes the Piterbarg Markovian projection diagnostics for a European swaption without pricing.
pub fn project_sv_cheyette_swaption<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    expiry: f64,
    swap_times: &[f64],
) -> Result<SvCheyetteSwapProjection<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let built = build_swap_projection(model, curve, expiry, swap_times)?;
        Ok(built.projection)
    })
}

/// European swaption specification for the SV-Cheyette Riccati-Lewis engine.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteEuropeanSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strike: T,
    pub is_payer: bool,
}

/// Valuation report from [`price_sv_cheyette_european_swaption`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteEuropeanSwaptionReport<T: Real = f64> {
    pub price: T,
    pub displaced_black_price: T,
    pub projection: SvCheyetteSwapProjection<T>,
}

/// Prices a strike strip of European swaptions sharing `(expiry, swap_times)` under
/// [`SvCheyetteModel`] via Piterbarg Markovian projection and strike-shared complex
/// Riccati-Lewis quadrature generically over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`).
#[allow(clippy::too_many_arguments)]
pub fn price_sv_cheyette_european_swaption_strip<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    notional: T,
    expiry: f64,
    swap_times: &[f64],
    strikes: &[T],
    is_payer: bool,
) -> Result<(SvCheyetteSwapProjection<T>, Vec<T>), RatesError> {
    TapeScope::rollback_on_err(|| {
        if !notional.all_lanes_finite() || notional.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "swaption notional must be finite and strictly positive".into(),
            ));
        }
        if strikes.is_empty() || strikes.iter().any(|k| !k.all_lanes_finite()) {
            return Err(RatesError::InvalidInput(
                "strikes must be non-empty and finite".into(),
            ));
        }
        let built = build_swap_projection(model, curve, expiry, swap_times)?;
        let proj = built.projection;
        let prices = ProjectedHeston {
            theta_v: model.theta_v,
            epsilon_v: model.epsilon_v,
            v0: model.v0,
            segments: &built.segments,
        }
        .price_strip::<32>(
            proj.forward_swap_rate,
            proj.effective_skew_alpha,
            proj.total_normal_variance,
            strikes,
            is_payer,
            [notional, proj.annuity],
        )
        .map_err(|msg| RatesError::InvalidInput(msg.into()))?;
        Ok((proj, prices))
    })
}

/// Prices a single European payer/receiver swaption under [`SvCheyetteModel`] via
/// Piterbarg Markovian projection and piecewise-analytic complex Heston Riccati-Lewis quadrature.
pub fn price_sv_cheyette_european_swaption<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    spec: &SvCheyetteEuropeanSwaptionSpec<T>,
) -> Result<SvCheyetteEuropeanSwaptionReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let (proj, prices) = price_sv_cheyette_european_swaption_strip(
            model,
            curve,
            spec.notional,
            spec.expiry,
            &spec.swap_times,
            &[spec.strike],
            spec.is_payer,
        )?;
        let displaced_black_price = displaced_black_option(
            proj.forward_swap_rate,
            spec.strike,
            proj.total_normal_variance.sqrt(),
            proj.effective_skew_alpha,
            spec.is_payer,
            [spec.notional, proj.annuity],
        );
        Ok(SvCheyetteEuropeanSwaptionReport {
            price: prices[0],
            displaced_black_price,
            projection: proj,
        })
    })
}

// ---------------------------------------------------------------------------
// 3. Sequential / Joint Swaption Smile Calibration with SVD-Guarded 1-/2-Pass IFT
// ---------------------------------------------------------------------------

/// Market European swaption smile calibration quote.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteSmileQuote<T: Real = f64> {
    pub notional: T,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strike: T,
    pub market_price: T,
    pub weight: f64,
    pub is_payer: bool,
}

impl<T: Real> SvCheyetteSmileQuote<T> {
    /// Builds a market price quote from an annual Bachelier normal volatility on `curve`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bachelier_vol<C: YieldTermStructure<T>>(
        curve: &C,
        notional: T,
        expiry: f64,
        swap_times: Vec<f64>,
        strike: T,
        normal_vol: T,
        weight: f64,
        is_payer: bool,
    ) -> Result<Self, RatesError> {
        TapeScope::rollback_on_err(|| {
            if !notional.all_lanes_finite()
                || notional.val() <= 0.0
                || !expiry.is_finite()
                || expiry <= 0.0
                || !strike.all_lanes_finite()
                || !normal_vol.all_lanes_finite()
                || normal_vol.val() < 0.0
                || !weight.is_finite()
                || weight <= 0.0
            {
                return Err(RatesError::InvalidInput(
                    "invalid inputs in SvCheyetteSmileQuote::from_bachelier_vol".into(),
                ));
            }
            validate_swap_schedule(expiry, &swap_times)?;
            let mut ann = T::zero();
            let start = swap_discount(curve, swap_times[0])?;
            let mut end = start;
            for w in swap_times.windows(2) {
                end = swap_discount(curve, w[1])?;
                ann += end * (w[1] - w[0]);
            }
            let market_price = bachelier_cash(
                notional,
                start - end,
                ann,
                strike,
                normal_vol,
                expiry,
                is_payer,
            )
            .ok_or_else(|| RatesError::InvalidInput("invalid Bachelier swaption quote".into()))?;
            Ok(Self {
                notional,
                expiry,
                swap_times,
                strike,
                market_price,
                weight,
                is_payer,
            })
        })
    }
}

/// Calibration strategy for [`calibrate_sv_cheyette_swaption_smile`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SvCheyetteCalibrationMode {
    /// Joint safeguarded Levenberg-Marquardt over all active parameters simultaneously.
    Joint,
    /// Sequential per-expiry bootstrap of `(sigma_k, b_k)` followed by global joint LM polish.
    SequentialThenJoint,
}

/// Configuration for [`calibrate_sv_cheyette_swaption_smile`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteCalibrationConfig<T: Real = f64> {
    pub kappa: T,
    pub theta_v: T,
    pub pillar_times: Vec<f64>,
    pub initial_sigmas: Vec<f64>,
    pub initial_skews: Vec<f64>,
    pub initial_epsilon_v: f64,
    pub initial_rho_xv: f64,
    pub calibrate_skews: bool,
    pub calibrate_epsilon_v: bool,
    pub calibrate_rho_xv: bool,
    pub mode: SvCheyetteCalibrationMode,
    pub tol: f64,
    pub max_iter: usize,
}

impl<T: Real> SvCheyetteCalibrationConfig<T> {
    /// Creates a standard configuration calibrating piecewise `(sigma_k, b_k)` and global `(epsilon_v, rho_xv)`.
    pub fn new(kappa: T, theta_v: T, pillar_times: Vec<f64>) -> Self {
        let n = pillar_times.len();
        Self {
            kappa,
            theta_v,
            pillar_times,
            initial_sigmas: vec![0.01; n],
            initial_skews: vec![0.0; n],
            initial_epsilon_v: 0.40,
            initial_rho_xv: -0.25,
            calibrate_skews: true,
            calibrate_epsilon_v: true,
            calibrate_rho_xv: true,
            mode: SvCheyetteCalibrationMode::SequentialThenJoint,
            tol: 1e-11,
            max_iter: 120,
        }
    }
}

/// Calibrated [`SvCheyetteModel`] lifted into generic `T: Real` via SVD-guarded 1-/2-pass IFT,
/// together with residual diagnostics and [`IftSystemSensitivity`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteCalibrationResult<T: Real = f64> {
    pub model: SvCheyetteModel<T>,
    pub rmse: f64,
    pub max_abs_error: f64,
    pub residuals: Vec<T>,
    pub sensitivity: IftSystemSensitivity,
    pub condition_number: f64,
}

impl<T: Real> SvCheyetteCalibrationConfig<T> {
    fn dim(&self) -> usize {
        self.pillar_times.len()
            + usize::from(self.calibrate_skews) * self.pillar_times.len()
            + usize::from(self.calibrate_epsilon_v)
            + usize::from(self.calibrate_rho_xv)
    }

    fn eps_index(&self) -> Option<usize> {
        self.calibrate_epsilon_v.then_some(
            self.pillar_times.len() + usize::from(self.calibrate_skews) * self.pillar_times.len(),
        )
    }

    fn rho_index(&self) -> Option<usize> {
        self.calibrate_rho_xv.then_some(
            self.pillar_times.len()
                + usize::from(self.calibrate_skews) * self.pillar_times.len()
                + usize::from(self.calibrate_epsilon_v),
        )
    }

    fn build_model<S: Real>(&self, kappa: S, theta_v: S, theta: &[S]) -> SvCheyetteModel<S> {
        let mut pillars = Vec::with_capacity(self.pillar_times.len());
        for k in 0..self.pillar_times.len() {
            let sigma = theta[k];
            let skew_b = if self.calibrate_skews {
                theta[self.pillar_times.len() + k]
            } else {
                S::from_f64(self.initial_skews[k])
            };
            pillars.push(SvCheyettePillar {
                time: self.pillar_times[k],
                sigma,
                skew_b,
            });
        }
        let epsilon_v = self
            .eps_index()
            .map(|idx| theta[idx])
            .unwrap_or_else(|| S::from_f64(self.initial_epsilon_v));
        let rho_xv = self
            .rho_index()
            .map(|idx| theta[idx])
            .unwrap_or_else(|| S::from_f64(self.initial_rho_xv));
        SvCheyetteModel::new(kappa, theta_v, epsilon_v, rho_xv, pillars)
    }
}

/// Groups quotes sharing identical `(expiry, swap_times, is_payer)` to evaluate each expiry smile strip
/// in a single Riccati-Lewis pass.
struct QuoteGroup {
    expiry: f64,
    swap_times: Vec<f64>,
    is_payer: bool,
    indices: Vec<usize>,
}

fn group_quotes<T: Real>(quotes: &[SvCheyetteSmileQuote<T>]) -> Vec<QuoteGroup> {
    let mut groups: Vec<QuoteGroup> = Vec::new();
    for (idx, q) in quotes.iter().enumerate() {
        if let Some(g) = groups.iter_mut().find(|g| {
            g.is_payer == q.is_payer && g.expiry == q.expiry && g.swap_times == q.swap_times
        }) {
            g.indices.push(idx);
        } else {
            groups.push(QuoteGroup {
                expiry: q.expiry,
                swap_times: q.swap_times.clone(),
                is_payer: q.is_payer,
                indices: vec![idx],
            });
        }
    }
    groups
}

fn eval_grouped_model_prices<S: Real, C: YieldTermStructure<S>>(
    model: &SvCheyetteModel<S>,
    curve: &C,
    groups: &[QuoteGroup],
    notionals: &[S],
    strikes: &[S],
) -> Result<Vec<S>, RatesError> {
    let mut out = vec![S::zero(); strikes.len()];
    for g in groups {
        let g_strikes: Vec<S> = g.indices.iter().map(|&i| strikes[i]).collect();
        let (_, unit_prices) = price_sv_cheyette_european_swaption_strip(
            model,
            curve,
            S::one(),
            g.expiry,
            &g.swap_times,
            &g_strikes,
            g.is_payer,
        )?;
        for (&quote_idx, unit_p) in g.indices.iter().zip(unit_prices) {
            out[quote_idx] = notionals[quote_idx] * unit_p;
        }
    }
    Ok(out)
}

/// Calibrates an [`SvCheyetteModel`] (`sigma_r(t_k)`, `b_r(t_k)`, `epsilon_v`, `rho_xv`) to
/// European swaption smile quotes using safeguarded Levenberg-Marquardt (optionally warm-started
/// by sequential per-expiry bootstrapping), and lifts exact 1st- and 2nd-order `<T: Real>`
/// sensitivities (`f64`, `Dual`, `Dual2`, `TapeVar`) through the converged optimality Jacobian
/// via SVD-guarded 1-/2-pass IFT wrapped in [`TapeScope::rollback_on_err`].
pub fn calibrate_sv_cheyette_swaption_smile<T: Real, C: YieldTermStructure<T>>(
    curve: &C,
    quotes: &[SvCheyetteSmileQuote<T>],
    cfg: &SvCheyetteCalibrationConfig<T>,
) -> Result<SvCheyetteCalibrationResult<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        // 1. Validate configuration and quotes before touching the solver.
        if !cfg.kappa.all_lanes_finite()
            || cfg.kappa.val() < 0.0
            || !cfg.theta_v.all_lanes_finite()
            || cfg.theta_v.val() <= 0.0
            || cfg.pillar_times.is_empty()
            || cfg.pillar_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || cfg.pillar_times.windows(2).any(|w| w[1] <= w[0])
            || cfg.initial_sigmas.len() != cfg.pillar_times.len()
            || cfg.initial_skews.len() != cfg.pillar_times.len()
            || cfg
                .initial_sigmas
                .iter()
                .any(|s| !s.is_finite() || *s <= 0.0)
            || cfg.initial_skews.iter().any(|b| !b.is_finite())
            || !cfg.initial_epsilon_v.is_finite()
            || cfg.initial_epsilon_v < 0.0
            || !cfg.initial_rho_xv.is_finite()
            || cfg.initial_rho_xv <= -1.0
            || cfg.initial_rho_xv >= 1.0
            || !cfg.tol.is_finite()
            || cfg.tol <= 0.0
            || cfg.max_iter == 0
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteCalibrationConfig".into(),
            ));
        }

        let p_dim = cfg.dim();
        let m_quotes = quotes.len();
        if m_quotes < p_dim {
            return Err(RatesError::InvalidInput(format!(
                "calibrate_sv_cheyette_swaption_smile requires at least {p_dim} quotes, got {m_quotes}"
            )));
        }
        for q in quotes {
            if !q.notional.all_lanes_finite()
                || q.notional.val() <= 0.0
                || !q.expiry.is_finite()
                || q.expiry <= 0.0
                || !q.strike.all_lanes_finite()
                || !q.market_price.all_lanes_finite()
                || q.market_price.val() < 0.
                || !q.weight.is_finite()
                || q.weight <= 0.0
            {
                return Err(RatesError::InvalidInput(
                    "invalid quote in calibrate_sv_cheyette_swaption_smile".into(),
                ));
            }
            validate_swap_schedule(q.expiry, &q.swap_times)?;
        }

        let groups = group_quotes(quotes);
        let primal_curve = PrimalCurveRef {
            curve,
            _marker: std::marker::PhantomData,
        };
        let kappa0 = cfg.kappa.val();
        let theta_v0 = cfg.theta_v.val();
        let calibration = Calibration::new(
            quotes.iter().map(|q| (q.market_price, q.weight)),
            RatesError::InvalidInput,
        );

        // Smooth interior parameter transforms for safeguarded LM:
        //   sigma_k   = SIGMA_FLOOR + exp(u)          in (1e-7, +inf)
        //   skew_b_k  = SKEW_BOUND * tanh(u / 50.0)   in (-250, +250)
        //   epsilon_v = EPS_FLOOR + exp(u)            in (1e-6, +inf)
        //   rho_xv    = RHO_BOUND * tanh(u)           in (-0.995, +0.995)
        const SIGMA_FLOOR: f64 = 1e-7;
        const EPS_FLOOR: f64 = 1e-6;
        const SKEW_BOUND: f64 = 250.0;
        const SKEW_SCALE: f64 = 50.0;
        const RHO_BOUND: f64 = 0.995;

        let map_u_to_phys_dual = |u: Dual<8>, idx: usize| -> Dual<8> {
            if idx < cfg.pillar_times.len() {
                u.max_val(Dual::from_value(-20.0))
                    .min_val(Dual::from_value(2.0))
                    .exp()
                    + SIGMA_FLOOR
            } else if cfg.calibrate_skews && idx < 2 * cfg.pillar_times.len() {
                let s = (u / SKEW_SCALE)
                    .max_val(Dual::from_value(-8.0))
                    .min_val(Dual::from_value(8.0));
                let e2 = (s * 2.0).exp();
                ((e2 - 1.0) / (e2 + 1.0)) * SKEW_BOUND
            } else if cfg.eps_index() == Some(idx) {
                u.max_val(Dual::from_value(-18.0))
                    .min_val(Dual::from_value(3.0))
                    .exp()
                    + EPS_FLOOR
            } else {
                let s = u
                    .max_val(Dual::from_value(-8.0))
                    .min_val(Dual::from_value(8.0));
                let e2 = (s * 2.0).exp();
                ((e2 - 1.0) / (e2 + 1.0)) * RHO_BOUND
            }
        };

        let map_u_to_phys_f64 = |u: f64, idx: usize| -> f64 {
            if idx < cfg.pillar_times.len() {
                u.clamp(-20.0, 2.0).exp() + SIGMA_FLOOR
            } else if cfg.calibrate_skews && idx < 2 * cfg.pillar_times.len() {
                SKEW_BOUND * (u / SKEW_SCALE).clamp(-8.0, 8.0).tanh()
            } else if cfg.eps_index() == Some(idx) {
                u.clamp(-18.0, 3.0).exp() + EPS_FLOOR
            } else {
                RHO_BOUND * u.clamp(-8.0, 8.0).tanh()
            }
        };

        let phys_to_u = |val: f64, idx: usize| -> f64 {
            if idx < cfg.pillar_times.len() {
                (val - SIGMA_FLOOR).max(1e-7).ln().clamp(-18.0, 1.5)
            } else if cfg.calibrate_skews && idx < 2 * cfg.pillar_times.len() {
                let ratio = (val / SKEW_BOUND).clamp(-0.999, 0.999);
                SKEW_SCALE * ratio.atanh()
            } else if cfg.eps_index() == Some(idx) {
                (val - EPS_FLOOR).max(1e-6).ln().clamp(-16.0, 2.5)
            } else {
                (val / RHO_BOUND).clamp(-0.999, 0.999).atanh()
            }
        };

        let mut cur_sigmas = cfg.initial_sigmas.clone();
        let mut cur_skews = cfg.initial_skews.clone();
        let cur_eps = cfg.initial_epsilon_v;
        let cur_rho = cfg.initial_rho_xv;

        // 2. Optional sequential per-expiry bootstrap for multi-pillar term structures.
        if cfg.mode == SvCheyetteCalibrationMode::SequentialThenJoint && cfg.pillar_times.len() > 1
        {
            for k in 0..cfg.pillar_times.len() {
                let t_lo = if k == 0 { 0.0 } else { cfg.pillar_times[k - 1] };
                let t_hi = cfg.pillar_times[k];
                let sub_quotes: Vec<_> = quotes
                    .iter()
                    .filter(|q| q.expiry > t_lo + 1e-12 && q.expiry <= t_hi + 1e-12)
                    .cloned()
                    .collect();
                if sub_quotes.is_empty() {
                    continue;
                }
                let fit_skew = cfg.calibrate_skews && sub_quotes.len() >= 2;
                let local = Calibration::new(
                    sub_quotes.iter().map(|q| (q.market_price, q.weight)),
                    RatesError::InvalidInput,
                );
                let sub_groups = group_quotes(&sub_quotes);
                let sub_not: Vec<Dual<8>> = sub_quotes
                    .iter()
                    .map(|q| Dual::from_value(q.notional.val()))
                    .collect();
                let sub_str: Vec<Dual<8>> = sub_quotes
                    .iter()
                    .map(|q| Dual::from_value(q.strike.val()))
                    .collect();

                let skew_idx = cfg.pillar_times.len() + k;
                let mut u_loc = vec![phys_to_u(cur_sigmas[k], k)];
                if fit_skew {
                    u_loc.push(phys_to_u(cur_skews[k], skew_idx));
                }
                if let Ok(u_fit) = local.solve(
                    u_loc,
                    |u| {
                        let sig_k = map_u_to_phys_dual(u[0], k);
                        let skew_k = if fit_skew {
                            map_u_to_phys_dual(u[1], skew_idx)
                        } else {
                            Dual::from_value(cur_skews[k])
                        };
                        let pillars: Vec<SvCheyettePillar<Dual<8>>> = (0..cfg.pillar_times.len())
                            .map(|j| {
                                let (sig, b) = if j == k {
                                    (sig_k, skew_k)
                                } else {
                                    (
                                        Dual::from_value(cur_sigmas[j]),
                                        Dual::from_value(cur_skews[j]),
                                    )
                                };
                                SvCheyettePillar {
                                    time: cfg.pillar_times[j],
                                    sigma: sig,
                                    skew_b: b,
                                }
                            })
                            .collect();
                        let mdl = SvCheyetteModel::new(
                            Dual::from_value(kappa0),
                            Dual::from_value(theta_v0),
                            Dual::from_value(cur_eps),
                            Dual::from_value(cur_rho),
                            pillars,
                        );
                        eval_grouped_model_prices(
                            &mdl,
                            &primal_curve,
                            &sub_groups,
                            &sub_not,
                            &sub_str,
                        )
                    },
                    cfg.tol.max(1e-8),
                    35,
                ) {
                    cur_sigmas[k] = map_u_to_phys_f64(u_fit[0], k);
                    if fit_skew {
                        cur_skews[k] = map_u_to_phys_f64(u_fit[1], skew_idx);
                    }
                }
            }
        }

        // 3. Joint safeguarded Levenberg-Marquardt across all active parameters.
        let mut init_u = Vec::with_capacity(p_dim);
        for &sig in &cur_sigmas {
            init_u.push(phys_to_u(sig, init_u.len()));
        }
        if cfg.calibrate_skews {
            for &b in &cur_skews {
                init_u.push(phys_to_u(b, init_u.len()));
            }
        }
        if cfg.calibrate_epsilon_v {
            init_u.push(phys_to_u(cur_eps, init_u.len()));
        }
        if cfg.calibrate_rho_xv {
            init_u.push(phys_to_u(cur_rho, init_u.len()));
        }

        let notionals_d8: Vec<_> = quotes
            .iter()
            .map(|q| Dual::from_value(q.notional.val()))
            .collect();
        let strikes_d8: Vec<_> = quotes
            .iter()
            .map(|q| Dual::from_value(q.strike.val()))
            .collect();
        let eval_d8 = |theta: &[Dual<8>]| {
            let mdl = cfg.build_model(Dual::from_value(kappa0), Dual::from_value(theta_v0), theta);
            eval_grouped_model_prices(&mdl, &primal_curve, &groups, &notionals_d8, &strikes_d8)
        };
        let sol = calibration
            .solve(
                init_u,
                |u| {
                    let theta: Vec<_> = u
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| map_u_to_phys_dual(v, i))
                        .collect();
                    eval_d8(&theta)
                },
                cfg.tol,
                cfg.max_iter,
            )
            .map_err(|e| {
                RatesError::InvalidInput(format!("SV-Cheyette LM calibration failed: {e}"))
            })?;
        let theta = sol
            .iter()
            .enumerate()
            .map(|(i, &v)| map_u_to_phys_f64(v, i))
            .collect();

        let is_feasible_phys = |th: &[f64]| -> bool {
            for &sig in th.iter().take(cfg.pillar_times.len()) {
                if !sig.is_finite() || sig <= 1e-8 {
                    return false;
                }
            }
            if let Some(idx) = cfg.eps_index()
                && (!th[idx].is_finite() || th[idx] < 0.0)
            {
                return false;
            }
            if let Some(idx) = cfg.rho_index()
                && (!th[idx].is_finite() || th[idx].abs() >= 0.999)
            {
                return false;
            }
            th.iter().all(|v| v.is_finite())
        };

        let notionals_d2: Vec<_> = quotes
            .iter()
            .map(|q| Dual2::from_value(q.notional.val()))
            .collect();
        let strikes_d2: Vec<_> = quotes
            .iter()
            .map(|q| Dual2::from_value(q.strike.val()))
            .collect();
        let fit = calibration.polish::<2>(theta, cfg.tol, is_feasible_phys, eval_d8, |theta| {
            let mdl = cfg.build_model(
                Dual2::from_value(kappa0),
                Dual2::from_value(theta_v0),
                theta,
            );
            eval_grouped_model_prices(&mdl, &primal_curve, &groups, &notionals_d2, &strikes_d2)
        })?;

        let notionals_t: Vec<T> = quotes.iter().map(|q| q.notional).collect();
        let strikes_t: Vec<T> = quotes.iter().map(|q| q.strike).collect();
        let any_curve_deriv = TapeScope::probe(|| {
            groups.iter().any(|g| {
                g.swap_times
                    .iter()
                    .any(|&ts| curve.discount_factor(ts).has_nonzero_derivative_lanes())
            })
        });
        let live_non_market_inputs = cfg.kappa.has_nonzero_derivative_lanes()
            || cfg.theta_v.has_nonzero_derivative_lanes()
            || any_curve_deriv
            || quotes.iter().any(|q| {
                q.strike.has_nonzero_derivative_lanes() || q.notional.has_nonzero_derivative_lanes()
            });

        let curve_j1 = JetCurve {
            inner: curve,
            _marker: std::marker::PhantomData,
        };
        let notionals_j1: Vec<_> = notionals_t.iter().copied().map(Jet1::constant).collect();
        let strikes_j1: Vec<_> = strikes_t.iter().copied().map(Jet1::constant).collect();
        let theta = calibration.lift(
            &fit,
            live_non_market_inputs,
            |theta| {
                let mdl = cfg.build_model(cfg.kappa, cfg.theta_v, theta);
                eval_grouped_model_prices(&mdl, curve, &groups, &notionals_t, &strikes_t)
            },
            |theta| {
                let mdl = cfg.build_model(
                    Jet1::constant(cfg.kappa),
                    Jet1::constant(cfg.theta_v),
                    theta,
                );
                eval_grouped_model_prices(&mdl, &curve_j1, &groups, &notionals_j1, &strikes_j1)
            },
            |theta| {
                let v = PriceJet::from_f64;
                let mdl = cfg.build_model(v(kappa0), v(theta_v0), theta);
                let cast = |xs: &[T]| xs.iter().map(|x| v(x.val())).collect::<Vec<_>>();
                eval_grouped_model_prices(
                    &mdl,
                    &primal_curve,
                    &groups,
                    &cast(&notionals_t),
                    &cast(&strikes_t),
                )
            },
        )?;
        let final_model = cfg.build_model(cfg.kappa, cfg.theta_v, &theta);
        let final_pvs =
            eval_grouped_model_prices(&final_model, curve, &groups, &notionals_t, &strikes_t)?;
        let (residuals, rmse, max_abs_error) = calibration.diagnostics(&final_pvs)?;
        Ok(SvCheyetteCalibrationResult {
            model: final_model,
            rmse,
            max_abs_error,
            residuals,
            sensitivity: fit.sensitivity,
            condition_number: fit.condition_number,
        })
    })
}

// ---------------------------------------------------------------------------
// 4. 2D (x, V) Hundsdorfer-Verwer ADI PDE Engine for Bermudan Swaptions & CMS
// ---------------------------------------------------------------------------

/// Configuration for the 2D `(x, V)` Hundsdorfer-Verwer ADI PDE solver with
/// sinh-clustered non-uniform grids and Rannacher implicit-Euler damping.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteAdiConfig {
    /// Number of spatial nodes in the short-rate state `x` (odd recommended so `x = 0` is an exact node).
    pub n_x: usize,
    /// Number of spatial nodes in the CIR variance state `V`.
    pub n_v: usize,
    /// Target backward time steps per year.
    pub time_steps_per_year: usize,
    /// Minimum total time steps across the pricing horizon.
    pub min_time_steps: usize,
    /// Number of Rannacher implicit-Euler half-steps at terminal maturity and each Bermudan exercise date.
    pub rannacher_steps: usize,
    /// Half-width of the `x`-grid in terminal standard deviations.
    pub x_std_width: f64,
    /// Relative sinh clustering parameter in `x` around `0`.
    pub x_clustering: f64,
    /// Absolute sinh clustering parameter in `V` around `V_0`.
    pub v_clustering: f64,
    /// Hundsdorfer-Verwer implicit parameter `theta` (default `0.5 + sqrt(3)/6`).
    pub hv_theta: f64,
    /// Hundsdorfer-Verwer corrector weight `mu` (default `0.5`).
    pub hv_mu: f64,
}

impl Default for SvCheyetteAdiConfig {
    fn default() -> Self {
        Self {
            n_x: 51,
            n_v: 25,
            time_steps_per_year: 24,
            min_time_steps: 24,
            rannacher_steps: 2,
            x_std_width: 6.0,
            x_clustering: 0.25,
            v_clustering: 0.35,
            hv_theta: 0.5 + 3.0_f64.sqrt() / 6.0,
            hv_mu: 0.5,
        }
    }
}

impl SvCheyetteAdiConfig {
    fn time_grid<T: Real>(
        &self,
        model: &SvCheyetteModel<T>,
        events: &[f64],
    ) -> Result<Vec<f64>, RatesError> {
        self.validate()?;
        build_time_grid(
            events,
            model.pillars.iter().map(|p| p.time),
            self.time_steps_per_year,
            self.min_time_steps,
            usize::MAX,
        )
        .ok_or_else(|| RatesError::InvalidInput("SV-Cheyette time grid too large".into()))
    }

    fn validate(&self) -> Result<(), RatesError> {
        if self.n_x < 5
            || self.n_v < 5
            || self.time_steps_per_year == 0
            || self.min_time_steps == 0
            || !self.x_std_width.is_finite()
            || self.x_std_width <= 1.0
            || !self.x_clustering.is_finite()
            || self.x_clustering <= 0.0
            || !self.v_clustering.is_finite()
            || self.v_clustering <= 0.0
            || !self.hv_theta.is_finite()
            || self.hv_theta <= 0.0
            || self.hv_theta > 1.0
            || !self.hv_mu.is_finite()
            || !(0.0..=1.0).contains(&self.hv_mu)
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteAdiConfig".into(),
            ));
        }
        Ok(())
    }
}

/// Reusable 2D `(x, V)` Hundsdorfer-Verwer ADI PDE solver workspace generic in `<T: Real>`.
struct SvCheyetteAdiSolver<T: Real> {
    x_grid: NonUniformGrid1D,
    v_grid: NonUniformGrid1D,
    /// Time-independent V-direction tridiagonal operator `A_2`.
    a2: TridiagOp<T>,
    hv_theta: f64,
    hv_mu: f64,
    rannacher_steps: usize,
}

impl<T: Real> SvCheyetteAdiSolver<T> {
    fn new(
        model: &SvCheyetteModel<T>,
        horizon: f64,
        cfg: &SvCheyetteAdiConfig,
    ) -> Result<Self, RatesError> {
        let y_max = model.deterministic_y_bar(horizon).val().max(1e-12);
        let sig_x = y_max.sqrt();
        let th_v = model.theta_v.val();
        let eps_v = model.epsilon_v.val();

        let n = cfg
            .n_x
            .checked_mul(cfg.n_v)
            .ok_or_else(|| RatesError::InvalidInput("SV-Cheyette grid size overflow".into()))?;
        if std::alloc::Layout::array::<T>(n).is_err() {
            return Err(RatesError::InvalidInput(
                "SV-Cheyette grid too large".into(),
            ));
        }
        // Inflate x-range slightly for stochastic-volatility kurtosis and skew.
        let kurt_boost = (1.0 + 0.5 * eps_v * eps_v / th_v.max(0.25)).sqrt();
        let x_max = quantize((cfg.x_std_width * sig_x * kurt_boost).max(0.02));
        let x_grid = NonUniformGrid1D::build_sinh_x(cfg.n_x, x_max, cfg.x_clustering);

        let v_grid = NonUniformGrid1D::variance(
            cfg.n_v,
            model.v0,
            th_v,
            model.epsilon_v,
            horizon,
            cfg.v_clustering,
        );
        let a2 = v_grid.variance_operator(model.theta_v, model.epsilon_v);
        Ok(Self {
            x_grid,
            v_grid,
            a2,
            hv_theta: cfg.hv_theta,
            hv_mu: cfg.hv_mu,
            rannacher_steps: cfg.rannacher_steps,
        })
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        j * self.x_grid.nodes.len() + i
    }

    /// Builds the `x`-operator `A_1(t, V_j)` for every `V_j` slice at midpoint time `t_mid`.
    fn build_a1_slices(
        &self,
        model: &SvCheyetteModel<T>,
        t_mid: f64,
        (sig_r, b_r): (T, T),
    ) -> (Vec<TridiagOp<T>>, Vec<T>) {
        let nx = self.x_grid.nodes.len();
        let y_bar = model.deterministic_y_bar(t_mid);

        // Local-vol factor g_i = sigma_r * max(1 + b_r * x_i, 0) at each x_i.
        let mut loc_vol = Vec::with_capacity(nx);
        let mut loc_var = Vec::with_capacity(nx);
        for &xi in &self.x_grid.nodes {
            let lin = T::one() + b_r * xi;
            let gv = if lin.val() > 0.0 {
                sig_r * lin
            } else {
                T::zero()
            };
            loc_vol.push(gv);
            loc_var.push(gv * gv);
        }

        let a1_per_v = self
            .v_grid
            .nodes
            .iter()
            .map(|&v| {
                self.x_grid
                    .rate_operator(model.kappa, y_bar, 0.5 * v, false, |i| loc_var[i])
            })
            .collect();
        (a1_per_v, loc_vol)
    }

    /// Applies `out = A_0 u = rho_xv * eps_v * V * loc_vol(x) * d^2 u / (dx dV)` on interior nodes.
    fn apply_a0(&self, model: &SvCheyetteModel<T>, loc_vol: &[T], u: &[T], out: &mut [T]) {
        let nx = self.x_grid.nodes.len();
        let nv = self.v_grid.nodes.len();
        out.fill(T::zero());
        let rho_eps = model.rho_xv * model.epsilon_v;
        if rho_eps.val().abs() <= 1e-18 && !rho_eps.has_nonzero_derivative_lanes() {
            return;
        }
        for j in 1..nv - 1 {
            let vj = self.v_grid.nodes[j];
            let dv_lo = self.v_grid.d1_lo[j];
            let dv_di = self.v_grid.d1_di[j];
            let dv_up = self.v_grid.d1_up[j];
            let row_m = (j - 1) * nx;
            let row_0 = j * nx;
            let row_p = (j + 1) * nx;
            let rho_eps_v = rho_eps * vj;
            for i in 1..nx - 1 {
                let coeff = rho_eps_v * loc_vol[i];
                let dx_lo = self.x_grid.d1_lo[i];
                let dx_di = self.x_grid.d1_di[i];
                let dx_up = self.x_grid.d1_up[i];

                let du_dx_m =
                    u[row_m + i - 1] * dx_lo + u[row_m + i] * dx_di + u[row_m + i + 1] * dx_up;
                let du_dx_0 =
                    u[row_0 + i - 1] * dx_lo + u[row_0 + i] * dx_di + u[row_0 + i + 1] * dx_up;
                let du_dx_p =
                    u[row_p + i - 1] * dx_lo + u[row_p + i] * dx_di + u[row_p + i + 1] * dx_up;

                out[row_0 + i] = coeff * (du_dx_m * dv_lo + du_dx_0 * dv_di + du_dx_p * dv_up);
            }
        }
    }

    /// Advances `u` backward by one Douglas implicit-Euler Rannacher step (`theta = 1.0`).
    fn step_rannacher(
        &self,
        model: &SvCheyetteModel<T>,
        pillar: (T, T),
        t_mid: f64,
        dt: f64,
        u: &mut [T],
    ) {
        let n = u.len();
        let (a1_per_v, loc_vol) = self.build_a1_slices(model, t_mid, pillar);
        let mut a0_u = vec![T::zero(); n];
        let mut a2_u = vec![T::zero(); n];
        self.apply_a0(model, &loc_vol, u, &mut a0_u);
        self.a2.apply_variance(u, &mut a2_u);

        let mut rhs1 = vec![T::zero(); n];
        for k in 0..n {
            // Y_0 - dt * A_1 u = u + dt * (A_0 u + A_2 u)
            rhs1[k] = u[k] + (a0_u[k] + a2_u[k]) * dt;
        }
        let mut y1 = vec![T::zero(); n];
        TridiagOp::solve_rows(&a1_per_v, dt, &rhs1, &mut y1);

        let mut rhs2 = vec![T::zero(); n];
        for k in 0..n {
            rhs2[k] = y1[k] - a2_u[k] * dt;
        }
        self.a2.solve_variance(dt, &rhs2, u);
    }

    /// Advances `u` backward by one full Hundsdorfer-Verwer ADI step `(hv_theta, hv_mu)`.
    fn step_hv(
        &self,
        model: &SvCheyetteModel<T>,
        pillar: (T, T),
        t_mid: f64,
        dt: f64,
        u: &mut [T],
    ) {
        let n = u.len();
        let (a1_per_v, loc_vol) = self.build_a1_slices(model, t_mid, pillar);
        let mut a0_u = vec![T::zero(); n];
        let mut a1_u = vec![T::zero(); n];
        let mut a2_u = vec![T::zero(); n];
        self.apply_a0(model, &loc_vol, u, &mut a0_u);
        TridiagOp::apply_rows(&a1_per_v, u, &mut a1_u);
        self.a2.apply_variance(u, &mut a2_u);

        let theta_dt = self.hv_theta * dt;
        let mut y0 = vec![T::zero(); n];
        let mut rhs1 = vec![T::zero(); n];
        for k in 0..n {
            y0[k] = u[k] + (a0_u[k] + a1_u[k] + a2_u[k]) * dt;
            rhs1[k] = y0[k] - a1_u[k] * theta_dt;
        }
        let mut y1 = vec![T::zero(); n];
        TridiagOp::solve_rows(&a1_per_v, theta_dt, &rhs1, &mut y1);

        let mut rhs2 = vec![T::zero(); n];
        for k in 0..n {
            rhs2[k] = y1[k] - a2_u[k] * theta_dt;
        }
        let mut y2 = vec![T::zero(); n];
        self.a2.solve_variance(theta_dt, &rhs2, &mut y2);

        // Corrector stage (mu = 0.5).
        let mut diff = vec![T::zero(); n];
        for k in 0..n {
            diff[k] = y2[k] - u[k];
        }
        let mut a0_d = vec![T::zero(); n];
        let mut a1_d = vec![T::zero(); n];
        let mut a2_d = vec![T::zero(); n];
        self.apply_a0(model, &loc_vol, &diff, &mut a0_d);
        TridiagOp::apply_rows(&a1_per_v, &diff, &mut a1_d);
        self.a2.apply_variance(&diff, &mut a2_d);

        let mu_dt = self.hv_mu * dt;
        let mut rhs3 = vec![T::zero(); n];
        for k in 0..n {
            let y0_tilde = y0[k] + (a0_d[k] + a1_d[k] + a2_d[k]) * mu_dt;
            let a1_y2 = a1_u[k] + a1_d[k];
            rhs3[k] = y0_tilde - a1_y2 * theta_dt;
        }
        let mut y1_tilde = vec![T::zero(); n];
        TridiagOp::solve_rows(&a1_per_v, theta_dt, &rhs3, &mut y1_tilde);

        let mut rhs4 = vec![T::zero(); n];
        for k in 0..n {
            let a2_y2 = a2_u[k] + a2_d[k];
            rhs4[k] = y1_tilde[k] - a2_y2 * theta_dt;
        }
        self.a2.solve_variance(theta_dt, &rhs4, u);
    }

    /// Interpolates the 2D grid at `(x = 0, V = v0)` using 3-point Lagrange interpolation in both axes,
    /// keeping `<T: Real>` derivative lanes with respect to `v0` live.
    fn eval_at_origin(&self, u: &[T], v0: T) -> T {
        let wx = interp_weights_1d_ad(&self.x_grid.nodes, T::zero());
        let wv = interp_weights_1d_ad(&self.v_grid.nodes, v0);
        let mut acc = T::zero();
        for &(j, wj) in &wv[..self.v_grid.nodes.len().min(3)] {
            for &(i, wi) in &wx {
                acc += u[self.idx(i, j)] * (wi * wj);
            }
        }
        acc
    }

    fn advance_step(
        &self,
        model: &SvCheyetteModel<T>,
        t0: f64,
        t1: f64,
        damping_left: &mut usize,
        u: &mut [T],
    ) {
        let dt = t1 - t0;
        let pillar = model.sigma_and_skew_at(t1);
        if *damping_left > 0 {
            let half_dt = 0.5 * dt;
            self.step_rannacher(model, pillar, t1 - 0.5 * half_dt, half_dt, u);
            self.step_rannacher(model, pillar, t0 + 0.5 * half_dt, half_dt, u);
            *damping_left -= 1;
        } else {
            self.step_hv(model, pillar, 0.5 * (t0 + t1), dt, u);
        }
    }

    fn evolve_european(&self, model: &SvCheyetteModel<T>, time_grid: &[f64], u: &mut [T]) {
        let mut damping_left = self.rannacher_steps;
        for w in time_grid.windows(2).rev() {
            self.advance_step(model, w[0], w[1], &mut damping_left, u);
        }
    }
}

/// Co-terminal Bermudan swaption specification (also supports single-exercise European swaptions).
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteBermudanSpec<T: Real = f64> {
    pub notional: T,
    /// Strictly increasing positive exercise times `0 < T_{e,1} < ... < T_{e,L}`.
    pub exercise_times: Vec<f64>,
    /// Underlying swap schedule `T_0 < T_1 < ... < T_m`; exercising at `T_{e,l}` enters the
    /// remaining swap tail starting at the first `T_s >= T_{e,l} - 1e-12`.
    pub swap_times: Vec<f64>,
    pub strike: T,
    pub is_payer: bool,
}

impl<T: Real> SvCheyetteBermudanSpec<T> {
    fn validate(&self) -> Result<Vec<usize>, RatesError> {
        if !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.0
            || !self.strike.all_lanes_finite()
            || self.exercise_times.is_empty()
            || self
                .exercise_times
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.0)
            || self.exercise_times.windows(2).any(|w| w[1] <= w[0])
            || self.swap_times.len() < 2
            || self.swap_times.iter().any(|t| !t.is_finite())
            || self.swap_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteBermudanSpec".into(),
            ));
        }
        let mut start_indices = Vec::with_capacity(self.exercise_times.len());
        let last_swap = *self.swap_times.last().unwrap();
        for &te in &self.exercise_times {
            let s_idx = self
                .swap_times
                .iter()
                .position(|&ts| ts >= te - 1e-12)
                .ok_or_else(|| {
                    RatesError::InvalidInput(
                        "exercise time occurs after final swap payment date".into(),
                    )
                })?;
            if s_idx + 1 >= self.swap_times.len() || self.swap_times[s_idx] >= last_swap - 1e-12 {
                return Err(RatesError::InvalidInput(
                    "exercise time leaves no remaining swap accrual periods".into(),
                ));
            }
            start_indices.push(s_idx);
        }
        Ok(start_indices)
    }
}

/// Valuation report from [`price_sv_cheyette_bermudan_adi`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteBermudanAdiReport<T: Real = f64> {
    pub price: T,
    pub n_x: usize,
    /// Realized variance grid size, one for constant variance without active variance risk.
    pub n_v: usize,
    pub n_time_steps: usize,
}

/// Evaluates curve-deflated immediate exercise payoff `P(0, t_ex) * E_l(x)` at `(t_ex, x, y_bar)`.
#[allow(clippy::too_many_arguments)]
fn deflated_swap_exercise_payoff<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    t_ex: f64,
    swap_tail: &[f64],
    notional: T,
    strike: T,
    is_payer: bool,
    x: f64,
    y_bar: T,
) -> T {
    let g0 = model.g_factor(t_ex, swap_tail[0]);
    let p_tilde_0 = curve.discount_factor(swap_tail[0]) * (-g0 * x - g0 * g0 * y_bar * 0.5).exp();
    let mut ann_tilde = T::zero();
    let mut p_tilde_m = p_tilde_0;
    for w in swap_tail.windows(2) {
        let tau = w[1] - w[0];
        let gj = model.g_factor(t_ex, w[1]);
        let pt = curve.discount_factor(w[1]) * (-gj * x - gj * gj * y_bar * 0.5).exp();
        ann_tilde += pt * tau;
        p_tilde_m = pt;
    }
    let raw = p_tilde_0 - p_tilde_m - strike * ann_tilde;
    let signed = if is_payer { raw } else { -raw };
    notional * signed.max_val(T::zero())
}

/// Prices a European or co-terminal Bermudan swaption under [`SvCheyetteModel`] via the
/// 2D `(x, V)` Hundsdorfer-Verwer ADI PDE solver with Rannacher damping and deterministic
/// `y_bar(t)` closure, generically over `T: Real`.
pub fn price_sv_cheyette_bermudan_adi<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    spec: &SvCheyetteBermudanSpec<T>,
    cfg: &SvCheyetteAdiConfig,
) -> Result<SvCheyetteBermudanAdiReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        let start_indices = spec.validate()?;
        let horizon = *spec.exercise_times.last().unwrap();

        let time_grid = cfg.time_grid(model, &spec.exercise_times)?;
        let (_, ex_at_step) = event_steps(&time_grid, &spec.exercise_times).ok_or_else(|| {
            RatesError::InvalidInput("colliding SV-Cheyette exercise times".into())
        })?;
        let solver = SvCheyetteAdiSolver::new(model, horizon, cfg)?;
        let nx = solver.x_grid.nodes.len();
        let nv = solver.v_grid.nodes.len();
        let mut u = vec![T::zero(); nx * nv];

        // Terminal payoff at final exercise date T_{e,L}.
        let last_ex = spec.exercise_times.len() - 1;
        let last_tail = &spec.swap_times[start_indices[last_ex]..];
        let y_last = model.deterministic_y_bar(horizon);
        for i in 0..nx {
            let pay_i = deflated_swap_exercise_payoff(
                model,
                curve,
                horizon,
                last_tail,
                spec.notional,
                spec.strike,
                spec.is_payer,
                solver.x_grid.nodes[i],
                y_last,
            );
            for j in 0..nv {
                u[solver.idx(i, j)] = pay_i;
            }
        }

        let mut damping_left = solver.rannacher_steps;
        for step in (0..time_grid.len() - 1).rev() {
            solver.advance_step(
                model,
                time_grid[step],
                time_grid[step + 1],
                &mut damping_left,
                &mut u,
            );

            if let Some(ex_idx) = ex_at_step[step]
                && ex_idx < last_ex
            {
                let te = spec.exercise_times[ex_idx];
                let tail = &spec.swap_times[start_indices[ex_idx]..];
                let y_ex = model.deterministic_y_bar(te);
                for i in 0..nx {
                    let pay_i = deflated_swap_exercise_payoff(
                        model,
                        curve,
                        te,
                        tail,
                        spec.notional,
                        spec.strike,
                        spec.is_payer,
                        solver.x_grid.nodes[i],
                        y_ex,
                    );
                    for j in 0..nv {
                        let idx = solver.idx(i, j);
                        u[idx] = u[idx].max_val(pay_i);
                    }
                }
                damping_left = solver.rannacher_steps;
            }
        }

        let price = solver.eval_at_origin(&u, model.v0);
        if !price.all_lanes_finite() {
            return Err(RatesError::InvalidInput(
                "non-finite SV-Cheyette 2D HV-ADI Bermudan swaption price".into(),
            ));
        }
        Ok(SvCheyetteBermudanAdiReport {
            price,
            n_x: nx,
            n_v: nv,
            n_time_steps: time_grid.len() - 1,
        })
    })
}

// ---------------------------------------------------------------------------
// 5. Live Forward-Smile CMS Convexity Adjustment & CMS-Spread Option Engine
// ---------------------------------------------------------------------------

/// Specification for a live forward-smile single-rate CMS or CMS-spread coupon & option
/// paying at `payment_time >= fixing_time` on `Z = gearing_1 * S_1 - gearing_2 * S_2 + margin`.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteCmsSpec<T: Real = f64> {
    pub notional: T,
    pub fixing_time: f64,
    pub payment_time: f64,
    pub accrual_factor: f64,
    pub swap_times_1: Vec<f64>,
    pub swap_times_2: Option<Vec<f64>>,
    pub gearing_1: T,
    pub gearing_2: T,
    pub margin: T,
    pub strike: T,
    pub is_cap: bool,
}

impl<T: Real> SvCheyetteCmsSpec<T> {
    /// Convenience constructor for a single-rate CMS coupon / caplet / floorlet.
    pub fn single_rate(
        notional: T,
        fixing_time: f64,
        payment_time: f64,
        accrual_factor: f64,
        swap_times: Vec<f64>,
        strike: T,
        is_cap: bool,
    ) -> Self {
        Self {
            notional,
            fixing_time,
            payment_time,
            accrual_factor,
            swap_times_1: swap_times,
            swap_times_2: None,
            gearing_1: T::one(),
            gearing_2: T::zero(),
            margin: T::zero(),
            strike,
            is_cap,
        }
    }

    fn validate(&self) -> Result<(), RatesError> {
        if ![
            self.notional,
            self.gearing_1,
            self.gearing_2,
            self.margin,
            self.strike,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || self.notional.val() <= 0.0
            || !self.fixing_time.is_finite()
            || self.fixing_time <= 0.0
            || !self.payment_time.is_finite()
            || self.payment_time < self.fixing_time - 1e-12
            || !self.accrual_factor.is_finite()
            || self.accrual_factor <= 0.0
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteCmsSpec scalar or date inputs".into(),
            ));
        }
        validate_swap_schedule(self.fixing_time, &self.swap_times_1)?;
        if let Some(ref st2) = self.swap_times_2 {
            validate_swap_schedule(self.fixing_time, st2)?;
        }
        Ok(())
    }
}

/// Valuation report from [`price_sv_cheyette_cms_and_spread`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteCmsReport<T: Real = f64> {
    pub forward_swap_rate_1: T,
    pub forward_swap_rate_2: Option<T>,
    pub cms_expected_rate_1: T,
    pub cms_expected_rate_2: Option<T>,
    pub convexity_adjustment_1: T,
    pub convexity_adjustment_2: Option<T>,
    pub cms_coupon_pv: T,
    pub option_pv: T,
    pub caplet_pv: T,
    pub floorlet_pv: T,
    pub discount_factor_pay: T,
}

/// Prices a live forward-smile single-rate CMS coupon/option or CMS-spread coupon/option
/// (`gearing_1 * S_1 - gearing_2 * S_2 + margin`) under [`SvCheyetteModel`] via the 2D `(x, V)`
/// Hundsdorfer-Verwer ADI PDE solver with payment-bond martingale normalization, generically over `T: Real`.
pub fn price_sv_cheyette_cms_and_spread<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    spec: &SvCheyetteCmsSpec<T>,
    cfg: &SvCheyetteAdiConfig,
) -> Result<SvCheyetteCmsReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;

        let tf = spec.fixing_time;
        let tp = spec.payment_time;
        let p0_tp = curve.discount_factor(tp);
        if !p0_tp.all_lanes_finite() || p0_tp.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "non-positive payment discount factor in CMS pricing".into(),
            ));
        }
        let (s0_1, _) =
            model.swap_rate_and_annuity(curve, 0.0, &spec.swap_times_1, T::zero(), T::zero())?;
        let s0_2 = if let Some(ref st2) = spec.swap_times_2 {
            Some(
                model
                    .swap_rate_and_annuity(curve, 0.0, st2, T::zero(), T::zero())?
                    .0,
            )
        } else {
            None
        };

        let time_grid = cfg.time_grid(model, &[tf])?;
        let solver = SvCheyetteAdiSolver::new(model, tf, cfg)?;
        let nx = solver.x_grid.nodes.len();
        let nv = solver.v_grid.nodes.len();
        let n_tot = nx * nv;

        let y_tf = model.deterministic_y_bar(tf);
        let g_pay = model.g_factor(tf, tp);

        // Precompute terminal curve-deflated payment bond P_tilde(tf, tp; x, y_bar) and swap rates S_1, S_2 on x_grid.
        let mut u_bond = vec![T::zero(); n_tot];
        let mut u_s1 = vec![T::zero(); n_tot];
        let mut u_s2 = spec.swap_times_2.as_ref().map(|_| vec![T::zero(); n_tot]);
        let mut u_cap = vec![T::zero(); n_tot];
        let mut u_flr = vec![T::zero(); n_tot];

        let eval_swap_at_x = |swap_times: &[f64], xi: f64| -> T {
            let g0 = model.g_factor(tf, swap_times[0]);
            let p0 = curve.discount_factor(swap_times[0]) * (-g0 * xi - g0 * g0 * y_tf * 0.5).exp();
            let mut ann = T::zero();
            let mut pm = p0;
            for w in swap_times.windows(2) {
                let tau = w[1] - w[0];
                let gj = model.g_factor(tf, w[1]);
                let pj = curve.discount_factor(w[1]) * (-gj * xi - gj * gj * y_tf * 0.5).exp();
                ann += pj * tau;
                pm = pj;
            }
            (p0 - pm) / ann
        };

        for i in 0..nx {
            let xi = solver.x_grid.nodes[i];
            let p_pay_tilde = p0_tp * (-g_pay * xi - g_pay * g_pay * y_tf * 0.5).exp();
            let r1 = eval_swap_at_x(&spec.swap_times_1, xi);
            let r2 = spec
                .swap_times_2
                .as_ref()
                .map(|st2| eval_swap_at_x(st2, xi));
            let index_rate = match r2 {
                Some(v2) => spec.gearing_1 * r1 - spec.gearing_2 * v2 + spec.margin,
                None => spec.gearing_1 * r1 + spec.margin,
            };
            let cap_pay = p_pay_tilde * (index_rate - spec.strike).max_val(T::zero());
            let flr_pay = p_pay_tilde * (spec.strike - index_rate).max_val(T::zero());

            for j in 0..nv {
                let idx = solver.idx(i, j);
                u_bond[idx] = p_pay_tilde;
                u_s1[idx] = p_pay_tilde * r1;
                if let (Some(buf2), Some(v2)) = (u_s2.as_mut(), r2) {
                    buf2[idx] = p_pay_tilde * v2;
                }
                u_cap[idx] = cap_pay;
                u_flr[idx] = flr_pay;
            }
        }

        solver.evolve_european(model, &time_grid, &mut u_bond);
        solver.evolve_european(model, &time_grid, &mut u_s1);
        if let Some(buf2) = u_s2.as_mut() {
            solver.evolve_european(model, &time_grid, buf2);
        }
        solver.evolve_european(model, &time_grid, &mut u_cap);
        solver.evolve_european(model, &time_grid, &mut u_flr);

        let v0 = model.v0;
        let pde_bond = solver.eval_at_origin(&u_bond, v0);
        if !pde_bond.all_lanes_finite() || pde_bond.val() <= 1e-15 {
            return Err(RatesError::InvalidInput(
                "degenerate payment bond PV in SV-Cheyette CMS PDE".into(),
            ));
        }
        // Payment-bond martingale normalization enforces E^{T_p}[1] == 1 and exact put-call parity.
        let norm_scale = p0_tp / pde_bond;
        let cms_expected_rate_1 = solver.eval_at_origin(&u_s1, v0) / pde_bond;
        let cms_expected_rate_2 = u_s2
            .as_ref()
            .map(|buf2| solver.eval_at_origin(buf2, v0) / pde_bond);
        let convexity_adjustment_1 = cms_expected_rate_1 - s0_1;
        let convexity_adjustment_2 = cms_expected_rate_2.zip(s0_2).map(|(e2, f2)| e2 - f2);

        let expected_index = match cms_expected_rate_2 {
            Some(e2) => spec.gearing_1 * cms_expected_rate_1 - spec.gearing_2 * e2 + spec.margin,
            None => spec.gearing_1 * cms_expected_rate_1 + spec.margin,
        };
        let scale = spec.notional * spec.accrual_factor;
        let cms_coupon_pv = scale * p0_tp * expected_index;
        let caplet_pv = scale * solver.eval_at_origin(&u_cap, v0) * norm_scale;
        let floorlet_pv = scale * solver.eval_at_origin(&u_flr, v0) * norm_scale;
        let option_pv = if spec.is_cap { caplet_pv } else { floorlet_pv };

        if ![
            cms_expected_rate_1,
            convexity_adjustment_1,
            cms_coupon_pv,
            caplet_pv,
            floorlet_pv,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite output in price_sv_cheyette_cms_and_spread".into(),
            ));
        }

        Ok(SvCheyetteCmsReport {
            forward_swap_rate_1: s0_1,
            forward_swap_rate_2: s0_2,
            cms_expected_rate_1,
            cms_expected_rate_2,
            convexity_adjustment_1,
            convexity_adjustment_2,
            cms_coupon_pv,
            option_pv,
            caplet_pv,
            floorlet_pv,
            discount_factor_pay: p0_tp,
        })
    })
}
