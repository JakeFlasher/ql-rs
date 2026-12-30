//! 2F swap-rate & CMS-spread Markovian projection and piecewise-analytic
//! Complex Riccati-Lewis European swaption & CMS-spread pricing engines.

use super::{
    DualCurveSwapLegs, GH7_W, GH7_Z, Qg2fSvError, Qg2fSvModel, Qg2fSvPillar, checked_df,
    displaced_black_option, validate_swap_schedule,
};
use crate::sv_cheyette::{
    CashScale, ProjectedHeston, ProjectedSegment,
    projection::{ProjectionMoments, VarianceStep, projection_intervals},
};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;

// ---------------------------------------------------------------------------
// 2. 2F Swap-Rate & CMS-Spread Markovian Projection + Complex Riccati-Lewis
// ---------------------------------------------------------------------------

/// 2F-SV Markovian projection parameters mapping a European swaption onto an effective
/// displaced-Heston swap-rate SDE $dS_t = \sqrt{V_t}\,\sigma_S(t)(1 + \alpha_{\mathrm{eff}}(S_t - S_0))\,dW_t^A$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvSwapProjection<T: Real = f64> {
    pub forward_swap_rate: T,
    pub annuity: T,
    pub gradient_q0: [T; 2],
    pub hessian_h0: [[T; 2]; 2],
    pub effective_skew_alpha: T,
    pub effective_beta: T,
    pub effective_rho_sv: T,
    pub effective_normal_vol: T,
    pub effective_lognormal_vol: T,
    pub total_normal_variance: T,
}

/// 2F-SV Markovian projection parameters for a CMS spread $Z = g_1 S_1 - g_2 S_2 + m$
/// under the $T_p$-forward measure $\mathbb{Q}^{T_p}$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvCmsSpreadProjection<T: Real = f64> {
    pub forward_swap_rate_1: T,
    pub forward_swap_rate_2: T,
    pub cms_expected_rate_1: T,
    pub cms_expected_rate_2: T,
    pub convexity_adjustment_1: T,
    pub convexity_adjustment_2: T,
    pub forward_spread: T,
    pub spread_gradient_q: [T; 2],
    pub spread_hessian_h: [[T; 2]; 2],
    pub swap_rate_correlation: T,
    pub effective_skew_alpha: T,
    pub effective_rho_sv: T,
    pub effective_normal_vol: T,
    pub total_normal_variance: T,
}

/// European swaption specification for the 2F-SV Riccati-Lewis engine.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvEuropeanSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strike: T,
    pub is_payer: bool,
}

/// Valuation report from [`price_qg2f_sv_european_swaption`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvEuropeanSwaptionReport<T: Real = f64> {
    pub price: T,
    pub displaced_black_price: T,
    pub projection: Qg2fSvSwapProjection<T>,
}

/// Valuation report from [`price_qg2f_sv_cms_spread_riccati`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvCmsSpreadAnalyticalReport<T: Real = f64> {
    pub coupon_pv: T,
    pub option_pv: T,
    pub caplet_pv: T,
    pub floorlet_pv: T,
    pub discount_factor_pay: T,
    pub projection: Qg2fSvCmsSpreadProjection<T>,
}

impl<T: Real> Qg2fSvSwapProjection<T> {
    fn all_lanes_finite(&self) -> bool {
        [
            self.forward_swap_rate,
            self.annuity,
            self.gradient_q0[0],
            self.gradient_q0[1],
            self.hessian_h0[0][0],
            self.hessian_h0[0][1],
            self.hessian_h0[1][0],
            self.hessian_h0[1][1],
            self.effective_skew_alpha,
            self.effective_beta,
            self.effective_rho_sv,
            self.effective_normal_vol,
            self.effective_lognormal_vol,
            self.total_normal_variance,
        ]
        .iter()
        .all(Real::all_lanes_finite)
    }
}

impl<T: Real> Qg2fSvCmsSpreadProjection<T> {
    fn all_lanes_finite(&self) -> bool {
        [
            self.forward_swap_rate_1,
            self.forward_swap_rate_2,
            self.cms_expected_rate_1,
            self.cms_expected_rate_2,
            self.convexity_adjustment_1,
            self.convexity_adjustment_2,
            self.forward_spread,
            self.spread_gradient_q[0],
            self.spread_gradient_q[1],
            self.spread_hessian_h[0][0],
            self.spread_hessian_h[0][1],
            self.spread_hessian_h[1][0],
            self.spread_hessian_h[1][1],
            self.swap_rate_correlation,
            self.effective_skew_alpha,
            self.effective_rho_sv,
            self.effective_normal_vol,
            self.total_normal_variance,
        ]
        .iter()
        .all(Real::all_lanes_finite)
    }
}

struct BuiltSwapProjection<T: Real> {
    projection: Qg2fSvSwapProjection<T>,
    segments: Vec<ProjectedSegment<T>>,
}

struct BuiltSpreadProjection<T: Real> {
    projection: Qg2fSvCmsSpreadProjection<T>,
    segments: Vec<ProjectedSegment<T>>,
    discount_factor_pay: T,
}

// For a single payment qᵢ = (1 + τ S) Bᵢ / τ. Preserve the nearly
// cancelling coefficient q₂ σ₂ + ρ q₁ σ₁ before and after the delay.
#[cold]
fn coupon_loading<T: Real>(
    model: &Qg2fSvModel<T>,
    pillar: Qg2fSvPillar<T>,
    (tenor, level): (T, T),
    q2: T,
    lag: f64,
) -> T {
    let (a, b) = (model.kappa_1, model.kappa_2);
    let (_, base) = crate::g2::OuPair::centered_loadings(
        a,
        b,
        pillar.sigma_1,
        pillar.sigma_2,
        model.rho_12,
        tenor,
    );
    let delay = q2 * pillar.sigma_2 * (-(b - a) * lag).exp_m1();
    (level * base + delay) * (-a * lag).exp()
}

// Share of the first factor in qᵀYq. Integrate both contractions in
// the centered basis since the entries of Y can agree to the last bit.
#[cold]
fn coupon_share<T: Real>(
    model: &Qg2fSvModel<T>,
    coupon: (T, T),
    q: [T; 2],
    t_ref: f64,
    tm: f64,
) -> T {
    let (a, b) = (model.kappa_1, model.kappa_2);
    let mut total = T::zero();
    let mut first = T::zero();
    for (lo, hi, _, _) in projection_intervals(tm, model.pillars.iter().map(|p| p.time)) {
        let p = model.pillar_at(hi);
        let lag = t_ref - hi;
        let x = q[0] * p.sigma_1 * (-a * lag).exp();
        let y = q[1] * p.sigma_2 * (-b * lag).exp();
        let common = coupon_loading(model, p, coupon, q[1], lag);
        let step = VarianceStep::under_q(model.theta_v, model.v0, lo, hi - lo);
        let (var, part) = step.pair_moments(a, b, model.rho_12, x, y, common);
        total += var * step.mass();
        first += part * step.mass();
    }
    first / total
}

/// Integrates piecewise-constant 2F-SV projected segments over `[0, horizon]`
/// with the measure-specific CIR drift shift.
fn integrate_2f_projected_segments<T: Real>(
    model: &Qg2fSvModel<T>,
    horizon: f64,
    t_ref: f64,
    q_ref: [T; 2],
    h_ref: [[T; 2]; 2],
    single_coupon: Option<(T, T)>,
    measure_g_bar: impl Fn(f64, T, T) -> [T; 2],
) -> Result<ProjectionMoments<T>, Qg2fSvError> {
    let (k1, k2, rho) = (model.kappa_1, model.kappa_2, model.rho_12);
    let mut moments = ProjectionMoments::new(model.theta_v, model.epsilon_v, model.v0);
    for (seg_start, seg_end, n_sub, dt) in
        projection_intervals(horizon, model.pillars.iter().map(|p| p.time))
    {
        moments.segments.try_reserve(n_sub).map_err(|_| {
            Qg2fSvError::WorkLimitExceeded("Cheyette projection grid too large".into())
        })?;
        let pillar = model.pillar_at(seg_end);

        for sub in 0..n_sub {
            let ta = seg_start + sub as f64 * dt;
            let tb = seg_start + (sub + 1) as f64 * dt;
            let tm = 0.5 * (ta + tb);

            let e1_mid = (-model.kappa_1 * (t_ref - tm)).exp();
            let e2_mid = (-model.kappa_2 * (t_ref - tm)).exp();
            let q_mid = [q_ref[0] * e1_mid, q_ref[1] * e2_mid];
            let h_mid = [
                [h_ref[0][0] * e1_mid * e1_mid, h_ref[0][1] * e1_mid * e2_mid],
                [h_ref[1][0] * e2_mid * e1_mid, h_ref[1][1] * e2_mid * e2_mid],
            ];
            let w1_mid = q_mid[0] * pillar.sigma_1;
            let w2_mid = q_mid[1] * pillar.sigma_2;
            let mut var_mid = w1_mid * w1_mid + w1_mid * w2_mid * rho * 2. + w2_mid * w2_mid;
            let mut cov_mid = w1_mid * model.rho_1v + w2_mid * model.rho_2v;
            let [g_bar_1, g_bar_2] = measure_g_bar(tm, e1_mid, e2_mid);
            let tilde_theta = model.theta_v
                + model.epsilon_v
                    * (model.rho_1v * g_bar_1 * pillar.sigma_1
                        + model.rho_2v * g_bar_2 * pillar.sigma_2);

            let step = moments.interval(dt, tilde_theta);
            let lag = t_ref - tb;
            let x = q_ref[0] * pillar.sigma_1 * (-k1 * lag).exp();
            let y = q_ref[1] * pillar.sigma_2 * (-k2 * lag).exp();
            let xx = x * x * step.weight(k1 * 2.);
            let yy = y * y * step.weight(k2 * 2.);
            let mut var_s = xx + x * y * rho * step.weight(k1 + k2) * 2. + yy;
            let mut coupon_alpha = None;
            let peak = xx.val() + yy.val();
            if peak > 0. && var_s.val() <= 1e-5 * peak {
                // In the basis (Z1 − rho Z2, Z2), only y + rho x can cancel.
                let common = if let Some(coupon) = single_coupon {
                    coupon_loading(model, pillar, coupon, q_ref[1], lag)
                } else {
                    rho.mul_add(x, y)
                };
                let orth = (T::one() - rho) * (T::one() + rho);
                var_s = step.pair_moments(k1, k2, rho, x, y, common).0;
                let half = 0.5 * dt;
                let mid = (common + y * (-(k2 - k1) * half).exp_m1()) * (-k1 * half).exp();
                var_mid = orth * w1_mid * w1_mid + mid * mid;
                cov_mid = w1_mid * (-rho).mul_add(model.rho_2v, model.rho_1v) + mid * model.rho_2v;
                if let Some(coupon @ (tau, level)) = single_coupon {
                    let mut alpha = tau / level;
                    let p = pillar;
                    if [p.b_11, p.b_12, p.b_21, p.b_22]
                        .iter()
                        .any(|b| b.val() != 0. || b.has_nonzero_derivative_lanes())
                        && var_mid.val() > 0.
                    {
                        // Project each skew column along instantaneous volatility,
                        // then combine columns along the accrued state covariance.
                        let lambda = w1_mid * (orth * w1_mid + rho * mid) / var_mid;
                        let eta = coupon_share(model, coupon, q_ref, t_ref, tm);
                        let left = (p.b_21 + lambda * (p.b_11 - p.b_21)) / q_mid[0];
                        let right = (p.b_22 + lambda * (p.b_12 - p.b_22)) / q_mid[1];
                        alpha += right + eta * (left - right);
                    }
                    coupon_alpha = Some(alpha);
                }
            }
            let (sig_mid, rho_sv) = if var_mid.val() > 0. {
                let s = var_mid.sqrt();
                (s, cov_mid / s)
            } else {
                (T::zero(), T::zero())
            };
            // Early loadings can decay to zero. A swaption requires
            // positive total variance, checked after all intervals.
            if !var_s.all_lanes_finite() || var_s.val() < 0. {
                return Err(Qg2fSvError::NumericalFailure(
                    "invalid projected segment variance".into(),
                ));
            }
            let alpha_mid = coupon_alpha.unwrap_or_else(|| {
                instantaneous_2f_skew(q_mid, h_mid, pillar, rho, model.lyapunov_y_bar(tm), sig_mid)
            });

            if ![rho_sv, tilde_theta, alpha_mid]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(Qg2fSvError::NumericalFailure(
                    "non-finite projected 2F-SV segment parameter".into(),
                ));
            }
            moments.advance(step, var_s, alpha_mid, rho_sv);
        }
    }

    Ok(moments)
}

/// Computes the 2D Gaussian-projection linear skew `alpha(t)` at time `tm` given
/// instantaneous gradient `q_mid`, Hessian `h_mid`, pillar `(sigma_1, sigma_2, b_ij)`,
/// Lyapunov covariance `y_bar`, and `sigma_s_mid`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn instantaneous_2f_skew<T: Real>(
    q_mid: [T; 2],
    h_mid: [[T; 2]; 2],
    pillar: Qg2fSvPillar<T>,
    rho_12: T,
    y_bar: [T; 3],
    sigma_s_mid: T,
) -> T {
    let w1 = q_mid[0] * pillar.sigma_1;
    let w2 = q_mid[1] * pillar.sigma_2;
    // R_12 * w
    let rw1 = w1 + rho_12 * w2;
    let rw2 = rho_12 * w1 + w2;

    // M_{ik} = sigma_i * (H_{ik} + q_i * b_{ik})
    let m11 = pillar.sigma_1 * (h_mid[0][0] + q_mid[0] * pillar.b_11);
    let m12 = pillar.sigma_1 * (h_mid[0][1] + q_mid[0] * pillar.b_12);
    let m21 = pillar.sigma_2 * (h_mid[1][0] + q_mid[1] * pillar.b_21);
    let m22 = pillar.sigma_2 * (h_mid[1][1] + q_mid[1] * pillar.b_22);

    // Projected vector u = Y_bar * q_mid, scalar denom = q_mid^T * Y_bar * q_mid
    let u1 = y_bar[0] * q_mid[0] + y_bar[1] * q_mid[1];
    let u2 = y_bar[1] * q_mid[0] + y_bar[2] * q_mid[1];
    let denom_y = q_mid[0] * u1 + q_mid[1] * u2;
    let sig_sq = sigma_s_mid * sigma_s_mid;
    if denom_y.val() <= 0. || sig_sq.val() <= 0. {
        return T::zero();
    }
    // sigma_S * g_sigma = M^T * (R_12 * w). Divide out the three
    // normalizers separately if their product would leave range.
    if !(sig_sq.val() * denom_y.val()).is_normal() {
        let s = sigma_s_mid;
        let gradient = |a: T, b: T| (a / s) * (rw1 / s) + (b / s) * (rw2 / s);
        return gradient(m11, m21) * (u1 / denom_y) + gradient(m12, m22) * (u2 / denom_y);
    }
    let sg1 = m11 * rw1 + m21 * rw2;
    let sg2 = m12 * rw1 + m22 * rw2;
    (sg1 * u1 + sg2 * u2) / (sig_sq * denom_y)
}

/// Builds the 2F-SV Markovian projection and piecewise-constant Riccati segments over `[0, expiry]`.
fn build_swap_projection<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    expiry: f64,
    swap_times: &[f64],
) -> Result<BuiltSwapProjection<T>, Qg2fSvError> {
    model.validate()?;
    if !expiry.is_finite() || expiry <= 0.0 {
        return Err(Qg2fSvError::InvalidSchedule(
            "swaption expiry must be finite and strictly positive",
        ));
    }
    validate_swap_schedule(expiry, swap_times)?;

    let t0 = swap_times[0];
    let derivs = model.swap_derivatives_at(discount_curve, forward_curve, t0, swap_times)?;
    let s0 = derivs.forward_swap_rate;
    let ann = derivs.annuity;
    let q0 = derivs.gradient_q;
    let h0 = derivs.hessian_h;
    let d1_bar = derivs.annuity_loading_g_bar;

    let coupon = (swap_times.len() == 2).then(|| {
        let tau = swap_times[1] - t0;
        (T::from_f64(tau), s0 * tau + 1.)
    });
    let integrated = integrate_2f_projected_segments(
        model,
        expiry,
        t0,
        q0,
        h0,
        coupon,
        |tm, e1_mid, e2_mid| {
            let [g1_tm_t0, g2_tm_t0] = model.g_factors(tm, t0);
            [g1_tm_t0 + e1_mid * d1_bar[0], g2_tm_t0 + e2_mid * d1_bar[1]]
        },
    )?;
    let w_cum = integrated.w_cum;
    let skew_num = integrated.skew_num;
    let skew_den = integrated.skew_den;
    let rho_num = integrated.rho_num;

    if !w_cum.all_lanes_finite() || w_cum.val() <= 0.0 || !skew_den.all_lanes_finite() {
        return Err(Qg2fSvError::NumericalFailure(
            "degenerate projected swap-rate variance".into(),
        ));
    }
    let effective_skew_alpha = if skew_den.val() > 0. {
        skew_num / skew_den
    } else {
        T::zero()
    };
    let effective_rho_sv = rho_num / w_cum;
    let effective_normal_vol = (w_cum / expiry).sqrt();
    let effective_beta = effective_skew_alpha * s0;
    let effective_lognormal_vol = if s0.val() > 0. {
        effective_normal_vol / s0
    } else {
        T::zero()
    };

    let projection = Qg2fSvSwapProjection {
        forward_swap_rate: s0,
        annuity: ann,
        gradient_q0: q0,
        hessian_h0: h0,
        effective_skew_alpha,
        effective_beta,
        effective_rho_sv,
        effective_normal_vol,
        effective_lognormal_vol,
        total_normal_variance: w_cum,
    };
    if !projection.all_lanes_finite() {
        return Err(Qg2fSvError::NumericalFailure(
            "non-finite 2F-SV swap projection".into(),
        ));
    }

    Ok(BuiltSwapProjection {
        projection,
        segments: integrated.segments,
    })
}

/// Evaluates $\mathbb{E}^{T_p}[S(T_f; \mathbf{x}, \bar Y(T_f))]$ using 7-point Gauss-Hermite
/// quadrature under the exact $T_p$-forward Gaussian measure
/// $\mathbf{x} \sim \mathcal{N}(-\bar Y(T_f)\mathbf{G}(T_f, T_p),\, \bar Y(T_f))$.
fn eval_cms_forward_gh<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    fixing_time: f64,
    payment_time: f64,
    swap_times: &[f64],
    y_bar: [T; 3],
) -> Result<T, Qg2fSvError> {
    let legs = DualCurveSwapLegs::build(discount_curve, forward_curve, swap_times)?;
    let [gp1, gp2] = model.g_factors(fixing_time, payment_time);
    let mu1 = -(y_bar[0] * gp1 + y_bar[1] * gp2);
    let mu2 = -(y_bar[1] * gp1 + y_bar[2] * gp2);

    let g_nodes: Vec<[T; 2]> = swap_times
        .iter()
        .map(|&tk| model.g_factors(fixing_time, tk))
        .collect();
    let base_exp: Vec<T> = g_nodes
        .iter()
        .map(|&[g1, g2]| {
            let quad = g1 * g1 * y_bar[0] + g1 * g2 * y_bar[1] * 2.0 + g2 * g2 * y_bar[2];
            (-quad * 0.5).exp()
        })
        .collect();

    let eval_swap = |x1: T, x2: T| -> T {
        let mut num = T::zero();
        let mut den = T::zero();
        for k in 0..swap_times.len() {
            let [g1, g2] = g_nodes[k];
            let pk = legs.p0_d[k] * base_exp[k] * (-(g1 * x1 + g2 * x2)).exp();
            num += legs.float_coeffs[k] * pk;
            if legs.annuity_weights[k] > 0.0 {
                den += pk * legs.annuity_weights[k];
            }
        }
        num / den
    };

    let eval_swap_with_d2_sub = |x1: T, x2: T, sub_axis: usize| -> (T, T) {
        let mut n = T::zero();
        let mut a = T::zero();
        let mut n1 = T::zero();
        let mut a1 = T::zero();
        let mut n2 = T::zero();
        let mut a2 = T::zero();
        for k in 0..swap_times.len() {
            let [g1, g2] = g_nodes[k];
            let gs = if sub_axis == 0 { g1 } else { g2 };
            let gs2 = gs * gs;
            let pk = legs.p0_d[k] * base_exp[k] * (-(g1 * x1 + g2 * x2)).exp();
            let fp = legs.float_coeffs[k] * pk;
            n += fp;
            n1 -= fp * gs;
            n2 += fp * gs2;
            if legs.annuity_weights[k] > 0.0 {
                let ap = pk * legs.annuity_weights[k];
                a += ap;
                a1 -= ap * gs;
                a2 += ap * gs2;
            }
        }
        let s = n / a;
        let s1 = (n1 - s * a1) / a;
        let s2 = (n2 - s * a2 - s1 * a1 * 2.0) / a;
        (s, s2)
    };

    // Pivot on the dominant diagonal variance so `l_dom = sqrt(y_dom) > 0` and
    // `l_off = y_12 / l_dom` stay nonsingular across `sigma_1 = 0` and `sigma_2 = 0`.
    let dom_is_x1 = y_bar[0].val() >= y_bar[2].val();
    let (y_dom, y_sub, sub_axis) = if dom_is_x1 {
        (y_bar[0], y_bar[2], 1usize)
    } else {
        (y_bar[2], y_bar[0], 0usize)
    };

    let mut acc = T::zero();
    if y_dom.val() <= 1e-28 {
        if !y_bar[0].has_nonzero_derivative_lanes()
            && !y_bar[1].has_nonzero_derivative_lanes()
            && !y_bar[2].has_nonzero_derivative_lanes()
        {
            acc = eval_swap(mu1, mu2);
        } else {
            let mut n = T::zero();
            let mut a = T::zero();
            let mut n1 = T::zero();
            let mut n2 = T::zero();
            let mut a1 = T::zero();
            let mut a2 = T::zero();
            let mut n11 = T::zero();
            let mut n12 = T::zero();
            let mut n22 = T::zero();
            let mut a11 = T::zero();
            let mut a12 = T::zero();
            let mut a22 = T::zero();
            for k in 0..swap_times.len() {
                let [g1, g2] = g_nodes[k];
                let pk = legs.p0_d[k] * base_exp[k] * (-(g1 * mu1 + g2 * mu2)).exp();
                let fp = legs.float_coeffs[k] * pk;
                n += fp;
                n1 -= fp * g1;
                n2 -= fp * g2;
                n11 += fp * g1 * g1;
                n12 += fp * g1 * g2;
                n22 += fp * g2 * g2;
                if legs.annuity_weights[k] > 0.0 {
                    let ap = pk * legs.annuity_weights[k];
                    a += ap;
                    a1 -= ap * g1;
                    a2 -= ap * g2;
                    a11 += ap * g1 * g1;
                    a12 += ap * g1 * g2;
                    a22 += ap * g2 * g2;
                }
            }
            let s = n / a;
            let s1 = (n1 - s * a1) / a;
            let s2 = (n2 - s * a2) / a;
            let s11 = (n11 - s * a11 - s1 * a1 * 2.0) / a;
            let s12 = (n12 - s * a12 - s1 * a2 - s2 * a1) / a;
            let s22 = (n22 - s * a22 - s2 * a2 * 2.0) / a;
            acc = s + (y_bar[0] * s11 + y_bar[1] * s12 * 2.0 + y_bar[2] * s22) * 0.5;
        }
    } else {
        let l_dom = y_dom.sqrt();
        let l_off = y_bar[1] / l_dom;
        let rem = y_sub - l_off * l_off;
        if rem.val() > 1e-24 * y_dom.val() {
            let l_sub = rem.sqrt();
            if dom_is_x1 {
                for (&z1, &w1) in GH7_Z.iter().zip(GH7_W.iter()) {
                    let x1 = mu1 + l_dom * z1;
                    let base_x2 = mu2 + l_off * z1;
                    let mut inner = T::zero();
                    for (&z2, &w2) in GH7_Z.iter().zip(GH7_W.iter()) {
                        inner += eval_swap(x1, base_x2 + l_sub * z2) * w2;
                    }
                    acc += inner * w1;
                }
            } else {
                for (&z1, &w1) in GH7_Z.iter().zip(GH7_W.iter()) {
                    let base_x1 = mu1 + l_off * z1;
                    let x2 = mu2 + l_dom * z1;
                    let mut inner = T::zero();
                    for (&z2, &w2) in GH7_Z.iter().zip(GH7_W.iter()) {
                        inner += eval_swap(base_x1 + l_sub * z2, x2) * w2;
                    }
                    acc += inner * w1;
                }
            }
        } else {
            let need_rem_deriv = rem.has_nonzero_derivative_lanes();
            for (&z1, &w1) in GH7_Z.iter().zip(GH7_W.iter()) {
                let (x1, x2) = if dom_is_x1 {
                    (mu1 + l_dom * z1, mu2 + l_off * z1)
                } else {
                    (mu1 + l_off * z1, mu2 + l_dom * z1)
                };
                if need_rem_deriv {
                    let (s_val, d2_sub) = eval_swap_with_d2_sub(x1, x2, sub_axis);
                    acc += (s_val + rem * d2_sub * 0.5) * w1;
                } else {
                    acc += eval_swap(x1, x2) * w1;
                }
            }
        }
    }
    if !acc.all_lanes_finite() {
        return Err(Qg2fSvError::NumericalFailure(
            "non-finite CMS Gauss-Hermite forward expectation".into(),
        ));
    }
    Ok(acc)
}

/// Builds the 2F-SV Markovian projection for a CMS spread $Z = g_1 S_1 - g_2 S_2 + m$
/// fixing at `fixing_time` and paying at `payment_time >= fixing_time`.
#[allow(clippy::too_many_arguments)]
fn build_cms_spread_projection<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    fixing_time: f64,
    payment_time: f64,
    swap_times_1: &[f64],
    swap_times_2: &[f64],
    gearing_1: T,
    gearing_2: T,
    margin: T,
) -> Result<BuiltSpreadProjection<T>, Qg2fSvError> {
    model.validate()?;
    if !fixing_time.is_finite()
        || fixing_time <= 0.0
        || !payment_time.is_finite()
        || payment_time < fixing_time - 1e-12
    {
        return Err(Qg2fSvError::InvalidSchedule(
            "CMS spread requires 0 < fixing_time <= payment_time",
        ));
    }
    if ![gearing_1, gearing_2, margin]
        .iter()
        .all(Real::all_lanes_finite)
    {
        return Err(Qg2fSvError::InvalidParameter(
            "non-finite gearing or margin in CMS spread projection",
        ));
    }
    validate_swap_schedule(fixing_time, swap_times_1)?;
    validate_swap_schedule(fixing_time, swap_times_2)?;

    let p0_tp = checked_df(discount_curve, payment_time, "CMS payment discount factor")?;
    let d1 = model.swap_derivatives_at(discount_curve, forward_curve, fixing_time, swap_times_1)?;
    let d2 = model.swap_derivatives_at(discount_curve, forward_curve, fixing_time, swap_times_2)?;

    let y_tf = model.lyapunov_y_bar(fixing_time);
    let cms_e1 = eval_cms_forward_gh(
        model,
        discount_curve,
        forward_curve,
        fixing_time,
        payment_time,
        swap_times_1,
        y_tf,
    )?;
    let cms_e2 = eval_cms_forward_gh(
        model,
        discount_curve,
        forward_curve,
        fixing_time,
        payment_time,
        swap_times_2,
        y_tf,
    )?;

    let qz_tf = [
        gearing_1 * d1.gradient_q[0] - gearing_2 * d2.gradient_q[0],
        gearing_1 * d1.gradient_q[1] - gearing_2 * d2.gradient_q[1],
    ];
    let hz_tf = [
        [
            gearing_1 * d1.hessian_h[0][0] - gearing_2 * d2.hessian_h[0][0],
            gearing_1 * d1.hessian_h[0][1] - gearing_2 * d2.hessian_h[0][1],
        ],
        [
            gearing_1 * d1.hessian_h[1][0] - gearing_2 * d2.hessian_h[1][0],
            gearing_1 * d1.hessian_h[1][1] - gearing_2 * d2.hessian_h[1][1],
        ],
    ];

    // Terminal swap-rate correlation from q_1, q_2, and Lyapunov covariance Y_bar(T_f).
    let quad_form = |a: [T; 2], b: [T; 2]| -> T {
        a[0] * (y_tf[0] * b[0] + y_tf[1] * b[1]) + a[1] * (y_tf[1] * b[0] + y_tf[2] * b[1])
    };
    let v1 = quad_form(d1.gradient_q, d1.gradient_q);
    let v2 = quad_form(d2.gradient_q, d2.gradient_q);
    let cov12 = quad_form(d1.gradient_q, d2.gradient_q);
    let swap_rate_correlation = if v1.val() > 0. && v2.val() > 0. {
        cov12 / (v1.sqrt() * v2.sqrt())
    } else {
        T::one()
    };

    let integrated = integrate_2f_projected_segments(
        model,
        fixing_time,
        fixing_time,
        qz_tf,
        hz_tf,
        None,
        |tm, _, _| model.g_factors(tm, payment_time),
    )?;
    let w_cum = integrated.w_cum;
    let skew_num = integrated.skew_num;
    let skew_den = integrated.skew_den;
    let rho_num = integrated.rho_num;

    let effective_skew_alpha = if skew_den.val() > 0. {
        skew_num / skew_den
    } else {
        T::zero()
    };
    let effective_rho_sv = if w_cum.val() > 0. {
        rho_num / w_cum
    } else {
        T::zero()
    };
    let effective_normal_vol = if w_cum.val() > 0. {
        (w_cum / fixing_time).sqrt()
    } else {
        T::zero()
    };
    let forward_spread = gearing_1 * cms_e1 - gearing_2 * cms_e2 + margin;

    let projection = Qg2fSvCmsSpreadProjection {
        forward_swap_rate_1: d1.forward_swap_rate,
        forward_swap_rate_2: d2.forward_swap_rate,
        cms_expected_rate_1: cms_e1,
        cms_expected_rate_2: cms_e2,
        convexity_adjustment_1: cms_e1 - d1.forward_swap_rate,
        convexity_adjustment_2: cms_e2 - d2.forward_swap_rate,
        forward_spread,
        spread_gradient_q: qz_tf,
        spread_hessian_h: hz_tf,
        swap_rate_correlation,
        effective_skew_alpha,
        effective_rho_sv,
        effective_normal_vol,
        total_normal_variance: w_cum,
    };
    if !projection.all_lanes_finite() {
        return Err(Qg2fSvError::NumericalFailure(
            "non-finite 2F-SV CMS spread projection".into(),
        ));
    }

    Ok(BuiltSpreadProjection {
        projection,
        segments: integrated.segments,
        discount_factor_pay: p0_tp,
    })
}

/// Computes the 2F-SV Markovian projection diagnostics for a dual-curve European swaption.
pub fn project_qg2f_sv_swaption<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    expiry: f64,
    swap_times: &[f64],
) -> Result<Qg2fSvSwapProjection<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        let built =
            build_swap_projection(model, discount_curve, forward_curve, expiry, swap_times)?;
        Ok(built.projection)
    })
}

/// Prices a strike strip of dual-curve European swaptions under [`Qg2fSvModel`] via
/// 2F Markovian projection and strike-shared complex Riccati-Lewis quadrature generically over `T: Real`.
#[allow(clippy::too_many_arguments)]
pub fn price_qg2f_sv_european_swaption_strip<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    notional: T,
    expiry: f64,
    swap_times: &[f64],
    strikes: &[T],
    is_payer: bool,
) -> Result<(Qg2fSvSwapProjection<T>, Vec<T>), Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        if !notional.all_lanes_finite() || notional.val() <= 0.0 {
            return Err(Qg2fSvError::InvalidParameter(
                "swaption notional must be finite and strictly positive",
            ));
        }
        if strikes.is_empty() || strikes.iter().any(|k| !k.all_lanes_finite()) {
            return Err(Qg2fSvError::InvalidParameter(
                "strikes must be non-empty and finite",
            ));
        }
        let built =
            build_swap_projection(model, discount_curve, forward_curve, expiry, swap_times)?;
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
        .map_err(|msg| Qg2fSvError::NumericalFailure(msg.into()))?;
        Ok((proj, prices))
    })
}

/// Prices a single dual-curve European payer/receiver swaption under [`Qg2fSvModel`].
pub fn price_qg2f_sv_european_swaption<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvEuropeanSwaptionSpec<T>,
) -> Result<Qg2fSvEuropeanSwaptionReport<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        let (proj, prices) = price_qg2f_sv_european_swaption_strip(
            model,
            discount_curve,
            forward_curve,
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
        Ok(Qg2fSvEuropeanSwaptionReport {
            price: prices[0],
            displaced_black_price,
            projection: proj,
        })
    })
}

/// Computes the 2F-SV Markovian projection diagnostics for a CMS-spread coupon/option.
#[allow(clippy::too_many_arguments)]
pub fn project_qg2f_sv_cms_spread<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    fixing_time: f64,
    payment_time: f64,
    swap_times_1: &[f64],
    swap_times_2: &[f64],
    gearing_1: T,
    gearing_2: T,
    margin: T,
) -> Result<Qg2fSvCmsSpreadProjection<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        let built = build_cms_spread_projection(
            model,
            discount_curve,
            forward_curve,
            fixing_time,
            payment_time,
            swap_times_1,
            swap_times_2,
            gearing_1,
            gearing_2,
            margin,
        )?;
        Ok(built.projection)
    })
}

/// Prices a CMS-spread coupon and caplet/floorlet under [`Qg2fSvModel`] via 2F spread
/// Markovian projection and complex Riccati-Lewis quadrature generically over `T: Real`.
#[allow(clippy::too_many_arguments)]
pub fn price_qg2f_sv_cms_spread_riccati<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    model: &Qg2fSvModel<T>,
    discount_curve: &D,
    forward_curve: &F,
    notional: T,
    fixing_time: f64,
    payment_time: f64,
    accrual_factor: f64,
    swap_times_1: &[f64],
    swap_times_2: &[f64],
    gearing_1: T,
    gearing_2: T,
    margin: T,
    strike: T,
    is_cap: bool,
) -> Result<Qg2fSvCmsSpreadAnalyticalReport<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        if !notional.all_lanes_finite()
            || notional.val() <= 0.0
            || !accrual_factor.is_finite()
            || accrual_factor <= 0.0
            || !strike.all_lanes_finite()
        {
            return Err(Qg2fSvError::InvalidParameter(
                "invalid notional, accrual_factor, or strike in price_qg2f_sv_cms_spread_riccati",
            ));
        }
        let built = build_cms_spread_projection(
            model,
            discount_curve,
            forward_curve,
            fixing_time,
            payment_time,
            swap_times_1,
            swap_times_2,
            gearing_1,
            gearing_2,
            margin,
        )?;
        let proj = built.projection;
        // Value the smaller premium directly. Parity then adds intrinsic
        // cash to recover the other side without losing a remote tail.
        let cash = CashScale::from([notional, built.discount_factor_pay]).in_units(accrual_factor);
        let gap = proj.forward_spread - strike;
        let price_cap = gap.val() < 0. || (gap.val() == 0. && is_cap);
        let otm = ProjectedHeston {
            theta_v: model.theta_v,
            epsilon_v: model.epsilon_v,
            v0: model.v0,
            segments: &built.segments,
        }
        .price_strip::<32>(
            proj.forward_spread,
            proj.effective_skew_alpha,
            proj.total_normal_variance,
            &[strike],
            price_cap,
            cash,
        )
        .map_err(|msg| Qg2fSvError::NumericalFailure(msg.into()))?[0];
        let (caplet_pv, floorlet_pv) = if price_cap {
            (otm, otm - cash.apply(gap))
        } else {
            (otm + cash.apply(gap), otm)
        };
        let coupon_pv = cash.apply(proj.forward_spread);
        let option_pv = if is_cap { caplet_pv } else { floorlet_pv };
        if ![coupon_pv, caplet_pv, floorlet_pv]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite projected CMS cash".into(),
            ));
        }
        Ok(Qg2fSvCmsSpreadAnalyticalReport {
            coupon_pv,
            option_pv,
            caplet_pv,
            floorlet_pv,
            discount_factor_pay: built.discount_factor_pay,
            projection: proj,
        })
    })
}
