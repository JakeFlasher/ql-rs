//! 2F swap-rate & CMS-spread Markovian projection and piecewise-analytic
//! Complex Riccati-Lewis European swaption & CMS-spread pricing engines.

use super::{
    Cplx, DualCurveSwapLegs, GH7_W, GH7_Z, Qg2fSvError, Qg2fSvModel, Qg2fSvPillar, checked_df,
    displaced_black_option, qg_g, real_decay_moment2, real_decay_ratio, real_log1p_over_x,
    validate_swap_schedule,
};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;

// ---------------------------------------------------------------------------
// 2. 2F Swap-Rate & CMS-Spread Markovian Projection + Complex Riccati-Lewis
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct ProjectedSegment<T: Real> {
    dt: f64,
    sigma_s: T,
    rho_sv: T,
    tilde_theta_v: T,
}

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

struct Integrated2fProjection<T: Real> {
    segments: Vec<ProjectedSegment<T>>,
    w_cum: T,
    skew_num: T,
    skew_den: T,
    rho_num: T,
}

/// Integrates piecewise-constant 2F-SV projected segments over `[0, horizon]`
/// using exact analytical interval variance integrals and measure-specific CIR drift shift.
#[allow(clippy::too_many_arguments)]
fn integrate_2f_projected_segments<T: Real>(
    model: &Qg2fSvModel<T>,
    horizon: f64,
    t_ref: f64,
    q_ref: [T; 2],
    h_ref: [[T; 2]; 2],
    require_positive_var: bool,
    measure_g_bar: impl Fn(f64, T, T) -> [T; 2],
) -> Result<Integrated2fProjection<T>, Qg2fSvError> {
    let mut knots = Vec::with_capacity(model.pillars.len() + 2);
    knots.push(0.0);
    for p in &model.pillars {
        if p.time > 1e-12 && p.time < horizon - 1e-12 {
            knots.push(p.time);
        }
    }
    knots.push(horizon);

    const MAX_DT: f64 = 0.25;
    let mut segments = Vec::new();
    let mut v_mean = model.v0;
    let mut c_var = T::zero();
    let mut w_cum = T::zero();
    let mut i_cov = T::zero();
    let mut skew_num = T::zero();
    let mut skew_den = T::zero();
    let mut rho_num = T::zero();

    for seg in knots.windows(2) {
        let seg_start = seg[0];
        let seg_end = seg[1];
        let span = seg_end - seg_start;
        if span <= 1e-14 {
            continue;
        }
        let n_sub = ((span / MAX_DT) - 1e-11).ceil().max(1.0) as usize;
        let dt = span / n_sub as f64;
        let pillar = model.pillar_at(0.5 * (seg_start + seg_end));

        for sub in 0..n_sub {
            let ta = seg_start + sub as f64 * dt;
            let tb = seg_start + (sub + 1) as f64 * dt;
            let tm = 0.5 * (ta + tb);

            // Exact analytical interval integral of instantaneous 2F variance:
            //   int_{ta}^{tb} (w1(s)^2 + 2*rho12*w1(s)*w2(s) + w2(s)^2) ds
            let e1_end = (-model.kappa_1 * (t_ref - tb)).exp();
            let e2_end = (-model.kappa_2 * (t_ref - tb)).exp();
            let i11 = e1_end * e1_end * real_decay_ratio(model.kappa_1 * (2.0 * dt));
            let i12 = e1_end * e2_end * real_decay_ratio((model.kappa_1 + model.kappa_2) * dt);
            let i22 = e2_end * e2_end * real_decay_ratio(model.kappa_2 * (2.0 * dt));

            let qs1 = q_ref[0] * pillar.sigma_1;
            let qs2 = q_ref[1] * pillar.sigma_2;
            let var_avg = qs1 * qs1 * i11 + qs1 * qs2 * model.rho_12 * i12 * 2.0 + qs2 * qs2 * i22;
            let sigma_s = if require_positive_var {
                if !var_avg.all_lanes_finite() || var_avg.val() <= 0.0 {
                    return Err(Qg2fSvError::NumericalFailure(
                        "non-positive instantaneous projected swap variance".into(),
                    ));
                }
                var_avg.sqrt()
            } else {
                if !var_avg.all_lanes_finite() || var_avg.val() < 0.0 {
                    return Err(Qg2fSvError::NumericalFailure(
                        "invalid projected CMS spread variance".into(),
                    ));
                }
                if var_avg.val() > 1e-30 {
                    var_avg.sqrt()
                } else {
                    T::zero()
                }
            };

            let e1_mid = (-model.kappa_1 * (t_ref - tm)).exp();
            let e2_mid = (-model.kappa_2 * (t_ref - tm)).exp();
            let q_mid = [q_ref[0] * e1_mid, q_ref[1] * e2_mid];
            let h_mid = [
                [h_ref[0][0] * e1_mid * e1_mid, h_ref[0][1] * e1_mid * e2_mid],
                [h_ref[1][0] * e2_mid * e1_mid, h_ref[1][1] * e2_mid * e2_mid],
            ];
            let w1_mid = q_mid[0] * pillar.sigma_1;
            let w2_mid = q_mid[1] * pillar.sigma_2;
            let var_mid = w1_mid * w1_mid + w1_mid * w2_mid * model.rho_12 * 2.0 + w2_mid * w2_mid;
            let (sig_mid, rho_sv) = if var_mid.val() > 1e-30 {
                let s = var_mid.sqrt();
                (s, (w1_mid * model.rho_1v + w2_mid * model.rho_2v) / s)
            } else {
                (T::zero(), T::zero())
            };

            let [g_bar_1, g_bar_2] = measure_g_bar(tm, e1_mid, e2_mid);
            let tilde_theta = model.theta_v
                + model.epsilon_v
                    * (model.rho_1v * g_bar_1 * pillar.sigma_1
                        + model.rho_2v * g_bar_2 * pillar.sigma_2);

            let th_dt = tilde_theta * dt;
            let exp_th = (-th_dt).exp();
            let v_next = v_mean * exp_th + model.theta_v * qg_g(tilde_theta, dt);
            let v_avg =
                v_mean * real_decay_ratio(th_dt) + model.theta_v * dt * real_decay_moment2(th_dt);
            let exp_2th = exp_th * exp_th;
            let c_next = c_var * exp_2th
                + model.epsilon_v * model.epsilon_v * v_avg * qg_g(tilde_theta * 2.0, dt);
            let c_mid = (c_var + c_next) * 0.5;

            let sig_s_sq_dt = var_avg * dt;
            let dw_seg = v_avg * sig_s_sq_dt;
            let w_mid = w_cum + dw_seg * 0.5;

            let i_cov_next = i_cov * exp_th + c_mid * sig_s_sq_dt;
            let i_cov_mid = (i_cov + i_cov_next) * 0.5;
            let y_bar_mid = model.lyapunov_y_bar(tm);
            let alpha_mid =
                instantaneous_2f_skew(q_mid, h_mid, pillar, model.rho_12, y_bar_mid, sig_mid);
            let weight_k = sig_s_sq_dt * (v_avg * w_mid + i_cov_mid);

            if ![sigma_s, rho_sv, tilde_theta, alpha_mid]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(Qg2fSvError::NumericalFailure(
                    "non-finite projected 2F-SV segment parameter".into(),
                ));
            }

            skew_num += alpha_mid * weight_k;
            skew_den += weight_k;
            rho_num += rho_sv * dw_seg;
            w_cum += dw_seg;
            v_mean = v_next;
            c_var = c_next;
            i_cov = i_cov_next;

            segments.push(ProjectedSegment {
                dt,
                sigma_s,
                rho_sv,
                tilde_theta_v: tilde_theta,
            });
        }
    }

    Ok(Integrated2fProjection {
        segments,
        w_cum,
        skew_num,
        skew_den,
        rho_num,
    })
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

    // sigma_S * g_sigma = M^T * (R_12 * w)
    let sg1 = m11 * rw1 + m21 * rw2;
    let sg2 = m12 * rw1 + m22 * rw2;

    // Projected vector u = Y_bar * q_mid, scalar denom = q_mid^T * Y_bar * q_mid
    let u1 = y_bar[0] * q_mid[0] + y_bar[1] * q_mid[1];
    let u2 = y_bar[1] * q_mid[0] + y_bar[2] * q_mid[1];
    let denom_y = q_mid[0] * u1 + q_mid[1] * u2;
    let sig_sq = sigma_s_mid * sigma_s_mid;
    if denom_y.val().abs() > 1e-34 && sig_sq.val() > 1e-34 {
        (sg1 * u1 + sg2 * u2) / (sig_sq * denom_y)
    } else {
        T::zero()
    }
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

    let integrated =
        integrate_2f_projected_segments(model, expiry, t0, q0, h0, true, |tm, e1_mid, e2_mid| {
            let [g1_tm_t0, g2_tm_t0] = model.g_factors(tm, t0);
            [g1_tm_t0 + e1_mid * d1_bar[0], g2_tm_t0 + e2_mid * d1_bar[1]]
        })?;
    let w_cum = integrated.w_cum;
    let skew_num = integrated.skew_num;
    let skew_den = integrated.skew_den;
    let rho_num = integrated.rho_num;

    if !w_cum.all_lanes_finite() || w_cum.val() <= 0.0 || !skew_den.all_lanes_finite() {
        return Err(Qg2fSvError::NumericalFailure(
            "degenerate projected swap-rate variance".into(),
        ));
    }
    let effective_skew_alpha = if skew_den.val().abs() > 1e-30 {
        skew_num / skew_den
    } else {
        T::zero()
    };
    let effective_rho_sv = rho_num / w_cum;
    let effective_normal_vol = (w_cum / expiry).sqrt();
    let effective_beta = effective_skew_alpha * s0;
    let effective_lognormal_vol = if s0.val() > 1e-10 {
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
    let denom_corr = (v1 * v2).sqrt();
    let swap_rate_correlation = if denom_corr.val() > 1e-24 {
        cov12 / denom_corr
    } else {
        T::one()
    };

    let integrated = integrate_2f_projected_segments(
        model,
        fixing_time,
        fixing_time,
        qz_tf,
        hz_tf,
        false,
        |tm, _, _| model.g_factors(tm, payment_time),
    )?;
    let w_cum = integrated.w_cum;
    let skew_num = integrated.skew_num;
    let skew_den = integrated.skew_den;
    let rho_num = integrated.rho_num;

    let effective_skew_alpha = if skew_den.val().abs() > 1e-30 {
        skew_num / skew_den
    } else {
        T::zero()
    };
    let effective_rho_sv = if w_cum.val() > 1e-30 {
        rho_num / w_cum
    } else {
        T::zero()
    };
    let effective_normal_vol = if w_cum.val() > 1e-30 {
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

/// Evaluates the exact piecewise-analytic complex Heston Riccati exponent
/// `E(u; eta) = C(0) + D(0) * V_0` with per-segment `(sigma_s, rho_sv, tilde_theta_v)`.
fn eval_piecewise_riccati_exponent<T: Real>(
    theta_v: T,
    epsilon_v: T,
    v0: T,
    segments: &[ProjectedSegment<T>],
    alpha: T,
    eta_opt: Option<f64>,
    u: f64,
) -> Result<Cplx<T>, Qg2fSvError> {
    let eps2 = epsilon_v * epsilon_v;
    let (eta_re, w_prod, mid_strip) = if let Some(eta) = eta_opt {
        let e_t = T::from_f64(eta);
        let u_t = T::from_f64(u);
        (
            e_t,
            Cplx::new(e_t, u_t).mul(Cplx::new(e_t - alpha, u_t)),
            false,
        )
    } else {
        (
            alpha * 0.5,
            Cplx::from_real(-(alpha * alpha * 0.25 + u * u)),
            true,
        )
    };

    let mut c_acc = Cplx::<T>::zero();
    let mut d_cur = Cplx::<T>::zero();

    for seg in segments.iter().rev() {
        let dt = seg.dt;
        let sig = seg.sigma_s;
        let rho_eps_sig = seg.rho_sv * epsilon_v * sig;
        let beta = Cplx::new(seg.tilde_theta_v - rho_eps_sig * eta_re, -rho_eps_sig * u);
        let gamma = w_prod.scale(sig * sig * 0.5);
        let (d_next, int_d) = crate::sv_cheyette_swaption_cms::step_sv_cheyette_riccati_segment(
            d_cur, beta, gamma, eps2, dt, mid_strip,
        )
        .map_err(|msg| Qg2fSvError::NumericalFailure(msg.into()))?;
        c_acc = c_acc.add(int_d.scale(theta_v));
        d_cur = d_next;
    }

    Ok(c_acc.add(d_cur.scale(v0)))
}

fn build_phase_aware_u_panels(u0: f64, u_max: f64, max_ell_abs: f64) -> (Vec<(f64, f64)>, f64) {
    let max_ell_q = if max_ell_abs > 1e-12 {
        2.0_f64.powi(max_ell_abs.log2().ceil() as i32)
    } else {
        0.0
    };
    let mut max_du = if max_ell_q > 0.0 {
        (6.0 * std::f64::consts::PI) / max_ell_q
    } else {
        f64::INFINITY
    };
    let mut panels: Vec<(f64, f64)> = Vec::with_capacity(20);
    panels.push((0.0, u0));
    let mut u_lo = u0;
    while u_lo < u_max - 1e-12 * u0 {
        let u_hi = (u_lo * 2.0).min(u_max);
        panels.push((u_lo, u_hi));
        u_lo = u_hi;
    }
    const MAX_SUB_PANELS: usize = 512;
    let total_sub: usize = panels
        .iter()
        .map(|&(a, b)| {
            if max_du.is_finite() {
                ((b - a) / max_du).ceil().max(1.0) as usize
            } else {
                1
            }
        })
        .sum();
    if total_sub > MAX_SUB_PANELS {
        let budget = MAX_SUB_PANELS.saturating_sub(panels.len()).max(1) as f64;
        max_du = (u_max / budget).max(max_du);
    }
    (panels, max_du)
}

fn eval_real_shifted_exponent(
    theta_v: f64,
    epsilon_v: f64,
    v0: f64,
    segments: &[ProjectedSegment<f64>],
    alpha: f64,
    eta: f64,
) -> Option<f64> {
    let eps2 = epsilon_v * epsilon_v;
    let mut c_acc = 0.0;
    let mut d_cur = 0.0;

    for seg in segments.iter().rev() {
        let dt = seg.dt;
        let sig = seg.sigma_s;
        let beta = seg.tilde_theta_v - seg.rho_sv * epsilon_v * sig * eta;
        let gamma = 0.5 * sig * sig * eta * (eta - alpha);
        let disc = beta * beta - 2.0 * eps2 * gamma;
        if disc >= 0.0 {
            let d = disc.sqrt();
            let s_d = real_decay_ratio(d * dt) * dt;
            let r_m = if beta >= 0.0 || eps2 <= 1e-16 {
                let bp = beta + d;
                if bp.abs() <= 1e-24 {
                    if eps2 <= 1e-16 {
                        c_acc += theta_v * (d_cur * dt + 0.5 * gamma * dt * dt);
                        d_cur += gamma * dt;
                        continue;
                    }
                    0.0
                } else {
                    2.0 * gamma / bp
                }
            } else {
                (beta - d) / eps2
            };
            let eta_r = 0.5 * (r_m - d_cur);
            let w = eta_r * s_d * eps2;
            let denom = 1.0 + w;
            if !denom.is_finite() || denom <= 0.15 {
                return None;
            }
            let c_tilde = gamma - 0.5 * eps2 * r_m * d_cur;
            let d_next = (d_cur * (-d * dt).exp() + c_tilde * s_d) / denom;
            let log_term = 2.0 * eta_r * s_d * real_log1p_over_x(w);
            c_acc += theta_v * (r_m * dt - log_term);
            d_cur = d_next;
        } else {
            let delta = (-disc).sqrt();
            let th0 = ((eps2 * d_cur - beta) / delta).atan();
            let th1 = th0 + 0.5 * delta * dt;
            if !th1.is_finite() || th1 >= std::f64::consts::FRAC_PI_2 - 0.20 {
                return None;
            }
            let d_next = (beta + delta * th1.tan()) / eps2;
            let ratio_cos = th1.cos() / th0.cos();
            if !ratio_cos.is_finite() || ratio_cos <= 0.0 {
                return None;
            }
            c_acc += theta_v * ((beta / eps2) * dt - (2.0 / eps2) * ratio_cos.ln());
            d_cur = d_next;
        }
        if !c_acc.is_finite() || !d_cur.is_finite() {
            return None;
        }
    }
    let e0 = c_acc + d_cur * v0;
    e0.is_finite().then_some(e0)
}

#[allow(clippy::too_many_arguments)]
fn choose_shifted_contour_eta(
    theta_v: f64,
    epsilon_v: f64,
    v0: f64,
    primal_segments: &[ProjectedSegment<f64>],
    alpha_p: f64,
    sig_tot_p: f64,
    ell_max_abs: f64,
    is_right_wing: bool,
) -> Option<(f64, f64)> {
    let sign = if is_right_wing { 1.0 } else { -1.0 };
    let base = if is_right_wing {
        alpha_p.max(0.0)
    } else {
        alpha_p.min(0.0)
    };
    let step0 = 2.0_f64.powi((0.5 / sig_tot_p.max(1e-10)).log2().floor() as i32);

    let mut offset = step0;
    let mut best: Option<(f64, f64, f64)> = None;
    for _ in 0..20 {
        let eta = base + sign * offset;
        if let Some(e0) =
            eval_real_shifted_exponent(theta_v, epsilon_v, v0, primal_segments, alpha_p, eta)
        {
            let obj = e0 - offset * ell_max_abs - (eta * (eta - alpha_p)).abs().max(1e-30).ln();
            best = Some((eta, e0, obj));
            break;
        }
        offset *= 0.5;
    }
    best?;

    let step_factor = std::f64::consts::SQRT_2;
    let mut cur_off = offset * step_factor;
    for _ in 0..48 {
        let eta = base + sign * cur_off;
        if !eta.is_finite() {
            break;
        }
        let Some(e0) =
            eval_real_shifted_exponent(theta_v, epsilon_v, v0, primal_segments, alpha_p, eta)
        else {
            break;
        };
        let obj = e0 - cur_off * ell_max_abs - (eta * (eta - alpha_p)).abs().max(1e-30).ln();
        if obj < best.unwrap().2 {
            best = Some((eta, e0, obj));
        } else {
            break;
        }
        cur_off *= step_factor;
    }
    best.map(|(eta, e0, _)| (eta, e0))
}

/// Core strike-shared Complex Riccati-Lewis unit option pricer over projected segments.
#[allow(clippy::too_many_arguments)]
fn price_projected_riccati_strip<T: Real>(
    theta_v: T,
    epsilon_v: T,
    v0: T,
    segments: &[ProjectedSegment<T>],
    forward: T,
    alpha: T,
    w_tot: T,
    strikes: &[T],
    is_call: bool,
) -> Result<Vec<T>, Qg2fSvError> {
    let sig_tot = if w_tot.val() > 0.0 {
        w_tot.sqrt()
    } else {
        T::zero()
    };

    let mut base_options = Vec::with_capacity(strikes.len());
    let mut ell_k = Vec::with_capacity(strikes.len());
    let mut sqrt_kf = Vec::with_capacity(strikes.len());
    let mut active_mask = Vec::with_capacity(strikes.len());

    for &strike in strikes {
        let dk = strike - forward;
        let kf = T::one() + alpha * dk;
        let opt_cv = displaced_black_option(forward, strike, sig_tot, alpha, is_call);
        base_options.push(opt_cv);
        if kf.val() > 1e-14 && sig_tot.val() > 1e-14 {
            ell_k.push(dk * real_log1p_over_x(alpha * dk));
            sqrt_kf.push(kf.sqrt());
            active_mask.push(true);
        } else {
            ell_k.push(T::zero());
            sqrt_kf.push(T::zero());
            active_mask.push(false);
        }
    }

    let mut sv_adjustments = vec![T::zero(); strikes.len()];
    let mut shifted_units: Vec<Option<T>> = vec![None; strikes.len()];
    let mut in_blend = vec![false; strikes.len()];
    let any_active = active_mask.iter().any(|&a| a);
    let need_integral =
        any_active && (epsilon_v.val() > 0.0 || epsilon_v.has_nonzero_derivative_lanes());

    if need_integral {
        let u0_raw = (1.5 / sig_tot.val().max(1e-10)).clamp(0.5, 1e8);
        let u0 = 2.0_f64.powi(u0_raw.log2().round() as i32);

        let th_p = theta_v.val();
        let eps_p = epsilon_v.val();
        let v0_p = v0.val();
        let primal_segments: Vec<ProjectedSegment<f64>> = segments
            .iter()
            .map(|s| ProjectedSegment {
                dt: s.dt,
                sigma_s: s.sigma_s.val(),
                rho_sv: s.rho_sv.val(),
                tilde_theta_v: s.tilde_theta_v.val(),
            })
            .collect();
        let alpha_p = alpha.val();
        let w_tot_p = w_tot.val();
        let sig_tot_p = sig_tot.val();
        let u_cap = u0 * 65_536.0;
        let gl32 = gauss_legendre(32);
        let gl_x = gl32.nodes();
        let gl_w = gl32.weights();
        let inv_pi = std::f64::consts::FRAC_1_PI;

        let mut mid_indices: Vec<usize> = Vec::with_capacity(strikes.len());
        let mut wing_right: Vec<usize> = Vec::new();
        let mut wing_left: Vec<usize> = Vec::new();
        for idx in 0..strikes.len() {
            if !active_mask[idx] {
                continue;
            }
            let lv = ell_k[idx].val();
            let ratio_p = lv.abs() / sig_tot_p;
            if ratio_p <= 1.75 {
                mid_indices.push(idx);
            } else {
                if ratio_p < 2.25 {
                    mid_indices.push(idx);
                    in_blend[idx] = true;
                }
                if lv > 0.0 {
                    wing_right.push(idx);
                } else {
                    wing_left.push(idx);
                }
            }
        }

        for (wing_candidates, is_right_wing) in [(&wing_right, true), (&wing_left, false)] {
            if wing_candidates.is_empty() {
                continue;
            }
            let base_eta = if is_right_wing {
                alpha_p.max(0.0)
            } else {
                alpha_p.min(0.0)
            };
            let mut buckets: std::collections::BTreeMap<(u64, i32), (f64, f64, Vec<usize>)> =
                std::collections::BTreeMap::new();
            for &idx in wing_candidates {
                let ell_abs = ell_k[idx].val().abs();
                if let Some((eta_shift, e0_p)) = choose_shifted_contour_eta(
                    th_p,
                    eps_p,
                    v0_p,
                    &primal_segments,
                    alpha_p,
                    sig_tot_p,
                    ell_abs,
                    is_right_wing,
                ) {
                    let ell_q_exp = if ell_abs > 1e-12 {
                        ell_abs.log2().ceil() as i32
                    } else {
                        i32::MIN
                    };
                    buckets
                        .entry((eta_shift.to_bits(), ell_q_exp))
                        .or_insert_with(|| (eta_shift, e0_p, Vec::new()))
                        .2
                        .push(idx);
                } else if !in_blend[idx] {
                    mid_indices.push(idx);
                }
            }

            for (eta_shift, e0_p, wing_indices) in buckets.into_values() {
                let max_ell_w = wing_indices
                    .iter()
                    .map(|&idx| ell_k[idx].val().abs())
                    .fold(0.0_f64, f64::max);
                let offset = (eta_shift - base_eta).abs();
                let u0_floor = u0 / 65_536.0;
                let mut u0_w =
                    u0.min(2.0_f64.powi((2.0 * offset).max(u0_floor).log2().round() as i32));
                while u0_w > u0_floor {
                    let e_sv_p = eval_piecewise_riccati_exponent(
                        th_p,
                        eps_p,
                        v0_p,
                        &primal_segments,
                        alpha_p,
                        Some(eta_shift),
                        u0_w,
                    )?;
                    if e_sv_p.re - e0_p >= -4.0 {
                        break;
                    }
                    u0_w *= 0.5;
                }

                let mut u_max_w = u0_w * 4.0;
                while u_max_w < u_cap {
                    let e_sv_p = eval_piecewise_riccati_exponent(
                        th_p,
                        eps_p,
                        v0_p,
                        &primal_segments,
                        alpha_p,
                        Some(eta_shift),
                        u_max_w,
                    )?;
                    if e_sv_p.re - e0_p < -48.0 {
                        break;
                    }
                    u_max_w *= 2.0;
                }
                u_max_w = u_max_w.min(u_cap);
                let (w_panels, max_du_w) = build_phase_aware_u_panels(u0_w, u_max_w, max_ell_w);

                let mut wing_acc = vec![T::zero(); wing_indices.len()];
                let eta_t = T::from_f64(eta_shift);
                let eta_ma_t = eta_t - alpha;
                for &(panel_lo, panel_hi) in &w_panels {
                    let span = panel_hi - panel_lo;
                    let n_sub = if max_du_w.is_finite() {
                        (span / max_du_w).ceil().max(1.0) as usize
                    } else {
                        1
                    };
                    let sub_du = span / n_sub as f64;
                    let half_span = 0.5 * sub_du;
                    for sub in 0..n_sub {
                        let mid = panel_lo + (sub as f64 + 0.5) * sub_du;
                        for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                            let u = mid + half_span * xi;
                            let quad_w = wi * half_span * inv_pi;
                            let e_sv = eval_piecewise_riccati_exponent(
                                theta_v,
                                epsilon_v,
                                v0,
                                segments,
                                alpha,
                                Some(eta_shift),
                                u,
                            )?;
                            if e_sv.re.val() - e0_p < -700.0 {
                                continue;
                            }
                            let e_norm = Cplx::new(e_sv.re - e0_p, e_sv.im).exp();
                            let u_t = T::from_f64(u);
                            let denom_w = Cplx::new(eta_t, u_t).mul(Cplx::new(eta_ma_t, u_t));
                            let coeff = e_norm.div(denom_w).scale_f64(quad_w);
                            for (loc, &idx) in wing_indices.iter().enumerate() {
                                let phase = -ell_k[idx] * u;
                                wing_acc[loc] += phase.cos() * coeff.re - phase.sin() * coeff.im;
                            }
                        }
                    }
                }
                for (loc, &idx) in wing_indices.iter().enumerate() {
                    let prefactor = ((alpha - eta_shift) * ell_k[idx] + e0_p).exp();
                    let otm_unit = (prefactor * wing_acc[loc]).max_val(T::zero());
                    let unit = if is_call == is_right_wing {
                        otm_unit
                    } else if is_call {
                        (forward - strikes[idx]) + otm_unit
                    } else {
                        (strikes[idx] - forward) + otm_unit
                    };
                    shifted_units[idx] = Some(unit);
                }
            }
        }

        if !mid_indices.is_empty() {
            let mut u_max = u0 * 4.0;
            while u_max < u_cap {
                let e_bs_p = -0.5 * w_tot_p * (0.25 * alpha_p * alpha_p + u_max * u_max);
                let e_sv_p = eval_piecewise_riccati_exponent(
                    th_p,
                    eps_p,
                    v0_p,
                    &primal_segments,
                    alpha_p,
                    None,
                    u_max,
                )?;
                if e_bs_p < -48.0 && e_sv_p.re < -48.0 {
                    break;
                }
                u_max *= 2.0;
            }
            u_max = u_max.min(u_cap);

            let max_ell_raw = mid_indices
                .iter()
                .map(|&idx| ell_k[idx].val().abs())
                .fold(0.0_f64, f64::max);
            let (base_panels, max_du) = build_phase_aware_u_panels(u0, u_max, max_ell_raw);
            let quarter_alpha_sq = alpha * alpha * 0.25;

            for &(panel_lo, panel_hi) in &base_panels {
                let span = panel_hi - panel_lo;
                let n_sub = if max_du.is_finite() {
                    (span / max_du).ceil().max(1.0) as usize
                } else {
                    1
                };
                let sub_du = span / n_sub as f64;
                let half_span = 0.5 * sub_du;
                for sub in 0..n_sub {
                    let mid = panel_lo + (sub as f64 + 0.5) * sub_du;
                    for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                        let u = mid + half_span * xi;
                        let quad_w = wi * half_span * inv_pi;

                        let u2_plus_qa2 = quarter_alpha_sq + u * u;
                        let e_bs = -(w_tot * u2_plus_qa2) * 0.5;
                        let e_sv = eval_piecewise_riccati_exponent(
                            theta_v, epsilon_v, v0, segments, alpha, None, u,
                        )?;
                        let diff_exp = Cplx::new(e_sv.re - e_bs, e_sv.im);
                        let phi_diff = if e_bs.val() < -700.0 && e_sv.re.val() < -700.0 {
                            continue;
                        } else if e_bs.val() < -750.0 {
                            e_sv.exp()
                        } else if e_bs.val() < -500.0 {
                            e_sv.exp().sub(Cplx::from_real(e_bs.exp()))
                        } else {
                            diff_exp.expm1().scale(e_bs.exp())
                        };
                        let coeff = phi_diff.scale(T::from_f64(quad_w) / u2_plus_qa2);

                        for &idx in &mid_indices {
                            let phase = -ell_k[idx] * u;
                            sv_adjustments[idx] += phase.cos() * coeff.re - phase.sin() * coeff.im;
                        }
                    }
                }
            }
            for &idx in &mid_indices {
                sv_adjustments[idx] *= sqrt_kf[idx];
            }
        }
    }

    let mut units = Vec::with_capacity(strikes.len());
    for (idx, &strike) in strikes.iter().enumerate() {
        let intrinsic = if is_call {
            (forward - strike).max_val(T::zero())
        } else {
            (strike - forward).max_val(T::zero())
        };
        let mid_unit = base_options[idx] - sv_adjustments[idx];
        let unit = match shifted_units[idx] {
            Some(u_sh) if in_blend[idx] => {
                let ell_abs = if ell_k[idx].val() >= 0.0 {
                    ell_k[idx]
                } else {
                    -ell_k[idx]
                };
                let s = (ell_abs / sig_tot - T::from_f64(1.75)) * T::from_f64(2.0);
                let s2 = s * s;
                let w =
                    s2 * s * (T::from_f64(10.0) - T::from_f64(15.0) * s + T::from_f64(6.0) * s2);
                ((T::one() - w) * mid_unit + w * u_sh).max_val(intrinsic)
            }
            Some(u_sh) => u_sh.max_val(intrinsic),
            None => mid_unit.max_val(intrinsic),
        };
        if !unit.all_lanes_finite() {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite Riccati-Lewis unit option value".into(),
            ));
        }
        units.push(unit);
    }
    Ok(units)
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
        let units = price_projected_riccati_strip(
            model.theta_v,
            model.epsilon_v,
            model.v0,
            &built.segments,
            proj.forward_swap_rate,
            proj.effective_skew_alpha,
            proj.total_normal_variance,
            strikes,
            is_payer,
        )?;
        let prices: Vec<T> = units
            .into_iter()
            .map(|u| notional * proj.annuity * u)
            .collect();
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
        let base_unit = displaced_black_option(
            proj.forward_swap_rate,
            spec.strike,
            proj.total_normal_variance.sqrt(),
            proj.effective_skew_alpha,
            spec.is_payer,
        );
        Ok(Qg2fSvEuropeanSwaptionReport {
            price: prices[0],
            displaced_black_price: spec.notional * proj.annuity * base_unit,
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
        let opt_unit = price_projected_riccati_strip(
            model.theta_v,
            model.epsilon_v,
            model.v0,
            &built.segments,
            proj.forward_spread,
            proj.effective_skew_alpha,
            proj.total_normal_variance,
            &[strike],
            is_cap,
        )?[0];
        let (cap_unit, floor_unit) = if is_cap {
            (
                opt_unit,
                (opt_unit - (proj.forward_spread - strike)).max_val(T::zero()),
            )
        } else {
            (
                (opt_unit + (proj.forward_spread - strike)).max_val(T::zero()),
                opt_unit,
            )
        };
        let scale = notional * accrual_factor * built.discount_factor_pay;
        let coupon_pv = scale * proj.forward_spread;
        let caplet_pv = scale * cap_unit;
        let floorlet_pv = scale * floor_unit;
        let option_pv = if is_cap { caplet_pv } else { floorlet_pv };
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
