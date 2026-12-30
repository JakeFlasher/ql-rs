use super::{
    BsSpreadRates, ConditionalBsMoments, FactorLevyProcess2D, HurdZhouFftConfig, HurdZhouFftGrid,
    HurdZhouQuadConfig, SpreadOptionSpec, apply_spread_parity, build_bs_spread_nodes,
    build_graded_edges, build_halfline_gl16, complex_ln_gamma, conditional_bs_spread_quad,
    gaussian_conditional_spread_price_exact, hurd_zhou_log_payoff_transform, is_pure_gaussian,
    push_gl16_panel, spread_intrinsic,
};
use crate::fft::radix2_fft_in_place;
use crate::time_changed_and_sato::PricingExponent;
use crate::{LevyModel, QlError};
use ql_ad::Real;
use ql_instruments::OptionType;
use std::f64::consts::{PI, TAU};

const MAX_QUADRATURE_NODES: usize = 1_500_000;
const LEWIS_FREQUENCY_LIMIT: f64 = 1e7;

struct QuadPlan2D {
    nodes: Vec<(f64, f64, f64, f64, f64)>, // (u1, u2, weight, ln_p_re, ln_p_im)
}

fn build_hurd_zhou_plan<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    mu: [T; 2],
    expiry: T,
    x1_val: f64,
    x2_val: f64,
    (eps1, eps2): (f64, f64),
    config: &HurdZhouQuadConfig,
) -> Result<Option<QuadPlan2D>, QlError> {
    const RAY_U_CAP: f64 = 2048.0;

    let (all_converged, s11, s_diff, v_max, w_neg_max, w_pos_max) = ql_ad::TapeScope::probe(|| {
        let (s11_t, s12_t, s22_t) =
            model
                .covariance(expiry)
                .unwrap_or((T::zero(), T::zero(), T::zero()));
        let s11 = s11_t.val().max(0.0);
        let s12 = s12_t.val();
        let s22 = s22_t.val().max(0.0);
        let s_diff = (s11 - 2.0 * s12 + s22).max(0.0);
        let eps1_t = T::from_f64(eps1);
        let eps2_t = T::from_f64(eps2);
        let log_env = |v: f64, w: f64| -> f64 {
            let u1 = v - w;
            let u2 = w;
            let (pr, _) = model.char_exponent_fast(
                mu,
                T::from_f64(u1),
                T::from_f64(u2),
                eps1_t,
                eps2_t,
                expiry,
            );
            let lr = hurd_zhou_log_payoff_transform(u1, u2, eps1, eps2)
                .map(|(r, _)| r)
                .unwrap_or(f64::NEG_INFINITY);
            pr.val() + lr
        };
        let peak = log_env(0.0, 0.0);
        let target = peak + config.tail_tol.ln();
        let probe_ray = |ray: &dyn Fn(f64) -> (f64, f64), base_scale: f64| -> (f64, bool) {
            let mut u = base_scale.clamp(4.0, 64.0);
            while u < RAY_U_CAP {
                let (rv, rw) = ray(u);
                if log_env(rv, rw) < target {
                    return (u, true);
                }
                u *= 1.6;
            }
            let (rv, rw) = ray(RAY_U_CAP);
            (RAY_U_CAP, log_env(rv, rw) < target)
        };
        let v_scale = (8.0 / s11.max(1e-8).sqrt()).clamp(6.0, 64.0);
        let w_scale = (8.0 / s_diff.max(1e-8).sqrt()).clamp(6.0, 64.0);
        let ratio_w = if s_diff > 1e-12 {
            (s11 - s12) / s_diff
        } else {
            0.0
        };
        let ratio_v = if s11 > 1e-12 { (s11 - s12) / s11 } else { 0.0 };
        // Probe all coordinate axes AND both Quadrant-I (s11 > s12) and Quadrant-IV (s11 < s12) ridges.
        let (v_ax, c1) = probe_ray(&|v| (v, 0.0), v_scale);
        let (v_opt, c2) = probe_ray(&|v| (v, v * ratio_w), v_scale);
        let (wn_ax, c3) = probe_ray(&|w| (0.0, -w), w_scale);
        let (wn_opt, c4) = probe_ray(&|w| ((-w * ratio_v).max(0.0), -w), w_scale);
        let (wp_ax, c5) = probe_ray(&|w| (0.0, w), w_scale);
        let (wp_opt, c6) = probe_ray(&|w| ((w * ratio_v).max(0.0), w), w_scale);
        (
            c1 && c2 && c3 && c4 && c5 && c6,
            s11,
            s_diff,
            v_ax.max(v_opt),
            wn_ax.max(wn_opt),
            wp_ax.max(wp_opt),
        )
    });
    if !all_converged {
        return Ok(None);
    }

    let a1 = -(eps1 + eps2 + 1.0);
    let a2 = eps2;
    let hard_max_panels = config.max_panels.max(256);
    let mu1_t = mu[0].val() * expiry.val();
    let mu2_t = mu[1].val() * expiry.val();
    // Resolve BOTH Fourier phase oscillations AND sharp diagonal Gaussian ridges
    // (transverse widths ~ 1/sqrt(s11) in v and 1/sqrt(s_diff) in w).
    let osc_v = x1_val
        .abs()
        .max((x1_val + mu1_t).abs())
        .max(2.8 * s11.sqrt());
    let osc_w = (x1_val - x2_val)
        .abs()
        .max((x1_val - x2_val + mu1_t - mu2_t).abs())
        .max(2.8 * s_diff.sqrt());

    let Some(v_nodes) = build_halfline_gl16(v_max, a1, osc_v, config.min_panels, hard_max_panels)
    else {
        return Ok(None);
    };
    let Some(w_neg_nodes) =
        build_halfline_gl16(w_neg_max, a2, osc_w, config.min_panels, hard_max_panels)
    else {
        return Ok(None);
    };
    let Some(w_pos_nodes) = build_halfline_gl16(
        w_pos_max,
        a2,
        osc_w,
        (config.min_panels / 2).max(2),
        hard_max_panels,
    ) else {
        return Ok(None);
    };

    let total_w = w_neg_nodes.len() + w_pos_nodes.len();
    if v_nodes.len().saturating_mul(total_w) > MAX_QUADRATURE_NODES {
        return Ok(None);
    }

    let lg_v: Vec<(f64, f64)> = v_nodes
        .iter()
        .map(|&(v, _)| complex_ln_gamma(a1, v))
        .collect::<Result<_, _>>()?;
    let mut w_all = Vec::with_capacity(total_w);
    for &(w_mag, wt) in &w_neg_nodes {
        w_all.push((-w_mag, wt));
    }
    for &(w_mag, wt) in &w_pos_nodes {
        w_all.push((w_mag, wt));
    }
    let lg_w: Vec<(f64, f64)> = w_all
        .iter()
        .map(|&(w, _)| complex_ln_gamma(a2, -w))
        .collect::<Result<_, _>>()?;

    let a3 = 1.0 - eps1;
    let (ln_p0_re, _) = hurd_zhou_log_payoff_transform(0.0, 0.0, eps1, eps2)?;
    let prune_cutoff = ln_p0_re - 45.0;
    let mut nodes = Vec::with_capacity(v_nodes.len() * w_all.len());
    for (&(v, wv), &(l1r, l1i)) in v_nodes.iter().zip(&lg_v) {
        for (&(w, ww), &(l2r, l2i)) in w_all.iter().zip(&lg_w) {
            let u1 = v - w;
            let u2 = w;
            let (l3r, l3i) = complex_ln_gamma(a3, u1)?;
            let ln_p_re = l1r + l2r - l3r;
            // Parameter-independent pruning of exponentially negligible tail (|Phi(u+ie)| <= Phi(ie)).
            if ln_p_re < prune_cutoff {
                continue;
            }
            let ln_p_im = l1i + l2i - l3i;
            nodes.push((u1, u2, wv * ww, ln_p_re, ln_p_im));
        }
    }
    Ok(Some(QuadPlan2D { nodes }))
}

/// Select an admissible damping contour along the convex strip segment
/// $(-1, 0) + \lambda(\epsilon_1 + 1, \epsilon_2)$ ($\lambda \in (0, 1]$) whenever the
/// configured contour would suffer severe high-vol or small-strike `f64` damping amplification.
fn select_effective_contour<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    mu: [T; 2],
    expiry: T,
    (x1_val, x2_val): (f64, f64),
    scale_log: f64,
    upper_log: f64,
    config: &HurdZhouQuadConfig,
) -> (f64, f64, f64) {
    ql_ad::TapeScope::probe(|| {
        let origin_excess = |e1: f64, e2: f64| -> f64 {
            let (pr, _) = model.char_exponent_fast(
                mu,
                T::zero(),
                T::zero(),
                T::from_f64(e1),
                T::from_f64(e2),
                expiry,
            );
            let lr = hurd_zhou_log_payoff_transform(0.0, 0.0, e1, e2)
                .map(|(r, _)| r)
                .unwrap_or(f64::INFINITY);
            let log_peak = scale_log - e1 * x1_val - e2 * x2_val + pr.val() + lr;
            log_peak - upper_log
        };
        let mut best_e1 = config.eps1;
        let mut best_e2 = config.eps2;
        let mut best_excess = origin_excess(best_e1, best_e2);
        if best_excess <= 12.0 {
            return (best_e1, best_e2, best_excess);
        }
        let mut lambda = 0.5_f64;
        for _ in 0..12 {
            let cand_e1 = -1.0 + lambda * (config.eps1 + 1.0);
            let cand_e2 = lambda * config.eps2;
            if cand_e2 > 1e-6
                && cand_e1 + cand_e2 < -1.0 - 1e-6
                && model.validate_strip(cand_e1, cand_e2).is_ok()
            {
                let ex = origin_excess(cand_e1, cand_e2);
                if ex < best_excess {
                    best_e1 = cand_e1;
                    best_e2 = cand_e2;
                    best_excess = ex;
                    if best_excess <= 12.0 {
                        break;
                    }
                }
            }
            lambda *= 0.5;
        }
        (best_e1, best_e2, best_excess)
    })
}

/// High-order 2D graded Gauss–Legendre evaluator for Hurd & Zhou (2010) spread options
/// $(w_1 S_1(T) - w_2 S_2(T) - K)_+$ ($K > 0$, puts via exact spread put-call parity).
/// Generic across `f64`, `Dual`, `Dual2`, and `TapeVar`.
pub fn price_spread_hurd_zhou<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    spec: &SpreadOptionSpec<T>,
    config: &HurdZhouQuadConfig,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        spec.validate(true)?;
        model.validate_strip(config.eps1, config.eps2)?;
        if spec.expiry.val() == 0.0 {
            let intrinsic = spread_intrinsic(spec);
            if !intrinsic.all_lanes_finite() {
                return Err(QlError::InvalidArgument("non-finite spread intrinsic"));
            }
            return Ok(intrinsic);
        }
        let (s11, _s12, s22) = model.covariance(spec.expiry)?;
        let legs = spec.prepaid_legs(model.risk_free_rate, model.dividend_yields, spec.expiry);
        let [f1_disc, f2_disc, k_disc] = legs;
        if !legs.iter().all(Real::all_lanes_finite) {
            return Err(QlError::InvalidArgument("non-finite prepaid spread legs"));
        }
        // A passive deterministic leg leaves a single Black payoff. Preserve
        // unsquared volatilities even when their variances underflow.
        if let Some((sig1, sig2, _)) = model.exact_bs_params() {
            let gap = spec.prepaid_gap(model.risk_free_rate, model.dividend_yields, legs);
            if sig2.val() == 0. && !sig2.has_nonzero_derivative_lanes() {
                return gaussian_exchange_price(
                    f1_disc,
                    f2_disc + k_disc,
                    gap,
                    sig1 * spec.expiry.sqrt(),
                    spec.option_type,
                );
            }
            if sig1.val() == 0. && !sig1.has_nonzero_derivative_lanes() {
                let k = f1_disc - k_disc;
                if k.val() <= 0. {
                    return Ok(crate::intrinsic_value(gap, T::zero(), spec.option_type));
                }
                let kind = if spec.option_type.is_call() {
                    OptionType::Put
                } else {
                    OptionType::Call
                };
                return gaussian_exchange_price(f2_disc, k, -gap, sig2 * spec.expiry.sqrt(), kind);
            }
        }
        if s11.val() == 0.0 && s22.val() == 0.0 {
            let diff = spec.prepaid_gap(model.risk_free_rate, model.dividend_yields, legs);
            let det = if spec.option_type.is_call() {
                diff.max_val(T::zero())
            } else {
                (-diff).max_val(T::zero())
            };
            return Ok(det);
        }

        let mu = model.pricing_drifts_unchecked();
        let x1 = ql_math::scaled_math::log_ratio(spec.weight1 * spec.spot1, spec.strike);
        let x2 = ql_math::scaled_math::log_ratio(spec.weight2 * spec.spot2, spec.strike);
        let inv_2pi_sq = 1.0 / (2.0 * PI * PI);
        let upper_scale = f1_disc.val().max(f2_disc.val() + k_disc.val());
        let scale_val = k_disc.val() * inv_2pi_sq;
        let (eps1_eff, eps2_eff, peak_excess) = select_effective_contour(
            model,
            mu,
            spec.expiry,
            (x1.val(), x2.val()),
            scale_val.ln(),
            upper_scale.ln(),
            config,
        );
        if !peak_excess.is_finite() || peak_excess > 25.0 {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou damping amplification exceeds f64 precision",
            ));
        }

        let pure_gaussian = is_pure_gaussian(model);
        let rates = BsSpreadRates {
            rate: model.risk_free_rate,
            div_yields: model.dividend_yields,
        };
        if pure_gaussian {
            let (g_s11, g_s12, g_s22, gap) = model.gaussian_cov_and_singular_gap(spec.expiry);
            let is_near_degenerate = g_s11.val() <= 1e-18
                || g_s22.val() <= 1e-18
                || gap.v_cond1.val() <= 1e-6 * g_s11.val();
            if is_near_degenerate {
                return gaussian_conditional_spread_price_exact(
                    spec,
                    g_s11,
                    g_s12,
                    g_s22,
                    Some(gap),
                    rates,
                );
            }
        }

        let Some(plan) = build_hurd_zhou_plan(
            model,
            mu,
            spec.expiry,
            x1.val(),
            x2.val(),
            (eps1_eff, eps2_eff),
            config,
        )?
        else {
            if pure_gaussian {
                let (g_s11, g_s12, g_s22, gap) = model.gaussian_cov_and_singular_gap(spec.expiry);
                return gaussian_conditional_spread_price_exact(
                    spec,
                    g_s11,
                    g_s12,
                    g_s22,
                    Some(gap),
                    rates,
                );
            }
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou 2D quadrature exceeds Nyquist panel budget",
            ));
        };

        let eps1 = T::from_f64(eps1_eff);
        let eps2 = T::from_f64(eps2_eff);
        let log_damp = -eps1 * x1 - eps2 * x2;
        let bs_cov = model.bs_unit_cov();
        let mut sum = T::zero();
        let mut sum_abs = 0.0_f64;
        for &(u1_f, u2_f, wt, ln_p_re, ln_p_im) in &plan.nodes {
            let u1 = T::from_f64(u1_f);
            let u2 = T::from_f64(u2_f);
            let (psi_r, psi_i) = if let Some((s1_sq, s12_u, s2_sq)) = bs_cov {
                FactorLevyProcess2D::<T, Z, Y>::char_exponent_bs(
                    mu,
                    s1_sq,
                    s12_u,
                    s2_sq,
                    u1,
                    u2,
                    eps1,
                    eps2,
                    spec.expiry,
                )
            } else {
                model.char_exponent_fast(mu, u1, u2, eps1, eps2, spec.expiry)
            };
            let log_amp = log_damp + psi_r + ln_p_re;
            let amp = log_amp.exp();
            let phase = x1 * u1_f + x2 * u2_f + psi_i + ln_p_im;
            let term = amp * phase.cos() * wt;
            sum_abs += amp.val().abs() * wt;
            sum += term;
        }
        if !sum_abs.is_finite() || scale_val * sum_abs > 1e11 * upper_scale {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou quadrature damping cancellation exceeds f64 precision",
            ));
        }
        apply_spread_parity(k_disc * sum * inv_2pi_sq, spec.option_type, legs)
    })
}

/// Precomputed radix-2 Bluestein / Chirp-Z plan for $\sum_{k=0}^{N-1} x_k e^{+i \alpha k m}$.
struct ChirpZInversePlan {
    n: usize,
    size: usize,
    chirp: Vec<(f64, f64)>,
    kernel_fft: Vec<(f64, f64)>,
}

impl ChirpZInversePlan {
    fn new(n: usize, alpha: f64) -> Self {
        let size = (2 * n - 1).next_power_of_two();
        let mut chirp = Vec::with_capacity(n);
        let mut kernel_fft = vec![(0.0, 0.0); size];
        for k in 0..n {
            let ang = 0.5 * alpha * (k as f64) * (k as f64);
            let (s, c) = ang.sin_cos();
            chirp.push((c, s));
            kernel_fft[k] = (c, -s);
            if k != 0 {
                kernel_fft[size - k] = (c, -s);
            }
        }
        radix2_fft_in_place(&mut kernel_fft, false);
        Self {
            n,
            size,
            chirp,
            kernel_fft,
        }
    }

    fn apply_in_place<T: Real>(&self, values: &mut [(T, T)], scratch: &mut [(T, T)]) {
        for slot in scratch.iter_mut() {
            *slot = (T::zero(), T::zero());
        }
        for k in 0..self.n {
            let (c, s) = self.chirp[k];
            let (xr, xi) = values[k];
            scratch[k] = (xr * c - xi * s, xr * s + xi * c);
        }
        radix2_fft_in_place(scratch, false);
        for (a, &(br, bi)) in scratch.iter_mut().zip(&self.kernel_fft) {
            let (ar, ai) = *a;
            *a = (ar * br - ai * bi, ar * bi + ai * br);
        }
        radix2_fft_in_place(scratch, true);
        for m in 0..self.n {
            let (c, s) = self.chirp[m];
            let (yr, yi) = scratch[m];
            values[m] = (yr * c - yi * s, yr * s + yi * c);
        }
    }
}

fn apply_2d_transform_in_place<T: Real>(
    grid: &mut [(T, T)],
    n: usize,
    mut transform_1d: impl FnMut(&mut [(T, T)]),
) {
    for k1 in 0..n {
        transform_1d(&mut grid[k1 * n..(k1 + 1) * n]);
    }
    let mut col = vec![(T::zero(), T::zero()); n];
    for m2 in 0..n {
        for k1 in 0..n {
            col[k1] = grid[k1 * n + m2];
        }
        transform_1d(&mut col);
        for m1 in 0..n {
            grid[m1 * n + m2] = col[m1];
        }
    }
}

/// $O(N^2 \log N)$ 2D radix-2 FFT (and optional fractional Chirp-Z FFT) grid evaluator for
/// Hurd & Zhou (2010) spread options. Returns a [`HurdZhouFftGrid`] supporting bilinear and
/// bicubic Lagrange lookup for any spot/weight/strike tuple inside the grid stencil.
pub fn price_spread_hurd_zhou_fft_grid<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    expiry: T,
    config: &HurdZhouFftConfig,
) -> Result<HurdZhouFftGrid<T>, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        if !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou 2D FFT requires finite positive expiry",
            ));
        }
        model.validate_strip(config.eps1, config.eps2)?;

        let n = 1usize << config.fft_power_of_two;
        let u_bar = config.u_max;
        let eta = 2.0 * u_bar / n as f64;
        let std_dx = TAU / (n as f64 * eta);
        let dx = config.dx.unwrap_or(std_dx);
        let fractional = config.dx.is_some() && (dx - std_dx).abs() > 1e-14 * std_dx;
        let half_span = 0.5 * n as f64 * dx;
        let x1_min = config.center_x[0] - half_span;
        let x2_min = config.center_x[1] - half_span;

        let mu = model.pricing_drifts_unchecked();
        let eps1 = T::from_f64(config.eps1);
        let eps2 = T::from_f64(config.eps2);

        // Precompute O(N) 1D Gamma logs and idiosyncratic characteristic exponents.
        let a1 = -(config.eps1 + config.eps2 + 1.0);
        let a2 = config.eps2;
        let a3 = 1.0 - config.eps1;
        let lg_sum: Vec<(f64, f64)> = (0..(2 * n - 1))
            .map(|s| complex_ln_gamma(a1, -2.0 * u_bar + s as f64 * eta))
            .collect::<Result<_, _>>()?;
        let mut lg_u1 = Vec::with_capacity(n);
        let mut lg_u2 = Vec::with_capacity(n);
        let mut idio1 = Vec::with_capacity(n);
        let mut idio2 = Vec::with_capacity(n);
        for k in 0..n {
            let u_f = -u_bar + k as f64 * eta;
            let u_t = T::from_f64(u_f);
            lg_u1.push(complex_ln_gamma(a3, u_f)?);
            lg_u2.push(complex_ln_gamma(a2, -u_f)?);
            let (y1r, y1i) = model.idiosyncratic[0].pricing_exponent(u_t, -eps1);
            let (y2r, y2i) = model.idiosyncratic[1].pricing_exponent(u_t, -eps2);
            idio1.push((y1r - eps1 * mu[0], y1i + u_t * mu[0]));
            idio2.push((y2r - eps2 * mu[1], y2i + u_t * mu[1]));
        }

        let mut grid = vec![(T::zero(), T::zero()); n * n];
        for k1 in 0..n {
            let u1_f = -u_bar + k1 as f64 * eta;
            let u1 = T::from_f64(u1_f);
            let phase1 = k1 as f64 * eta * x1_min;
            let (l3r, l3i) = lg_u1[k1];
            let (i1r, i1i) = idio1[k1];
            let row_offset = k1 * n;
            for k2 in 0..n {
                let u2_f = -u_bar + k2 as f64 * eta;
                let u2 = T::from_f64(u2_f);
                let mut re = i1r + idio2[k2].0;
                let mut im = i1i + idio2[k2].1;
                for (z, a) in model.factors.iter().zip(&model.loadings) {
                    let uk = a[0] * u1 + a[1] * u2;
                    let bk = -(a[0] * eps1 + a[1] * eps2);
                    let (zr, zi) = z.pricing_exponent(uk, bk);
                    re += zr;
                    im += zi;
                }
                let (l1r, l1i) = lg_sum[k1 + k2];
                let (l2r, l2i) = lg_u2[k2];
                let lp_r = l1r + l2r - l3r;
                let lp_i = l1i + l2i - l3i;
                let phase = im * expiry + (lp_i + phase1 + k2 as f64 * eta * x2_min);
                let amp = (re * expiry + lp_r).exp();
                grid[row_offset + k2] = (amp * phase.cos(), amp * phase.sin());
            }
        }

        if fractional {
            let plan = ChirpZInversePlan::new(n, eta * dx);
            let mut scratch = vec![(T::zero(), T::zero()); plan.size];
            apply_2d_transform_in_place(&mut grid, n, |line| {
                plan.apply_in_place(line, &mut scratch);
            });
        } else {
            apply_2d_transform_in_place(&mut grid, n, |line| {
                radix2_fft_in_place(line, true);
            });
        }

        let scale = if fractional {
            (eta / TAU) * (eta / TAU)
        } else {
            1.0 / (dx * dx)
        };
        let mut damped_surface = Vec::with_capacity(n * n);
        for m1 in 0..n {
            let x1 = x1_min + m1 as f64 * dx;
            for m2 in 0..n {
                let x2 = x2_min + m2 as f64 * dx;
                let (gr, gi) = grid[m1 * n + m2];
                let ang = -u_bar * (x1 + x2);
                let (s, c) = ang.sin_cos();
                let val = (gr * c - gi * s) * scale;
                if !val.all_lanes_finite() {
                    return Err(QlError::InvalidArgument(
                        "non-finite entry in Hurd-Zhou 2D FFT surface",
                    ));
                }
                damped_surface.push(val);
            }
        }

        Ok(HurdZhouFftGrid {
            x1_min,
            x2_min,
            dx,
            n,
            eps1: config.eps1,
            eps2: config.eps2,
            expiry,
            risk_free_rate: model.risk_free_rate,
            dividend_yields: model.dividend_yields,
            damped_surface,
        })
    })
}

/// Build oscillation-aware 16-point Gauss–Legendre nodes `(u, weight)` (including the
/// Lewis kernel $1 / (u^2 + 1/4)$) for the 1D Lévy Margrabe exchange integral on $[0, \infty)$.
/// Uses geometric grading near $u = 0$, Nyquist-resolved panels $\Delta u \le 10 / \omega$
/// throughout the oscillatory body, and exact 16-order binomial Euler tail acceleration when
/// slow algebraic tails (e.g. pure-jump VG/Merton/Kou) oscillate past the direct panel budget.
fn build_exchange_margrabe_nodes<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    mu: [T; 2],
    expiry: T,
    x_val: f64,
) -> Vec<(f64, f64)> {
    ql_ad::TapeScope::probe(|| {
        let half = T::from_f64(-0.5);
        let char_at = |u: f64| -> (f64, f64) {
            let (er, ei) =
                model.char_exponent_fast(mu, T::from_f64(u), T::from_f64(-u), half, half, expiry);
            (er.val(), ei.val())
        };
        let log_env = |u: f64| -> f64 { char_at(u).0 - (u * u + 0.25).ln() };
        let peak = log_env(0.0);
        let mut u_decay = 1.0_f64;
        while u_decay < LEWIS_FREQUENCY_LIMIT && log_env(u_decay) > peak - 38.0 {
            u_decay *= 1.5;
        }

        let drift_diff = (mu[0].val() - mu[1].val()) * expiry.val();
        let ei_1 = char_at(1.0).1;
        let osc_freq = (x_val + drift_diff)
            .abs()
            .max(x_val.abs())
            .max((x_val + ei_1).abs());
        let h_osc = if osc_freq > 1e-6 {
            10.0 / osc_freq
        } else {
            f64::INFINITY
        };

        let push_lewis_panel = |nodes: &mut Vec<(f64, f64)>, a: f64, b: f64, scale: f64| {
            push_gl16_panel(nodes, a, b, |u, w| scale * w / (u * u + 0.25));
        };

        let direct_edges = |u_end: f64| -> Option<Vec<f64>> {
            let h0 = 0.4_f64.min(h_osc).min(u_end / 4.0);
            build_graded_edges(u_end, h0, h_osc, 1.6, 128)
        };

        if let Some(edges) = direct_edges(u_decay) {
            let mut nodes = Vec::with_capacity((edges.len() - 1) * 16);
            for panel in edges.windows(2) {
                push_lewis_panel(&mut nodes, panel[0], panel[1], 1.0);
            }
            return nodes;
        }

        // Slow oscillatory tail (e.g. pure-jump VG/Merton/Kou or tiny diff_var):
        // integrate [0, u0] directly and close [u0, inf) with 16-order binomial Euler half-periods.
        let omega_tail = (x_val + drift_diff).abs();
        if omega_tail > 1e-4 {
            let half_period = PI / omega_tail;
            let u0 = (32.0 * half_period).max(20.0 * h_osc.min(4.0)).min(u_decay);
            let phi_at = |u: f64| x_val * u + char_at(u).1;
            let dphi1 = (phi_at(u0 + half_period) - phi_at(u0)).abs();
            let dphi2 = (phi_at(u0 + 2.0 * half_period) - phi_at(u0 + half_period)).abs();
            let steady_osc = (dphi1 - PI).abs() < 0.05 * PI && (dphi2 - PI).abs() < 0.05 * PI;
            if steady_osc && let Some(body_edges) = direct_edges(u0) {
                const EULER_M: usize = 16;
                let mut binom = [0u64; EULER_M + 1];
                binom[0] = 1;
                for i in 1..=EULER_M {
                    for j in (1..=i).rev() {
                        binom[j] += binom[j - 1];
                    }
                }
                let inv_pow2 = 1.0 / ((1u64 << EULER_M) as f64);
                let mut suffix = 0u64;
                let mut euler_w = [0.0_f64; EULER_M];
                for k in (0..EULER_M).rev() {
                    suffix += binom[k + 1];
                    euler_w[k] = suffix as f64 * inv_pow2;
                }
                let mut nodes = Vec::with_capacity((body_edges.len() - 1 + EULER_M) * 16);
                for panel in body_edges.windows(2) {
                    push_lewis_panel(&mut nodes, panel[0], panel[1], 1.0);
                }
                for (k, &wk) in euler_w.iter().enumerate() {
                    let a = u0 + k as f64 * half_period;
                    let b = a + half_period;
                    push_lewis_panel(&mut nodes, a, b, wk);
                }
                return nodes;
            }
        }

        // Non-steady or non-oscillatory fallback: cap direct panels while respecting h_osc.
        let mut nodes = Vec::new();
        let mut t = 0.0_f64;
        let mut h = 0.4_f64.min(h_osc).min(u_decay / 4.0).max(1e-6);
        for _ in 0..256 {
            if t >= u_decay {
                break;
            }
            let next = (t + h).min(u_decay);
            push_lewis_panel(&mut nodes, t, next, 1.0);
            t = next;
            h = (h * 1.6).min(h_osc);
        }
        nodes
    })
}

/// Keep both residual risks when the volatilities nearly match and rho approaches one.
pub(super) fn gaussian_log_ratio_variance<T: Real>(gap: T, product: T, rho: T, expiry: T) -> T {
    (gap * gap + product * (T::one() - rho) * 2.0) * expiry
}

fn gaussian_log_ratio_sd<T: Real>(gap: T, sigma1: T, sigma2: T, rho: T, expiry: T) -> T {
    // At fixed perfect correlation, sqrt(gap² T) loses the volatility Hessian.
    if expiry.val() > 0.0 && rho.val() == 1.0 && !rho.has_nonzero_derivative_lanes() {
        return gap.abs() * expiry.sqrt();
    }
    let scale = sigma1.val().max(sigma2.val());
    if scale > 0. && !(1e-100..=1e100).contains(&scale) && expiry.val() > 0. {
        let product = (sigma1 / scale) * (sigma2 / scale);
        let var = gaussian_log_ratio_variance(gap / scale, product, rho, T::one());
        if var.val() > 0. {
            return var.sqrt() * scale * expiry.sqrt();
        }
    }
    let var = gaussian_log_ratio_variance(gap, sigma1 * sigma2, rho, expiry);
    if var.val() == 0.0 && var.all_lanes_finite() {
        T::zero()
    } else {
        var.sqrt()
    }
}

fn gaussian_exchange_price<T: Real>(
    f1: T,
    f2: T,
    difference: T,
    sd: T,
    kind: OptionType,
) -> Result<T, QlError> {
    if ![f1, f2, difference, sd].iter().all(Real::all_lanes_finite) {
        return Err(QlError::InvalidArgument(
            "non-finite Gaussian exchange inputs",
        ));
    }
    let price = if sd.val() == 0.0 {
        crate::intrinsic_value(difference, T::zero(), kind)
    } else {
        ql_vol::black76_with_difference(f1, f2, difference, sd, T::one(), kind.is_call())
    };
    if !price.all_lanes_finite() {
        return Err(QlError::InvalidArgument(
            "non-finite Gaussian exchange price",
        ));
    }
    Ok(price)
}

// A relative carry below one ulp still changes the payoff on large legs.
fn discounted_gap<T: Real>([x, y]: [T; 2], [qx, qy]: [T; 2], expiry: T, [fx, fy]: [T; 2]) -> T {
    let raw = fx - fy;
    if raw.val().abs() <= 1e-4 * fy.val() && x.val() > 0. && y.val() > 0. {
        let carry = (qy - qx) * expiry;
        if carry.val().abs() < 1e-8 {
            let gap = ql_math::scaled_math::forward_gap(x, y, carry, x * carry.exp());
            return crate::fft::discount(qy, expiry)(gap);
        }
    }
    raw
}

impl<T: Real> SpreadOptionSpec<T> {
    fn prepaid_gap(&self, rate: T, [q1, q2]: [T; 2], [f1, f2, k]: [T; 3]) -> T {
        let x = self.weight1 * self.spot1;
        if k.val() < f2.val() {
            discounted_gap(
                [x, self.weight2 * self.spot2],
                [q1, q2],
                self.expiry,
                [f1, f2],
            ) - k
        } else {
            discounted_gap([x, self.strike], [q1, rate], self.expiry, [f1, k]) - f2
        }
    }
}

// Conditional on jump counts the ratio is lognormal. Each clock scales
// one prepaid leg and contributes an independent normal jump loading.
fn conditional_counts<T: Real>(
    clocks: &[crate::MertonJumpDiffusion<T>],
    [f1, f2, gap]: [T; 3],
    expiry: T,
    loadings: &mut Vec<T>,
    kind: OptionType,
    work: &mut usize,
) -> Result<T, &'static str> {
    let Some((m, rest)) = clocks.split_first() else {
        // A zero volatility still has curvature when another loading is
        // positive. Start the norm at a nonzero component of this count.
        let sd = if let Some(i) = loadings.iter().position(|x| x.val() != 0.) {
            loadings[..i]
                .iter()
                .chain(&loadings[i + 1..])
                .fold(loadings[i].abs(), |sd, &x| {
                    ql_math::scaled_math::hypot(sd, x)
                })
        } else {
            T::zero()
        };
        return gaussian_exchange_price(f1, f2, gap, sd, kind)
            .map_err(|QlError::InvalidArgument(e)| e);
    };
    m.condition_counts(expiry, 2048, 2e-15, |n, stock, log| {
        *work = work
            .checked_sub(1)
            .ok_or("exchange Poisson quadrature exhausted its work budget")?;
        let legs = crate::merton::conditional_legs([f1, f2, gap], stock, log);
        loadings.push(m.delta_j * (n as f64).sqrt());
        let result = conditional_counts(rest, legs, expiry, loadings, kind, work);
        loadings.pop();
        result
    })
}

// Common martingales cancel. A finite collection of remaining jump clocks
// can retain a no-jump atom at arbitrarily small scales.
fn conditional_exchange<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    spots: [T; 2],
    prepaid: [T; 3],
    expiry: T,
    kind: OptionType,
) -> Option<Result<T, QlError>> {
    let zero = T::zero();
    let one = T::one();
    let fixed = |v: T, x: f64| v.val() == x && !v.has_nonzero_derivative_lanes();
    let idio = &model.idiosyncratic;
    let factors = model
        .factors
        .iter()
        .zip(&model.loadings)
        .map(|(z, &a)| (z as &dyn LevyModel<T>, a))
        .chain([
            (&idio[0] as &dyn LevyModel<T>, [one, zero]),
            (&idio[1], [zero, one]),
        ]);
    let mut jumps = Vec::new();
    let mut gaussian = Vec::new();
    for (m, [a, b]) in factors {
        if fixed(a, b.val()) && !b.has_nonzero_derivative_lanes() {
            continue;
        }
        if let Some(vol) = m.gaussian_diffusion_vol() {
            if !fixed(vol, 0.) {
                gaussian.push((vol, a, b));
            }
        } else {
            jumps.push((m.conditional_component()?, [a, b]));
        }
    }
    if gaussian.is_empty()
        && let [(law, [a, b])] = jumps.as_slice()
    {
        let i = usize::from(a.val() < b.val());
        if (fixed(*a, 1.) && fixed(*b, 0.)) || (fixed(*a, 0.) && fixed(*b, 1.)) {
            let q = model.dividend_yields;
            let side = if i == 0 {
                kind
            } else if kind.is_call() {
                OptionType::Put
            } else {
                OptionType::Call
            };
            return crate::fft::conditional_jump_strip(
                law,
                spots[i],
                &[spots[1 - i]],
                q[1 - i],
                q[i],
                expiry,
                |_| side,
                LEWIS_FREQUENCY_LIMIT,
            )
            .map(|res| res.map(|v| v[0]));
        }
    }
    let mut clocks = Vec::with_capacity(jumps.len());
    for (law, [a, b]) in jumps {
        let m = law.conditional_merton()?;
        let mean = |x: T| {
            m.lambda_j.val()
                * expiry.val()
                * (x.val() * m.mu_j.val() + 0.5 * (x.val() * m.delta_j.val()).powi(2)).exp()
        };
        if mean(a).max(mean(b)) > 4096. {
            return None;
        }
        if !fixed(m.sigma, 0.) {
            gaussian.push((m.sigma, a, b));
        }
        clocks.push((m, a, b));
    }
    // Keep the 1D transform for resolved densities. The integration limit
    // must reach six diffusion widths in frequency space.
    let width = gaussian.iter().fold(0_f64, |sd, (v, a, b)| {
        sd.hypot((a.val() - b.val()) * v.val())
    });
    if !clocks.is_empty() && width * expiry.val().sqrt() * LEWIS_FREQUENCY_LIMIT >= 6. {
        return None;
    }
    // The series always evaluates at least three counts for each clock.
    if 3usize
        .checked_pow(clocks.len() as u32)
        .is_none_or(|n| n > MAX_QUADRATURE_NODES)
    {
        return Some(Err(QlError::InvalidArgument(
            "too many independent exchange jump clocks",
        )));
    }
    let mut loadings = Vec::with_capacity(gaussian.len() + clocks.len());
    let t = expiry.sqrt();
    loadings.extend(gaussian.into_iter().map(|(v, a, b)| (a - b) * v * t));
    // Tilt by S2. A normal jump's mean moves by b delta² and its
    // intensity is multiplied by the b moment.
    let clocks: Vec<_> = clocks
        .into_iter()
        .map(|(m, a, b)| {
            let d = a - b;
            let offset = b * m.delta_j * m.delta_j;
            crate::MertonJumpDiffusion {
                sigma: zero,
                lambda_j: m.lambda_j * (b * (m.mu_j + offset * 0.5)).exp(),
                mu_j: d * (m.mu_j + offset),
                delta_j: d.abs() * m.delta_j,
            }
        })
        .collect();
    let mut work = MAX_QUADRATURE_NODES;
    Some(
        conditional_counts(&clocks, prepaid, expiry, &mut loadings, kind, &mut work)
            .map_err(Into::into),
    )
}

/// Exact pricer at $K = 0$ for the bivariate Lévy Margrabe
/// exchange option $(w_1 S_1(T) - w_2 S_2(T))_+$ (call) or $(w_2 S_2(T) - w_1 S_1(T))_+$ (put).
/// Pure Gaussian models use the Black formula. Under-resolved compound Poisson
/// densities use conditional prices where available. The 1D Lewis integral uses
/// $S_2$ as numeraire so the half-moment contour $\Phi_T(u - i/2, -u - i/2)$ is guaranteed
/// to lie strictly inside the open exponential-moment strip of every martingale-valid factor model.
pub fn price_exchange_levy_margrabe<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
    spot1: T,
    spot2: T,
    weight1: T,
    weight2: T,
    expiry: T,
    option_type: OptionType,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        model.validate()?;
        if [spot1, spot2, weight1, weight2, expiry]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || spot1.val() <= 0.0
            || spot2.val() <= 0.0
            || weight1.val() <= 0.0
            || weight2.val() <= 0.0
            || expiry.val() < 0.0
        {
            return Err(QlError::InvalidArgument("invalid exchange option inputs"));
        }
        let w1s1 = weight1 * spot1;
        let w2s2 = weight2 * spot2;
        if expiry.val() == 0.0 {
            return gaussian_exchange_price(w1s1, w2s2, w1s1 - w2s2, T::zero(), option_type);
        }
        let f1_disc = crate::fft::discount(model.dividend_yields[0], expiry)(w1s1);
        let f2_disc = crate::fft::discount(model.dividend_yields[1], expiry)(w2s2);
        let gap = discounted_gap(
            [w1s1, w2s2],
            model.dividend_yields,
            expiry,
            [f1_disc, f2_disc],
        );
        let exchange = |sd| gaussian_exchange_price(f1_disc, f2_disc, gap, sd, option_type);
        if let Some((sig1, sig2, rho)) = model.exact_bs_params() {
            return exchange(gaussian_log_ratio_sd(sig1 - sig2, sig1, sig2, rho, expiry));
        }
        // A single common Gaussian shock has an unsquared log-ratio loading.
        if let [a] = model.loadings.as_slice()
            && let Some(sigma) = model.factors[0].gaussian_diffusion_vol()
            && model.idiosyncratic.iter().all(|y| {
                y.gaussian_diffusion_vol()
                    .is_some_and(|v| v.val() == 0.0 && !v.has_nonzero_derivative_lanes())
            })
        {
            return exchange((a[0] - a[1]).abs() * sigma * expiry.sqrt());
        }
        let diff_var = model.validated_spread_diff_variance(expiry)?;
        // A vanishing fourth cumulant alone can miss an active skew Hessian at nu=0 in VG.
        if diff_var.val() > 0.0
            && model
                .factors
                .iter()
                .all(|z| z.gaussian_diffusion_vol().is_some())
            && model
                .idiosyncratic
                .iter()
                .all(|y| y.gaussian_diffusion_vol().is_some())
        {
            return exchange(diff_var.sqrt());
        }
        if let Some(value) = conditional_exchange(
            model,
            [w1s1, w2s2],
            [f1_disc, f2_disc, gap],
            expiry,
            option_type,
        ) {
            return value;
        }
        if diff_var.val() == 0. {
            return exchange(T::zero());
        }

        // Convexity of the exponential-moment strip guarantees eps = (-0.5, -0.5) is interior.
        let mu = model.pricing_drifts_unchecked();
        let half = T::from_f64(-0.5);
        let log_ratio = ql_math::scaled_math::log_ratio(w1s1, w2s2);
        let half_t = expiry * 0.5;
        let [q1, q2] = model.dividend_yields;
        let carry = (model.risk_free_rate - q1) * half_t + (model.risk_free_rate - q2) * half_t;
        let nodes = build_exchange_margrabe_nodes(model, mu, expiry, log_ratio.val());
        let mut integral = T::zero();
        for &(u_f, wt) in &nodes {
            let u = T::from_f64(u_f);
            let (er, ei) = model.char_exponent_fast(mu, u, -u, half, half, expiry);
            let phase = log_ratio * u_f + ei;
            integral += (er - carry).exp() * phase.cos() * wt;
        }
        let root1 = crate::fft::discount(q1, half_t)(w1s1.sqrt());
        let root2 = crate::fft::discount(q2, half_t)(w2s2.sqrt());
        let leg = if option_type.is_call() {
            f1_disc
        } else {
            f2_disc
        };
        let raw_price = leg - (root1 / PI) * root2 * integral;
        if !raw_price.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite Levy Margrabe exchange price",
            ));
        }
        let lb = crate::intrinsic_value(gap, T::zero(), option_type);
        let ub = if option_type.is_call() {
            f1_disc.val()
        } else {
            f2_disc.val()
        };
        let scale = f1_disc.val().max(f2_disc.val());
        if raw_price.val() < lb.val() - 1e-8 * scale || raw_price.val() > ub + 1e-8 * scale {
            return Err(QlError::InvalidArgument(
                "Levy Margrabe quadrature violated exchange no-arbitrage bounds",
            ));
        }
        Ok(raw_price.max_val(lb))
    })
}

/// Closed-form Margrabe (1978) Black–Scholes exchange option price for $(w_1 S_1(T) - w_2 S_2(T))_+$.
#[allow(clippy::too_many_arguments)]
pub fn margrabe_black_scholes_price<T: Real>(
    spot1: T,
    spot2: T,
    weight1: T,
    weight2: T,
    sigma1: T,
    sigma2: T,
    rho: T,
    dividend_yield1: T,
    dividend_yield2: T,
    expiry: T,
    option_type: OptionType,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            spot1,
            spot2,
            weight1,
            weight2,
            sigma1,
            sigma2,
            rho,
            dividend_yield1,
            dividend_yield2,
            expiry,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || spot1.val() <= 0.0
            || spot2.val() <= 0.0
            || weight1.val() <= 0.0
            || weight2.val() <= 0.0
            || sigma1.val() < 0.0
            || sigma2.val() < 0.0
            || rho.val().abs() > 1.0
            || expiry.val() < 0.0
        {
            return Err(QlError::InvalidArgument("invalid Margrabe inputs"));
        }
        let f1 = crate::fft::discount(dividend_yield1, expiry)(weight1 * spot1);
        let f2 = crate::fft::discount(dividend_yield2, expiry)(weight2 * spot2);
        let sd = gaussian_log_ratio_sd(sigma1 - sigma2, sigma1, sigma2, rho, expiry);
        let gap = discounted_gap(
            [weight1 * spot1, weight2 * spot2],
            [dividend_yield1, dividend_yield2],
            expiry,
            [f1, f2],
        );
        gaussian_exchange_price(f1, f2, gap, sd, option_type)
    })
}

/// Kirk (1995) lognormal spread-option approximation benchmark for $(w_1 S_1(T) - w_2 S_2(T) - K)_+$.
pub fn kirk_spread_approximation<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    rho: T,
    risk_free_rate: T,
    dividend_yield1: T,
    dividend_yield2: T,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        spec.validate(false)?;
        if [
            sigma1,
            sigma2,
            rho,
            risk_free_rate,
            dividend_yield1,
            dividend_yield2,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || sigma1.val() < 0.0
            || sigma2.val() < 0.0
            || rho.val().abs() > 1.0
        {
            return Err(QlError::InvalidArgument(
                "invalid Kirk spread approximation parameters",
            ));
        }
        let [f1, f2, k_disc] = spec.prepaid_legs(
            risk_free_rate,
            [dividend_yield1, dividend_yield2],
            spec.expiry,
        );
        let f2_plus_k = f2 + k_disc;
        // Subtract the larger component first to retain both gaps even below one ulp of F2.
        let difference = spec.prepaid_gap(
            risk_free_rate,
            [dividend_yield1, dividend_yield2],
            [f1, f2, k_disc],
        );
        let (gap, effective_sigma2) = if k_disc.val() < f2.val() {
            let w = k_disc / f2_plus_k;
            (sigma1 - sigma2 + sigma2 * w, sigma2 * (T::one() - w))
        } else {
            let vol = sigma2 * (f2 / f2_plus_k);
            (sigma1 - vol, vol)
        };
        let sd = gaussian_log_ratio_sd(gap, sigma1, effective_sigma2, rho, spec.expiry);
        gaussian_exchange_price(f1, f2_plus_k, difference, sd, spec.option_type)
    })
}

#[derive(Clone, Copy)]
enum SpreadUnknown<T> {
    Correlation { sigma1: T, sigma2: T },
    Volatility { rho: T },
}

impl<T: Real> SpreadUnknown<T> {
    fn parameters(self, x: T) -> [T; 3] {
        match self {
            Self::Correlation { sigma1, sigma2 } => [sigma1, sigma2, x],
            Self::Volatility { rho } => [x, x, rho],
        }
    }

    fn exchange_root(
        self,
        [f1, f2, gap, expiry, price]: [T; 5],
        is_call: bool,
    ) -> Result<T, QlError> {
        let vol = ql_vol::implied_black_with_difference(f1, f2, gap, expiry, price, is_call)
            .map_err(|_| QlError::InvalidArgument("invalid implied exchange price"))?;
        let x = match self {
            Self::Correlation { sigma1, sigma2 } => {
                let gap = sigma1 - sigma2;
                T::one() - ((vol - gap) / sigma2) * ((vol + gap) / sigma1) * 0.5
            }
            Self::Volatility { rho } => vol / ((T::one() - rho) * 2.).sqrt(),
        };
        self.checked_root(x)
    }

    fn checked_root(self, x: T) -> Result<T, QlError> {
        let interior = match self {
            Self::Correlation { .. } => x.val().abs() < 1.,
            Self::Volatility { .. } => x.val() > 0.,
        };
        if !interior || !x.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "price outside implied spread domain",
            ));
        }
        Ok(x)
    }

    fn exchange(
        self,
        spec: &SpreadOptionSpec<T>,
        [f1, f2, k]: [T; 3],
        gap: T,
        target: T,
    ) -> Result<T, QlError> {
        let is_call = spec.option_type.is_call();
        if let SpreadUnknown::Correlation { sigma1, sigma2 } = self.primal() {
            // Inverting a rounded endpoint premium can move rho a few ulps
            // into the open interval. Test the prices themselves first.
            let endpoint = |rho| {
                let sd =
                    gaussian_log_ratio_sd(sigma1 - sigma2, sigma1, sigma2, rho, spec.expiry.val());
                gaussian_exchange_price(f1.val(), f2.val(), gap.val(), sd, spec.option_type)
            };
            if target.val() <= endpoint(1.)? || target.val() >= endpoint(-1.)? {
                return Err(QlError::InvalidArgument(
                    "exchange price outside implied correlation domain",
                ));
            }
        }
        let input = [f1, f2, gap, spec.expiry, target];
        if !k.has_nonzero_derivative_lanes() {
            return self.exchange_root(input, is_call);
        }

        // A live strike still moves the exercise boundary at K=0. Reuse
        // the two-asset law's exact lognormal density at that boundary.
        let root = self.primal().exchange_root(input.map(Real::val), is_call)?;
        let [a, b, rho] = self.primal().parameters(root);
        let t = spec.expiry.val().sqrt();
        let sd = gaussian_log_ratio_sd(a - b, a, b, rho, spec.expiry.val());
        let d1 = ql_math::scaled_math::log_ratio(f1.val(), f2.val()) / sd + sd * 0.5;
        let slope = f1.val()
            * d1.norm_pdf()
            * match self {
                Self::Correlation { .. } => -(a * t / sd) * (b * t),
                Self::Volatility { .. } => sd / root,
            };
        let invalid = |_| QlError::InvalidArgument("singular implied exchange lift");
        ql_ad::try_ift_lift_1d_fallible(
            root,
            slope,
            |x| {
                let [a, b, rho] = self.parameters(x);
                let law = ql_vol::TwoAssetLaw {
                    means: [f1, f2],
                    weights: [T::one(), -T::one()],
                    spread: T::zero(),
                    annual_vols: [a * spec.expiry.sqrt(), b * spec.expiry.sqrt()],
                    correlation: rho,
                    expiry: 1.,
                    model: ql_vol::TwoAssetModel::ShiftedLognormal {
                        shifts: [T::zero(); 2],
                    },
                };
                let price = law
                    .price(k, is_call, false, Default::default())
                    .map_err(|_| {
                        QlError::InvalidArgument("non-finite exchange strike derivatives")
                    })?;
                let residual = price.option_rate - target;
                Ok(residual - residual.val())
            },
            invalid,
        )
    }

    fn primal(self) -> SpreadUnknown<f64> {
        match self {
            Self::Correlation { sigma1, sigma2 } => SpreadUnknown::Correlation {
                sigma1: sigma1.val(),
                sigma2: sigma2.val(),
            },
            Self::Volatility { rho } => SpreadUnknown::Volatility { rho: rho.val() },
        }
    }

    fn solve(
        self,
        target: T,
        spec: &SpreadOptionSpec<T>,
        rates: BsSpreadRates<T>,
        config: &HurdZhouQuadConfig,
    ) -> Result<T, QlError> {
        config.validate()?;
        spec.validate(false)?;
        let valid = match self {
            Self::Correlation { sigma1, sigma2 } => sigma1.val() > 0. && sigma2.val() > 0.,
            Self::Volatility { rho } => rho.val().abs() < 1.,
        };
        if !valid
            || spec.expiry.val() <= 0.
            || target.val() <= 0.
            || !self
                .parameters(T::zero())
                .iter()
                .chain(&rates.div_yields)
                .chain([&rates.rate, &target])
                .all(Real::all_lanes_finite)
        {
            return Err(QlError::InvalidArgument("invalid implied spread inputs"));
        }
        let legs = spec.prepaid_legs(rates.rate, rates.div_yields, spec.expiry);
        let [f1, f2, k] = legs;
        let gap = spec.prepaid_gap(rates.rate, rates.div_yields, legs);
        // Use the same side at equality in both the time value and price,
        // so differentiating parity does not leave a spurious ATM delta.
        let call = gap.val() <= 0.;
        let intrinsic = match (call, spec.option_type.is_call()) {
            (true, false) => -gap,
            (false, true) => gap,
            _ => T::zero(),
        };
        let cap = if spec.option_type.is_call() {
            f1
        } else {
            f2 + k
        };
        if !legs.iter().all(Real::all_lanes_finite)
            || target.val() <= intrinsic.val()
            || target.val() >= cap.val()
        {
            return Err(QlError::InvalidArgument(
                "spread price outside strict no-arbitrage bounds",
            ));
        }
        if spec.strike.val() == 0. {
            return self.exchange(spec, legs, gap + k, target);
        }

        // Solve for the time value. This keeps a large intrinsic component
        // out of the residual and avoids discounting trial prices twice.
        let target = target - intrinsic;
        let sp = SpreadOptionSpec {
            spot1: f1,
            spot2: f2,
            weight1: T::one(),
            weight2: T::one(),
            strike: k,
            expiry: spec.expiry,
            option_type: if call {
                OptionType::Call
            } else {
                OptionType::Put
            },
        };
        let rates = BsSpreadRates {
            rate: T::zero(),
            div_yields: [T::zero(); 2],
        };
        let sp_f = sp.map_real(|x| x.val());
        let rates_f = rates.map_real(|x| x.val());
        let unknown = self.primal();
        let point = |x| {
            let [a, b, rho] = unknown.parameters(x);
            let grid = build_bs_spread_nodes(&sp_f, rates_f, a, b, rho);
            let (price, slope) = unknown.price_and_slope(&sp_f, rates_f, x, &grid);
            (x, grid, price - target.val(), slope)
        };
        let no_root = QlError::InvalidArgument("spread price outside implied parameter domain");
        let (lo, hi, left, right) = match unknown {
            SpreadUnknown::Correlation { sigma1, sigma2 } => {
                let endpoint = |rho| {
                    let (u, v, w, gap) = super::gaussian_spread::gaussian_cov_and_singular_gap_bs(
                        sigma1,
                        sigma2,
                        rho,
                        sp_f.expiry,
                    );
                    gaussian_conditional_spread_price_exact(&sp_f, u, v, w, Some(gap), rates_f)
                        .map(|p| p - target.val())
                };
                let (left, right) = (endpoint(-1.)?, endpoint(1.)?);
                if left <= 0. || right >= 0. {
                    return Err(no_root);
                }
                (-1., 1., left, right)
            }
            SpreadUnknown::Volatility { .. } => {
                let mut hi = 0.5 / sp_f.expiry.sqrt();
                let mut right = point(hi).2;
                while right < 0. {
                    hi *= 2.;
                    if !hi.is_finite() {
                        return Err(no_root);
                    }
                    right = point(hi).2;
                }
                (0., hi, -target.val(), right)
            }
        };
        // One final Newton step uses the unrounded residual and the same
        // quadrature. Measure convergence in parameter units.
        let mut last = None;
        let solve = |x| {
            if x == lo {
                return (left, 0.);
            }
            if x == hi {
                return (right, 0.);
            }
            let trial = point(x);
            let (r, s) = (trial.2, trial.3);
            last = Some(trial);
            let unit = if lo == 0. { x } else { 1. };
            if (r / s).abs() <= 1e-13 * unit {
                (0., s)
            } else {
                (r, s)
            }
        };
        let root = ql_math::newton_safe_solve(solve, lo, hi, 0., 128).map_err(|_| no_root)?;
        let (_, nodes, residual, slope) =
            last.filter(|v| v.0 == root).unwrap_or_else(|| point(root));
        let lifted = ql_ad::try_ift_lift_1d_iterated(root, slope, |x| {
            if T::derivative_order() == 0 {
                return T::from_f64(residual);
            }
            let moments = self.moments(x, sp.expiry);
            conditional_bs_spread_quad(&sp, rates, moments, &nodes, None).0 - target
        })
        .map_err(|_| QlError::InvalidArgument("singular or non-finite implied spread lift"))?;
        self.checked_root(lifted)
    }

    fn moments(self, x: T, expiry: T) -> ConditionalBsMoments<T> {
        let [a, b, rho] = self.parameters(x);
        let s1 = a * expiry.sqrt();
        let s2 = b * expiry.sqrt();
        ConditionalBsMoments {
            sd2: s2,
            sd2_sq: s2 * s2,
            beta: rho * s1,
            sd_cond: s1 * ((T::one() - rho) * (T::one() + rho)).sqrt(),
        }
    }
}

impl SpreadUnknown<f64> {
    fn price_and_slope(
        self,
        sp: &SpreadOptionSpec,
        rates: BsSpreadRates<f64>,
        x: f64,
        nodes: &[(f64, f64)],
    ) -> (f64, f64) {
        let m = self.moments(x, sp.expiry);
        let [_, _, rho] = self.parameters(x);
        let residual_var = (1. - rho) * (1. + rho);
        let mut weight = |w: f64| match self {
            Self::Correlation { .. } => w,
            Self::Volatility { .. } => residual_var + (w - rho) * (w - rho),
        };
        let (p, df, sum) = conditional_bs_spread_quad(sp, rates, m, nodes, Some(&mut weight));
        let scale = match self {
            Self::Correlation { .. } => -m.sd2,
            Self::Volatility { .. } => sp.expiry.sqrt(),
        };
        (p, df * scale / residual_var.sqrt() * sum)
    }
}

/// Implied correlation in $(-1,1)$ for a bivariate Black–Scholes spread ($K > 0$)
/// or exchange ($K = 0$, Margrabe) option. The positive-strike solve uses safeguarded
/// Newton steps in `f64` and replays the conditional price for each AD order.
#[allow(clippy::too_many_arguments)]
pub fn try_implied_correlation_spread<T: Real>(
    target_price: T,
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    risk_free_rate: T,
    dividend_yield1: T,
    dividend_yield2: T,
    config: &HurdZhouQuadConfig,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        SpreadUnknown::Correlation { sigma1, sigma2 }.solve(
            target_price,
            spec,
            BsSpreadRates {
                rate: risk_free_rate,
                div_yields: [dividend_yield1, dividend_yield2],
            },
            config,
        )
    })
}

/// Implied symmetric volatility $\sigma_1 = \sigma_2 = \sigma^* > 0$ of a
/// bivariate Black–Scholes spread at fixed correlation $\rho \in (-1, 1)$.
pub fn try_implied_spread_vol<T: Real>(
    target_price: T,
    spec: &SpreadOptionSpec<T>,
    rho: T,
    risk_free_rate: T,
    dividend_yield1: T,
    dividend_yield2: T,
    config: &HurdZhouQuadConfig,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        SpreadUnknown::Volatility { rho }.solve(
            target_price,
            spec,
            BsSpreadRates {
                rate: risk_free_rate,
                div_yields: [dividend_yield1, dividend_yield2],
            },
            config,
        )
    })
}
