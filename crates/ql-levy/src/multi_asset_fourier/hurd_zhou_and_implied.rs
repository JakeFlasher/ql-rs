use super::{
    BsSpreadRates, ConditionalBsMoments, FactorLevyProcess2D, HurdZhouFftConfig, HurdZhouFftGrid,
    HurdZhouQuadConfig, SpreadOptionSpec, apply_spread_parity, build_bs_spread_nodes,
    build_graded_edges, build_halfline_gl16, complex_ln_gamma, conditional_bs_spread_quad,
    gaussian_conditional_spread_price_exact, hurd_zhou_log_payoff_transform, is_pure_gaussian,
    ln_ratio_near_one, probe_without_tape, push_gl16_panel, spread_intrinsic,
};
use crate::fft::radix2_fft_in_place;
use crate::{LevyModel, QlError};
use ql_ad::Real;
use ql_instruments::OptionType;
use std::f64::consts::{PI, TAU};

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
    const MAX_2D_GRID_NODES: usize = 1_500_000;

    let (all_converged, s11, s_diff, v_max, w_neg_max, w_pos_max) = probe_without_tape(|| {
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
    if v_nodes.len().saturating_mul(total_w) > MAX_2D_GRID_NODES {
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
    probe_without_tape(|| {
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
        let f1_disc = spec.weight1 * spec.spot1 * (-model.dividend_yields[0] * spec.expiry).exp();
        let f2_disc = spec.weight2 * spec.spot2 * (-model.dividend_yields[1] * spec.expiry).exp();
        let df_r = (-model.risk_free_rate * spec.expiry).exp();
        let k_disc = spec.strike * df_r;
        if s11.val() == 0.0 && s22.val() == 0.0 {
            let diff = f1_disc - f2_disc - k_disc;
            let det = if spec.option_type.is_call() {
                diff.max_val(T::zero())
            } else {
                (-diff).max_val(T::zero())
            };
            return Ok(det);
        }

        let mu = model.risk_neutral_drifts_unchecked();
        let x1 = (spec.weight1 * spec.spot1 / spec.strike).ln();
        let x2 = (spec.weight2 * spec.spot2 / spec.strike).ln();
        let inv_2pi_sq = 1.0 / (2.0 * PI * PI);
        let upper_scale = f1_disc.val().max(f2_disc.val() + k_disc.val()).max(1e-12);
        let scale_val = (df_r * spec.strike * inv_2pi_sq).val();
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
        let call = df_r * spec.strike * sum * inv_2pi_sq;
        let call_lb_t = (f1_disc - f2_disc - k_disc).max_val(T::zero());
        let call_lb = call_lb_t.val();
        let call_ub = f1_disc.val();
        let bound_tol = 1e-7 * upper_scale.max(1.0);
        if !call.all_lanes_finite()
            || call.val() < call_lb - bound_tol
            || call.val() > call_ub + bound_tol
        {
            return Err(QlError::InvalidArgument(
                "Hurd-Zhou quadrature violated spread no-arbitrage bounds",
            ));
        }
        let call = call.max_val(call_lb_t);
        let price = apply_spread_parity(
            call,
            spec,
            model.risk_free_rate,
            model.dividend_yields,
            spec.expiry,
        );
        if !price.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite Hurd-Zhou quadrature spread price",
            ));
        }
        Ok(price)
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

        let mu = model.risk_neutral_drifts_unchecked();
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
            let (y1r, y1i) = model.idiosyncratic[0].char_exponent_shifted(u_t, -eps1);
            let (y2r, y2i) = model.idiosyncratic[1].char_exponent_shifted(u_t, -eps2);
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
                    let (zr, zi) = z.char_exponent_shifted(uk, bk);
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
    probe_without_tape(|| {
        let half = T::from_f64(-0.5);
        let char_at = |u: f64| -> (f64, f64) {
            let (er, ei) =
                model.char_exponent_fast(mu, T::from_f64(u), T::from_f64(-u), half, half, expiry);
            (er.val(), ei.val())
        };
        let log_env = |u: f64| -> f64 { char_at(u).0 - (u * u + 0.25).ln() };
        let peak = log_env(0.0);
        let mut u_decay = 1.0_f64;
        while u_decay < 1e7 && log_env(u_decay) > peak - 38.0 {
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

fn gaussian_log_ratio_sd<T: Real>(gap: T, product: T, rho: T, expiry: T) -> T {
    // At fixed perfect correlation, sqrt(gap² T) loses the volatility Hessian.
    if expiry.val() > 0.0 && rho.val() == 1.0 && !rho.has_nonzero_derivative_lanes() {
        return gap.abs() * expiry.sqrt();
    }
    let var = gaussian_log_ratio_variance(gap, product, rho, expiry);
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

/// Exact pricer at $K = 0$ for the bivariate Lévy Margrabe
/// exchange option $(w_1 S_1(T) - w_2 S_2(T))_+$ (call) or $(w_2 S_2(T) - w_1 S_1(T))_+$ (put).
/// Pure Gaussian models use the Black formula. The 1D Lewis integral for jump models uses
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
        let f1_disc = w1s1 * (-model.dividend_yields[0] * expiry).exp();
        let f2_disc = w2s2 * (-model.dividend_yields[1] * expiry).exp();
        let diff_var = model.validated_spread_diff_variance(expiry)?;
        let exchange =
            |sd| gaussian_exchange_price(f1_disc, f2_disc, f1_disc - f2_disc, sd, option_type);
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
        if diff_var.val() <= 1e-24 {
            return exchange(T::zero());
        }

        // Convexity of the exponential-moment strip guarantees eps = (-0.5, -0.5) is interior.
        let mu = model.risk_neutral_drifts_unchecked();
        let half = T::from_f64(-0.5);
        let log_ratio = (w1s1 / w2s2).ln();
        let nodes = build_exchange_margrabe_nodes(model, mu, expiry, log_ratio.val());
        let mut integral = T::zero();
        for &(u_f, wt) in &nodes {
            let u = T::from_f64(u_f);
            let (er, ei) = model.char_exponent_fast(mu, u, -u, half, half, expiry);
            let phase = log_ratio * u_f + ei;
            integral += er.exp() * phase.cos() * wt;
        }
        let df_r = (-model.risk_free_rate * expiry).exp();
        let call = f1_disc - df_r * (w1s1 * w2s2).sqrt() * integral / PI;
        let raw_price = if option_type.is_call() {
            call
        } else {
            call - f1_disc + f2_disc
        };
        if !raw_price.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite Levy Margrabe exchange price",
            ));
        }
        let lb = crate::intrinsic_value(f1_disc, f2_disc, option_type);
        let ub = if option_type.is_call() {
            f1_disc.val()
        } else {
            f2_disc.val()
        };
        let scale = f1_disc.val().max(f2_disc.val()).max(1.0);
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
        let f1 = weight1 * spot1 * (-dividend_yield1 * expiry).exp();
        let f2 = weight2 * spot2 * (-dividend_yield2 * expiry).exp();
        let sd = gaussian_log_ratio_sd(sigma1 - sigma2, sigma1 * sigma2, rho, expiry);
        gaussian_exchange_price(f1, f2, f1 - f2, sd, option_type)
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
        let f1 = spec.weight1 * spec.spot1 * (-dividend_yield1 * spec.expiry).exp();
        let f2 = spec.weight2 * spec.spot2 * (-dividend_yield2 * spec.expiry).exp();
        let k_disc = spec.strike * (-risk_free_rate * spec.expiry).exp();
        let f2_plus_k = f2 + k_disc;
        // Subtract the larger component first to retain both gaps even below one ulp of F2.
        let (difference, gap, effective_sigma2) = if k_disc.val() < f2.val() {
            let w = k_disc / f2_plus_k;
            (
                f1 - f2 - k_disc,
                sigma1 - sigma2 + sigma2 * w,
                sigma2 * (T::one() - w),
            )
        } else {
            let vol = sigma2 * (f2 / f2_plus_k);
            (f1 - k_disc - f2, sigma1 - vol, vol)
        };
        let sd = gaussian_log_ratio_sd(gap, sigma1 * effective_sigma2, rho, spec.expiry);
        gaussian_exchange_price(f1, f2_plus_k, difference, sd, spec.option_type)
    })
}

/// Overflow-free 1D conditional Black–Scholes spread price and exact analytical `dV/drho`
/// over precomputed quadrature nodes (preserves all AD lanes for `Dual`, `Dual2`, `TapeVar`).
fn bs_conditional_rho_eval<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    rho: T,
    rates: BsSpreadRates<T>,
    nodes: &[(f64, f64)],
) -> (T, T) {
    let sqrt_t = spec.expiry.sqrt();
    let s1 = sigma1 * sqrt_t;
    let s2 = sigma2 * sqrt_t;
    let beta = rho * s1;
    let s_cond = s1 * ((T::one() - rho) * (T::one() + rho)).sqrt();
    let moments = ConditionalBsMoments {
        sd2: s2,
        sd2_sq: s2 * s2,
        beta,
        sd_cond: s_cond,
    };
    let (price, df_r, sum_drho) =
        conditional_bs_spread_quad(spec, rates, moments, nodes, Some(&mut |w| w));
    let dv_drho = -df_r * (s1 * s2 / s_cond) * sum_drho;
    (price, dv_drho)
}

/// Overflow-free 1D conditional Black–Scholes spread price and exact analytical `dV/dsigma`
/// at symmetric volatility $\sigma_1 = \sigma_2 = \sigma$.
fn bs_conditional_vol_eval<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma: T,
    rho: T,
    rates: BsSpreadRates<T>,
    nodes: &[(f64, f64)],
) -> (T, T) {
    let sqrt_t = spec.expiry.sqrt();
    let s = sigma * sqrt_t;
    let beta = rho * s;
    let sqrt_1mr2 = ((T::one() - rho) * (T::one() + rho)).sqrt();
    let s_cond = s * sqrt_1mr2;
    let moments = ConditionalBsMoments {
        sd2: s,
        sd2_sq: s * s,
        beta,
        sd_cond: s_cond,
    };
    let (price, df_r, sum_dsig) = conditional_bs_spread_quad(
        spec,
        rates,
        moments,
        nodes,
        Some(&mut |w| T::one() - rho * w * 2.0 + w * w),
    );
    let dv_dsig = df_r * (sqrt_t / sqrt_1mr2) * sum_dsig;
    (price, dv_dsig)
}

/// Evaluate bivariate Black–Scholes spread price together with analytic first derivative
/// `dV/drho` in `T` (preserving exact mixed partials for `Dual2` IFT) and primal second
/// derivative `d2V/drho2` in `f64`. At $K = 0$, preserves exact 1st and 2nd right-derivatives
/// on active `spec.strike` AD lanes via exact closed-form Margrabe strike sensitivities.
fn bs_hurd_zhou_price_and_rho_jets<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma1: T,
    sigma2: T,
    rho: T,
    rates: BsSpreadRates<T>,
    need_second: bool,
) -> Result<(T, T, f64), QlError> {
    if spec.strike.val() == 0.0 {
        let f1 = spec.weight1 * spec.spot1 * (-rates.div_yields[0] * spec.expiry).exp();
        let f2 = spec.weight2 * spec.spot2 * (-rates.div_yields[1] * spec.expiry).exp();
        let s1_sq = sigma1 * sigma1 * spec.expiry;
        let s2_sq = sigma2 * sigma2 * spec.expiry;
        let c = sigma1 * sigma2 * spec.expiry;
        let var = gaussian_log_ratio_variance(sigma1 - sigma2, sigma1 * sigma2, rho, spec.expiry);
        let s = var.sqrt();
        let ln_ratio = ln_ratio_near_one(f1, f2);
        let d1 = ln_ratio / s + s * 0.5;
        let d2 = d1 - s;
        let mut price =
            ql_vol::black76_undiscounted(f1, f2, s, T::one(), spec.option_type.is_call());
        let vega = f1 * d1.norm_pdf();
        let mut dv_drho = -vega * (c / s);
        let s_f = s.val();
        let c_f = c.val();
        let d2v_drho2 = vega.val() * (c_f * c_f) / (s_f * s_f * s_f) * (d1.val() * d2.val() - 1.0);
        if spec.strike.has_nonzero_derivative_lanes() {
            let df_r = (-rates.rate * spec.expiry).exp();
            let mu_w = ln_ratio - (s1_sq - s2_sq) * 0.5;
            let d0 = mu_w / s;
            let dv_dk = if spec.option_type.is_call() {
                -df_r * d0.norm_cdf()
            } else {
                df_r * (-d0).norm_cdf()
            };
            price += spec.strike * dv_dk;
            if need_second {
                let d0_f = d0.val();
                let df_r_f = df_r.val();
                let var_f = var.val();
                let s1_sq_f = s1_sq.val();
                let s2_sq_f = s2_sq.val();
                let rho_f = rho.val();
                let alpha = (s2_sq_f - rho_f * c_f) / var_f;
                let expo = -0.5 * d0_f * d0_f + 0.5 * s2_sq_f - alpha * mu_w.val()
                    + 0.5 * s1_sq_f * s2_sq_f * (1.0 - rho_f * rho_f) / var_f;
                let d2v_dk2_f = (df_r_f * df_r_f / (f2.val() * s_f * TAU.sqrt())) * expo.exp();
                price += spec.strike * spec.strike * (0.5 * d2v_dk2_f);
                let d2v_drho_dk_f = -df_r_f * d0_f.norm_pdf() * d0_f * c_f / var_f;
                dv_drho += spec.strike * d2v_drho_dk_f;
            }
        }
        return Ok((price, dv_drho, d2v_drho2));
    }

    let nodes = build_bs_spread_nodes(spec, rates, sigma1.val(), sigma2.val(), rho.val());
    let (price, dv_drho) = bs_conditional_rho_eval(spec, sigma1, sigma2, rho, rates, &nodes);
    let d2v_drho2 = if need_second {
        let lift = |x: T| ql_ad::Dual::<1>::from_value(x.val());
        let sp_d = spec.map_real(lift);
        let rates_d = rates.map_real(lift);
        let (_, dv_d) = bs_conditional_rho_eval(
            &sp_d,
            lift(sigma1),
            lift(sigma2),
            ql_ad::Dual::<1>::variable(rho.val(), 0),
            rates_d,
            &nodes,
        );
        dv_d.d[0]
    } else {
        0.0
    };
    Ok((price, dv_drho, d2v_drho2))
}

/// Evaluate bivariate Black–Scholes spread price at symmetric volatility $\sigma_1 = \sigma_2 = \sigma$
/// together with exact `dV/dsigma` in `T` and `d2V/dsigma2` in `f64`. At $K = 0$, preserves exact
/// 1st and 2nd right-derivatives on active `spec.strike` AD lanes.
fn bs_hurd_zhou_price_and_vol_jets<T: Real>(
    spec: &SpreadOptionSpec<T>,
    sigma: T,
    rho: T,
    rates: BsSpreadRates<T>,
    need_second: bool,
) -> Result<(T, T, f64), QlError> {
    if spec.strike.val() == 0.0 {
        let f1 = spec.weight1 * spec.spot1 * (-rates.div_yields[0] * spec.expiry).exp();
        let f2 = spec.weight2 * spec.spot2 * (-rates.div_yields[1] * spec.expiry).exp();
        let c = ((T::one() - rho) * 2.0 * spec.expiry).sqrt();
        let s = sigma * c;
        let ln_ratio = ln_ratio_near_one(f1, f2);
        let d1 = ln_ratio / s + s * 0.5;
        let d2 = d1 - s;
        let mut price =
            ql_vol::black76_undiscounted(f1, f2, s, T::one(), spec.option_type.is_call());
        let vega = f1 * d1.norm_pdf();
        let mut dv_dsig = vega * c;
        let d2v_dsig2 = vega.val() * c.val() * c.val() * d1.val() * d2.val() / s.val();
        if spec.strike.has_nonzero_derivative_lanes() {
            let df_r = (-rates.rate * spec.expiry).exp();
            let d0 = ln_ratio / s;
            let dv_dk = if spec.option_type.is_call() {
                -df_r * d0.norm_cdf()
            } else {
                df_r * (-d0).norm_cdf()
            };
            price += spec.strike * dv_dk;
            if need_second {
                let sig2_t = sigma.val() * sigma.val() * spec.expiry.val();
                let rho_f = rho.val();
                let s_f = s.val();
                let d0_f = d0.val();
                let df_r_f = df_r.val();
                let expo =
                    -0.5 * d0_f * d0_f - 0.5 * ln_ratio.val() + 0.25 * (3.0 + rho_f) * sig2_t;
                let d2v_dk2_f = (df_r_f * df_r_f / (f2.val() * s_f * TAU.sqrt())) * expo.exp();
                price += spec.strike * spec.strike * (0.5 * d2v_dk2_f);
                let d2v_dsig_dk_f = df_r_f * d0_f.norm_pdf() * d0_f / sigma.val();
                dv_dsig += spec.strike * d2v_dsig_dk_f;
            }
        }
        return Ok((price, dv_dsig, d2v_dsig2));
    }

    let nodes = build_bs_spread_nodes(spec, rates, sigma.val(), sigma.val(), rho.val());
    let (price, dv_dsig) = bs_conditional_vol_eval(spec, sigma, rho, rates, &nodes);
    let d2v_dsig2 = if need_second {
        let lift = |x: T| ql_ad::Dual::<1>::from_value(x.val());
        let sp_d = spec.map_real(lift);
        let rates_d = rates.map_real(lift);
        let (_, dv_d) = bs_conditional_vol_eval(
            &sp_d,
            ql_ad::Dual::<1>::variable(sigma.val(), 0),
            lift(rho),
            rates_d,
            &nodes,
        );
        dv_d.d[0]
    } else {
        0.0
    };
    Ok((price, dv_dsig, d2v_dsig2))
}

/// Safeguarded Newton–bisection solver on a monotone bracket `(lo, hi)` where `eval(x)` returns
/// `(residual, slope)`. `increasing` indicates whether `residual` is strictly increasing in `x`.
fn safeguarded_newton_1d(
    mut lo: f64,
    mut hi: f64,
    mut x: f64,
    tol: f64,
    increasing: bool,
    eval: impl Fn(f64) -> Result<(f64, f64), QlError>,
    err_msg: &'static str,
) -> Result<f64, QlError> {
    for _ in 0..64 {
        let (res, slope) = eval(x)?;
        if res.abs() <= tol || (hi - lo) <= 1e-13 * (1.0 + x.abs()) {
            return Ok(x);
        }
        let go_right = if increasing { res < 0.0 } else { res > 0.0 };
        if go_right {
            lo = x;
        } else {
            hi = x;
        }
        let slope_ok = slope.is_finite()
            && if increasing {
                slope > 1e-16
            } else {
                slope < -1e-16
            };
        let cand = if slope_ok {
            x - res / slope
        } else {
            0.5 * (lo + hi)
        };
        x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }
    Err(QlError::InvalidArgument(err_msg))
}

/// 1D IFT implied correlation inversion for a bivariate Black–Scholes spread ($K > 0$)
/// or exchange ($K = 0$, Margrabe) option. Solves for the unique $\rho^* \in (-1, 1)$ in primal
/// `f64` via safeguarded Newton–bisection and lifts exact `Dual`/`Dual2`/`TapeVar` sensitivities
/// via [`ql_ad::try_ift_lift_1d`] inside [`ql_ad::TapeScope::rollback_on_err`].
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
        config.validate()?;
        spec.validate(false)?;
        if [
            target_price,
            sigma1,
            sigma2,
            risk_free_rate,
            dividend_yield1,
            dividend_yield2,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || sigma1.val() <= 0.0
            || sigma2.val() <= 0.0
            || spec.expiry.val() <= 0.0
            || target_price.val() <= 0.0
        {
            return Err(QlError::InvalidArgument(
                "invalid inputs for implied spread correlation",
            ));
        }

        let spec_f = spec.map_real(|x| x.val());
        let rates = BsSpreadRates {
            rate: risk_free_rate,
            div_yields: [dividend_yield1, dividend_yield2],
        };
        let rates_f = rates.map_real(|x| x.val());
        let (s1_f, s2_f) = (sigma1.val(), sigma2.val());
        let target_f = target_price.val();

        let eval_f = |rho: f64| -> Result<(f64, f64), QlError> {
            let (p, dp, _) =
                bs_hurd_zhou_price_and_rho_jets(&spec_f, s1_f, s2_f, rho, rates_f, false)?;
            Ok((p - target_f, dp))
        };

        // Price is strictly decreasing in rho: f(lo) > 0 > f(hi).
        let (lo, hi) = (-0.999, 0.999);
        if eval_f(lo)?.0 <= 0.0 || eval_f(hi)?.0 >= 0.0 {
            return Err(QlError::InvalidArgument(
                "target spread price outside implied correlation bracket (-0.999, 0.999)",
            ));
        }
        let tol = 1e-12 * target_f.abs().max(1e-12);
        let rho = safeguarded_newton_1d(
            lo,
            hi,
            0.0,
            tol,
            false,
            eval_f,
            "implied spread correlation solver did not converge",
        )?;

        let (price_t, dv_drho_t, d2v_drho2_f) =
            bs_hurd_zhou_price_and_rho_jets(spec, sigma1, sigma2, T::from_f64(rho), rates, true)?;
        let residual_t = price_t - target_price;
        ql_ad::try_ift_lift_1d(rho, |_| residual_t, dv_drho_t, d2v_drho2_f)
            .map_err(|_| QlError::InvalidArgument("singular or non-finite IFT correlation lift"))
    })
}

/// 1D IFT implied spread-volatility inversion solving for symmetric bivariate Black–Scholes
/// volatility $\sigma^* > 0$ ($\sigma_1 = \sigma_2 = \sigma^*$) at fixed $\rho \in (-1, 1)$.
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
        config.validate()?;
        spec.validate(false)?;
        if [
            target_price,
            rho,
            risk_free_rate,
            dividend_yield1,
            dividend_yield2,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || rho.val() <= -1.0
            || rho.val() >= 1.0
            || spec.expiry.val() <= 0.0
            || target_price.val() <= 0.0
        {
            return Err(QlError::InvalidArgument(
                "invalid inputs for implied spread volatility",
            ));
        }

        let spec_f = spec.map_real(|x| x.val());
        let rates = BsSpreadRates {
            rate: risk_free_rate,
            div_yields: [dividend_yield1, dividend_yield2],
        };
        let rates_f = rates.map_real(|x| x.val());
        let rho_f = rho.val();
        let target_f = target_price.val();

        let eval_f = |sig: f64| -> Result<(f64, f64), QlError> {
            let (p, dp, _) = bs_hurd_zhou_price_and_vol_jets(&spec_f, sig, rho_f, rates_f, false)?;
            Ok((p - target_f, dp))
        };

        // Price is strictly increasing in sigma: f(lo) < 0 < f(hi).
        let lo = 1e-3;
        let mut hi = 0.5;
        if eval_f(lo)?.0 >= 0.0 {
            return Err(QlError::InvalidArgument(
                "target spread price below minimum implied volatility bracket",
            ));
        }
        while eval_f(hi)?.0 <= 0.0 {
            hi *= 2.0;
            if hi > 5.0 {
                return Err(QlError::InvalidArgument(
                    "target spread price exceeds maximum implied volatility bracket",
                ));
            }
        }
        let tol = 1e-12 * target_f.abs().max(1e-12);
        let sigma = safeguarded_newton_1d(
            lo,
            hi,
            0.25_f64.clamp(lo + 1e-4, hi - 1e-4),
            tol,
            true,
            eval_f,
            "implied spread volatility solver did not converge",
        )?;

        let (price_t, dv_dsig_t, d2v_dsig2_f) =
            bs_hurd_zhou_price_and_vol_jets(spec, T::from_f64(sigma), rho, rates, true)?;
        let residual_t = price_t - target_price;
        ql_ad::try_ift_lift_1d(sigma, |_| residual_t, dv_dsig_t, d2v_dsig2_f)
            .map_err(|_| QlError::InvalidArgument("singular or non-finite IFT volatility lift"))
    })
}
