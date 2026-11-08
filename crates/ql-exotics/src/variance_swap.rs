use ql_ad::Real;
use ql_vol::black_scholes_price;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarianceSwapStrikeQuote<T: Real> {
    pub strike: T,
    pub implied_vol: T,
}

pub fn replicate_variance_swap_fair_strike<T: Real>(
    spot: T,
    rate: T,
    div_yield: T,
    expiry: T,
    cut_strike: T,
    quotes: &[VarianceSwapStrikeQuote<T>],
) -> (T, T) {
    if quotes.len() < 2 || expiry.val() <= 0.0 {
        return (T::zero(), T::zero());
    }
    let forward = spot * ((rate - div_yield) * expiry).exp();
    // Changing the put/call split from the forward to `cut_strike` adds the
    // parity integral over the interval between them.  The log-contract
    // correction therefore enters with the opposite sign to that parity
    // contribution.
    let drift = T::one() - forward / cut_strike + (forward / cut_strike).ln();
    // Refine each market interval once with a midpoint (piecewise-linear
    // implied-vol interpolation).  This is still the prescribed trapezoidal
    // rule, applied on a denser grid, and avoids a material bias when a quoted
    // strike lies far from the forward.
    let mut option_sum = T::zero();
    let first = &quotes[0];
    let mut prev_integrand = black_scholes_price(
        spot,
        first.strike,
        first.implied_vol,
        expiry,
        rate,
        div_yield,
        first.strike.val() >= cut_strike.val(),
    ) / (first.strike * first.strike);
    for q in quotes.windows(2) {
        let k0 = q[0].strike;
        let k1 = q[1].strike;
        let km = (k0 + k1) * 0.5;
        let vm = (q[0].implied_vol + q[1].implied_vol) * 0.5;
        let mid_price = black_scholes_price(
            spot,
            km,
            vm,
            expiry,
            rate,
            div_yield,
            km.val() >= cut_strike.val(),
        );
        let next_integrand = black_scholes_price(
            spot,
            k1,
            q[1].implied_vol,
            expiry,
            rate,
            div_yield,
            k1.val() >= cut_strike.val(),
        ) / (k1 * k1);
        option_sum +=
            (k1 - k0) * (prev_integrand + mid_price * 2.0 / (km * km) + next_integrand) * 0.25;
        prev_integrand = next_integrand;
    }
    // Analytic log-contract tails under the endpoint Black volatilities.
    // These are the omitted (0,K0) put and (Kmax,infinity) call integrals.
    let k0 = quotes[0].strike;
    let kn = quotes[quotes.len() - 1].strike;
    let sig0 = quotes[0].implied_vol;
    let sign = expiry.sqrt();
    let v0 = sig0 * sign;
    let d10 = ((forward / k0).ln() + v0 * v0 * 0.5) / v0;
    let d20 = d10 - v0;
    let cdf_neg_d20 = (-d20).norm_cdf();
    let cdf_neg_d10 = (-d10).norm_cdf();
    let put_tail =
        forward / k0 * cdf_neg_d10 - cdf_neg_d20 + v0 * ((-d20) * cdf_neg_d20 + d20.norm_pdf());
    let signn = quotes[quotes.len() - 1].implied_vol * sign;
    let d1n = ((forward / kn).ln() + signn * signn * 0.5) / signn;
    let d2n = d1n - signn;
    let cdf_d1n = d1n.norm_cdf();
    let cdf_d2n = d2n.norm_cdf();
    let call_tail = forward / kn * cdf_d1n - cdf_d2n - signn * (d2n * cdf_d2n + d2n.norm_pdf());
    let variance = (drift + put_tail + call_tail + (rate * expiry).exp() * option_sum)
        * (T::from_f64(2.0) / expiry);
    (variance, variance.max_val(T::zero()).sqrt())
}

pub fn variance_swap_npv<T: Real>(
    notional_vega: T,
    strike_vol: T,
    fair_variance: T,
    discount_factor: T,
) -> T {
    discount_factor
        * (notional_vega / (strike_vol * 2.0))
        * (fair_variance - strike_vol * strike_vol)
}

pub fn heston_analytical_fair_variance<T: Real>(v0: T, kappa: T, theta: T, expiry: T) -> T {
    let u = kappa * expiry;
    if u.val().abs() < 1e-6 {
        v0 - (v0 - theta) * u * 0.5 + (v0 - theta) * u * u / 6.0
    } else {
        theta + (v0 - theta) * (T::one() - (-u).exp()) / u
    }
}

pub fn volatility_swap_convexity_adjustment<T: Real>(fair_variance: T, var_of_var: T) -> T {
    let root = fair_variance.max_val(T::from_f64(1e-16)).sqrt();
    root - var_of_var / (root * root * root * 8.0)
}

pub fn heston_integrated_variance_var<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    expiry: T,
) -> T {
    if expiry.val() <= 0.0 {
        return T::zero();
    }
    let u = kappa * expiry;
    let value = if u.val().abs() < 1e-3 {
        sigma_v
            * sigma_v
            * expiry
            * ((v0 - theta)
                * (T::from_f64(1.0 / 3.0) - u / 3.0 + u * u * 11.0 / 60.0
                    - u * u * u * 13.0 / 180.0)
                + theta
                    * (T::from_f64(1.0 / 3.0) - u / 4.0 + u * u * 7.0 / 60.0 - u * u * u / 24.0))
    } else {
        let ek = (-u).exp();
        let e2 = ek * ek;
        sigma_v * sigma_v / (kappa * kappa * kappa * expiry * expiry)
            * ((v0 - theta) * (T::one() - u * 2.0 * ek - e2)
                + theta * 0.5 * (u * 2.0 - 3.0 + ek * 4.0 - e2))
    };
    value.max_val(T::zero())
}
pub fn heston_volatility_swap_fair_strike<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    expiry: T,
) -> T {
    volatility_swap_convexity_adjustment(
        heston_analytical_fair_variance(v0, kappa, theta, expiry),
        heston_integrated_variance_var(v0, kappa, theta, sigma_v, expiry),
    )
}
pub fn bates_analytical_fair_variance_qv<T: Real>(p: &ql_models::BatesParams<T>, expiry: T) -> T {
    heston_analytical_fair_variance(p.heston.v0, p.heston.kappa, p.heston.theta, expiry)
        + p.lambda * (p.mu_j * p.mu_j + p.sigma_j * p.sigma_j)
}
pub fn bates_analytical_fair_variance_log<T: Real>(p: &ql_models::BatesParams<T>, expiry: T) -> T {
    heston_analytical_fair_variance(p.heston.v0, p.heston.kappa, p.heston.theta, expiry)
        + p.lambda * 2.0 * ((p.mu_j + p.sigma_j * p.sigma_j * 0.5).exp() - 1.0 - p.mu_j)
}

#[allow(clippy::too_many_arguments)]
pub fn replicate_corridor_variance_swap_fair_strike<T: Real>(
    spot: T,
    rate: T,
    div_yield: T,
    expiry: T,
    cut_strike: T,
    lower_barrier: T,
    upper_barrier: T,
    quotes: &[VarianceSwapStrikeQuote<T>],
) -> (T, T) {
    if quotes.len() < 2 || expiry.val() <= 0.0 || lower_barrier.val() >= upper_barrier.val() {
        return (T::zero(), T::zero());
    }
    let forward = spot * ((rate - div_yield) * expiry).exp();
    let lo = lower_barrier.max_val(T::from_f64(1e-14));
    let hi = upper_barrier.max_val(lo + T::from_f64(1e-14));
    let ftilde = forward.max_val(lo).min_val(hi);
    let kctilde = cut_strike.max_val(lo).min_val(hi);
    let drift = ftilde * (T::one() / ftilde - T::one() / kctilde) - (kctilde / ftilde).ln();
    let mut integral = T::zero();
    let mut tail_integral = T::zero();
    let vol_at = |k: T, k0: T, k1: T, v0: T, v1: T| {
        let w = ((k - k0) / (k1 - k0)).max_val(T::zero()).min_val(T::one());
        v0 + (v1 - v0) * w
    };
    let integrand = |k: T, vol: T, is_call: bool| {
        black_scholes_price(spot, k, vol, expiry, rate, div_yield, is_call) / (k * k)
    };
    for q in quotes.windows(2) {
        let k0 = q[0].strike;
        let k1 = q[1].strike;
        let a = k0.max_val(lo);
        let b = k1.min_val(hi);
        if b.val() <= a.val() {
            continue;
        }
        let mut cuts = [a, b, kctilde];
        let mut cut_len = 2;
        if cut_strike.val() > a.val() && cut_strike.val() < b.val() {
            cut_len = 3;
        }
        cuts[..cut_len].sort_by(|x, y| x.val().total_cmp(&y.val()));
        let mut x0 = cuts[0];
        let mut integrand_x0 = {
            let v0 = vol_at(x0, k0, k1, q[0].implied_vol, q[1].implied_vol);
            integrand(x0, v0, x0.val() >= kctilde.val())
        };
        for ab in cuts[..cut_len].windows(2) {
            let x1 = ab[1];
            let xm = (x0 + x1) * 0.5;
            let vm = vol_at(xm, k0, k1, q[0].implied_vol, q[1].implied_vol);
            let v1 = vol_at(x1, k0, k1, q[0].implied_vol, q[1].implied_vol);
            let integrand_xm = integrand(xm, vm, xm.val() >= kctilde.val());
            let integrand_x1 = integrand(x1, v1, x1.val() >= kctilde.val());
            integral += (x1 - x0) * (integrand_x0 + integrand_xm * 2.0 + integrand_x1) * 0.25;
            x0 = x1;
            integrand_x0 = integrand_x1;
        }
    }
    let sign = expiry.sqrt();
    let put_tail = |k: T, vol: T| {
        let vv = vol * sign;
        if vv.val() <= 1e-14 {
            return T::zero();
        }
        let d1 = ((forward / k).ln() + vv * vv * 0.5) / vv;
        let d2 = d1 - vv;
        forward / k * (-d1).norm_cdf() - (-d2).norm_cdf()
            + vv * ((-d2) * (-d2).norm_cdf() + d2.norm_pdf())
    };
    let call_tail = |k: T, vol: T| {
        let vv = vol * sign;
        if vv.val() <= 1e-14 {
            return T::zero();
        }
        let d1 = ((forward / k).ln() + vv * vv * 0.5) / vv;
        let d2 = d1 - vv;
        forward / k * d1.norm_cdf() - d2.norm_cdf() - vv * (d2 * d2.norm_cdf() + d2.norm_pdf())
    };
    if lo.val() < quotes[0].strike.val() {
        let end = quotes[0].strike.min_val(hi);
        if end.val() > lo.val() {
            tail_integral +=
                put_tail(end, quotes[0].implied_vol) - put_tail(lo, quotes[0].implied_vol);
        }
    }
    let kn = quotes[quotes.len() - 1].strike;
    if hi.val() > kn.val() {
        let begin = kn.max_val(lo);
        if hi.val() > begin.val() {
            tail_integral += call_tail(begin, quotes[quotes.len() - 1].implied_vol)
                - call_tail(hi, quotes[quotes.len() - 1].implied_vol);
        }
    }
    let variance =
        (drift + tail_integral + (rate * expiry).exp() * integral) * (T::from_f64(2.0) / expiry);
    (variance, variance.max_val(T::zero()).sqrt())
}

#[derive(Clone, Debug, PartialEq)]
pub struct GammaSwapAndVarOptionSpec<T: Real = f64> {
    pub spot: T,
    pub rate: T,
    pub div_yield: T,
    pub expiry: T,
    pub cut_strike: T,
    pub variance_strike: T,
    pub quotes: Vec<VarianceSwapStrikeQuote<T>>,
    pub heston: ql_models::HestonParams<T>,
    pub is_variance_call: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GammaSwapAndVarOptionReport<T: Real> {
    pub fair_variance_strike: T,
    pub fair_gamma_swap_strike: T,
    pub variance_gamma_skew_spread: T,
    pub variance_option_price: T,
    pub expected_realized_variance: T,
    pub std_realized_variance: T,
}

pub fn price_gamma_swap_and_variance_option<T: Real>(
    spec: &GammaSwapAndVarOptionSpec<T>,
) -> GammaSwapAndVarOptionReport<T> {
    let (fair_var, _) = replicate_variance_swap_fair_strike(
        spec.spot,
        spec.rate,
        spec.div_yield,
        spec.expiry,
        spec.cut_strike,
        &spec.quotes,
    );
    let t = spec.expiry.max_val(T::from_f64(1e-8));
    let exp_rt = (spec.rate * t).exp();
    let forward = spec.spot * ((spec.rate - spec.div_yield) * t).exp();
    let inv_f = T::one() / forward;
    // Neuberger (1994) / Carr-Lee (2010): Gamma Swap weights OTM options by 1 / (K * F) with analytic lognormal tails
    let mut gamma_strip = T::zero();
    let mut gamma_strip_flat0 = T::zero();
    let mut vs_strip_flat0 = T::zero();
    if spec.quotes.len() >= 2 {
        let v_ref = spec.quotes[spec.quotes.len() / 2].implied_vol;
        let first = &spec.quotes[0];
        let mut p0 = black_scholes_price(
            spec.spot,
            first.strike,
            first.implied_vol,
            t,
            spec.rate,
            spec.div_yield,
            first.strike.val() >= spec.cut_strike.val(),
        );
        let mut p0_f = black_scholes_price(
            spec.spot,
            first.strike,
            v_ref,
            t,
            spec.rate,
            spec.div_yield,
            first.strike.val() >= spec.cut_strike.val(),
        );
        for w in spec.quotes.windows(2) {
            let k0 = w[0].strike;
            let k1 = w[1].strike;
            let km = (k0 + k1) * 0.5;
            let vm = (w[0].implied_vol + w[1].implied_vol) * 0.5;
            let pm = black_scholes_price(
                spec.spot,
                km,
                vm,
                t,
                spec.rate,
                spec.div_yield,
                km.val() >= spec.cut_strike.val(),
            );
            let p1 = black_scholes_price(
                spec.spot,
                k1,
                w[1].implied_vol,
                t,
                spec.rate,
                spec.div_yield,
                k1.val() >= spec.cut_strike.val(),
            );
            gamma_strip +=
                (k1 - k0) * (p0 / k0 * inv_f + pm * 2.0 / km * inv_f + p1 / k1 * inv_f) * 0.25;

            let pm_f = black_scholes_price(
                spec.spot,
                km,
                v_ref,
                t,
                spec.rate,
                spec.div_yield,
                km.val() >= spec.cut_strike.val(),
            );
            let p1_f = black_scholes_price(
                spec.spot,
                k1,
                v_ref,
                t,
                spec.rate,
                spec.div_yield,
                k1.val() >= spec.cut_strike.val(),
            );
            vs_strip_flat0 +=
                (k1 - k0) * (p0_f / (k0 * k0) + pm_f * 2.0 / (km * km) + p1_f / (k1 * k1)) * 0.25;
            gamma_strip_flat0 += (k1 - k0)
                * (p0_f / k0 * inv_f + pm_f * 2.0 / km * inv_f + p1_f / k1 * inv_f)
                * 0.25;
            p0 = p1;
            p0_f = p1_f;
        }
    }
    let gs_drift = T::one() - spec.cut_strike / forward + (spec.cut_strike / forward).ln();
    let (gs_put_tail, gs_call_tail, quad_bias_corr) = if spec.quotes.len() >= 2 {
        let k0 = spec.quotes[0].strike;
        let kn = spec.quotes[spec.quotes.len() - 1].strike;
        let ln_f_k0 = (forward / k0).ln();
        let ln_f_kn = (forward / kn).ln();
        let sqrt_t = t.sqrt();
        let v0 = (spec.quotes[0].implied_vol * sqrt_t).max_val(T::from_f64(1e-12));
        let d10 = (ln_f_k0 + v0 * v0 * 0.5) / v0;
        let d20 = d10 - v0;
        let cdf_neg_d20 = (-d20).norm_cdf();
        let cdf_neg_d10 = (-d10).norm_cdf();
        let pt =
            k0 * inv_f * cdf_neg_d20 - cdf_neg_d10 - v0 * (d10.norm_pdf() + (-d10) * cdf_neg_d10);

        let vn =
            (spec.quotes[spec.quotes.len() - 1].implied_vol * sqrt_t).max_val(T::from_f64(1e-12));
        let d1n = (ln_f_kn + vn * vn * 0.5) / vn;
        let d2n = d1n - vn;
        let cdf_d2n = d2n.norm_cdf();
        let cdf_d1n = d1n.norm_cdf();
        let ct = kn * inv_f * cdf_d2n - cdf_d1n + vn * (d1n.norm_pdf() + d1n * cdf_d1n);

        let v_ref = spec.quotes[spec.quotes.len() / 2].implied_vol;
        let vr = (v_ref * sqrt_t).max_val(T::from_f64(1e-12));
        let d10_r = (ln_f_k0 + vr * vr * 0.5) / vr;
        let d20_r = d10_r - vr;
        let neg_d20_r_cdf = (-d20_r).norm_cdf();
        let neg_d10_r_cdf = (-d10_r).norm_cdf();
        let d10_r_pdf = d10_r.norm_pdf();
        let d20_r_pdf = d20_r.norm_pdf();
        let pt_r = k0 * inv_f * neg_d20_r_cdf
            - neg_d10_r_cdf
            - vr * (d10_r_pdf + (-d10_r) * neg_d10_r_cdf);
        let vs_pt_r = forward / k0 * neg_d10_r_cdf - neg_d20_r_cdf
            + vr * ((-d20_r) * neg_d20_r_cdf + d20_r_pdf);

        let d1n_r = (ln_f_kn + vr * vr * 0.5) / vr;
        let d2n_r = d1n_r - vr;
        let d1n_r_cdf = d1n_r.norm_cdf();
        let d2n_r_cdf = d2n_r.norm_cdf();
        let d1n_r_pdf = d1n_r.norm_pdf();
        let d2n_r_pdf = d2n_r.norm_pdf();
        let ct_r = kn * inv_f * d2n_r_cdf - d1n_r_cdf + vr * (d1n_r_pdf + d1n_r * d1n_r_cdf);
        let vs_ct_r = forward / kn * d1n_r_cdf - d2n_r_cdf - vr * (d2n_r * d2n_r_cdf + d2n_r_pdf);

        let vs_drift = T::one() - forward / spec.cut_strike + (forward / spec.cut_strike).ln();
        let flat_gs =
            (gs_drift + pt_r + ct_r + exp_rt * gamma_strip_flat0) * (T::from_f64(2.0) / t);
        let flat_vs =
            (vs_drift + vs_pt_r + vs_ct_r + exp_rt * vs_strip_flat0) * (T::from_f64(2.0) / t);
        (pt, ct, flat_vs - flat_gs)
    } else {
        (T::zero(), T::zero(), T::zero())
    };
    let fair_gamma = ((gs_drift + gs_put_tail + gs_call_tail + exp_rt * gamma_strip)
        * (T::from_f64(2.0) / t)
        + quad_bias_corr)
        .max_val(T::zero());
    let skew_spread = fair_var - fair_gamma;

    let mean_rv =
        heston_analytical_fair_variance(spec.heston.v0, spec.heston.kappa, spec.heston.theta, t)
            .max_val(T::from_f64(1e-12));
    let var_rv = heston_integrated_variance_var(
        spec.heston.v0,
        spec.heston.kappa,
        spec.heston.theta,
        spec.heston.sigma_v,
        t,
    )
    .max_val(T::from_f64(1e-16));
    let std_rv = var_rv.sqrt();
    let sigma_ln = (T::one() + var_rv / (mean_rv * mean_rv))
        .max_val(T::from_f64(1.0 + 1e-12))
        .ln()
        .sqrt();
    let kv = spec.variance_strike.max_val(T::from_f64(1e-10));
    let d1 = ((mean_rv / kv).ln() + sigma_ln * sigma_ln * 0.5) / sigma_ln;
    let d2 = d1 - sigma_ln;
    let df = (-spec.rate * t).exp();
    let var_opt = if spec.is_variance_call {
        df * (mean_rv * d1.norm_cdf() - kv * d2.norm_cdf())
    } else {
        df * (kv * (-d2).norm_cdf() - mean_rv * (-d1).norm_cdf())
    };

    GammaSwapAndVarOptionReport {
        fair_variance_strike: fair_var,
        fair_gamma_swap_strike: fair_gamma,
        variance_gamma_skew_spread: skew_spread,
        variance_option_price: var_opt,
        expected_realized_variance: mean_rv,
        std_realized_variance: std_rv,
    }
}
