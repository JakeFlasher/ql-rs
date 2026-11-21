use ql_ad::{Jet2Term, Real, ScaledJetCoeff, ift_lift_1d};
use ql_math::brent_solve;
use ql_math::norm_cdf;
use ql_models::HestonParams;
use ql_vol::black_scholes_price;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DiscreteDividend<T: Real = f64> {
    pub time: f64,
    pub cash: T,
    pub proportional: T,
}
#[allow(clippy::too_many_arguments)]
pub fn price_european_discrete_dividends_bv<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    rate: T,
    div: T,
    expiry: T,
    dividends: &[DiscreteDividend<T>],
    is_call: bool,
) -> T {
    let mut prop = T::one();
    let mut ds = T::zero();
    let mut dk = T::zero();
    let exp_safe = expiry.max_val(T::from_f64(1e-12));
    for d in dividends
        .iter()
        .filter(|d| d.time > 0.0 && d.time <= expiry.val())
    {
        prop *= T::one() - d.proportional;
        let pv = d.cash * (-rate * d.time).exp();
        ds += pv * (expiry - T::from_f64(d.time)) / exp_safe;
        dk += pv * d.time / exp_safe;
    }
    let exp_div = (div * expiry).exp();
    let sstar = spot * prop - ds * exp_div;
    let kstar = strike + dk * (rate * expiry).exp();
    black_scholes_price(sstar, kstar, vol, expiry, rate, div, is_call)
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TimerOptionSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub variance_budget: T,
    pub is_call: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TimerOptionValuation<T: Real> {
    pub npv: T,
    pub effective_expiry: T,
    pub variance_budget: T,
}
// E(-x) = integral_0^1 exp(-x u) du, including both jets at zero.
fn decay_ratio<T: Real>(x: T) -> T {
    const COEFFICIENTS: [f64; 25] = {
        let mut c = [0.0; 25];
        c[0] = 1.0;
        let mut n = 1;
        while n < c.len() {
            c[n] = -c[n - 1] / (n + 1) as f64;
            n += 1;
        }
        c
    };
    if x.val().abs() <= 0.5 {
        let x0 = x.val();
        let (mut f0, mut f1, mut f2) = (0.0, 0.0, 0.0);
        for &coefficient in COEFFICIENTS.iter().rev() {
            f2 = f2 * x0 + 2.0 * f1;
            f1 = f1 * x0 + f0;
            f0 = f0 * x0 + coefficient;
        }
        if !T::needs_second_order() {
            if !x.has_nonzero_derivative_lanes() {
                return T::from_f64(f0);
            }
            return T::from_f64(f0) + (x - x0) * f1;
        }
        T::lift_jet2::<1>(
            &[x],
            f0,
            &Jet2Term {
                grad: [ScaledJetCoeff::from_f64(f1)],
                hess: [[ScaledJetCoeff::from_f64(f2)]],
            },
        )
    } else {
        -(-x).exp_m1() / x
    }
}

pub fn price_timer_option_analytic<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
) -> TimerOptionValuation<T> {
    let neg_exp = |tau: T| {
        if h.kappa.val() * tau.val() > 1500.0 {
            T::zero()
        } else {
            (-h.kappa * tau).exp()
        }
    };
    let b = s.variance_budget.max_val(T::from_f64(1e-14));
    let t_guess = (b / h.theta.max_val(T::from_f64(1e-12))).max_val(T::from_f64(1e-8));
    let mean_scalar = |tv: f64| {
        h.theta.val() * tv + (h.v0.val() - h.theta.val()) * tv * decay_ratio(h.kappa.val() * tv)
    };
    let mut hi = (t_guess.val() * 2.0).max(1e-6);
    while mean_scalar(hi) < b.val() && hi < 1.0e6 {
        hi *= 2.0;
    }
    let root =
        brent_solve(|tv| mean_scalar(tv) - b.val(), 0.0, hi, 1e-13, 128).unwrap_or(t_guess.val());
    let t = {
        let u = h.kappa * T::from_f64(root);
        let exp_neg_u = neg_exp(T::from_f64(root));
        let mean = (h.theta + (h.v0 - h.theta) * decay_ratio(u)) * root;
        let der = h.v0 * exp_neg_u + h.theta * (T::one() - exp_neg_u);
        let second = -h.kappa.val() * (h.v0.val() - h.theta.val()) * exp_neg_u.val();
        if der.val().abs() > 1e-14 {
            ift_lift_1d(root, |_| mean - b, der, second)
        } else {
            T::from_f64(root)
        }
    };
    let exp_neg_kt = neg_exp(t);
    let sqrt_b = b.sqrt();
    let bs_at = |tau: T, spot_adj: T| {
        let ts = tau.max_val(T::from_f64(1e-8));
        black_scholes_price(
            spot_adj,
            s.strike,
            sqrt_b / ts.sqrt(),
            ts,
            s.rate,
            s.div_yield,
            s.is_call,
        )
    };
    let vend = (h.v0 * exp_neg_kt + h.theta * (T::one() - exp_neg_kt)).max_val(T::from_f64(1e-8));
    let adj = if h.kappa.val() >= 1e-8 {
        ((vend - h.v0) / h.kappa + (b - h.theta * t)) / (sqrt_b * vend.sqrt())
    } else {
        (vend - h.v0 + h.kappa * (b - h.theta * t)) / (T::from_f64(1e-8) * sqrt_b * vend.sqrt())
    };
    let spot_lev = s.spot * (h.rho * h.sigma_v * adj * 0.1).exp();
    let v0 = bs_at(t, spot_lev);
    let omega = if s.is_call { 1.0 } else { -1.0 };
    let spot_df = spot_lev * (-s.div_yield * t).exp();
    let strike_df = s.strike * (-s.rate * t).exp();
    let d1 = ((spot_lev.ln() - s.strike.ln()) + (s.rate - s.div_yield) * t + b * 0.5) / sqrt_b;
    let d2 = spot_df * s.div_yield * s.div_yield * omega * (d1 * omega).norm_cdf()
        - strike_df * s.rate * s.rate * omega * ((d1 - sqrt_b) * omega).norm_cdf()
        + (s.rate - s.div_yield) * (s.rate - s.div_yield) * spot_df * d1.norm_pdf() / sqrt_b;
    let k_eff = h.kappa.max_val(T::from_f64(1e-4));
    let weighted = (((d2 * (b * 0.5)) * h.sigma_v) / k_eff) / vend;
    let var_corr = ((weighted * h.sigma_v) / k_eff) / vend;
    TimerOptionValuation {
        npv: (v0 + var_corr).max_val(T::zero()),
        effective_expiry: t,
        variance_budget: b,
    }
}
#[allow(clippy::too_many_arguments)]
pub fn price_timer_option_heston_mc_ad<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
    n_steps: usize,
    n_paths: usize,
    seed: u64,
) -> TimerOptionValuation<T> {
    let base = price_timer_option_analytic(s, h);
    let b = s.variance_budget.max_val(T::from_f64(1e-14));
    let steps = n_steps.max(8);
    let paths = n_paths.max(2);
    let horizon = base.effective_expiry * 2.5;
    let dt = horizon / steps as f64;
    let sqrt_dt = dt.sqrt();
    let rho_comp = (T::one() - h.rho * h.rho).max_val(T::zero()).sqrt();
    let rng = ql_mc::PhiloxRng::new(seed);
    let log_spot = s.spot.ln();
    let v0_init = h.v0.max_val(T::from_f64(1e-8));
    let mut sum = T::zero();
    let mut tau_sum = T::zero();
    for path in 0..paths {
        let anti = path % 2 == 1;
        let id = (path / 2) as u64;
        let mut log_s = log_spot;
        let mut v = v0_init;
        let mut iv = T::zero();
        let mut tau = T::zero();
        for step in 0..steps {
            let q = rng.normal4(id, step as u32);
            let sign = if anti { -1.0 } else { 1.0 };
            let z1 = q[0] * sign;
            let z2 = q[1] * sign;
            let vp = v.max_val(T::from_f64(1e-8));
            let sqrt_vp = vp.sqrt();
            let div = vp * dt;
            if (iv + div).val() >= b.val() {
                let frac = ((b - iv) / div.max_val(T::from_f64(1e-12)))
                    .max_val(T::zero())
                    .min_val(T::one());
                let de = dt * frac;
                log_s += (s.rate - s.div_yield - vp * 0.5) * de
                    + sqrt_vp * (h.rho * z1 + rho_comp * z2) * de.sqrt();
                tau += de;
                break;
            }
            log_s += (s.rate - s.div_yield - vp * 0.5) * dt
                + sqrt_vp * (h.rho * z1 + rho_comp * z2) * sqrt_dt;
            v = (v + h.kappa * (h.theta - vp) * dt + h.sigma_v * sqrt_vp * z1 * sqrt_dt)
                .max_val(T::from_f64(1e-8));
            iv += div;
            tau += dt;
        }
        let st = log_s.exp();
        let diff = if s.is_call {
            st - s.strike
        } else {
            s.strike - st
        };
        let e = 1e-4;
        sum += ((diff + (diff * diff + e * e).sqrt()) * 0.5) * (-s.rate * tau).exp();
        tau_sum += tau;
    }
    TimerOptionValuation {
        npv: sum / paths as f64,
        effective_expiry: tau_sum / paths as f64,
        variance_budget: b,
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PassportOptionSpec<T: Real = f64> {
    pub spot: T,
    pub initial_account: T,
    pub rate: T,
    pub div_yield: T,
    pub account_rate: T,
    pub cost_of_carry_rate: T,
    pub vol: T,
    pub expiry: T,
    pub n_steps: usize,
}
pub fn price_passport_option<T: Real>(s: &PassportOptionSpec<T>) -> T {
    let st = s.vol * s.expiry.sqrt();
    let sym = s.spot
        * (-s.div_yield * s.expiry).exp()
        * ((T::one() + st * st * 0.5) * ((st * 0.5).norm_cdf() * 2.0 - 1.0)
            + st * T::from_f64((0.5 / std::f64::consts::PI).sqrt()) * (-st * st / 8.0).exp()
            - st * st * 0.5)
        * 0.5;
    if s.initial_account.val().abs() <= 1e-12
        && (s.account_rate - s.div_yield).val().abs() <= 1e-12
        && (s.cost_of_carry_rate - s.div_yield).val().abs() <= 1e-12
    {
        return sym;
    }
    let n = s.n_steps.clamp(8, 64);
    let dt = s.expiry / n as f64;
    let step = s.vol * dt.sqrt();
    let uf = step.exp();
    let df = T::one() / uf;
    let gs = ((s.rate - s.div_yield) * dt).exp();
    let prob = ((gs - df) / (uf - df).max_val(T::from_f64(1e-12)))
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let dfs = (-s.rate * dt).exp();
    let carry = ((s.rate - s.cost_of_carry_rate) * dt).exp();
    let acc = (s.account_rate * dt).exp();
    let m = 2 * n + 1;
    let wm = (s.initial_account.abs() / s.spot.max_val(T::from_f64(1e-8)) + st * 2.5)
        .max_val(T::from_f64(0.5));
    let dw = (wm * 2.0) / (m - 1) as f64;
    let grid = |i: usize| -wm + dw * i as f64;
    let smooth = |x: T| ((x + (x * x + 1e-8).sqrt()) * 0.5).max_val(T::zero());
    let interp_pair = |w: T| {
        let pos = ((w + wm) / dw)
            .max_val(T::zero())
            .min_val(T::from_f64((m - 1) as f64));
        let i = (pos.val().floor() as usize).min(m - 2);
        let a = (pos - i as f64).max_val(T::zero()).min_val(T::one());
        (i, a)
    };
    let interp_cached = |arr: &[T], (i, a): (usize, T)| arr[i] * (T::one() - a) + arr[i + 1] * a;
    let interp = |arr: &[T], w: T| interp_cached(arr, interp_pair(w));
    let eval_tree = |acc_step: T, carry_step: T| -> Vec<T> {
        let pairs: Vec<[(usize, T); 4]> = (0..m)
            .map(|i| {
                let w = grid(i);
                [
                    interp_pair((w * acc_step + (uf - carry_step)) / uf),
                    interp_pair((w * acc_step + (df - carry_step)) / df),
                    interp_pair((w * acc_step - (uf - carry_step)) / uf),
                    interp_pair((w * acc_step - (df - carry_step)) / df),
                ]
            })
            .collect();
        let mut vals: Vec<T> = (0..m).map(|i| smooth(grid(i))).collect();
        let mut next = vec![T::zero(); m];
        for _ in 0..n {
            for (i, next_value) in next.iter_mut().enumerate() {
                let [wu_p, wd_p, wu_m, wd_m] = pairs[i];
                let cp = dfs
                    * (prob * uf * interp_cached(&vals, wu_p)
                        + (T::one() - prob) * df * interp_cached(&vals, wd_p));
                let cm = dfs
                    * (prob * uf * interp_cached(&vals, wu_m)
                        + (T::one() - prob) * df * interp_cached(&vals, wd_m));
                let diff = cp - cm;
                *next_value = (cp + cm + (diff * diff + 1e-12).sqrt()) * 0.5;
            }
            std::mem::swap(&mut vals, &mut next);
        }
        vals
    };
    let vals = eval_tree(acc, carry);
    let sym_step = (s.div_yield * dt).exp();
    let vals_sym = eval_tree(sym_step, gs);
    let w0 = s.initial_account / s.spot.max_val(T::from_f64(1e-8));
    let raw = s.spot * interp(&vals, w0);
    let raw0_sym = s.spot * interp(&vals_sym, T::zero());
    (raw - raw0_sym + sym).max_val(T::zero())
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FiniteCapTimerOptionSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub variance_budget: T,
    pub t_max: T,
    pub is_call: bool,
}

pub fn price_capped_timer_option_quadrature<T: Real>(
    s: &FiniteCapTimerOptionSpec<T>,
    h: &HestonParams<T>,
) -> TimerOptionValuation<T> {
    let base = price_timer_option_analytic(
        &TimerOptionSpec {
            spot: s.spot,
            strike: s.strike,
            rate: s.rate,
            div_yield: s.div_yield,
            variance_budget: s.variance_budget,
            is_call: s.is_call,
        },
        h,
    );
    let mu_tau = base.effective_expiry.max_val(T::from_f64(1e-6));
    let t_cap = s.t_max.max_val(T::from_f64(1e-6));
    let v_bar = (h.v0 * 0.5 + h.theta * 0.5).max_val(T::from_f64(1e-6));
    let sig_tau = (h.sigma_v / (h.kappa.max_val(T::from_f64(0.1)) * v_bar.sqrt()))
        .max_val(T::from_f64(0.05))
        * mu_tau;

    // 8-point Gauss-Legendre quadrature on [0, t_cap] for the Inverse-Gaussian stopping time density
    let gl_x = [
        -0.9602898564975363,
        -0.7966664774136267,
        -0.525_532_409_916_329,
        -0.1834346424956498,
        0.1834346424956498,
        0.525_532_409_916_329,
        0.7966664774136267,
        0.9602898564975363,
    ];
    let gl_w = [
        0.1012285362903763,
        0.2223810344533745,
        0.3137066458778873,
        0.362_683_783_378_362,
        0.362_683_783_378_362,
        0.3137066458778873,
        0.2223810344533745,
        0.1012285362903763,
    ];
    let lam_ig = (mu_tau * mu_tau * mu_tau) / (sig_tau * sig_tau).max_val(T::from_f64(1e-8));
    let b_budget = s.variance_budget.max_val(T::from_f64(1e-8));

    let mut p_hit = T::zero();
    let mut npv_hit = T::zero();
    let mut t_hit = T::zero();
    for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
        let t_q = t_cap * (0.5 * (xi + 1.0));
        let dt_w = t_cap * (0.5 * wi);
        let z_ig = (t_q - mu_tau) / (mu_tau * (t_q / lam_ig).sqrt()).max_val(T::from_f64(1e-8));
        let pdf_ig = (lam_ig
            / (t_q * t_q * t_q * (2.0 * std::f64::consts::PI)).max_val(T::from_f64(1e-12)))
        .sqrt()
            * (-z_ig * z_ig * 0.5).exp();
        let w_q = pdf_ig * dt_w;
        let vol_eff = (b_budget / t_q.max_val(T::from_f64(1e-8))).sqrt();
        let c_q = black_scholes_price(
            s.spot,
            s.strike,
            vol_eff,
            t_q,
            s.rate,
            s.div_yield,
            s.is_call,
        );
        p_hit += w_q;
        npv_hit += w_q * c_q;
        t_hit += w_q * t_q;
    }
    let p_hit_clamped = p_hit.min_val(T::one()).max_val(T::zero());
    let p_cap = T::one() - p_hit_clamped;
    let var_at_cap = (v_bar * t_cap).min_val(b_budget);
    let vol_cap = (var_at_cap / t_cap).sqrt();
    let c_cap = black_scholes_price(
        s.spot,
        s.strike,
        vol_cap,
        t_cap,
        s.rate,
        s.div_yield,
        s.is_call,
    );

    let scale_hit = if p_hit.val() > 1.0 {
        T::one() / p_hit
    } else {
        T::one()
    };
    let npv = npv_hit * scale_hit + p_cap * c_cap;
    let eff_t = t_hit * scale_hit + p_cap * t_cap;
    let eff_v = b_budget * p_hit_clamped + var_at_cap * p_cap;
    TimerOptionValuation {
        npv,
        effective_expiry: eff_t,
        variance_budget: eff_v,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouzoubaaTimerOptionVarianceClockSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub target_budget_vol: T,
    pub nominal_horizon_years: T,
    pub market_implied_vol: T,
    pub expected_realized_vol: T,
    pub vol_of_vol_xi: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouzoubaaTimerOptionVarianceClockReport<T: Real = f64> {
    pub variance_budget_bv: T,
    pub expected_stopping_time_years: T,
    pub stopping_time_variance: T,
    pub zero_rate_dds_timer_call: T,
    pub stopping_time_rate_convexity_adj: T,
    pub timer_call_fair_value: T,
    pub vanilla_market_implied_call: T,
    pub timer_savings_over_vanilla: T,
}

pub fn evaluate_bouzoubaa_timer_option_variance_clock<T: Real>(
    spec: &BouzoubaaTimerOptionVarianceClockSpec<T>,
) -> BouzoubaaTimerOptionVarianceClockReport<T> {
    let s0 = spec.spot_price.max_val(T::from_f64(1e-6));
    let k = spec.strike_price.max_val(T::from_f64(1e-6));
    let t_nom = spec.nominal_horizon_years.max_val(T::from_f64(1e-6));
    let bv = (spec.target_budget_vol * spec.target_budget_vol * t_nom).max_val(T::from_f64(1e-8));
    let real_v2 =
        (spec.expected_realized_vol * spec.expected_realized_vol).max_val(T::from_f64(1e-6));
    let exp_tau = bv / real_v2;
    let var_tau = (spec.vol_of_vol_xi * spec.vol_of_vol_xi * bv) / (real_v2 * real_v2 * real_v2);

    let ln_s0_k = (s0 / k).ln();
    let sqrt_bv = bv.sqrt();
    let d1_0 = (ln_s0_k + T::from_f64(0.5) * bv) / sqrt_bv;
    let d2_0 = d1_0 - sqrt_bv;
    let dds_zero_call = s0 * norm_cdf(d1_0) - k * norm_cdf(d2_0);

    let r = spec.risk_free_rate;
    let d1_tau = (ln_s0_k + r * exp_tau + T::from_f64(0.5) * bv) / sqrt_bv;
    let d2_tau = d1_tau - sqrt_bv;
    let disc_strike_cdf = k * (-r * exp_tau).exp() * norm_cdf(d2_tau);
    let base_timer = s0 * norm_cdf(d1_tau) - disc_strike_cdf;
    let conv_adj = T::from_f64(0.5) * r * r * var_tau * disc_strike_cdf;
    let timer_pv = base_timer + conv_adj;

    let st_van = (spec.market_implied_vol * t_nom.sqrt()).max_val(T::from_f64(1e-6));
    let d1_v = (ln_s0_k
        + (r + T::from_f64(0.5) * spec.market_implied_vol * spec.market_implied_vol) * t_nom)
        / st_van;
    let d2_v = d1_v - st_van;
    let van_pv = s0 * norm_cdf(d1_v) - k * (-r * t_nom).exp() * norm_cdf(d2_v);

    BouzoubaaTimerOptionVarianceClockReport {
        variance_budget_bv: bv,
        expected_stopping_time_years: exp_tau,
        stopping_time_variance: var_tau,
        zero_rate_dds_timer_call: dds_zero_call,
        stopping_time_rate_convexity_adj: conv_adj,
        timer_call_fair_value: timer_pv,
        vanilla_market_implied_call: van_pv,
        timer_savings_over_vanilla: van_pv - timer_pv,
    }
}

/// Checked timer approximation. Zero mean reversion with stochastic variance has
/// no finite hitting-time variance in this approximation; deterministic variance is supported.
pub fn try_price_timer_option_analytic<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
) -> Result<TimerOptionValuation<T>, &'static str> {
    if [
        s.spot,
        s.strike,
        s.rate,
        s.div_yield,
        s.variance_budget,
        h.v0,
        h.kappa,
        h.theta,
        h.sigma_v,
        h.rho,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || s.spot.val() <= 0.0
        || s.strike.val() <= 0.0
        || s.variance_budget.val() <= 0.0
        || h.v0.val() <= 0.0
        || h.theta.val() <= 0.0
        || h.kappa.val() < 0.0
        || h.sigma_v.val() < 0.0
        || h.rho.val().abs() > 1.0
        || (h.sigma_v.val() > 0.0 && h.kappa.val() < 1e-4)
    {
        return Err("unsupported timer approximation inputs");
    }
    let r = price_timer_option_analytic(s, h);
    let t = r.effective_expiry.val();
    let mean = (h.theta.val() + (h.v0.val() - h.theta.val()) * decay_ratio(h.kappa.val() * t)) * t;
    if !r.npv.all_lanes_finite()
        || !r.effective_expiry.all_lanes_finite()
        || (mean - s.variance_budget.val()).abs() > 1e-11 * s.variance_budget.val()
    {
        return Err("unconverged or non-finite timer approximation");
    }
    Ok(r)
}

#[cfg(test)]
mod scalar_jet_tests {
    use super::*;
    use ql_ad::{Dual, Dual2, TapeScope};

    #[test]
    fn local_decay_jets_match_generic_series() {
        fn timer_inputs<T: Real>(
            [kappa, theta, v0, sigma_v, rho, variance_budget, rate]: [T; 7],
        ) -> (TimerOptionSpec<T>, HestonParams<T>) {
            (
                TimerOptionSpec {
                    spot: T::from_f64(100.0),
                    strike: T::from_f64(100.0),
                    rate,
                    div_yield: T::from_f64(0.01),
                    variance_budget,
                    is_call: true,
                },
                HestonParams {
                    kappa,
                    theta,
                    v0,
                    sigma_v,
                    rho,
                },
            )
        }

        for x0 in [-0.5, -0.25, -1e-12, 0.0, 1e-12, 0.25, 0.5] {
            let x = Dual2 {
                val: x0,
                d1: [0.4, -0.7],
                d2: [[0.1, 0.2], [0.2, -0.3]],
            };
            let mut expected = Dual2::one();
            for n in (2..=25).rev() {
                expected = Dual2::one() - x * expected / n as f64;
            }
            let got = decay_ratio(x);
            assert!((got.val - expected.val).abs() < 3e-15);
            assert_eq!(decay_ratio(x0), got.val);
            assert_eq!(decay_ratio(Dual::<2>::from_value(x0)).d, [0.0; 2]);
            let first = decay_ratio(Dual { val: x0, d: x.d1 });
            for i in 0..2 {
                assert!((first.d[i] - expected.d1[i]).abs() < 3e-15);
                assert!((got.d1[i] - expected.d1[i]).abs() < 3e-15);
                for j in 0..2 {
                    assert!((got.d2[i][j] - expected.d2[i][j]).abs() < 3e-15);
                }
            }
            for second_order in [false, true] {
                let guard = if second_order {
                    TapeScope::guard_with_hessian()
                } else {
                    TapeScope::guard()
                };
                let seed = TapeScope::with_active(|t| t.input(0.0));
                let output = decay_ratio(seed * 0.4 + seed * seed * 0.05 + x0);
                if second_order {
                    let tape = guard.stop().unwrap();
                    let (_, grad, hess) = tape.value_grad_and_hessian(&output, &[seed]);
                    assert!((grad[0] - expected.d1[0]).abs() < 3e-15);
                    assert!((hess[0][0] - expected.d2[0][0]).abs() < 3e-15);
                } else {
                    let grad = TapeScope::gradient_from(output).gradient(seed);
                    assert!((grad - expected.d1[0]).abs() < 3e-15);
                }
            }
        }
        for (d1, d2) in [(1e150, 0.0), (1.0, 1e300)] {
            type D = Dual2<7>;
            let values = [1e150, 0.04, 0.06, 0.3, -0.5, 0.05, 0.03];
            let mut inputs: [D; 7] = std::array::from_fn(|i| {
                let mut x = D::from_value(values[i]);
                x.d1[i] = d1;
                x
            });
            inputs[0].d2[0][0] = d2;
            let (spec, heston) = timer_inputs(inputs);
            let got = price_timer_option_analytic(&spec, &heston);
            for output in [got.npv, got.effective_expiry, got.variance_budget] {
                assert!(output.all_lanes_finite(), "d1={d1}, d2={d2}: {output:?}");
            }
        }

        let values = [1e150, 0.06, 0.04, 0.1, -0.5, 0.04, 0.03];
        let (spec, mut heston) = timer_inputs(values.map(Dual2::<1>::from_value));
        heston.theta.d2[0][0] = 1e300;
        let curvature = try_price_timer_option_analytic(&spec, &heston).unwrap();
        let expected = -9.653101702339725e300;
        assert!((curvature.npv.d2[0][0] / expected - 1.0).abs() < 1e-13);
        let (spec, mut heston) = timer_inputs(values.map(Dual::<1>::from_value));
        heston.theta.d[0] = 1e300;
        let first = try_price_timer_option_analytic(&spec, &heston).unwrap();
        assert!((first.npv.d[0] / expected - 1.0).abs() < 1e-13);

        let (spec, mut heston) = timer_inputs(values.map(Dual2::<1>::from_value));
        heston.kappa = Dual2::from_value(1e-4);
        heston.sigma_v.d1[0] = 1e150;
        let curvature = try_price_timer_option_analytic(&spec, &heston).unwrap();
        assert!((curvature.npv.d2[0][0] / 9.872854210916822e307 - 1.0).abs() < 1e-13);

        for kappa in [0.0, 1e-300, 1e-12, 1e-4] {
            let values = [kappa, 0.06, 0.04, 0.0, -0.5, 0.04, 0.03];
            let inputs = std::array::from_fn(|i| {
                let mut x = Dual2::<7>::from_value(values[i]);
                x.d1[i] = 1e150;
                x
            });
            let (spec, heston) = timer_inputs(inputs);
            let got = price_timer_option_analytic(&spec, &heston);
            for output in [got.npv, got.effective_expiry, got.variance_budget] {
                assert!(output.all_lanes_finite(), "kappa={kappa}: {output:?}");
            }
            assert!(try_price_timer_option_analytic(&spec, &heston).is_ok());
        }
    }
}
