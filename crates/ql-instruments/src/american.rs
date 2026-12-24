//! Closed-form approximations for early-exercise American options.

use ql_ad::{Dual2, Jet2Term, Real, ScaledJetCoeff, ift_lift_1d};
use ql_math::brent_solve;
use ql_vol::black_scholes_price;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AmericanError {
    #[error("American implied-volatility solve failed: {0}")]
    Solve(String),
}

fn european<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T, call: bool) -> T {
    black_scholes_price(s, k, v, t, r, q, call)
}

fn baw_hk<T: Real>(rate: T, expiry: T, variance: T) -> T {
    T::from_f64(2.0) / (variance * expiry * ql_math::ou_moments::decay_ratio(rate * expiry))
}

// Put-call parity avoids subtracting two spot-sized values in the
// deep-in-the-money call boundary equation (Barone-Adesi & Whaley, Eq. 19).
fn exercise_gap<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T, call: bool) -> T {
    let put = european(s, k, r, q, v, t, false);
    if call {
        k * (-r * t).exp_m1() - s * (-q * t).exp_m1() - put
    } else {
        k - s - put
    }
}

#[inline]
fn is_european_only(rate: f64, div: f64, is_call: bool) -> bool {
    if is_call {
        div <= 0.0 && div <= rate
    } else {
        rate <= 0.0 && rate <= div
    }
}

#[inline]
fn is_double_nonpositive_active(rate: f64, div: f64, is_call: bool) -> bool {
    if is_call {
        rate < 0.0 && div <= 0.0 && div > rate
    } else {
        rate <= 0.0 && div < rate
    }
}

fn bbs_call_step<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T, steps: usize) -> (T, T) {
    let n = steps.max(2);
    let dt = t / (n as f64);
    let sqrt_dt = dt.sqrt();
    let sig_sqrt_dt = v * sqrt_dt;
    let b = r - q;
    let use_drift_centered =
        (b.val() * dt.val()).abs() >= 0.9 * sig_sqrt_dt.val() || sig_sqrt_dt.val() >= 1.5;
    let (u, d, p) = if !use_drift_centered {
        let u = sig_sqrt_dt.exp();
        let d = T::one() / u;
        let p = ((b * dt).exp() - d) / (u - d);
        (u, d, p)
    } else {
        let half_v2_dt = v * v * dt * 0.5;
        let m = b * dt - half_v2_dt;
        let u = (m + sig_sqrt_dt).exp();
        let d = (m - sig_sqrt_dt).exp();
        let p =
            (half_v2_dt.exp() - (-sig_sqrt_dt).exp()) / (sig_sqrt_dt.exp() - (-sig_sqrt_dt).exp());
        (u, d, p)
    };
    let one_m_p = T::one() - p;
    let df = (-r * dt).exp();
    let mut u_pow = Vec::with_capacity(n);
    let mut d_pow = Vec::with_capacity(n);
    u_pow.push(T::one());
    d_pow.push(T::one());
    for _ in 1..n {
        u_pow.push(*u_pow.last().unwrap() * u);
        d_pow.push(*d_pow.last().unwrap() * d);
    }
    let m = n - 1;
    let mut vals = Vec::with_capacity(n);
    for i in 0..=m {
        let spot_node = s * u_pow[i] * d_pow[m - i];
        let cont = european(spot_node, k, r, q, v, dt, true);
        let intr = (spot_node - k).max_val(T::zero());
        vals.push(cont.max_val(intr));
    }
    for j in (0..m).rev() {
        for i in 0..=j {
            let cont = df * (p * vals[i + 1] + one_m_p * vals[i]);
            if j == 0 {
                let intr = (s - k).max_val(T::zero());
                return (cont.max_val(intr), cont);
            }
            let spot_node = s * u_pow[i] * d_pow[j - i];
            vals[i] = cont.max_val(spot_node - k);
        }
    }
    let intr = (s - k).max_val(T::zero());
    (vals[0].max_val(intr), vals[0])
}

/// Broadie & Detemple (1996) Binomial Black-Scholes with Richardson extrapolation
/// for double-nonpositive active early-exercise regimes (`r < q <= 0` call / `q < r <= 0` put),
/// exact under McDonald-Schroeder `(S, K, r, q, call) <-> (K, S, q, r, !call)` duality.
fn bbsr_call_and_cont<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> (T, T) {
    let n1 = ((0.5 * v.val() * v.val() * t.val()).ceil() as usize).clamp(64, 512);
    let n2 = 2 * n1;
    let (v1, c1) = bbs_call_step(s, k, r, q, v, t, n1);
    let (v2, c2) = bbs_call_step(s, k, r, q, v, t, n2);
    let raw_price = v2 * 2.0 - v1;
    let raw_cont = c2 * 2.0 - c1;
    let euro = european(s, k, r, q, v, t, true);
    let intr = (s - k).max_val(T::zero());
    (raw_price.max_val(euro).max_val(intr), raw_cont)
}

fn bbsr_price<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T, is_call: bool) -> T {
    if is_call {
        bbsr_call_and_cont(s, k, r, q, v, t).0
    } else {
        bbsr_call_and_cont(k, s, q, r, v, t).0
    }
}

fn critical_double_neg_call(strike: f64, rate: f64, div: f64, vol: f64, expiry: f64) -> f64 {
    let gap = |x: f64| bbsr_call_and_cont(x, strike, rate, div, vol, expiry).1 - (x - strike);
    if div == 0.0 {
        let mut lo = strike;
        let mut hi = strike * 1.25;
        for _ in 0..80 {
            if !hi.is_finite() {
                return f64::INFINITY;
            }
            if gap(hi) <= 0.0 {
                return brent_solve(gap, lo, hi, 1e-12 * strike, 100)
                    .unwrap_or(hi)
                    .max(strike);
            }
            lo = hi;
            hi *= 1.5;
        }
        return hi;
    }
    let ratio = ((-rate * expiry).exp_m1() / (-div * expiry).exp_m1()).max(rate / div);
    let x_cap = strike * ratio;
    if !x_cap.is_finite() || x_cap <= strike {
        return strike;
    }
    let steps = 64usize;
    let mut prev_x = strike;
    for k in 1..=steps {
        let frac = k as f64 / steps as f64;
        let x = strike * (ratio.powf(frac));
        if gap(x) <= 0.0 {
            return brent_solve(gap, prev_x, x, 1e-12 * strike, 100)
                .unwrap_or(x)
                .max(strike);
        }
        prev_x = x;
    }
    x_cap
}

fn critical_call(strike: f64, rate: f64, div: f64, vol: f64, expiry: f64) -> f64 {
    if expiry <= 0.0 || vol <= 0.0 || strike <= 0.0 {
        return strike;
    }
    if rate < 0.0 {
        if is_european_only(rate, div, true) {
            return f64::INFINITY;
        }
        if div > 0.0 {
            let p_star = critical_put(strike, strike, div, rate, vol, expiry);
            return if p_star.is_finite() && p_star > 0.0 {
                (strike * strike / p_star).max(strike)
            } else {
                f64::INFINITY
            };
        }
        return critical_double_neg_call(strike, rate, div, vol, expiry);
    }
    if div <= 0.0 {
        return strike;
    }
    let sig2 = vol * vol;
    let n = 2.0 * (rate - div) / sig2;
    let h_k = baw_hk(rate, expiry, sig2);
    let q2 = (-(n - 1.0) + ((n - 1.0).powi(2) + 4.0 * h_k).sqrt()) / 2.0;
    let vol_sqrt_t = vol * expiry.sqrt();
    let drift_t = (rate - div + 0.5 * sig2) * expiry;
    let df_div = (-div * expiry).exp();
    let carry = -(-div * expiry).exp_m1();
    let residual = |x: f64| {
        let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
        exercise_gap(x, strike, rate, div, vol, expiry, true)
            - x / q2 * (carry + df_div * (-d1).norm_cdf())
    };
    // For Q2 > 1 the residual is increasing. Small dividends can put the
    // boundary many strikes away, regardless of the current spot.
    let mut hi = strike * 2.;
    while hi.is_finite() && hi > strike && residual(hi) < 0. {
        hi *= 2.;
    }
    brent_solve(residual, strike, hi, 1e-14 * strike, 200).unwrap_or(f64::NAN)
}

#[allow(clippy::too_many_arguments)]
fn lift_critical_spot<T: Real>(
    root: f64,
    strike: T,
    rate: T,
    div: T,
    vol: T,
    expiry: T,
    q: T,
    vol_sqrt_t: T,
    drift_t: T,
    df_div: T,
    is_call: bool,
) -> T {
    let sign = if is_call { 1.0 } else { -1.0 };
    let growth = |d1: T| -(-div * expiry).exp_m1() + df_div * (d1 * -sign).norm_cdf();
    let residual = |x: T| {
        let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
        exercise_gap(x, strike, rate, div, vol, expiry, is_call) - (x / q) * sign * growth(d1)
    };
    let x = T::from_f64(root);
    let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
    let a = df_div * d1.norm_pdf() / vol_sqrt_t;
    let fx = (T::one() - T::one() / q) * growth(d1) * sign + a / q;
    // The sign from differentiating the CDF cancels the exercise sign.
    let fxx = a / x * ((T::one() - d1 / vol_sqrt_t) / q - T::one());
    ift_lift_1d(root, residual, fx, fxx.val())
}

fn critical_put(_spot: f64, strike: f64, rate: f64, div: f64, vol: f64, expiry: f64) -> f64 {
    if expiry <= 0.0 || vol <= 0.0 || strike <= 0.0 {
        return strike;
    }
    if is_european_only(rate, div, false) {
        return 0.0;
    }
    if is_double_nonpositive_active(rate, div, false) {
        let c_star = critical_double_neg_call(strike, div, rate, vol, expiry);
        return if c_star.is_finite() && c_star >= strike {
            (strike * strike / c_star).clamp(0.0, strike)
        } else {
            0.0
        };
    }
    let v2 = vol * vol;
    let n = 2.0 * (rate - div) / v2;
    let hk = baw_hk(rate, expiry, v2);
    let q1 = (-(n - 1.0) - ((n - 1.0).powi(2) + 4.0 * hk).sqrt()) / 2.0;
    let vol_sqrt_t = vol * expiry.sqrt();
    let drift_t = (rate - div + 0.5 * v2) * expiry;
    let df_div = (-div * expiry).exp();
    let dres = |x: f64| {
        let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
        let pe = european(x, strike, rate, div, vol, expiry, false).val();
        strike - x - pe + x / q1 * (1.0 - df_div * (-d1).norm_cdf())
    };
    let hi = (strike * (1.0 - 1e-10)).max(1e-10);
    brent_solve(dres, 1e-10, hi, 1e-12, 200).unwrap_or_else(|_| {
        let mut x = (strike * 0.5).max(1e-10);
        for _ in 0..80 {
            let f = dres(x);
            let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
            let df = -(1.0 - 1.0 / q1) * (1.0 - df_div * (-d1).norm_cdf())
                + df_div * d1.norm_pdf() / (q1 * vol_sqrt_t);
            if !df.is_finite() || df.abs() < 1e-14 {
                break;
            }
            x = (x - f / df).clamp(1e-10, hi);
        }
        x
    })
}

fn baw_price<T: Real>(spot: T, strike: T, rate: T, div: T, vol: T, expiry: T, is_call: bool) -> T {
    let sign = if is_call { 1.0 } else { -1.0 };
    if expiry.val() <= 0.0 || vol.val() <= 0.0 {
        return ((spot - strike) * sign).max_val(T::zero());
    }
    if is_european_only(rate.val(), div.val(), is_call) {
        return european(spot, strike, rate, div, vol, expiry, is_call);
    }
    if is_double_nonpositive_active(rate.val(), div.val(), is_call) {
        return bbsr_price(spot, strike, rate, div, vol, expiry, is_call);
    }
    if is_call && rate.val() < 0.0 && div.val() > 0.0 {
        return baw_price(strike, spot, div, rate, vol, expiry, false);
    }
    let root = BaroneAdesiWhaleyEngine::critical_spot(
        spot.val(),
        strike.val(),
        rate.val(),
        div.val(),
        vol.val(),
        expiry.val(),
        is_call,
    );
    if (spot.val() - root) * sign >= 0.0 {
        return (spot - strike) * sign;
    }
    let v2 = vol * vol;
    let n = (rate - div) * 2.0 / v2;
    let hk = baw_hk(rate, expiry, v2);
    let disc = ((n - T::one()) * (n - T::one()) + hk * 4.0).sqrt();
    let q = (T::one() - n + disc * sign) / 2.0;
    let vol_sqrt_t = vol * expiry.sqrt();
    let drift_t = (rate - div + v2 * 0.5) * expiry;
    let df_div = (-div * expiry).exp();
    let star = lift_critical_spot(
        root, strike, rate, div, vol, expiry, q, vol_sqrt_t, drift_t, df_div, is_call,
    );
    let ds = ((star / strike).ln() + drift_t) / vol_sqrt_t;
    let acoef = (star / q) * sign * (-(-div * expiry).exp_m1() + df_div * (ds * -sign).norm_cdf());
    european(spot, strike, rate, div, vol, expiry, is_call) + acoef * (spot / star).pow(q)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BaroneAdesiWhaleyEngine;
impl BaroneAdesiWhaleyEngine {
    pub fn critical_spot(
        spot: f64,
        strike: f64,
        rate: f64,
        div: f64,
        vol: f64,
        expiry: f64,
        is_call: bool,
    ) -> f64 {
        if is_call {
            critical_call(strike, rate, div, vol, expiry)
        } else {
            critical_put(spot, strike, rate, div, vol, expiry)
        }
    }
    pub fn price<T: Real>(
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        baw_price(spot, strike, rate, div, vol, expiry, is_call)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BjerksundStensland1993Engine;
fn bs_phi<T: Real>(s: T, t: T, gamma: T, h: T, i: T, market: [T; 3]) -> T {
    let [r, b, v] = market;
    let st = v * t.sqrt();
    let v2 = v * v;
    let lambda_rate = -r + gamma * b + gamma * (gamma - 1.0) * v2 * 0.5;
    let lambda = lambda_rate * t;
    let d1 = (-(s / h).ln() - (b + (gamma - 0.5) * v2) * t) / st;
    let d2 = d1 - T::from_f64(2.0) * (i / s).ln() / st;
    lambda.exp()
        * (d1.norm_cdf()
            - (i / s).pow(T::from_f64(2.0) * b / v2 + gamma * 2.0 - 1.0) * d2.norm_cdf())
}
fn bs_time_growth<T: Real>(b: T, v: T, tau: T) -> T {
    if b.val() < 0.0 {
        let ratio = v.val() / (-b.val());
        if tau.val() > ratio * ratio {
            return v * v / (-b);
        }
    }
    b * tau + T::from_f64(2.0) * v * tau.sqrt()
}
#[allow(clippy::too_many_arguments)]
fn bs93_at_barrier<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T, beta: T, i: T) -> T {
    let euro = european(s, k, r, q, v, t, true);
    let intr = (s - k).max_val(T::zero());
    if s.val() >= i.val() {
        return (s - k).max_val(euro).max_val(intr);
    }
    let b = r - q;
    let phi_b = bs_phi(s, t, beta, i, i, [r, b, v]);
    let phi_1_i = bs_phi(s, t, T::one(), i, i, [r, b, v]);
    let phi_1_k = bs_phi(s, t, T::one(), k, i, [r, b, v]);
    let phi_0_i = bs_phi(s, t, T::zero(), i, i, [r, b, v]);
    let phi_0_k = bs_phi(s, t, T::zero(), k, i, [r, b, v]);
    let raw =
        (i - k) * (s / i).pow(beta) * (T::one() - phi_b) + s * phi_1_i - s * phi_1_k - k * phi_0_i
            + k * phi_0_k;
    raw.max_val(euro).max_val(intr)
}
fn bs93_call<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> T {
    // Immediate call exercise is suboptimal on all S > K iff q <= 0 and q <= r.
    if t.val() <= 0.0 || v.val() <= 0.0 || is_european_only(r.val(), q.val(), true) {
        return european(s, k, r, q, v, t, true);
    }
    if is_double_nonpositive_active(r.val(), q.val(), true) {
        return bbsr_price(s, k, r, q, v, t, true);
    }
    let v2 = v * v;
    let b_over_v2 = (r - q) / v2;
    let beta_term = b_over_v2 - T::from_f64(0.5);
    let beta =
        (T::from_f64(0.5) - b_over_v2) + (beta_term * beta_term + T::from_f64(2.0) * r / v2).sqrt();
    let binf = beta / (beta - 1.0) * k;
    let b = r - q;
    let b0 = if r.val() <= 0.0 {
        k
    } else {
        k.max_val(r / q.max_val(T::from_f64(1e-12)) * k)
    };
    let h = -bs_time_growth(b, v, t) * b0 / (binf - b0).max_val(T::from_f64(1e-12));
    let i = b0 + (binf - b0) * (T::one() - h.exp());
    bs93_at_barrier(s, k, r, q, v, t, beta, i)
}
impl BjerksundStensland1993Engine {
    pub fn price<T: Real>(
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        if is_call {
            bs93_call(spot, strike, rate, div, vol, expiry)
        } else {
            bs93_call(strike, spot, div, rate, vol, expiry)
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BjerksundStensland2002Engine;
fn bs_psi<T: Real>(s: T, t: T, gamma: T, h: T, boundaries: [T; 3], market: [T; 3]) -> T {
    let [i2, i1, t1] = boundaries;
    let [r, b, v] = market;
    // Two-time correction from Bjerksund--Stensland (2002).  The four
    // bivariate-normal terms are retained in AD form; no finite differences or
    // primal extraction is used in the pricing graph.
    let st = v * t.sqrt();
    let v2 = v * v;
    let st1 = v * t1.sqrt();
    let rho = (t1 / t).sqrt();
    let kappa = T::from_f64(2.0) * b / v2 + T::from_f64(2.0) * gamma - T::one();
    let lambda = -r + gamma * b + gamma * (gamma - T::one()) * v2 * 0.5;
    let drift = b + (gamma - 0.5) * v2;
    let ln_s_i1 = (s / i1).ln();
    let ln_i2_sq_s_i1 = (i2 * i2 / (s * i1)).ln();
    let drift_t1 = drift * t1;
    let drift_t = drift * t;
    let e1 = -(ln_s_i1 + drift_t1) / st1;
    let e2 = -(ln_i2_sq_s_i1 + drift_t1) / st1;
    let e3 = -(ln_s_i1 - drift_t1) / st1;
    let e4 = -(ln_i2_sq_s_i1 - drift_t1) / st1;
    let f1 = -((s / h).ln() + drift_t) / st;
    let f2 = -((i2 * i2 / (s * h)).ln() + drift_t) / st;
    let f3 = -((i1 * i1 / (s * h)).ln() + drift_t) / st;
    let f4 = -((s * i1 * i1 / (h * i2 * i2)).ln() + drift_t) / st;
    let p11 = ql_math::bivariate_normal_cdf(e1, f1, rho);
    let p12 = ql_math::bivariate_normal_cdf(e2, f2, rho);
    let p13 = ql_math::bivariate_normal_cdf(e3, f3, -rho);
    let p14 = ql_math::bivariate_normal_cdf(e4, f4, -rho);
    (lambda * t).exp()
        * (p11 - (i2 / s).pow(kappa) * p12 - (i1 / s).pow(kappa) * p13 + (i1 / i2).pow(kappa) * p14)
}
fn bs2002_call<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> T {
    if t.val() <= 0.0 || v.val() <= 0.0 || is_european_only(r.val(), q.val(), true) {
        return european(s, k, r, q, v, t, true);
    }
    if is_double_nonpositive_active(r.val(), q.val(), true) {
        return bbsr_price(s, k, r, q, v, t, true);
    }
    let t1 = (T::from_f64(5.0).sqrt() - T::one()) * t * 0.5;
    let v2 = v * v;
    let b = r - q;
    let b_over_v2 = b / v2;
    let beta_term = b_over_v2 - T::from_f64(0.5);
    let beta =
        (T::from_f64(0.5) - b_over_v2) + (beta_term * beta_term + T::from_f64(2.0) * r / v2).sqrt();
    let binf = beta / (beta - T::one()) * k;
    let b0 = if r.val() <= 0.0 {
        k
    } else {
        k.max_val(r / q.max_val(T::from_f64(1e-12)) * k)
    };
    let denom = (binf - b0).max_val(T::from_f64(1e-12)) * b0;
    let h1 = -bs_time_growth(b, v, t1) * k * k / denom;
    let h2 = -bs_time_growth(b, v, t) * k * k / denom;
    let i1 = b0 + (binf - b0) * (T::one() - h1.exp());
    let i2 = b0 + (binf - b0) * (T::one() - h2.exp());
    if i2.val() <= i1.val() {
        return bs93_at_barrier(s, k, r, q, v, t, beta, i2);
    }
    let euro = european(s, k, r, q, v, t, true);
    let intr = (s - k).max_val(T::zero());
    if s.val() >= i2.val() {
        return (s - k).max_val(euro).max_val(intr);
    }
    let a1 = (i1 - k) / i1.pow(beta);
    let a2 = (i2 - k) / i2.pow(beta);
    let phi = |gamma: T, h: T, i: T| bs_phi(s, t1, gamma, h, i, [r, b, v]);
    let sb = s.pow(beta);
    let raw = a2 * sb * (T::one() - phi(beta, i2, i2))
        + s * (phi(T::one(), i2, i2) - phi(T::one(), i1, i2))
        - k * (phi(T::zero(), i2, i2) - phi(T::zero(), i1, i2))
        + a1 * sb * (phi(beta, i1, i2) - bs_psi(s, t, beta, i1, [i2, i1, t1], [r, b, v]))
        + s * (bs_psi(s, t, T::one(), i1, [i2, i1, t1], [r, b, v])
            - bs_psi(s, t, T::one(), k, [i2, i1, t1], [r, b, v]))
        - k * (bs_psi(s, t, T::zero(), i1, [i2, i1, t1], [r, b, v])
            - bs_psi(s, t, T::zero(), k, [i2, i1, t1], [r, b, v]));
    raw.max_val(euro).max_val(intr)
}
impl BjerksundStensland2002Engine {
    pub fn price<T: Real>(
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        if is_call {
            bs2002_call(spot, strike, rate, div, vol, expiry)
        } else {
            bs2002_call(strike, spot, div, rate, vol, expiry)
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JuQuadraticEngine;
impl JuQuadraticEngine {
    pub fn critical_spot(
        spot: f64,
        strike: f64,
        rate: f64,
        div: f64,
        vol: f64,
        expiry: f64,
        is_call: bool,
    ) -> f64 {
        BaroneAdesiWhaleyEngine::critical_spot(spot, strike, rate, div, vol, expiry, is_call)
    }
    pub fn price<T: Real>(
        spot: T,
        strike: T,
        rate: T,
        div: T,
        vol: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        // Direct sign-symmetric Ju construction keeps h = 1 - exp(-rT) tied to the
        // domestic rate for puts instead of swapping (r, q) via call duality.
        let sign = if is_call { 1.0 } else { -1.0 };
        if expiry.val() <= 0.0
            || vol.val() <= 0.0
            || is_european_only(rate.val(), div.val(), is_call)
        {
            return european(spot, strike, rate, div, vol, expiry, is_call);
        }
        if is_double_nonpositive_active(rate.val(), div.val(), is_call) {
            return bbsr_price(spot, strike, rate, div, vol, expiry, is_call);
        }
        if is_call && rate.val() < 0.0 && div.val() > 0.0 {
            return Self::price(strike, spot, div, rate, vol, expiry, false);
        }
        let root = BaroneAdesiWhaleyEngine::critical_spot(
            spot.val(),
            strike.val(),
            rate.val(),
            div.val(),
            vol.val(),
            expiry.val(),
            is_call,
        );
        if (spot.val() - root) * sign >= 0.0 {
            let intrinsic = (spot - strike) * sign;
            return if is_call {
                intrinsic
            } else {
                intrinsic.max_val(european(spot, strike, rate, div, vol, expiry, false))
            };
        }
        let v2 = vol * vol;
        let beta = (rate - div) * 2.0 / v2;
        let sqrt_t = expiry.sqrt();
        let vol_sqrt_t = vol * sqrt_t;
        let drift_t = (rate - div + v2 * 0.5) * expiry;
        let df_q = (-div * expiry).exp();
        let df_r = (-rate * expiry).exp();
        let h = T::one() - df_r;
        let alpha_over_h = baw_hk(rate, expiry, v2);
        let beta_m_one = beta - T::one();
        let disc = (beta_m_one * beta_m_one + alpha_over_h * 4.0).sqrt();
        let lambda = (T::one() - beta + disc * sign) * 0.5;
        let star0 = if is_call {
            root.max(strike.val() * (1.0 + 1e-10))
        } else {
            root
        };
        let star = lift_critical_spot(
            star0, strike, rate, div, vol, expiry, lambda, vol_sqrt_t, drift_t, df_q, is_call,
        );
        let d1s = ((star / strike).ln() + drift_t) / vol_sqrt_t;
        let pdf_s = d1s.norm_pdf();
        let h_a = exercise_gap(star, strike, rate, div, vol, expiry, is_call);
        let d_ve_dt = (-div * star * df_q * (d1s * sign).norm_cdf()
            + rate * strike * df_r * ((d1s - vol_sqrt_t) * sign).norm_cdf())
            * sign
            + star * df_q * pdf_s * vol / (sqrt_t * 2.0);
        let alpha_lambda_prime = -alpha_over_h * alpha_over_h / disc * sign;
        let alpha_ve_h = T::from_f64(2.0) / (v2 * df_r) * d_ve_dt;
        let denom = disc * sign;
        let bju = (T::one() - h) * alpha_lambda_prime / (denom * 2.0);
        let cju = -((T::one() - h) / denom)
            * (alpha_ve_h / h_a + alpha_over_h + alpha_lambda_prime / denom);
        let ell = (spot / star).ln();
        let den = T::one() - bju * ell * ell - cju * ell;
        european(spot, strike, rate, div, vol, expiry, is_call)
            + h_a * (spot / star).pow(lambda) / den
    }
}

pub fn american_implied_vol<T: Real>(
    target_price: T,
    spot: T,
    strike: T,
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
) -> Result<T, String> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let inputs = [target_price, spot, strike, rate, div, expiry];
        if inputs.iter().any(|x| !x.all_lanes_finite())
            || spot.val() <= 0.0
            || strike.val() <= 0.0
            || expiry.val() <= 0.0
            || target_price.val() < 0.0
        {
            return Err("invalid American implied-volatility inputs".into());
        }
        let root = brent_solve(
            |v| {
                JuQuadraticEngine::price(
                    spot.val(),
                    strike.val(),
                    rate.val(),
                    div.val(),
                    v,
                    expiry.val(),
                    is_call,
                )
                .val()
                    - target_price.val()
            },
            1e-8,
            5.0,
            1e-12,
            200,
        )
        .map_err(|e| e.to_string())?;
        // Differentiate the actual approximation in all six financial coordinates
        // and volatility. The mixed root slopes are part of the second-order IFT.
        let p: [Dual2<7>; 6] = core::array::from_fn(|i| Dual2::variable(inputs[i].val(), i));
        let residual = JuQuadraticEngine::price(
            p[1],
            p[2],
            p[3],
            p[4],
            Dual2::variable(root, 6),
            p[5],
            is_call,
        ) - p[0];
        let fx = residual.d1[6];
        if !residual.all_lanes_finite()
            || fx == 0.0
            || residual.val.abs() > 1e-9 * target_price.val().abs().max(1.0)
        {
            return Err("unidentifiable American implied volatility".into());
        }
        let grad: [f64; 6] = core::array::from_fn(|i| -residual.d1[i] / fx);
        let term = Jet2Term {
            grad: grad.map(ScaledJetCoeff::from_f64),
            hess: core::array::from_fn(|i| {
                core::array::from_fn(|j| {
                    ScaledJetCoeff::from_f64(
                        -(residual.d2[i][j]
                            + residual.d2[6][i] * grad[j]
                            + residual.d2[6][j] * grad[i]
                            + residual.d2[6][6] * grad[i] * grad[j])
                            / fx,
                    )
                })
            }),
        };
        let out = T::lift_jet2(&inputs, root, &term);
        if out.all_lanes_finite() {
            Ok(out)
        } else {
            Err("non-finite American implied-volatility jet".into())
        }
    })
}

pub fn american_implied_vol_typed<T: Real>(
    target_price: T,
    spot: T,
    strike: T,
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
) -> Result<T, AmericanError> {
    american_implied_vol(target_price, spot, strike, rate, div, expiry, is_call)
        .map_err(AmericanError::Solve)
}
