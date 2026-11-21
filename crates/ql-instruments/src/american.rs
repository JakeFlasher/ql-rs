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
    let x = rate * expiry;
    let e = if x.val().abs() <= 0.5 {
        let mut e = T::one();
        for k in (2..=25).rev() {
            e = T::one() - x * e / k as f64;
        }
        e
    } else {
        -(-x).exp_m1() / x
    };
    T::from_f64(2.0) / (variance * expiry * e)
}

fn critical_call(spot: f64, strike: f64, rate: f64, div: f64, vol: f64, expiry: f64) -> f64 {
    if expiry <= 0.0 || vol <= 0.0 || div <= 0.0 {
        return strike;
    }
    let sig2 = vol * vol;
    let n = 2.0 * (rate - div) / sig2;
    let h_k = baw_hk(rate, expiry, sig2);
    let q2 = (-(n - 1.0) + ((n - 1.0).powi(2) + 4.0 * h_k).sqrt()) / 2.0;
    let s_inf = strike * q2 / (q2 - 1.0).max(1e-12);
    let h =
        -((rate - div) * expiry + 2.0 * vol * expiry.sqrt()) * strike / (s_inf - strike).max(1e-12);
    let seed = s_inf + (strike - s_inf) * h.exp();
    let vol_sqrt_t = vol * expiry.sqrt();
    let drift_t = (rate - div + 0.5 * sig2) * expiry;
    let df_div = (-div * expiry).exp();
    let residual = |x: f64| {
        let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
        x - strike
            - black_scholes_price(x, strike, vol, expiry, rate, div, true)
            - x / q2 * (1.0 - df_div * d1.norm_cdf())
    };
    let lo = strike.max(1e-10);
    let hi = (seed * 4.0).max(spot.max(strike) * 4.0).max(lo * 2.0);
    if let Ok(root) = brent_solve(residual, lo, hi, 1e-12, 200) {
        root
    } else {
        let mut x = seed.max(strike * (1.0 + 1e-8));
        for _ in 0..64 {
            let fx = residual(x);
            let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
            let dx = (1.0 - 1.0 / q2) * (1.0 - df_div * d1.norm_cdf())
                + df_div * d1.norm_pdf() / (q2 * vol_sqrt_t);
            if !fx.is_finite() || !dx.is_finite() || dx.abs() < 1e-14 {
                break;
            }
            let xn = (x - fx / dx).clamp(lo, hi);
            if (xn - x).abs() < 1e-12 {
                x = xn;
                break;
            }
            x = xn;
        }
        x
    }
}

fn baw_call<T: Real>(spot: T, strike: T, rate: T, div: T, vol: T, expiry: T) -> T {
    if expiry.val() <= 0.0 || vol.val() <= 0.0 {
        return (spot - strike).max_val(T::zero());
    }
    if div.val() <= 0.0 {
        return european(spot, strike, rate, div, vol, expiry, true);
    }
    let root = critical_call(
        spot.val(),
        strike.val(),
        rate.val(),
        div.val(),
        vol.val(),
        expiry.val(),
    );
    if spot.val() >= root {
        return spot - strike;
    }
    let sig2 = vol * vol;
    let n = (rate - div) * 2.0 / sig2;
    let h_k = baw_hk(rate, expiry, sig2);
    let q2 = (-(n - T::one()) + ((n - T::one()) * (n - T::one()) + h_k * 4.0).sqrt()) / 2.0;
    let vol_sqrt_t = vol * expiry.sqrt();
    let drift_t = (rate - div + sig2 * 0.5) * expiry;
    let df_div = (-div * expiry).exp();
    let residual = |x: T| {
        let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
        x - strike
            - european(x, strike, rate, div, vol, expiry, true)
            - x / q2 * (T::one() - df_div * d1.norm_cdf())
    };
    let x = T::from_f64(root);
    let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
    let delta = df_div * d1.norm_cdf();
    let pdf = d1.norm_pdf();
    let dres = (T::one() - T::one() / q2) * (T::one() - delta) + df_div * pdf / (q2 * vol_sqrt_t);
    let a = df_div * pdf / vol_sqrt_t;
    let gamma_e = a / x;
    let d2res = -gamma_e - (-a / x + a * d1 / (x * vol_sqrt_t)) / q2;
    let star = ift_lift_1d(
        root,
        residual,
        dres.max_val(T::from_f64(1e-14)),
        d2res.val(),
    );
    let d1s = ((star / strike).ln() + drift_t) / vol_sqrt_t;
    let a2 = star / q2 * (T::one() - df_div * d1s.norm_cdf());
    european(spot, strike, rate, div, vol, expiry, true) + a2 * (spot / star).pow(q2)
}

fn critical_put(_spot: f64, strike: f64, rate: f64, div: f64, vol: f64, expiry: f64) -> f64 {
    if expiry <= 0.0 || vol <= 0.0 {
        return strike;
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

fn baw_put<T: Real>(spot: T, strike: T, rate: T, div: T, vol: T, expiry: T) -> T {
    if expiry.val() <= 0.0 || vol.val() <= 0.0 {
        return (strike - spot).max_val(T::zero());
    }
    let v2 = vol * vol;
    let n = (rate - div) * 2.0 / v2;
    let hk = baw_hk(rate, expiry, v2);
    let q1 = (-(n - T::one()) - ((n - T::one()) * (n - T::one()) + hk * 4.0).sqrt()) / 2.0;
    let root = critical_put(
        spot.val(),
        strike.val(),
        rate.val(),
        div.val(),
        vol.val(),
        expiry.val(),
    );
    if spot.val() <= root {
        return strike - spot;
    }
    let vol_sqrt_t = vol * expiry.sqrt();
    let drift_t = (rate - div + v2 * 0.5) * expiry;
    let df_div = (-div * expiry).exp();
    let residual = |x: T| {
        let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
        strike - x - european(x, strike, rate, div, vol, expiry, false)
            + x / q1 * (T::one() - df_div * (-d1).norm_cdf())
    };
    let x = T::from_f64(root);
    let d1 = ((x / strike).ln() + drift_t) / vol_sqrt_t;
    let d = df_div * (-d1).norm_cdf();
    let pdf = d1.norm_pdf();
    let fx = -(T::one() - T::one() / q1) * (T::one() - d) + df_div * pdf / (q1 * vol_sqrt_t);
    // second derivative of the residual, assembled from the BS gamma and the
    // analytic derivative of the boundary term.
    let a = df_div * pdf / vol_sqrt_t;
    let gamma_e = a / x;
    let fxx = -gamma_e + (-a / x + a * d1 / (x * vol_sqrt_t)) / q1;
    let star = ift_lift_1d(root, residual, fx, fxx.val());
    let ds = ((star / strike).ln() + drift_t) / vol_sqrt_t;
    let acoef = -star / q1 * (T::one() - df_div * (-ds).norm_cdf());
    european(spot, strike, rate, div, vol, expiry, false) + acoef * (spot / star).pow(q1)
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
            critical_call(spot, strike, rate, div, vol, expiry)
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
        if is_call {
            baw_call(spot, strike, rate, div, vol, expiry)
        } else {
            baw_put(spot, strike, rate, div, vol, expiry)
        }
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
fn bs93_call<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> T {
    // Early exercise is unnecessary only when b=r-q >= r (q<=0).  In
    // particular r=0 with q>0 still has an optimal finite exercise boundary.
    if t.val() <= 0.0 || v.val() <= 0.0 || q.val() <= 0.0 {
        return european(s, k, r, q, v, t, true);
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
    let h =
        -(b * t + T::from_f64(2.0) * v * t.sqrt()) * b0 / (binf - b0).max_val(T::from_f64(1e-12));
    let i = b0 + (binf - b0) * (T::one() - h.exp());
    if s.val() >= i.val() {
        s - k
    } else {
        let phi_b = bs_phi(s, t, beta, i, i, [r, b, v]);
        let phi_1_i = bs_phi(s, t, T::one(), i, i, [r, b, v]);
        let phi_1_k = bs_phi(s, t, T::one(), k, i, [r, b, v]);
        let phi_0_i = bs_phi(s, t, T::zero(), i, i, [r, b, v]);
        let phi_0_k = bs_phi(s, t, T::zero(), k, i, [r, b, v]);
        (i - k) * (s / i).pow(beta) * (T::one() - phi_b) + s * phi_1_i - s * phi_1_k - k * phi_0_i
            + k * phi_0_k
    }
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
    if t.val() <= 0.0 || v.val() <= 0.0 || q.val() <= 0.0 {
        return european(s, k, r, q, v, t, true);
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
    let h1 = -(b * t1 + T::from_f64(2.0) * v * t1.sqrt()) * k * k / denom;
    let h2 = -(b * t + T::from_f64(2.0) * v * t.sqrt()) * k * k / denom;
    let i1 = b0 + (binf - b0) * (T::one() - h1.exp());
    let i2 = b0 + (binf - b0) * (T::one() - h2.exp());
    let a1 = (i1 - k) / i1.pow(beta);
    let a2 = (i2 - k) / i2.pow(beta);
    if s.val() >= i2.val() {
        return s - k;
    }
    let phi = |gamma: T, h: T, i: T| bs_phi(s, t1, gamma, h, i, [r, b, v]);
    let sb = s.pow(beta);
    let raw = a2 * sb * (T::one() - phi(beta, i2, i2))
        + s * (phi(T::one(), i2, i2) - phi(T::one(), i1, i2))
        - k * (phi(T::zero(), i2, i2) - phi(T::zero(), i1, i2))
        + a1 * sb * (phi(beta, i1, i2) - bs_psi(s, t, beta, i2, [i2, i1, t1], [r, b, v]))
        + s * (bs_psi(s, t, T::one(), i2, [i2, i1, t1], [r, b, v])
            - bs_psi(s, t, T::one(), k, [i2, i1, t1], [r, b, v]))
        - k * (bs_psi(s, t, T::zero(), i2, [i2, i1, t1], [r, b, v])
            - bs_psi(s, t, T::zero(), k, [i2, i1, t1], [r, b, v]));
    raw.max_val(european(s, k, r, q, v, t, true))
        .max_val((s - k).max_val(T::zero()))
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
        fn ju_call<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> T {
            if t.val() <= 0.0 || v.val() <= 0.0 || q.val() <= 0.0 {
                return european(s, k, r, q, v, t, true);
            }
            let root = critical_call(s.val(), k.val(), r.val(), q.val(), v.val(), t.val());
            if s.val() >= root {
                return s - k;
            }
            let v2 = v * v;
            let n = (r - q) * 2.0 / v2;
            let beta = n;
            let sqrt_t = t.sqrt();
            let vol_sqrt_t = v * sqrt_t;
            let drift_t = (r - q + v2 * 0.5) * t;
            let df_q = (-q * t).exp();
            let df_r = (-r * t).exp();
            let h = T::one() - df_r;
            let alpha_over_h = baw_hk(r, t, v2);
            let disc = ((beta - T::one()) * (beta - T::one()) + alpha_over_h * 4.0).sqrt();
            let q2 = (-(beta - T::one()) + disc) * 0.5;
            let residual = |x: T| {
                let d1 = ((x / k).ln() + drift_t) / vol_sqrt_t;
                x - k
                    - european(x, k, r, q, v, t, true)
                    - x / q2 * (T::one() - df_q * d1.norm_cdf())
            };
            let star0 = root.max(k.val() * (1.0 + 1e-10));
            let star_t = T::from_f64(star0);
            let d1s0 = ((star_t / k).ln() + drift_t) / vol_sqrt_t;
            let dlt = df_q * d1s0.norm_cdf();
            let pdf = d1s0.norm_pdf();
            let f_x =
                (T::one() - T::one() / q2) * (T::one() - dlt) + df_q * pdf / (q2 * vol_sqrt_t);
            let a = df_q * pdf / vol_sqrt_t;
            let gamma_e = a / star_t;
            let f_xx = -gamma_e - (-a / star_t + a * d1s0 / (star_t * vol_sqrt_t)) / q2;
            let star = ift_lift_1d(star0, residual, f_x, f_xx.val());
            let d1s = ((star / k).ln() + drift_t) / vol_sqrt_t;
            let pdf_s = d1s.norm_pdf();
            let euro_star = european(star, k, r, q, v, t, true);
            let h_a = star - k - euro_star;
            let ell = (s / star).ln();
            let d_ve_dt = -q * star * df_q * d1s.norm_cdf()
                + r * k * df_r * (d1s - vol_sqrt_t).norm_cdf()
                + star * df_q * pdf_s * v / (sqrt_t * 2.0);
            let disc0 = df_r;
            let alpha_lambda_prime = -alpha_over_h * alpha_over_h / disc;
            let alpha_ve_h = T::from_f64(2.0) / (v2 * disc0) * d_ve_dt;
            let denom_l = disc;
            let bju = (T::one() - h) * alpha_lambda_prime / (T::from_f64(2.0) * denom_l);
            let cju = -((T::one() - h) / denom_l)
                * (alpha_ve_h / h_a + alpha_over_h + alpha_lambda_prime / denom_l);
            let den = T::one() - bju * ell * ell - cju * ell;
            european(s, k, r, q, v, t, true) + h_a * (s / star).pow(q2) / den
        }
        fn ju_put_direct<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> T {
            if t.val() <= 0.0 || v.val() <= 0.0 || (r.val() <= 0.0 && r.val() <= q.val()) {
                return european(s, k, r, q, v, t, false);
            }
            let v2 = v * v;
            let beta = (r - q) * 2.0 / v2;
            let sqrt_t = t.sqrt();
            let vol_sqrt_t = v * sqrt_t;
            let drift_t = (r - q + v2 * 0.5) * t;
            let df_q = (-q * t).exp();
            let df_r = (-r * t).exp();
            let h = T::one() - df_r;
            let alpha_over_h = baw_hk(r, t, v2);
            let beta_m_one = beta - T::one();
            let disc = (beta_m_one * beta_m_one + alpha_over_h * 4.0).sqrt();
            let lambda = (T::one() - beta - disc) * 0.5;
            let root = critical_put(s.val(), k.val(), r.val(), q.val(), v.val(), t.val());
            if s.val() <= root {
                return (k - s).max_val(european(s, k, r, q, v, t, false));
            }
            let residual = |x: T| {
                let d1 = ((x / k).ln() + drift_t) / vol_sqrt_t;
                let euro = european(x, k, r, q, v, t, false);
                k - x - euro + x / lambda * (T::one() - df_q * (-d1).norm_cdf())
            };
            let x = T::from_f64(root);
            let d1 = ((x / k).ln() + drift_t) / vol_sqrt_t;
            let d = df_q * (-d1).norm_cdf();
            let pdf = d1.norm_pdf();
            let fx = -(T::one() - T::one() / lambda) * (T::one() - d)
                + df_q * pdf / (lambda * vol_sqrt_t);
            let a = df_q * pdf / vol_sqrt_t;
            let gamma_e = a / x;
            let fxx = -gamma_e + (-a / x + a * d1 / (x * vol_sqrt_t)) / lambda;
            let star = ift_lift_1d(root, residual, fx, fxx.val());
            let d1s = ((star / k).ln() + drift_t) / vol_sqrt_t;
            let pdf_s = d1s.norm_pdf();
            let euro_star = european(star, k, r, q, v, t, false);
            let h_a = k - star - euro_star;
            let theta = q * star * df_q * (-d1s).norm_cdf()
                - r * k * df_r * (-d1s + vol_sqrt_t).norm_cdf()
                + star * df_q * pdf_s * v / (sqrt_t * 2.0);
            let disc0 = df_r;
            let alpha_lambda_prime = alpha_over_h * alpha_over_h / disc;
            let alpha_ve_h = T::from_f64(2.0) / (v2 * disc0) * theta;
            let denom = -disc;
            let bju = (T::one() - h) * alpha_lambda_prime / (denom * 2.0);
            let cju = -((T::one() - h) / denom)
                * (alpha_ve_h / h_a + alpha_over_h + alpha_lambda_prime / denom);
            let ell = (s / star).ln();
            let chi = bju * ell * ell + cju * ell;
            european(s, k, r, q, v, t, false) + h_a * (s / star).pow(lambda) / (T::one() - chi)
        }
        if is_call {
            ju_call(spot, strike, rate, div, vol, expiry)
        } else {
            // Direct negative-root Ju construction.  In particular this keeps
            // h=1-exp(-rT) tied to the domestic rate instead of changing it
            // through call duality when the stock has zero dividends.
            ju_put_direct(spot, strike, rate, div, vol, expiry)
        }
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
