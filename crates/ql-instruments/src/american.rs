//! Closed-form approximations for early-exercise American options.

use ql_ad::{Dual2, Jet2Term, Real, ScaledJetCoeff, ift_lift_1d};
use ql_math::{brent_solve, scaled_math::log_ratio};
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

/// Exact zero-volatility American value for constant continuously compounded
/// rates. Ties prefer maturity, then immediate exercise, then an interior date.
pub fn deterministic_american_price<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    dividend: T,
    expiry: T,
    is_call: bool,
) -> T {
    let (s, k, r, q) = if is_call {
        (spot, strike, rate, dividend)
    } else {
        (strike, spot, dividend, rate)
    };
    let intrinsic = (s - k).max_val(T::zero());
    if expiry.val() <= 0. {
        return intrinsic;
    }
    let exercise = |t: T| {
        let carry = (r - q) * t;
        // Preserve the carry when the two prepaid legs round to the same value.
        let gain = if carry.val().abs() < 0.5 {
            ((s - k) + s * carry.exp_m1()) * (-r * t).exp()
        } else {
            s * (-q * t).exp() - k * (-r * t).exp()
        };
        gain.max_val(T::zero())
    };
    let mut best = exercise(expiry).max_val(intrinsic);
    // At a stationary point, g''(t) = q (q-r) S exp(-qt).
    if s.val() > 0.
        && k.val() > 0.
        && ((r.val() > q.val() && q.val() > 0.) || (r.val() < q.val() && q.val() < 0.))
    {
        let log_ratio = |x: T, y: T| {
            if (x.val() - y.val()).abs() < y.val().abs() * 0.5 {
                ((x - y) / y).ln_1p()
            } else {
                x.abs().ln() - y.abs().ln()
            }
        };
        let t = (log_ratio(r, q) + log_ratio(k, s)) / (r - q);
        if t.val() > 0. && t.val() < expiry.val() {
            best = best.max_val(exercise(t));
        }
    }
    best
}

// Multiply BAW (13) by sigma². Work with the reciprocal root so a
// large exponent does not erase the distance between exercise and strike.
struct Quadratic<T: Real> {
    r: T,
    q: T,
    v: T,
    t: T,
    sd: T,
    carry: T,
    df_r: T,
    df_q: T,
    sign: f64,
    m: T,
    disc: T,
    inv_root: T,
}
impl<T: Real> Quadratic<T> {
    fn new(r: T, q: T, v: T, t: T, call: bool) -> Self {
        let s = if call { 1. } else { -1. };
        let m = T::from_f64(2.) / (t * ql_math::ou_moments::decay_ratio(r * t));
        let a = (r - q) * 2. - v * v;
        let disc = ql_math::scaled_math::hypot(a, v * m.sqrt() * 2.);
        let inv = if a.val() * s >= 0. {
            (a + disc * s) * 0.5 / m
        } else {
            v * 2. / (disc * s - a) * v
        };
        Self {
            r,
            q,
            v,
            t,
            sd: v * t.sqrt(),
            carry: (r - q) * t,
            df_r: (-r * t).exp(),
            df_q: (-q * t).exp(),
            sign: s,
            m,
            disc,
            inv_root: inv,
        }
    }

    // 1 - 1/q₂ can be small at long tenors with low dividend yield.
    fn root_complement(&self) -> T {
        if self.inv_root.val() <= 0.5 {
            return T::one() - self.inv_root;
        }
        let residual = self.m * self.df_r + self.q * 2.;
        residual * 2. / (residual * 2. + self.disc + (self.r - self.q) * 2. + self.v * self.v)
    }

    fn d1(&self, u: T) -> T {
        (u.ln_1p() * self.sign + self.carry) / self.sd + self.sd * 0.5
    }
    fn growth(&self, d1: T) -> T {
        -(-self.q * self.t).exp_m1() + self.df_q * (d1 * (-self.sign)).norm_cdf()
    }
    // u = |S*−K| / min(S*,K). In these units the intrinsic value is
    // exactly u, even for an exercise boundary less than one ulp from K.
    fn residual(&self, u: T) -> T {
        let call = self.sign > 0.;
        let (spot, strike) = if call {
            (u + 1., T::one())
        } else {
            (T::one(), u + 1.)
        };
        let d1 = self.d1(u);
        let g = self.growth(d1);
        // Combine the cash and share legs directly when the total
        // width is well resolved. Near a deterministic boundary use
        // a separately centered forward gap and the out-of-money leg.
        if self.sd.val() >= 0.01 || u.val() > 0.25 {
            let h =
                -(-self.r * self.t).exp_m1() + self.df_r * ((self.sd - d1) * self.sign).norm_cdf();
            return (self.root_complement() * spot * g - strike * h) * self.sign;
        }
        let f = spot * self.carry.exp();
        let gap = if self.carry.val().abs() < 0.5 {
            spot.mul_add(self.carry.exp_m1(), u * self.sign)
        } else {
            f - strike
        };
        let otm = gap.val() * self.sign < 0.;
        let value = ql_vol::black76_price_with_difference(
            f,
            strike,
            gap,
            self.v,
            self.t,
            self.df_r,
            call == otm,
        );
        let edge = if otm {
            u
        } else {
            // Use put-call parity when both intrinsic and European values are large.
            let roll = if call { self.q } else { self.r };
            let diff = if self.carry.val().abs() <= 0.5 {
                self.df_q * (-self.carry).exp_m1()
            } else {
                self.df_r - self.df_q
            };
            diff * self.sign - u * (-roll * self.t).exp_m1()
        };
        edge - value - self.inv_root * spot * self.sign * g
    }
    // Differentiate the boundary residual in u. For the put the
    // normalized strike is 1 + u. For the call the spot is 1 + u.
    fn lift(&self, gap: f64) -> T {
        let u = T::from_f64(gap);
        let d1 = self.d1(u);
        let (rate, df, z, ratio) = if self.sign > 0. {
            (self.q, self.df_q, d1, self.root_complement())
        } else {
            (self.r, self.df_r, self.sd - d1, T::one())
        };
        let a = df * z.norm_pdf() / self.sd;
        let b = -(-rate * self.t).exp_m1() + df * (-z).norm_cdf();
        let first = ratio * b + a * self.inv_root * self.sign;
        if T::derivative_order() > 2 {
            return ql_ad::try_ift_lift_1d_iterated(gap, first.val(), |x| self.residual(x))
                .unwrap_or(u);
        }
        let second = -a.val() / (1. + gap)
            * (ratio.val() + z.val() * (self.inv_root.val() * self.sign / self.sd.val()));
        ift_lift_1d(gap, |x| self.residual(x), first, second)
    }
    fn premium<const JU: bool>(&self, log: T, strike: T, gap: f64, shift: f64) -> T {
        let u = self.lift(gap);
        let d1 = self.d1(u);
        let ell = log - u.ln_1p() * self.sign;
        let a = self.boundary_premium(u, d1);
        let power = ell / self.inv_root + shift;
        let value = if power.val() < -700. {
            (strike.ln() + a.ln() + power).exp()
        } else {
            strike * a * power.exp()
        };
        if JU {
            value / self.ju_denom(u, d1, a, ell)
        } else {
            value
        }
    }
    fn boundary_premium(&self, u: T, d1: T) -> T {
        let a = self.inv_root * self.sign * self.growth(d1);
        if self.sign > 0. {
            a * (u + 1.)
        } else {
            a / (u + 1.)
        }
    }
    // Regroup the Ju-Zhong correction in log(S/S*) / (sigma² * discriminant).
    // Only the dimensionless ratio of European theta to premium is needed.
    fn ju_denom(&self, u: T, d1: T, premium: T, ell: T) -> T {
        let ratio = if self.sign > 0. {
            u + 1.
        } else {
            T::one() / (u + 1.)
        };
        let eu = if self.sign > 0. {
            u - premium
        } else {
            u * ratio - premium
        };
        let theta =
            (self.r - self.q) * self.sign * self.df_r * ((d1 - self.sd) * self.sign).norm_cdf()
                - self.q * eu
                + ratio * self.df_q * d1.norm_pdf() * self.v / (self.t.sqrt() * 2.);
        let ell_d = ell / self.disc;
        let a = self.m * ell_d;
        let c = self.v * self.m.sqrt() / self.disc;
        T::one()
            + self.df_r * a * (a * 0.5 + (T::one() - c * c) * self.sign)
            + ell_d * (theta / premium) * (2. * self.sign)
    }
}

impl Quadratic<f64> {
    fn gap(&self) -> f64 {
        let mut hi = 1_f64;
        while hi.is_finite() && self.residual(hi) < 0. {
            hi *= 2.;
        }
        brent_solve(|x| self.residual(x), 0., hi, f64::MIN_POSITIVE, 200).unwrap_or(f64::NAN)
    }
}

// A tiny K / q can overflow derivatives of the power before the
// premium coefficient cancels them. Differentiate in units of log
// moneyness, cash and volatility first, then rescale each derivative.
#[cold]
fn scaled_premium<T: Real, const JU: bool>(
    params: [T; 6],
    state: &Quadratic<f64>,
    gap: f64,
    log: f64,
) -> T {
    let [s, k, r, q, v, t] = params.map(Real::val);
    let rel = state.inv_root.abs().min(1.);
    let rate = (v / t.sqrt()).max((r - q).abs()).min(1.);
    let scale = [rel, rel, rate, rate, v, t];
    let levels = [1., 1., r, q, v, t];
    let [ds, dk, rd, div, sig, time]: [Dual2<6>; 6] =
        core::array::from_fn(|i| Dual2::variable(0., i) * scale[i] + levels[i]);
    let model = Quadratic::new(rd, div, sig, time, state.sign > 0.);
    // Removing the passive exponent keeps the unit premium representable
    // even when a far-tail value would round away before cash scaling.
    let shift = (state.sign * gap.ln_1p() - log) / state.inv_root;
    let p = model.premium::<JU>(log_ratio(ds, dk) + log, dk, gap, shift);
    let mut units = scale.map(ScaledJetCoeff::from_f64);
    units[0] = units[0] * s;
    units[1] = units[1] * k;
    let cash = ql_math::scaled_math::scaled_exp(ScaledJetCoeff::from_f64(-shift)) * k;
    let jet = Jet2Term {
        grad: core::array::from_fn(|i| cash * p.d1[i] / units[i]),
        hess: core::array::from_fn(|i| {
            core::array::from_fn(|j| cash * p.d2[i][j] / units[i] / units[j])
        }),
    };
    T::lift_jet2(&params, (cash * p.val).to_f64(), &jet)
}

// Positive variance gives continuation at the strike. If rounding would
// select immediate exercise there, return the adjacent exercise spot.
fn trigger(k: f64, gap: f64, call: bool) -> f64 {
    let spot = if call {
        k.mul_add(gap, k)
    } else if gap < 0.25 {
        k.mul_add(-gap / (1. + gap), k)
    } else {
        k / (1. + gap)
    };
    if spot != k {
        spot
    } else if call {
        k.next_up()
    } else {
        k.next_down()
    }
}

#[inline]
pub(crate) fn is_european_only(rate: f64, div: f64, is_call: bool) -> bool {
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
            return trigger(
                strike,
                Quadratic::new(div, rate, vol, expiry, false).gap(),
                true,
            );
        }
        return critical_double_neg_call(strike, rate, div, vol, expiry);
    }
    if div <= 0.0 {
        return strike;
    }
    trigger(
        strike,
        Quadratic::new(rate, div, vol, expiry, true).gap(),
        true,
    )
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
            (strike * (strike / c_star)).clamp(0.0, strike)
        } else {
            0.0
        };
    }
    trigger(
        strike,
        Quadratic::new(rate, div, vol, expiry, false).gap(),
        false,
    )
}

fn baw_price<T: Real, const JU: bool>(
    spot: T,
    strike: T,
    rate: T,
    div: T,
    vol: T,
    expiry: T,
    is_call: bool,
) -> T {
    let sign = if is_call { 1.0 } else { -1.0 };
    if expiry.val() <= 0.0 || vol.val() <= 0.0 {
        let intrinsic = ((spot - strike) * sign).max_val(T::zero());
        let price = deterministic_american_price(spot, strike, rate, div, expiry, is_call);
        return if JU { price } else { intrinsic.max_val(price) };
    }
    if is_european_only(rate.val(), div.val(), is_call) {
        return european(spot, strike, rate, div, vol, expiry, is_call);
    }
    if is_double_nonpositive_active(rate.val(), div.val(), is_call) {
        return bbsr_price(spot, strike, rate, div, vol, expiry, is_call);
    }
    if is_call && rate.val() < 0.0 && div.val() > 0.0 {
        return baw_price::<_, JU>(strike, spot, div, rate, vol, expiry, false);
    }
    quadratic_price::<_, JU>(spot, strike, rate, div, vol, expiry, is_call).0
}

// Shared exercise and continuation rules. Ju corrects only the premium.
fn quadratic_price<T: Real, const JU: bool>(
    spot: T,
    strike: T,
    rate: T,
    div: T,
    vol: T,
    expiry: T,
    is_call: bool,
) -> (T, f64, f64) {
    let state = Quadratic::new(rate.val(), div.val(), vol.val(), expiry.val(), is_call);
    let u = state.gap();
    let root = trigger(strike.val(), u, is_call);
    let intrinsic = (spot - strike) * state.sign;
    let exponent = state.inv_root.recip();
    if (spot.val() - root) * state.sign >= 0. {
        if JU && !is_call {
            let price = european(spot, strike, rate, div, vol, expiry, false);
            if price.val() > intrinsic.val() || !price.all_lanes_finite() {
                return (price, root, exponent);
            }
        }
        return (intrinsic, root, exponent);
    }
    let european = european(spot, strike, rate, div, vol, expiry, is_call);
    let log = log_ratio(spot.val(), strike.val());
    if state.inv_root.abs() < f64::MIN_POSITIVE && state.sign * (rate.val() - div.val()) < 0. {
        // With adverse carry at the strike all Gaussian tails vanish.
        // The inverse exponent can underflow even if K / q is finite.
        let price = if spot.val() == strike.val() {
            let carry = (rate - div).abs() * 2.;
            let scaled = (strike * vol) * (vol / carry);
            let jet = Jet2Term {
                grad: [ScaledJetCoeff::from_f64(state.sign)],
                hess: [[ScaledJetCoeff::from_f64(carry.val())
                    / vol.val()
                    / vol.val()
                    / strike.val()]],
            };
            (scaled + T::lift_jet2(&[spot - strike], 0., &jet)) / std::f64::consts::E
        } else {
            european
        };
        return (price, root, exponent);
    }
    let power = (log - state.sign * u.ln_1p()) / state.inv_root;
    // Beyond four full binary64 log ranges the price and its first
    // two derivatives all vanish, including the extreme cash scalings.
    if power < -3000. {
        return (european, root, exponent);
    }
    let params = [spot, strike, rate, div, vol, expiry];
    let scaled = !(1e-70..=1e70).contains(&spot.val())
        || !(1e-70..=1e70).contains(&strike.val())
        || state.inv_root.abs() < 1e-70
        || power < -500.;
    let premium = if scaled
        && !T::has_nested_derivatives()
        && params.iter().any(Real::has_nonzero_derivative_lanes)
    {
        scaled_premium::<_, JU>(params, &state, u, log)
    } else {
        Quadratic::new(rate, div, vol, expiry, is_call).premium::<JU>(
            log_ratio(spot, strike),
            strike,
            u,
            0.,
        )
    };
    let mut price = european + premium;
    if JU && price.all_lanes_finite() {
        if price.val() < european.val() {
            price = european;
        }
        if price.val() < intrinsic.val() {
            price = intrinsic;
        }
    }
    (price, root, exponent)
}

pub(crate) fn baw_active<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div: T,
    vol: T,
    expiry: T,
    is_call: bool,
) -> (T, f64, f64) {
    quadratic_price::<_, false>(spot, strike, rate, div, vol, expiry, is_call)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BaroneAdesiWhaleyEngine;
impl BaroneAdesiWhaleyEngine {
    /// Signed BAW root for annualized volatility, continuously compounded
    /// annual rates and expiry in years. Zero denotes a deterministic option.
    #[doc(hidden)]
    pub fn quadratic_exponent<T: Real>(rate: T, div: T, vol: T, expiry: T, is_call: bool) -> T {
        if expiry.val() <= 0. || vol.val() <= 0. {
            T::zero()
        } else {
            T::one() / Quadratic::new(rate, div, vol, expiry, is_call).inv_root
        }
    }
    /// For an active boundary rounded onto the strike, report the first
    /// representable spot on the exercise side (zero or infinity at the
    /// limits of the currency range).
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
        baw_price::<_, false>(spot, strike, rate, div, vol, expiry, is_call)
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
// Boundaries in units of strike. Write beta = 1 + d and solve
// v² d²/2 + (r-q+v²/2)d - q = 0 for the positive root.
fn bs_limits<T: Real>(r: T, q: T, v: T) -> (T, T, T) {
    let v2 = v * v;
    let a = r - q + v2 * 0.5;
    let root = (a * a + q * v2 * 2.).sqrt();
    let d = if a.val() > 0. {
        q * 2. / (a + root)
    } else {
        (root - a) / v2
    };
    let beta = T::one() + d;
    if r.val() > q.val() {
        (beta, r / q, v2 * beta * 0.5 / q)
    } else {
        (beta, T::one(), T::one() / d)
    }
}

pub(crate) fn bs93_active<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> (T, T, T) {
    let (beta, base, span) = bs_limits(r, q, v);
    let h = -bs_time_growth(r - q, v, t) * base / span;
    let i = k * (base - span * h.exp_m1());
    (bs93_at_barrier(s, k, r, q, v, t, beta, i), beta, i)
}

fn bs93_call<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> T {
    if t.val() <= 0. || v.val() <= 0. {
        return deterministic_american_price(s, k, r, q, t, true);
    }
    // Immediate call exercise is suboptimal on all S > K iff q <= 0 and q <= r.
    if is_european_only(r.val(), q.val(), true) {
        return european(s, k, r, q, v, t, true);
    }
    if is_double_nonpositive_active(r.val(), q.val(), true) {
        return bbsr_price(s, k, r, q, v, t, true);
    }
    bs93_active(s, k, r, q, v, t).0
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
    let ln_i2_sq_s_i1 = (i2 / s).ln() + (i2 / i1).ln();
    let drift_t1 = drift * t1;
    let drift_t = drift * t;
    let e1 = -(ln_s_i1 + drift_t1) / st1;
    let e2 = -(ln_i2_sq_s_i1 + drift_t1) / st1;
    let e3 = -(ln_s_i1 - drift_t1) / st1;
    let e4 = -(ln_i2_sq_s_i1 - drift_t1) / st1;
    let f1 = -((s / h).ln() + drift_t) / st;
    let f2 = -((i2 / s).ln() + (i2 / h).ln() + drift_t) / st;
    let f3 = -((i1 / s).ln() + (i1 / h).ln() + drift_t) / st;
    let f4 = -((s / h).ln() + (i1 / i2).ln() * 2. + drift_t) / st;
    let p11 = ql_math::bivariate_normal_cdf(e1, f1, rho);
    let p12 = ql_math::bivariate_normal_cdf(e2, f2, rho);
    let p13 = ql_math::bivariate_normal_cdf(e3, f3, -rho);
    let p14 = ql_math::bivariate_normal_cdf(e4, f4, -rho);
    (lambda * t).exp()
        * (p11 - (i2 / s).pow(kappa) * p12 - (i1 / s).pow(kappa) * p13 + (i1 / i2).pow(kappa) * p14)
}
fn bs2002_call<T: Real>(s: T, k: T, r: T, q: T, v: T, t: T) -> T {
    if t.val() <= 0. || v.val() <= 0. {
        return deterministic_american_price(s, k, r, q, t, true);
    }
    if is_european_only(r.val(), q.val(), true) {
        return european(s, k, r, q, v, t, true);
    }
    if is_double_nonpositive_active(r.val(), q.val(), true) {
        return bbsr_price(s, k, r, q, v, t, true);
    }
    let t1 = (T::from_f64(5.0).sqrt() - T::one()) * t * 0.5;
    let b = r - q;
    let (beta, base, span) = bs_limits(r, q, v);
    let trigger = |tau| k * (base - span * (-bs_time_growth(b, v, tau) / base / span).exp_m1());
    let i1 = trigger(t1);
    let i2 = trigger(t);
    if i2.val() <= i1.val() {
        return bs93_at_barrier(s, k, r, q, v, t, beta, i2);
    }
    let euro = european(s, k, r, q, v, t, true);
    let intr = (s - k).max_val(T::zero());
    if s.val() >= i2.val() {
        return (s - k).max_val(euro).max_val(intr);
    }
    let a1 = (i1 - k) * (s / i1).pow(beta);
    let a2 = (i2 - k) * (s / i2).pow(beta);
    let phi = |gamma: T, h: T, i: T| bs_phi(s, t1, gamma, h, i, [r, b, v]);
    let raw = a2 * (T::one() - phi(beta, i2, i2))
        + s * (phi(T::one(), i2, i2) - phi(T::one(), i1, i2))
        - k * (phi(T::zero(), i2, i2) - phi(T::zero(), i1, i2))
        + a1 * (phi(beta, i1, i2) - bs_psi(s, t, beta, i1, [i2, i1, t1], [r, b, v]))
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
        baw_price::<_, true>(spot, strike, rate, div, vol, expiry, is_call)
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
        // Ju is homogeneous in cash. Differentiate in strike units so
        // cash gammas stay representable, then restore the caller's units
        // in wide coefficients before contracting the input seeds.
        let unit = strike.val();
        let units = [unit, unit, unit, 1., 1., 1.];
        let levels: [f64; 6] = core::array::from_fn(|i| inputs[i].val() / units[i]);
        let [target, s, k, r, q, t] = levels;
        let root = brent_solve(
            |v| JuQuadraticEngine::price(s, k, r, q, v, t, is_call) - target,
            1e-8,
            5.0,
            1e-12,
            200,
        )
        .map_err(|e| e.to_string())?;
        // Differentiate the actual approximation in all six financial coordinates
        // and volatility. The mixed root slopes are part of the second-order IFT.
        let p: [Dual2<7>; 6] = core::array::from_fn(|i| Dual2::variable(levels[i], i));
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
        if !residual.all_lanes_finite() || fx == 0.0 || residual.val.abs() > 1e-9 * target.max(1.0)
        {
            return Err("unidentifiable American implied volatility".into());
        }
        let grad: [f64; 6] = core::array::from_fn(|i| -residual.d1[i] / fx);
        let term = Jet2Term {
            grad: core::array::from_fn(|i| ScaledJetCoeff::from_f64(grad[i]) / units[i]),
            hess: core::array::from_fn(|i| {
                core::array::from_fn(|j| {
                    ScaledJetCoeff::from_f64(
                        -(residual.d2[i][j]
                            + residual.d2[6][i] * grad[j]
                            + residual.d2[6][j] * grad[i]
                            + residual.d2[6][6] * grad[i] * grad[j])
                            / fx,
                    ) / units[i]
                        / units[j]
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
