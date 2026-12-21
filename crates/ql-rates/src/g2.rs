use crate::quadrature::gauss_legendre;
use crate::swaption::{BermudanSwaption, EuropeanSwaption, SwaptionSettlement};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
pub(crate) use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
use ql_math::ou_moments::{exponential_b, integrated_b_product};

#[inline]
fn g2_quotient_primal(a: f64, b: f64) -> f64 {
    if b.is_normal() && (1.0 / b).is_normal() {
        let p = a * (1.0 / b);
        if a == 0.0 || p.is_normal() {
            return p;
        }
    }
    a / b
}

// Match reciprocal/multiply primals without forming reciprocal derivative lanes.
#[inline]
fn quotient<T: Real>(numerator: T, denominator: T) -> T {
    let target = g2_quotient_primal(numerator.val(), denominator.val());
    with_primal(numerator / denominator, target)
}

fn with_primal<T: Real>(q: T, target: f64) -> T {
    if q.val().to_bits() == target.to_bits() || !target.is_finite() || !q.val().is_finite() {
        q
    } else {
        q + (target - q.val())
    }
}

const Z_GH9: [f64; 9] = [
    -4.512745863399783,
    -3.20542900285647,
    -2.07684797867783,
    -1.0232556637891326,
    0.0,
    1.0232556637891326,
    2.07684797867783,
    3.20542900285647,
    4.512745863399783,
];
const W_GH9: [f64; 9] = [
    2.2345844007746583e-05,
    0.002789141321231769,
    0.04991640676521787,
    0.24409750289493945,
    0.40634920634920635,
    0.24409750289493945,
    0.04991640676521787,
    0.002789141321231769,
    2.2345844007746583e-05,
];

#[derive(Clone, Debug, PartialEq)]
pub struct BrigoMercurioG2TwistSwaptionSpec<T: Real = f64> {
    pub a: T,
    pub sigma: T,
    pub b: T,
    pub eta: T,
    pub rho: T,
    pub flat_zero_rate: T,
    pub option_expiry: T,
    pub swap_payment_times: Vec<T>,
    pub fixed_strike: T,
    pub notional: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoMercurioG2TwistSwaptionReport<T: Real = f64> {
    pub payer_swaption_pv: T,
    pub receiver_swaption_pv: T,
    pub underlying_swap_pv: T,
    pub payer_receiver_parity_error: T,
    pub sigma_x_expiry: T,
    pub sigma_y_expiry: T,
    pub terminal_factor_correlation: T,
    pub corr_xy_expiry: T,
    pub zero_rate_2y_10y_correlation: T,
    pub yield_twist_correlation: T,
    pub critical_y_star_at_mean: T,
}

pub fn price_brigo_mercurio_g2_twist_and_swaption<T: Real>(
    s: &BrigoMercurioG2TwistSwaptionSpec<T>,
) -> BrigoMercurioG2TwistSwaptionReport<T> {
    try_price_brigo_mercurio_g2_twist_and_swaption(s)
        .expect("valid G2 swaption inputs and converged critical root")
}

/// Checked G2 swaption with an analytical bracket for each critical factor.
pub fn try_price_brigo_mercurio_g2_twist_and_swaption<T: Real>(
    s: &BrigoMercurioG2TwistSwaptionSpec<T>,
) -> Result<BrigoMercurioG2TwistSwaptionReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            s.a,
            s.sigma,
            s.b,
            s.eta,
            s.rho,
            s.flat_zero_rate,
            s.option_expiry,
            s.fixed_strike,
            s.notional,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || s.a.val() < 0.0
            || s.b.val() < 0.0
            || s.option_expiry.val() < 0.0
            || s.swap_payment_times.is_empty()
            || s.swap_payment_times
                .iter()
                .any(|t| !t.all_lanes_finite() || t.val() < s.option_expiry.val())
            || s.swap_payment_times
                .windows(2)
                .any(|w| w[1].val() <= w[0].val())
        {
            return Err("invalid G2 swaption inputs");
        }
        let a = s.a;
        let b = s.b;
        let sig = s.sigma.abs().max_val(T::from_f64(1e-8));
        let eta = s.eta.abs().max_val(T::from_f64(1e-8));
        let rho = s
            .rho
            .max_val(T::from_f64(-0.999))
            .min_val(T::from_f64(0.999));
        let t0 = s.option_expiry.max_val(T::from_f64(1e-6));
        let b_fn = |k: T, dt: T| G2PlusPlus::<T>::phi1(k * dt) * dt;
        let v_fn = |u: T| {
            let product =
                |x: T, y: T| G2PlusPlus::<T>::integrated_b_product(x * u, y * u, 1.0) * u * u * u;
            sig * sig * product(a, a)
                + eta * eta * product(b, b)
                + rho * sig * eta * product(a, b) * 2.0
        };
        let sx = (sig * sig * b_fn(a * 2.0, t0))
            .max_val(T::from_f64(1e-16))
            .sqrt();
        let sy = (eta * eta * b_fn(b * 2.0, t0))
            .max_val(T::from_f64(1e-16))
            .sqrt();
        let cxy = rho * sig * eta * b_fn(a + b, t0);
        let rxy = quotient(cxy, (sx * sy).max_val(T::from_f64(1e-16)))
            .max_val(T::from_f64(-0.999))
            .min_val(T::from_f64(0.999));
        let s1mr2 = (T::one() - rxy * rxy).max_val(T::from_f64(1e-12)).sqrt();
        let ba = b_fn(a, t0);
        let bb = b_fn(b, t0);
        let difference = |x: T, y: T| G2PlusPlus::<T>::b_difference(x * t0, y * t0, 1.0) * t0 * t0;
        let mux = -(sig * sig * ba * ba * 0.5 + rho * sig * eta * difference(a, b));
        let muy = -(eta * eta * bb * bb * 0.5 + rho * sig * eta * difference(b, a));
        let p0_t0 = (-s.flat_zero_rate * t0).exp();
        let n = s.swap_payment_times.len();
        let mut c_vec = Vec::with_capacity(n);
        let mut a_vec = Vec::with_capacity(n);
        let mut ba_vec = Vec::with_capacity(n);
        let mut bb_vec = Vec::with_capacity(n);
        let mut swap_pv = p0_t0;
        let mut prev_t = t0;
        let v_t0 = v_fn(t0);
        for (i, &ti) in s.swap_payment_times.iter().enumerate() {
            let dt = (ti - prev_t).max_val(T::from_f64(1e-6));
            prev_t = ti;
            let tau = (ti - t0).max_val(T::from_f64(1e-6));
            let p0_ti = (-s.flat_zero_rate * ti).exp();
            let ci = if i + 1 == n {
                T::one() + s.fixed_strike * dt
            } else {
                s.fixed_strike * dt
            };
            swap_pv -= ci * p0_ti;
            let ai =
                quotient(p0_ti, p0_t0) * (T::from_f64(0.5) * (v_fn(tau) - v_fn(ti) + v_t0)).exp();
            c_vec.push(ci);
            a_vec.push(ai);
            ba_vec.push(b_fn(a, tau));
            bb_vec.push(b_fn(b, tau));
        }
        if bb_vec
            .iter()
            .any(|b| !b.all_lanes_finite() || b.val() <= 0.0)
        {
            return Err("invalid G2 bond loadings");
        }
        let b_min = bb_vec.iter().map(|b| b.val()).fold(f64::INFINITY, f64::min);
        let solve_y_star = |xq: T| -> Result<(T, Vec<T>), &'static str> {
            let ca_ba_x: Vec<T> = (0..n)
                .map(|i| c_vec[i] * a_vec[i] * (-ba_vec[i] * xq).exp())
                .collect();
            if ca_ba_x
                .iter()
                .any(|c| !c.all_lanes_finite() || c.val() < 0.0)
            {
                return Err("negative or non-finite G2 cashflows");
            }
            let s0: f64 = ca_ba_x.iter().map(|c| c.val()).sum();
            if !s0.is_finite() || s0 <= 0.0 {
                return Err("invalid G2 critical-root scale");
            }
            let (lower, upper) = if s0 >= 1.0 {
                (0.0, s0.ln() / b_min + 1.0)
            } else {
                // A single cashflow reaches one at ln(c_i)/b_i. The largest
                // such root is a lower bound for the full positive sum.
                let lower = ca_ba_x
                    .iter()
                    .zip(&bb_vec)
                    .filter(|(c, _)| c.val() > 0.0)
                    .map(|(c, b)| c.val().ln() / b.val())
                    .fold(f64::NEG_INFINITY, f64::max);
                (lower - 1.0, 0.0)
            };
            let f_scalar = |yv: f64| {
                if yv == 0.0 {
                    return s0 - 1.0;
                }
                ca_ba_x
                    .iter()
                    .zip(&bb_vec)
                    .filter(|(c, _)| c.val() > 0.0)
                    .map(|(c, b)| (c.val().ln() - b.val() * yv).exp())
                    .sum::<f64>()
                    - 1.0
            };
            let root = brent_solve(f_scalar, lower, upper, 1e-12, 128)
                .map_err(|_| "G2 critical root did not converge")?;
            let residual_and_slope = |y: T| {
                let mut residual = -T::one();
                let mut slope = T::zero();
                for i in 0..n {
                    let term = ca_ba_x[i] * (-bb_vec[i] * y).exp();
                    residual += term;
                    slope -= bb_vec[i] * term;
                }
                (residual, slope)
            };
            let mut y = T::from_f64(root);
            for _ in 0..3 {
                let (residual, slope) = residual_and_slope(y);
                if !residual.all_lanes_finite() || !slope.all_lanes_finite() || slope.val() >= 0.0 {
                    return Err("invalid G2 critical-root slope");
                }
                y -= quotient(residual, slope);
            }
            let (residual, _) = residual_and_slope(y);
            if !y.all_lanes_finite() || !residual.all_lanes_finite() || residual.val().abs() > 1e-11
            {
                return Err("G2 critical-root residual exceeds tolerance");
            }
            Ok((y, ca_ba_x))
        };
        let (y_star_mean, _) = solve_y_star(mux)?;
        let sy_s1mr2 = sy * s1mr2;
        let h2_shift: Vec<T> = bb_vec.iter().map(|&bb| bb * sy_s1mr2).collect();
        let kappa_base: Vec<T> = bb_vec
            .iter()
            .map(|&bb| muy - T::from_f64(0.5) * (T::one() - rxy * rxy) * sy * sy * bb)
            .collect();
        let mut payer = T::zero();
        let mut receiver = T::zero();
        for q in 0..9 {
            let xq = mux + sx * T::from_f64(Z_GH9[q]);
            let (yq, ca_ba_x) = solve_y_star(xq)?;
            let h1 = quotient(yq - muy, sy_s1mr2) - quotient(rxy * T::from_f64(Z_GH9[q]), s1mr2);
            let mut sum_pay = (-h1).norm_cdf();
            let mut sum_rec = -h1.norm_cdf();
            for i in 0..n {
                let h2 = h1 + h2_shift[i];
                let kappa_i = -bb_vec[i] * (kappa_base[i] + rxy * sy * T::from_f64(Z_GH9[q]));
                let coef = ca_ba_x[i] * kappa_i.exp();
                sum_pay -= coef * (-h2).norm_cdf();
                sum_rec += coef * h2.norm_cdf();
            }
            payer += T::from_f64(W_GH9[q]) * sum_pay;
            receiver += T::from_f64(W_GH9[q]) * sum_rec;
        }
        payer *= s.notional * p0_t0;
        receiver *= s.notional * p0_t0;
        let underlying = s.notional * swap_pv;
        let t_first = s.swap_payment_times[0];
        let t_first_safe = t_first.max_val(T::from_f64(1e-6));
        let t_last = s.swap_payment_times[n - 1];
        let t_last_safe = t_last.max_val(T::from_f64(1e-6));
        let ts = quotient(b_fn(a, t_first), t_first_safe);
        let tl = quotient(b_fn(a, t_last), t_last_safe);
        let us = quotient(b_fn(b, t_first), t_first_safe);
        let ul = quotient(b_fn(b, t_last), t_last_safe);
        let (xs, xl, ys, yl) = (ts * sx, tl * sx, us * sy, ul * sy);
        let vs = xs * xs + ys * ys + T::from_f64(2.0) * ts * us * cxy;
        let vl = xl * xl + yl * yl + T::from_f64(2.0) * tl * ul * cxy;
        let cv = xs * xl + ys * yl + (ts * ul + tl * us) * cxy;
        let ycorr = if cv.val() > 0.0
            && (vs.val().max(0.0).sqrt() * vl.val().max(0.0).sqrt()) > 1e-12
            && (sx * sy).val() > 1e-16
            && rxy.val().abs() < 0.999
        {
            // Cancellation-free Lagrange identity: vs * vl - cv^2 = (1 - rxy^2) * (xs*yl - xl*ys)^2.
            let u = quotient(s1mr2 * (xs * yl - xl * ys), cv);
            quotient(T::one(), (T::one() + u * u).sqrt())
        } else {
            quotient(cv, (vs.sqrt() * vl.sqrt()).max_val(T::from_f64(1e-12)))
        };
        let parity_error = (payer - receiver - underlying).abs();
        if [
            payer,
            receiver,
            underlying,
            sx,
            sy,
            rxy,
            ycorr,
            parity_error,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite G2 swaption valuation");
        }
        Ok(BrigoMercurioG2TwistSwaptionReport {
            sigma_x_expiry: sx,
            sigma_y_expiry: sy,
            terminal_factor_correlation: rxy,
            corr_xy_expiry: rxy,
            zero_rate_2y_10y_correlation: ycorr,
            yield_twist_correlation: ycorr,
            payer_swaption_pv: payer,
            receiver_swaption_pv: receiver,
            underlying_swap_pv: underlying,
            payer_receiver_parity_error: parity_error,
            critical_y_star_at_mean: y_star_mean,
        })
    })
}

/// Two correlated Gaussian short-rate factors with a deterministic shift
/// that fits the initial discount curve.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct G2PlusPlus<T: Real> {
    pub a: T,
    pub sigma: T,
    pub b: T,
    pub eta: T,
    pub rho: T,
}
impl<T: Real> G2PlusPlus<T> {
    fn phi1(z: T) -> T {
        with_primal(decay_ratio(z), decay_ratio(z.val()))
    }
    pub fn b_fn(z: T, tau: f64) -> T {
        Self::phi1(z * tau) * tau
    }

    pub(crate) fn integrated_b_product(a: T, b: T, t: f64) -> T {
        with_primal(
            integrated_b_product(a, b, t),
            integrated_b_product(a.val(), b.val(), t),
        )
    }

    pub(crate) fn b_difference(z: T, other: T, t: f64) -> T {
        with_primal(
            exponential_b(z, other, t),
            exponential_b(z.val(), other.val(), t),
        )
    }

    // Beyond 40 mean-reversion times the loadings have reached their limits.
    fn integrate_loadings(&self, t: f64, mut add: impl FnMut(f64, f64)) {
        let stop = if self.a.val() > 0. {
            t.min(40. / self.a.val())
        } else {
            t
        };
        let rule = gauss_legendre(32);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            add((1. + node) * 0.5 * stop, weight * 0.5 * stop);
        }
        if stop < t {
            add(t, t - stop);
        }
    }

    fn standard_deviation(p: T, residual: T) -> T {
        let vol = (p * p + residual).sqrt();
        if p.val() == 0. || vol.val() == 0. {
            vol
        } else {
            p.abs() + quotient(residual, vol + p.abs())
        }
    }

    // Return the variance as parallel² + residual. Keeping the main loading
    // linear avoids losing its second derivatives in sqrt(x² + small).
    fn variance_parts(
        &self,
        t: f64,
        diagonal: T,
        cross: T,
        exposure: impl Fn(f64) -> (f64, f64),
    ) -> (T, T) {
        let total = diagonal + self.rho * cross * 2.;
        if t <= 0. || cross.val() <= 0. || total.val() > 1e-5 * diagonal.val() {
            return (T::zero(), total);
        }
        let m = self.ordered_factors();
        let gap = m.b - m.a;
        // Express the difference as (sigma-eta) A + eta (b-a) D, where
        // A is the first loading and D its divided difference, regular at a=b.
        let (mut aa, mut ad, mut dd) = (T::zero(), T::zero(), T::zero());
        m.integrate_loadings(t, |u, weight| {
            let (delay, tenor) = exposure(u);
            let a = Self::b_fn(m.a, tenor);
            let d = Self::b_difference(m.a, gap, tenor)
                + Self::b_fn(gap, delay) * Self::b_fn(m.b, tenor);
            let w = (-m.a * (2. * delay)).exp() * weight;
            aa += a * a * w;
            ad += a * d * w;
            dd += d * d * w;
        });

        // Project onto the larger component. The perpendicular component
        // is quadratic in the smaller coefficient, including at a tie.
        let (mut x, mut y) = (m.sigma - m.eta, m.eta * gap);
        if x.val().abs() * aa.val().sqrt() < y.val().abs() * dd.val().sqrt() {
            std::mem::swap(&mut x, &mut y);
            std::mem::swap(&mut aa, &mut dd);
        }
        let length = aa.sqrt();
        let projection = quotient(ad, length);
        let parallel = x * length + y * projection;
        let residual = y * y * (dd - projection * projection).max_val(T::zero())
            + (T::one() + self.rho) * cross * 2.;
        (parallel, residual)
    }

    pub fn v_fn(&self, t: f64) -> T {
        let diagonal = |k: T| {
            let z = k * t;
            with_primal(integrated_decay_square(z), integrated_decay_square(z.val())) * (t * t * t)
        };
        let sum =
            self.sigma * self.sigma * diagonal(self.a) + self.eta * self.eta * diagonal(self.b);
        let cross = self.sigma * self.eta * Self::integrated_b_product(self.a, self.b, t);
        let (p, r) = self.variance_parts(t, sum, cross, |u| (0., u));
        p * p + r
    }
    pub fn a_factor<C: YieldTermStructure<T> + ?Sized>(&self, curve: &C, t: f64, big_t: f64) -> T {
        quotient(curve.discount_factor(big_t), curve.discount_factor(t))
            * (T::from_f64(0.5) * (self.v_fn(big_t - t) - self.v_fn(big_t) + self.v_fn(t))).exp()
    }
    pub fn discount_bond<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t: f64,
        big_t: f64,
        x: T,
        y: T,
    ) -> T {
        let tau = big_t - t;
        self.a_factor(curve, t, big_t)
            * (-Self::b_fn(self.a, tau) * x - Self::b_fn(self.b, tau) * y).exp()
    }
    pub fn sigma_p(&self, expiry: f64, maturity: f64) -> T {
        self.bond_ratio_vol(expiry, expiry, maturity)
    }

    fn bond_ratio_vol(&self, expiry: f64, start: f64, maturity: f64) -> T {
        if expiry == 0. {
            return T::zero();
        }
        let loading = |k: T| (-k * (start - expiry)).exp() * Self::b_fn(k, maturity - start);
        let x = self.sigma * loading(self.a);
        let y = self.eta * loading(self.b);
        let va = Self::b_fn(self.a * 2.0, expiry);
        let vb = Self::b_fn(self.b * 2.0, expiry);
        let cross = Self::b_fn(self.a + self.b, expiry);
        let (p, r) = self.variance_parts(expiry, x * x * va + y * y * vb, x * y * cross, |u| {
            (start - expiry + u, maturity - start)
        });
        Self::standard_deviation(p, r)
    }
    pub fn discount_bond_option<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        is_call: bool,
        strike: f64,
        expiry: f64,
        maturity: f64,
    ) -> T {
        let p0 = curve.discount_factor(maturity);
        let pe = curve.discount_factor(expiry);
        let sp = self.sigma_p(expiry, maturity);
        bond_option(p0, pe * strike, sp, is_call)
    }
    pub fn swaption_price<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        swap: &EuropeanSwaption,
        n_quad: usize,
    ) -> T {
        self.swaption_price_dual_curve(curve, curve, swap, n_quad)
    }

    /// European swaption with deterministic forward/OIS basis ratios. A single
    /// coupon is priced as an exchange option on two bonds.
    /// The outer normal integral uses at least 24 Legendre nodes on six
    /// standard deviations either side of zero. Without a unique exercise
    /// boundary the inner positive-part integral uses at least 64 nodes.
    ///
    /// Equal mean reversions reduce to one OU factor at every correlation.
    /// The reduction retains first derivatives away from exact cancellation.
    /// Second derivatives there apply to shifts preserving the common reversion.
    /// At exact cancellation an at-the-money option may lack a two-sided derivative.
    pub fn swaption_price_dual_curve<D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        ois_discount: &D,
        ibor_forward: &F,
        swap: &EuropeanSwaption,
        n_quad: usize,
    ) -> T {
        if swap.swap_times.len() < 2 {
            return T::zero();
        }
        let n_payments = swap.swap_times.len() - 1;
        let t_exp = swap.expiry;
        let ratios = forward_basis(ois_discount, ibor_forward, &swap.swap_times);
        if let &[start, maturity] = swap.swap_times.as_slice() {
            let model = self.ordered_factors();
            return one_coupon_option(
                ois_discount.discount_factor(start),
                ois_discount.discount_factor(maturity),
                ratios[0],
                1. + swap.strike * (maturity - start),
                model.bond_ratio_vol(t_exp, start, maturity),
                swap.is_payer,
                swap.settlement,
            ) * swap.notional;
        }
        let model = self.swaption_factors();
        let sign = if swap.is_payer { 1.0 } else { -1.0 };
        if t_exp == 0. || (model.sigma.val() == 0. && model.eta.val() == 0.) {
            let swap_value = payer_swap_value(
                &swap.swap_times,
                &ratios,
                swap.strike,
                swap.settlement,
                |i| ois_discount.discount_factor(swap.swap_times[i]),
            );
            return (swap_value * sign).max_val(T::zero()) * swap.notional;
        }

        // Under the expiry measure, discounted bond prices have means P(0,u).
        // Put the start-to-maturity bond ratio along the conditional axis
        // so the exercise boundary stays resolved even at high correlation.
        let state = model.state_distribution(t_exp);
        let mut bonds: Vec<_> = swap
            .swap_times
            .iter()
            .map(|&u| {
                let a = Self::b_fn(model.a, u - t_exp);
                let b = Self::b_fn(model.b, u - t_exp);
                state.bond(
                    ois_discount.discount_factor(u),
                    model.sigma * a,
                    model.eta * b,
                )
            })
            .collect();
        let (_, x0, y0) = bonds[0];
        let (_, xn, yn) = bonds[n_payments];
        let (dx, dy) = (xn - x0, yn - y0);
        let length = (dx * dx + dy * dy).sqrt();
        if length.val() > 0.
            && bonds[1..].iter().all(|&(_, x, y)| {
                (x.val() - x0.val()) * dx.val() + (y.val() - y0.val()) * dy.val() > 0.
            })
        {
            let (c, s) = (quotient(dx, length), quotient(dy, length));
            for (_, x, y) in &mut bonds {
                (*x, *y) = (*x * s - *y * c, *x * c + *y * s);
            }
        }
        let coupons: Vec<_> = swap
            .swap_times
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let paid = T::from_f64(1. + swap.strike * (w[1] - w[0]));
                if i + 1 == n_payments {
                    paid
                } else {
                    paid - ratios[i + 1]
                }
            })
            .collect();
        let relative: Vec<_> = bonds[1..].iter().map(|&(_, _, b)| b - bonds[0].2).collect();
        // A negative coupon adds to the start leg. The ratio of the two
        // positive legs is monotone if their factor loadings do not overlap.
        let mut start_max = 0.0_f64;
        let mut end_min = f64::INFINITY;
        for (&coupon, &b) in coupons.iter().zip(&relative) {
            if coupon.val() < 0. {
                start_max = start_max.max(b.val());
            } else if coupon.val() > 0. {
                end_min = end_min.min(b.val());
            }
        }
        let monotone = ratios[0].val() > 0. && end_min.is_finite() && start_max < end_min;
        let n = n_quad.max(24);
        let rule = gauss_legendre(n);
        let mut fallback_rule = None;
        let mut lambda = vec![T::zero(); n_payments];
        let mut levels = vec![T::zero(); n_payments + 1];
        let mut integral = T::zero();
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let z = 6. * node;
            for (p, &(d, x, _)) in levels.iter_mut().zip(&bonds) {
                *p = d * (-x * z).exp();
            }
            let start = ratios[0] * levels[0];
            let boundary = if monotone {
                for i in 0..n_payments {
                    lambda[i] = levels[i + 1] * coupons[i];
                }
                Self::swaption_boundary(start, &lambda, &relative)
            } else {
                None
            };
            let value = if let Some(h) = boundary
                && swap.settlement == SwaptionSettlement::Physical
            {
                let moment = |b: T| (b * b * 0.5).exp() * (-(h + b) * sign).norm_cdf();
                let mut value = start * moment(bonds[0].2);
                for (&cash, &(_, _, b)) in lambda.iter().zip(&bonds[1..]) {
                    value -= cash * moment(b);
                }
                value * sign
            } else {
                // Cash settlement depends on the state at exercise. Retain the
                // moving integration limit when differentiating the payoff.
                let cap = T::from_f64(6.);
                let (lo, hi) = if let Some(h) = boundary {
                    let h = h.max_val(-cap).min_val(cap);
                    if swap.is_payer { (h, cap) } else { (-cap, h) }
                } else {
                    (-cap, cap)
                };
                let half = (hi - lo) * 0.5;
                let mid = (hi + lo) * 0.5;
                let inner = if boundary.is_some() {
                    &rule
                } else {
                    fallback_rule.get_or_insert_with(|| gauss_legendre(n.max(64)))
                };
                let mut value = T::zero();
                for (&u, &w) in inner.nodes().iter().zip(inner.weights()) {
                    let y = mid + half * u;
                    let payoff = payer_swap_value(
                        &swap.swap_times,
                        &ratios,
                        swap.strike,
                        swap.settlement,
                        |i| levels[i] * (-bonds[i].2 * y).exp(),
                    );
                    value += (payoff * sign).max_val(T::zero())
                        * (-y * y * 0.5).exp()
                        * (w / std::f64::consts::TAU.sqrt());
                }
                value * half
            };
            integral += value * (6. * weight * (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt());
        }
        integral * swap.notional
    }

    fn swaption_boundary(start: T, lambda: &[T], bb: &[T]) -> Option<T> {
        let f_scalar = |y: f64| {
            lambda.iter().zip(bb).fold(start.val(), |residual, (l, b)| {
                residual - l.val() * (-b.val() * y).exp()
            })
        };
        let mut bound = 10.0_f64;
        while f_scalar(-bound) > 0.0 || f_scalar(bound) < 0.0 {
            bound *= 2.0;
            if !bound.is_finite() {
                return None;
            }
        }
        let root = brent_solve(f_scalar, -bound, bound, 1e-10, 200).ok()?;
        let residual_and_slope = |y: T| {
            lambda
                .iter()
                .zip(bb)
                .fold((start, T::zero()), |(r, d), (&l, &b)| {
                    let term = l * (-b * y).exp();
                    (r - term, d + term * b)
                })
        };
        // Three AD Newton corrections recover both the first and second
        // implicit derivatives from the primal Brent root.
        let mut y = T::from_f64(root);
        for _ in 0..3 {
            let (residual, slope) = residual_and_slope(y);
            if !residual.all_lanes_finite() || !slope.all_lanes_finite() || slope.val() <= 0.0 {
                return None;
            }
            y -= quotient(residual, slope);
        }
        let (residual, _) = residual_and_slope(y);
        (y.all_lanes_finite()
            && residual.all_lanes_finite()
            && residual.val().abs() <= 1e-11 * start.val().abs().max(1.0))
        .then_some(y)
    }
}

// A scalar and its AD variants divide differently. Use the same Black
// primal at the exercise decision to keep the chosen branch identical.
fn bond_option<T: Real>(asset: T, cash: T, vol: T, call: bool) -> T {
    use ql_vol::black76_undiscounted as black;
    with_primal(
        black(asset, cash, vol, T::one(), call),
        black(asset.val(), cash.val(), vol.val(), 1., call),
    )
}

// A single floating coupon and its fixed leg exchange two bonds.
// The par-yield annuity differs from the physical one by the basis ratio.
fn one_coupon_option<T: Real>(
    start: T,
    end: T,
    basis: T,
    redemption: f64,
    vol: T,
    payer: bool,
    settlement: SwaptionSettlement,
) -> T {
    let v = bond_option(start * basis, end * redemption, vol, payer);
    match settlement {
        SwaptionSettlement::Physical => v,
        SwaptionSettlement::CashParYield => quotient(v, basis),
    }
}

fn forward_basis<T: Real>(
    ois_discount: &impl YieldTermStructure<T>,
    ibor_forward: &impl YieldTermStructure<T>,
    times: &[f64],
) -> Vec<T> {
    times
        .windows(2)
        .map(|w| {
            let d = quotient(
                ois_discount.discount_factor(w[0]),
                ois_discount.discount_factor(w[1]),
            );
            let f = quotient(
                ibor_forward.discount_factor(w[0]),
                ibor_forward.discount_factor(w[1]),
            );
            // Exact unit primal and zero forward jets for a shared curve.
            if f.val() < 0.5 * d.val() {
                quotient(f, d)
            } else {
                T::one() + quotient(f - d, d)
            }
        })
        .collect()
}

// Payer value in the units of the supplied bond prices. The deterministic
// forwarding basis scales the start bond of each floating coupon.
fn payer_swap_value<T: Real>(
    times: &[f64],
    basis: &[T],
    strike: f64,
    settlement: SwaptionSettlement,
    bond: impl Fn(usize) -> T,
) -> T {
    let start = bond(0);
    let mut previous = start;
    let mut floating = T::zero();
    let mut annuity = T::zero();
    for (i, w) in times.windows(2).enumerate() {
        let payment = bond(i + 1);
        floating += previous * basis[i] - payment;
        annuity += payment * (w[1] - w[0]);
        previous = payment;
    }
    if settlement == SwaptionSettlement::Physical {
        return floating - annuity * strike;
    }
    let rate = quotient(floating, annuity);
    let mut discount = start;
    let mut cash_annuity = T::zero();
    for w in times.windows(2) {
        let tau = w[1] - w[0];
        discount = quotient(discount, T::one() + rate * tau);
        cash_annuity += discount * tau;
    }
    cash_annuity * (rate - strike)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct G2ppBermudanSwaptionEngine {
    /// Resolution along the swap start bond, clamped to 5..=21 including
    /// the center and mirrored about zero. The orthogonal axis uses five nodes.
    pub state_grid_points: usize,
    /// Order for the European exercise bounds, subject to the model's minimum.
    pub quad_order: usize,
}
impl Default for G2ppBermudanSwaptionEngine {
    fn default() -> Self {
        Self {
            state_grid_points: 21,
            quad_order: 7,
        }
    }
}
impl<T: Real> G2PlusPlus<T> {
    fn swapped(&self) -> Self {
        Self {
            a: self.b,
            b: self.a,
            sigma: self.eta,
            eta: self.sigma,
            rho: self.rho,
        }
    }

    // Fix the orientation of the Gaussian grid independently of factor names.
    fn ordered_factors(&self) -> Self {
        if (self.a.val(), self.sigma.val()) > (self.b.val(), self.eta.val()) {
            self.swapped()
        } else {
            *self
        }
    }

    fn swaption_factors(&self) -> Self {
        let model = self.ordered_factors();
        if self.a.val() != self.b.val() || self.rho.val().abs() > 1. {
            return model;
        }
        let shared = model.sigma + model.rho * model.eta;
        let variance = shared * shared
            + model.eta * model.eta * (T::one() - model.rho) * (T::one() + model.rho);
        // Weight each reversion by its covariance with the sum. This preserves
        // first derivatives even when the two equal rates are seeded separately.
        let reversion = if variance.val() == 0. {
            model.a
        } else {
            let weight = model.eta * (model.eta + model.rho * model.sigma);
            model.a + quotient((model.b - model.a) * weight, variance)
        };
        Self {
            a: reversion,
            b: reversion,
            sigma: T::zero(),
            eta: variance.sqrt(),
            rho: T::zero(),
        }
    }

    // Factor out the volatilities. The Gaussian law and its inverse then
    // stay well defined even when one loading is zero but has active risk.
    fn state_distribution(&self, t: f64) -> GaussianState<T> {
        let sx = Self::b_fn(self.a * 2., t).sqrt();
        let sy = Self::b_fn(self.b * 2., t).sqrt();
        let syx = if sx.val() == 0. {
            T::zero()
        } else {
            quotient(self.rho * Self::b_fn(self.a + self.b, t), sx)
        };
        let residual = (sy - syx) * (sy + syx);
        let orth = if residual.val() > 1e-5 * sy.val() * sy.val() {
            residual.sqrt()
        } else {
            // Different reversions still give distinct states under a single
            // Brownian driver. Center B(b-a,u) before squaring its loading.
            let gap = self.b - self.a;
            let twice = self.a * 2.;
            let mean = quotient(Self::b_difference(twice, gap, t), Self::b_fn(twice, t));
            let mut variance = T::zero();
            self.integrate_loadings(t, |u, w| {
                let d = Self::b_fn(gap, u) - mean;
                variance += d * d * (-twice * u).exp() * w;
            });
            let parallel = self.rho * gap * variance.sqrt();
            Self::standard_deviation(
                parallel,
                sy * sy * (T::one() - self.rho) * (T::one() + self.rho),
            )
        };
        GaussianState {
            sx,
            syx,
            syy: orth,
            c: T::one(),
            s: T::zero(),
        }
    }

    pub fn sigma_x(&self, t: f64) -> T {
        (self.sigma * self.sigma * Self::b_fn(self.a * 2.0, t)).sqrt()
    }
    pub fn sigma_y(&self, t: f64) -> T {
        (self.eta * self.eta * Self::b_fn(self.b * 2.0, t)).sqrt()
    }
}

// Cholesky factor of two unit-volatility OU states, with an optional
// rotation of the independent normals to align the exercise grid.
#[derive(Clone, Copy)]
struct GaussianState<T> {
    sx: T,
    syx: T,
    syy: T,
    c: T,
    s: T,
}

impl<T: Real> GaussianState<T> {
    fn along(mut self, bx: T, by: T) -> Self {
        let x = bx * self.sx + by * self.syx;
        let y = by * self.syy;
        let length = (x * x + y * y).sqrt();
        if length.val() > 0. {
            self.c = quotient(x, length);
            self.s = quotient(y, length);
        }
        self
    }

    fn draw(&self, z: f64, u: f64) -> (T, T) {
        let x = self.c * z - self.s * u;
        let y = self.s * z + self.c * u;
        (self.sx * x, self.syx * x + self.syy * y)
    }

    fn coordinates(&self, x: T, y: T) -> (T, T) {
        let z = quotient(x, self.sx);
        let u = if self.syy.val() == 0. {
            T::zero()
        } else {
            quotient(y - self.syx * z, self.syy)
        };
        (z * self.c + u * self.s, u * self.c - z * self.s)
    }

    fn bond(&self, mean: T, bx: T, by: T) -> (T, T, T) {
        let x = bx * self.sx + by * self.syx;
        let y = by * self.syy;
        (
            mean * (-(x * x + y * y) * 0.5).exp(),
            x * self.c + y * self.s,
            y * self.c - x * self.s,
        )
    }
}

// Integrate the positive part of a sampled, density-weighted payoff. A
// local cubic through four adjacent samples locates the moving exercise
// boundary. Lifting its root keeps the boundary term in the Hessian.
fn positive_integral<T: Real>(row: &[T], mut project: impl FnMut(usize, T, T)) -> T {
    let mut area = T::zero();
    for (i, &[l, a, b, r]) in row.array_windows::<4>().enumerate() {
        if a.val() <= 0. && b.val() <= 0. {
            continue;
        }
        // The two exterior intervals end on zero padding.
        if (a.val() > 0. && b.val() > 0.) || i == 0 || i + 4 == row.len() {
            area += ((a + b) * 13. - l - r) * (1. / 24.);
            continue;
        }
        let flip = a.val() <= 0.;
        let (l, a, b, r) = if flip { (r, b, a, l) } else { (l, a, b, r) };
        let d1 = (b * 6. - l * 2. - a * 3. - r) * (1. / 6.);
        let d2 = (l - a * 2. + b) * 0.5;
        let d3 = (r - l + (a - b) * 3.) * (1. / 6.);
        let crossing = ql_math::brent_solve_ad_analytic(
            |x| a * (T::one() - x) + b * x + x * (x - 1.) * (d2 + (x + 1.) * d3),
            |x| {
                (
                    d1 + d2 * (2. * x) + d3 * (3. * x * x),
                    2. * d2.val() + 6. * x * d3.val(),
                )
            },
            0.,
            1.,
            1e-14,
            64,
        );
        let (value, moment) = match crossing {
            Ok(h) => (
                h * (a + h * (d1 * 0.5 + h * (d2 * (1. / 3.) + h * d3 * 0.25))),
                h * h * (a * 0.5 + h * (d1 * (1. / 3.) + h * (d2 * 0.25 + h * d3 * 0.2))),
            ),
            // A linear crossing remains identifiable at a multiple cubic root.
            Err(_) => {
                let h = quotient(a, a - b);
                (a * h * 0.5, a * h * h * (1. / 6.))
            }
        };
        area += value;
        // Project the crossing onto its two knots for the next rollback.
        // Match area and first moment after removing the trapezoid and
        // its endpoint slope correction (unit spacing).
        let mass = value - a * 0.5 + (l - b) * (1. / 24.);
        let right = moment - a * (1. / 12.);
        let left = mass - right;
        if flip {
            project(i, right, left);
        } else {
            project(i, left, right);
        }
    }
    area.max_val(T::zero())
}

// Natural cubic B-splines on a uniform grid. Interior coefficients solve
// c[i-1] + 4c[i] + c[i+1] = 6v[i] with the endpoint values fixed. Use the
// same scalar elimination factors for both axes and every AD backend.
fn prepare_rollback<T: Real>(grid: &mut [T], nx: usize) {
    let ny = grid.len() / nx;
    let mut inv = vec![0.; nx.max(ny)];
    for i in 1..inv.len() - 1 {
        inv[i] = 1. / (4. - inv[i - 1]);
    }
    let mut fit = |start: usize, n: usize, step: usize| {
        for (i, &w) in inv.iter().enumerate().take(n - 1).skip(1) {
            let k = start + i * step;
            grid[k] = (grid[k] * 6. - grid[k - step]) * w;
        }
        for i in (1..n - 1).rev() {
            let k = start + i * step;
            grid[k] -= grid[k + step] * inv[i];
        }
    };
    for j in 0..ny {
        fit(j * nx, nx, 1);
    }
    for i in 0..nx {
        fit(i, ny, nx);
    }
}

// Extend the endpoint coefficients linearly and hold value flat outside.
fn rollback_stencil<T: Real>(u: T, n: usize) -> (usize, [T; 4]) {
    let u = u.max_val(T::zero()).min_val(T::from_f64((n - 1) as f64));
    let i = (u.val().floor() as usize).min(n - 2);
    let z = u - i as f64;
    let r = T::one() - z;
    let a = r * r * r * (1. / 6.);
    let d = z * z * z * (1. / 6.);
    let b = r - a * 2. + d;
    let c = z + a - d * 2.;
    if i == 0 {
        (0, [b + a * 2., c - a, d, T::zero()])
    } else if i + 2 == n {
        (i - 2, [T::zero(), a, b - d, c + d * 2.])
    } else {
        (i - 1, [a, b, c, d])
    }
}

// Match the first four normal moments on the orthogonal axis.
const ORTHOGONAL_WEIGHTS: [f64; 5] = [1. / 96., 5. / 24., 9. / 16., 5. / 24., 1. / 96.];

fn rollback_value<T: Real>(grid: &[T], x: T, y: T) -> T {
    let n = grid.len() / ORTHOGONAL_WEIGHTS.len();
    let (i, a) = rollback_stencil((x + 4.) * ((n - 1) as f64 / 8.), n);
    let (j, b) = rollback_stencil(
        y * std::f64::consts::FRAC_1_SQRT_2 + 2.,
        ORTHOGONAL_WEIGHTS.len(),
    );
    let dot = |w: [T; 4], v: &[T]| w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
    let row = |k: usize| dot(a, &grid[k * n + i..]);
    dot(b, &[row(j), row(j + 1), row(j + 2), row(j + 3)])
}

impl G2ppBermudanSwaptionEngine {
    pub fn new(state_grid_points: usize, quad_order: usize) -> Self {
        Self {
            state_grid_points: state_grid_points.max(3),
            quad_order: quad_order.max(3),
        }
    }
    pub fn price<T: Real, C: YieldTermStructure<T>>(
        &self,
        model: &G2PlusPlus<T>,
        curve: &C,
        bermudan: &BermudanSwaption,
    ) -> T {
        self.price_dual_curve(model, curve, curve, bermudan)
    }

    pub fn price_dual_curve<T: Real, C1: YieldTermStructure<T>, C2: YieldTermStructure<T>>(
        &self,
        model: &G2PlusPlus<T>,
        ois_discount: &C1,
        ibor_forward: &C2,
        bermudan: &BermudanSwaption,
    ) -> T {
        let Some(mut dates) = bermudan.exercise_schedule() else {
            return T::from_f64(f64::NAN);
        };
        // For the same physical swap a later decision before accrual begins
        // dominates an earlier one. The cash annuity depends on the decision date.
        if bermudan.settlement == SwaptionSettlement::Physical {
            dates.reverse();
            dates.dedup_by_key(|t| bermudan.remaining_swap_times(*t).len());
            dates.reverse();
        }
        let position = |value: T| bermudan.signed_value(value * bermudan.notional.abs());
        let european = |expiry| {
            let swap = EuropeanSwaption {
                notional: 1.,
                strike: bermudan.strike,
                expiry,
                swap_times: bermudan.remaining_swap_times(expiry).to_vec(),
                is_payer: bermudan.is_payer,
                settlement: bermudan.settlement,
            };
            model.swaption_price_dual_curve(ois_discount, ibor_forward, &swap, self.quad_order)
        };
        let today = if dates.first() == Some(&0.) {
            european(0.)
        } else {
            T::zero()
        };
        let dates = &dates[dates.partition_point(|&t| t == 0.)..];
        let model = model.swaption_factors();
        if dates.len() < 2 || (model.sigma.val() == 0. && model.eta.val() == 0.) {
            return position(dates.iter().copied().map(european).fold(today, T::max_val));
        }
        let sign = if bermudan.is_payer { 1.0 } else { -1.0 };
        let times = bermudan.remaining_swap_times(dates[0]);
        let terminal = times[times.len() - 1];
        let terminal_df = ois_discount.discount_factor(terminal);
        let radius = self.state_grid_points.clamp(5, 21) - 1;
        let nodes: Vec<_> = (0..=2 * radius)
            .map(|i| 4. * i as f64 / radius as f64 - 4.)
            .collect();
        let dx = nodes[1] - nodes[0];
        let weights: Vec<_> = nodes.iter().map(|x| x.norm_pdf() * dx).collect();
        // Two zero samples at each end close the four-point integration rule.
        let mut exercise = vec![T::zero(); nodes.len() + 4];
        let mut gain = exercise.clone();
        let basis = forward_basis(ois_discount, ibor_forward, times);
        // A final one-coupon swap has an exact continuation at the
        // preceding exercise, so its exercise kink needs no state grid.
        let m_ex = dates.len();
        let last = dates[m_ex - 1];
        let last_coupon = bermudan.remaining_swap_times(last).len() == 2;
        let final_vol = last_coupon.then(|| {
            let prev = dates[m_ex - 2];
            model.bond_ratio_vol(last - prev, times[times.len() - 2] - prev, terminal - prev)
        });
        let dates = &dates[..m_ex - usize::from(last_coupon)];
        // Roll back under the terminal measure in standard normal coordinates.
        // Each bond ratio P(t,u)/P(t,T) has mean P(0,u)/P(0,T).
        let mut pv = european(last);
        let mut next: Option<(f64, GaussianState<T>, Vec<T>)> = None;
        for &t in dates.iter().rev() {
            let remaining = bermudan.remaining_swap_times(t);
            let loadings = |u: f64| {
                let b = |k: T| (-k * (u - t)).exp() * G2PlusPlus::b_fn(k, terminal - u);
                (model.sigma * b(model.a), model.eta * b(model.b))
            };
            // Align one axis with the swap start bond. This also keeps
            // the single-factor limit independent of the unused driver.
            let (bx, by) = loadings(remaining[0]);
            let state = model.state_distribution(t).along(bx, by);
            let bonds: Vec<_> = remaining
                .iter()
                .map(|&u| {
                    let (bx, by) = loadings(u);
                    let mean = quotient(ois_discount.discount_factor(u), terminal_df);
                    state.bond(mean, bx, by)
                })
                .collect();
            // The change of Gaussian coordinates is linear. Project each
            // innovation once per date instead of once per grid point.
            let transition = next.as_ref().map(|(t_next, target, surface)| {
                let dt = *t_next - t;
                let noise = model.state_distribution(dt).along(bx, by);
                // Use more shocks across the swap start bond than along the
                // orthogonal axis. Normalize the finite normal grid.
                let mut shocks = Vec::with_capacity(50);
                let mut mass = 0.;
                for i in -12..=12 {
                    let zx = i as f64 * 0.4;
                    let w = zx.norm_pdf();
                    mass += 2. * w;
                    for zy in [-1., 1.] {
                        let (x, y) = noise.draw(zx, zy);
                        let (z, u) = target.coordinates(x, y);
                        shocks.push((z, u, w));
                    }
                }
                for (_, _, weight) in &mut shocks {
                    *weight /= mass;
                }
                let ea = (-model.a * dt).exp();
                let eb = (-model.b * dt).exp();
                let column = |(x, y): (T, T)| target.coordinates(ea * x, eb * y);
                let (a, b) = column(state.draw(1., 0.));
                let (c, d) = column(state.draw(0., 1.));
                move |x: f64, y: f64| {
                    let (mx, my) = (a * x + c * y, b * x + d * y);
                    shocks
                        .iter()
                        .fold(T::zero(), |sum, &(dx, dy, w)| {
                            sum + rollback_value(surface, mx + dx, my + dy) * w
                        })
                        .max_val(T::zero())
                }
            });
            let remaining_basis = &basis[times.len() - remaining.len()..];
            let choices = |x: f64, y: f64| {
                let bond = |i: usize| {
                    let (d, bx, by) = bonds[i];
                    d * (bx * x + by * y).exp()
                };
                let swap = payer_swap_value(
                    remaining,
                    remaining_basis,
                    bermudan.strike,
                    bermudan.settlement,
                    bond,
                );
                let continuation = if let Some(expectation) = &transition {
                    expectation(x, y)
                } else if let Some(vol) = final_vol {
                    let i = remaining.len() - 2;
                    one_coupon_option(
                        bond(i),
                        T::one(),
                        remaining_basis[i],
                        1. + bermudan.strike * (terminal - remaining[i]),
                        vol,
                        bermudan.is_payer,
                        bermudan.settlement,
                    )
                } else {
                    T::zero()
                };
                (swap * sign, continuation)
            };
            let has_choice = transition.is_some() || final_vol.is_some();
            let earlier = t != dates[0];
            let mut values =
                Vec::with_capacity(usize::from(earlier) * nodes.len() * ORTHOGONAL_WEIGHTS.len());
            let (mut take, mut wait) = (T::zero(), T::zero());
            for (j, weight) in ORTHOGONAL_WEIGHTS.into_iter().enumerate() {
                let row_start = values.len();
                let mut carry = T::zero();
                for (i, &x) in nodes.iter().enumerate() {
                    let (swap, hold) = choices(x, (j as f64 - 2.) * std::f64::consts::SQRT_2);
                    if earlier {
                        values.push(swap.max_val(hold));
                    }
                    let w = weights[i];
                    exercise[i + 2] = swap * w;
                    gain[i + 2] = (swap - hold) * w;
                    carry += hold * w;
                }
                let early = positive_integral(&gain, |i, left, right| {
                    if earlier {
                        let j = row_start + i;
                        values[j - 1] += left * weights[i - 1].recip();
                        values[j] += right * weights[i].recip();
                    }
                });
                if has_choice {
                    take += early * weight;
                    wait += (carry + early - positive_integral(&exercise, |_, _, _| {}))
                        .max_val(T::zero())
                        * weight;
                }
            }
            if has_choice {
                // Both estimates equal E[max(exercise, continuation)]. Weight
                // the one with the smaller numerical correction more heavily.
                let immediate = european(t);
                let floor = immediate.max_val(pv);
                let total = take + wait;
                if total.val() > 0. {
                    let from_hold = pv + terminal_df * take;
                    let from_exercise = immediate + terminal_df * wait;
                    pv = from_hold + (from_exercise - from_hold) * quotient(take, total);
                }
                pv = pv.max_val(floor);
            }
            if !earlier {
                break;
            }
            prepare_rollback(&mut values, nodes.len());
            next = Some((t, state, values));
        }
        position(pv.max_val(today))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FongVasicekStochVolShortRateSpec<T: Real = f64> {
    pub initial_short_rate_r0: T,
    pub initial_variance_v0: T,
    pub rate_mean_reversion_alpha: T,
    pub long_run_rate_r_bar: T,
    pub vol_mean_reversion_gamma: T,
    pub long_run_variance_v_bar: T,
    pub vol_of_vol_xi: T,
    pub correlation_rho: T,
    pub maturity_tau: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FongVasicekStochVolShortRateReport<T: Real = f64> {
    pub zero_coupon_bond_price: T,
    pub continuously_compounded_yield: T,
    pub riccati_rate_loading_b: T,
    pub riccati_variance_loading_c: T,
    pub riccati_intercept_a: T,
    pub rate_duration_dr: T,
    pub volatility_duration_dv: T,
    pub vasicek_constant_vol_bond_price: T,
    pub stochastic_vol_convexity_premium_bps: T,
}
pub fn price_fong_vasicek_stochastic_vol_bond<T: Real>(
    s: &FongVasicekStochVolShortRateSpec<T>,
) -> FongVasicekStochVolShortRateReport<T> {
    let t = s.maturity_tau;
    let a = s.rate_mean_reversion_alpha;
    let at = a * t;
    let b = G2PlusPlus::<T>::phi1(at) * t;
    let vbar = s.long_run_variance_v_bar.max_val(T::zero());
    // The two variance terms in the Vasicek intercept have a removable
    // singularity at a=0.  Evaluate their joint series there instead of
    // manufacturing a 1e-12 denominator (which also destroys AD lanes).
    let vbar_term = if at.val().abs() < 1e-3 {
        let at2 = at * at;
        let at3 = at2 * at;
        let at4 = at3 * at;
        vbar * t
            * t
            * t
            * (T::from_f64(1.0 / 6.0) - at * 0.125 + T::from_f64(7.0 / 120.0) * at2
                - at3 * (1.0 / 48.0)
                + T::from_f64(31.0 / 5040.0) * at4)
    } else {
        // This is algebraically equal to the two closed-form variance terms
        // in `avas`, but keeps the original sign and all AD lanes.
        quotient(-vbar * (b - t), T::from_f64(2.0) * a * a)
            - quotient(vbar * b * b, T::from_f64(4.0) * a)
    };
    let avas = (b - t) * s.long_run_rate_r_bar + vbar_term;
    let pconst = (avas - b * s.initial_short_rate_r0).exp();
    let dt = t * (1.0 / 64.0);
    let half_dt = dt * 0.5;
    let dt_over_6 = dt * (1.0 / 6.0);
    let mut c = T::zero();
    let mut av = T::zero();
    let deriv = |u: T, cc: T, _aa: T| -> (T, T) {
        let bu = G2PlusPlus::<T>::phi1(a * u) * u;
        let dc = -T::from_f64(0.5) * bu * bu
            - (s.vol_mean_reversion_gamma - s.correlation_rho * s.vol_of_vol_xi * bu) * cc
            + T::from_f64(0.5) * s.vol_of_vol_xi * s.vol_of_vol_xi * cc * cc;
        let da = -a * s.long_run_rate_r_bar * bu
            + vbar * bu * bu
            + s.vol_mean_reversion_gamma * vbar * cc;
        (dc, da)
    };
    let mut u = T::zero();
    for _ in 0..64 {
        let (k1c, k1a) = deriv(u, c, av);
        let (k2c, k2a) = deriv(u + half_dt, c + half_dt * k1c, av + half_dt * k1a);
        let (k3c, k3a) = deriv(u + half_dt, c + half_dt * k2c, av + half_dt * k2a);
        let (k4c, k4a) = deriv(u + dt, c + dt * k3c, av + dt * k3a);
        c += dt_over_6 * (k1c + T::from_f64(2.0) * k2c + T::from_f64(2.0) * k3c + k4c);
        av += dt_over_6 * (k1a + T::from_f64(2.0) * k2a + T::from_f64(2.0) * k3a + k4a);
        u += dt;
    }
    let p = (av - b * s.initial_short_rate_r0 + c * s.initial_variance_v0).exp();
    let y = quotient(-p.ln(), t.max_val(T::from_f64(1e-12)));
    let prem = quotient(
        quotient(p, pconst).ln() * T::from_f64(1e4),
        t.max_val(T::from_f64(1e-12)),
    );
    FongVasicekStochVolShortRateReport {
        zero_coupon_bond_price: p,
        continuously_compounded_yield: y,
        riccati_rate_loading_b: b,
        riccati_variance_loading_c: c,
        riccati_intercept_a: av,
        rate_duration_dr: b,
        volatility_duration_dv: -c,
        vasicek_constant_vol_bond_price: pconst,
        stochastic_vol_convexity_premium_bps: prem,
    }
}

/// Hunt--Kennedy--Pelsser terminal-measure Markov-functional range-accrual engine.
#[derive(Clone, Debug, PartialEq)]
pub struct HuntKennedyMarkovFunctionalSpec<T: Real = f64> {
    pub fixing_times: Vec<T>,
    pub initial_forwards: Vec<T>,
    pub market_caplet_vols: Vec<T>,
    pub smile_curvature_eta: T,
    pub mean_reversion: T,
    pub range_lower: T,
    pub range_upper: T,
    pub accrual_coupon_rate: T,
    pub call_strike_spread: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct HuntKennedyMarkovFunctionalReport<T: Real = f64> {
    pub numeraire_calibration_max_error: T,
    pub terminal_bond_discount_factor: T,
    pub markov_caplet_prices: Vec<T>,
    pub range_accrual_expected_fractions: Vec<T>,
    pub non_callable_range_accrual_npv: T,
    pub callable_range_accrual_npv: T,
    pub embedded_bermudan_call_value: T,
}
fn hk_smooth_pos<T: Real>(x: T) -> T {
    T::from_f64(0.5) * (x + (x * x + T::from_f64(1e-12)).sqrt())
}
pub fn evaluate_hunt_kennedy_markov_functional_range_accrual<T: Real>(
    s: &HuntKennedyMarkovFunctionalSpec<T>,
) -> HuntKennedyMarkovFunctionalReport<T> {
    let n = s
        .fixing_times
        .len()
        .min(s.initial_forwards.len())
        .min(s.market_caplet_vols.len());
    let mut max_err = T::zero();
    let mut caplets = Vec::with_capacity(n);
    let mut fractions = Vec::with_capacity(n);
    let mut dfs = vec![T::one(); n + 1];
    let mut node_fracs: Vec<[T; 9]> = Vec::with_capacity(n);
    let mut dts = Vec::with_capacity(n);
    let mean_rev_abs = s.mean_reversion.abs();
    let eta = s.smile_curvature_eta;
    for i in 0..n {
        let f = s.initial_forwards[i];
        let vol = s.market_caplet_vols[i].abs();
        let ti = s.fixing_times[i].max_val(T::from_f64(1e-10));
        let tprev = if i == 0 {
            T::zero()
        } else {
            s.fixing_times[i - 1]
        };
        let dt = (ti - tprev).max_val(T::from_f64(1e-8));
        dts.push(dt);
        let scale = (-mean_rev_abs * ti).exp();
        let vol_sqrt_ti_scale = vol * ti.sqrt() * scale;
        let mut rates = [T::zero(); 9];
        for k in 0..9 {
            let zi = Z_GH9[k];
            rates[k] = f
                * (vol_sqrt_ti_scale * T::from_f64(zi)
                    + eta * T::from_f64(zi * zi - 1.0) * T::from_f64(0.5))
                .exp();
        }
        let mut norm = T::zero();
        for k in 0..9 {
            norm += T::from_f64(W_GH9[k]) * rates[k];
        }
        let f_over_norm = quotient(f, norm);
        let mut conserved = T::zero();
        let mut p = T::zero();
        let mut cap = T::zero();
        let mut fracs = [T::zero(); 9];
        for k in 0..9 {
            let l = rates[k] * f_over_norm;
            conserved += T::from_f64(W_GH9[k]) * l;
            let in_low = T::one() / (T::one() + (-(l - s.range_lower) * T::from_f64(80.0)).exp());
            let in_high = T::one() / (T::one() + ((l - s.range_upper) * T::from_f64(80.0)).exp());
            let frac_k = in_low * in_high;
            fracs[k] = frac_k;
            p += T::from_f64(W_GH9[k]) * frac_k;
            cap += T::from_f64(W_GH9[k]) * hk_smooth_pos(l - f);
        }
        max_err = max_err.max_val((conserved - f).abs());
        fractions.push(p);
        node_fracs.push(fracs);
        dfs[i + 1] = quotient(dfs[i], T::one() + f.max_val(T::from_f64(-0.99)) * dt);
        caplets.push(dfs[i + 1] * dt * cap);
    }
    let mut noncall = T::zero();
    for i in 0..n {
        noncall += dfs[i + 1] * s.accrual_coupon_rate * dts[i] * fractions[i];
    }
    let mut next = [T::zero(); 9];
    for i in (0..n).rev() {
        let dt = dts[i];
        let mut avg = T::zero();
        for k in 0..9 {
            avg += T::from_f64(W_GH9[k]) * next[k];
        }
        let rho = (-(s.mean_reversion.abs()) * dt).exp();
        let mut cur = [T::zero(); 9];
        let base_coupon = dfs[i + 1] * dt * s.accrual_coupon_rate;
        let base_strike = dfs[i + 1] * dt * s.call_strike_spread.max_val(T::zero());
        for k in 0..9 {
            let coupon = base_coupon * node_fracs[i][k];
            let cont = coupon + rho * next[k] + (T::one() - rho) * avg;
            let strike = coupon + base_strike;
            cur[k] = cont - hk_smooth_pos(cont - strike);
        }
        next = cur;
    }
    let mut callable = T::zero();
    for k in 0..9 {
        callable += T::from_f64(W_GH9[k]) * next[k];
    }
    callable = callable.min_val(noncall).max_val(T::zero());
    HuntKennedyMarkovFunctionalReport {
        numeraire_calibration_max_error: max_err,
        terminal_bond_discount_factor: dfs[n],
        markov_caplet_prices: caplets,
        range_accrual_expected_fractions: fractions,
        non_callable_range_accrual_npv: noncall,
        callable_range_accrual_npv: callable,
        embedded_bermudan_call_value: (noncall - callable).max_val(T::zero()),
    }
}
