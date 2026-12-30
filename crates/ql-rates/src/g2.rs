use crate::quadrature::gauss_legendre;
use crate::swaption::{BermudanSwaption, EuropeanSwaption, SwaptionSettlement};
use ql_ad::Real;
use ql_curves::{YieldTermStructure, discount_growth, log_discount_ratio};
use ql_math::brent_solve;
use ql_math::ou_moments::{
    b_difference_parts, exponential_b, exponential_difference_square, exponential_moments,
    integrate_loadings, integrated_b_product, mean_reverting_weights, projected_std_dev,
};
pub(crate) use ql_math::ou_moments::{decay_ratio, integrated_decay_square};
use ql_math::scaled_math::hypot;
use ql_vol::gaussian_exposure::{CashSum, GaussianTerm, gaussian_exposure_pair};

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
    /// Correlation between zero yields at the first and last supplied tenor.
    pub yield_twist_correlation: T,
    pub critical_y_star_at_mean: T,
}

pub fn price_brigo_mercurio_g2_twist_and_swaption<T: Real>(
    s: &BrigoMercurioG2TwistSwaptionSpec<T>,
) -> BrigoMercurioG2TwistSwaptionReport<T> {
    try_price_brigo_mercurio_g2_twist_and_swaption(s)
        .expect("valid G2 swaption inputs and converged critical root")
}

/// Physical swaption under the expiry measure. Dates must increase strictly.
/// An initial date equal to expiry marks the swap start and pays no coupon.
/// Signed fixed coupons are permitted if redemption including the last coupon
/// stays positive. The critical factor is reported at the expiry-mean X.
/// Undefined correlations (zero variance) are reported as zero.
pub fn try_price_brigo_mercurio_g2_twist_and_swaption<T: Real>(
    s: &BrigoMercurioG2TwistSwaptionSpec<T>,
) -> Result<BrigoMercurioG2TwistSwaptionReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (a, b, sig, eta, rho) = (s.a, s.b, s.sigma, s.eta, s.rho);
        let (t, r, k) = (s.option_expiry, s.flat_zero_rate, s.fixed_strike);
        let dates = &s.swap_payment_times;
        if [a, b, sig, eta, rho, t, r, k, s.notional]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || [a, b, sig, eta, t].iter().any(|x| x.val() < 0.)
            || rho.val().abs() > 1.
            || dates.is_empty()
            || dates
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() < t.val())
            || dates.windows(2).any(|w| w[1].val() <= w[0].val())
        {
            return Err("invalid G2 swaption inputs");
        }
        let payments = &dates[usize::from(dates[0].val() == t.val())..];
        let &last = payments.last().ok_or("missing G2 payment after expiry")?;
        let n = payments.len();
        let root_t = t.sqrt();
        let pair = OuPair::new(a * t, b * t, rho, T::one());
        let avg = |u| pair.average_loadings(a, b, sig, eta, rho, u);
        let sx_unit = decay_ratio(a * t * 2.).sqrt();
        let sy_unit = pair.y;
        let sx = sig * root_t * sx_unit;
        let sy = eta * root_t * sy_unit;
        let rxy = if sx.val() == 0. || sy.val() == 0. {
            T::zero()
        } else {
            (rho * decay_ratio((a + b) * t) / sx_unit / sy_unit)
                .max_val(-T::one())
                .min_val(T::one())
        };
        let corr = |u, v| {
            if t.val() == 0. {
                return T::zero();
            }
            let (mut x, mut y) = avg(u);
            let (mut w, mut z) = avg(v);
            for (p, q) in [(&mut x, &mut y), (&mut w, &mut z)] {
                let peak = p.val().abs().max(q.val().abs());
                if peak == 0. {
                    return T::zero();
                }
                if !(1e-50..=1e50).contains(&peak) {
                    *p = *p / peak;
                    *q = *q / peak;
                }
            }
            // Lagrange's identity retains curvature for nearly parallel yields.
            let dot = x * w + y * z;
            let det = x * z - y * w;
            if dot.val().abs() > det.val().abs() {
                let u = det / dot;
                T::from_f64(dot.val().signum()) / (T::one() + u * u).sqrt()
            } else {
                dot / hypot(dot, det)
            }
        };
        let fixed_corr = corr(T::from_f64(2.), T::from_f64(10.));
        let twist_corr = corr(dates[0], last);
        let b_fn = |tau| decay_ratio(b * tau) * tau;
        let muy = -(eta * eta * b_fn(t) * b_fn(t) * 0.5
            + rho * sig * eta * exponential_b(b * t, a * t, 1.) * t * t);
        let mut gap = CashSum::new(-(-r * (last - t)).exp_m1());
        let mut bonds = Vec::with_capacity(n);
        let mut cash = Vec::with_capacity(n);
        let mut bb = Vec::with_capacity(n);
        let mut previous = t;
        for (i, &u) in payments.iter().enumerate() {
            let dt = u - previous;
            previous = u;
            let tau = u - t;
            let df = (-r * tau).exp();
            let coupon = k * dt;
            gap.add(-coupon * df);
            let amount = if i + 1 == n {
                let redemption = k.mul_add(dt, T::one());
                if redemption.val() <= 0. {
                    return Err("nonpositive G2 redemption");
                }
                redemption
            } else {
                coupon
            };
            let (x, y) = avg(tau);
            let (x, y) = (x * tau * root_t, y * tau * root_t);
            let loading = b_fn(tau);
            if loading.val() <= 0. || !loading.all_lanes_finite() {
                return Err("invalid G2 bond loading");
            }
            bonds.push((amount * df, x, y));
            let correction = (x * x + y * y) * 0.5;
            if n == 1 {
                let log_amount = if coupon.val().abs() < 0.5 {
                    coupon.ln_1p()
                } else {
                    amount.ln()
                };
                cash.push(log_amount - r * tau - correction);
            } else {
                cash.push(amount * (-r * tau - correction).exp());
            }
            bb.push(loading);
        }
        let root = if n == 1 {
            cash[0] / bb[0]
        } else if k.val() < 0. {
            // Divide by the last exponential and reflect y. All loadings and
            // coefficients in the new sum are positive, so the root is unique.
            let redemption = cash[n - 1];
            for i in (1..n).rev() {
                cash[i] = -cash[i - 1];
                bb[i] = (-b * (payments[i - 1] - t)).exp() * b_fn(last - payments[i - 1]);
            }
            cash[0] = T::one();
            bb[0] = b_fn(last - t);
            -G2PlusPlus::swaption_boundary(redemption, &cash, &bb)
                .ok_or("G2 critical root did not converge")?
        } else {
            G2PlusPlus::swaption_boundary(T::one(), &cash, &bb)
                .ok_or("G2 critical root did not converge")?
        };
        let y_star = muy + root;
        let gap = gap.value();
        let scale = s.notional * (-r * t).exp();
        let underlying = gap * scale;
        let (payer, receiver) = if let &[(strike, x, y)] = bonds.as_slice() {
            let width = hypot(x, y);
            let price = |call| {
                ql_vol::black76_price_with_difference(
                    T::one(),
                    strike,
                    gap,
                    width,
                    T::one(),
                    scale,
                    call,
                )
            };
            (price(true), price(false))
        } else {
            let (p, q) =
                physical_swaption_pair(&mut bonds, T::one(), gap, Z_GH9.into_iter().zip(W_GH9))?;
            (p * scale, q * scale)
        };
        let parity_error = (payer - receiver - underlying).abs();
        if [
            payer,
            receiver,
            underlying,
            sx,
            sy,
            rxy,
            fixed_corr,
            twist_corr,
            parity_error,
            y_star,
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
            zero_rate_2y_10y_correlation: fixed_corr,
            yield_twist_correlation: twist_corr,
            payer_swaption_pv: payer,
            receiver_swaption_pv: receiver,
            underlying_swap_pv: underlying,
            payer_receiver_parity_error: parity_error,
            critical_y_star_at_mean: y_star,
        })
    })
}

// Rotate the terminal bond onto the analytically integrated axis. The other
// normal then only moves the intermediate coupons, even at |rho| = 1.
fn physical_swaption_pair<T: Real>(
    bonds: &mut [(T, T, T)],
    start: T,
    gap: T,
    rule: impl IntoIterator<Item = (f64, f64)>,
) -> Result<(T, T), &'static str> {
    let (_, x, y) = bonds[bonds.len() - 1];
    let norm = hypot(x, y);
    if norm.val() > 0. {
        let (c, s) = (x / norm, y / norm);
        for (_, x, y) in bonds.iter_mut() {
            (*x, *y) = (*x * s - *y * c, *x * c + *y * s);
        }
    }
    let mut terms = Vec::with_capacity(bonds.len() + 1);
    terms.push(GaussianTerm {
        pv: start,
        vol: T::zero(),
    });
    let mut value = T::zero();
    let mut mass = 0.;
    for (z, w) in rule {
        mass += w;
        terms.truncate(1);
        for &(cash, x, y) in bonds.iter() {
            let pv = -cash * (-x * (x * 0.5 + z)).exp();
            terms.push(GaussianTerm { pv, vol: y });
        }
        let (payer, receiver) =
            gaussian_exposure_pair(&terms).map_err(|_| "G2 conditional integration failed")?;
        value += if gap.val() > 0. {
            receiver * w
        } else {
            payer * w
        };
    }
    let value = value / mass;
    Ok(if gap.val() > 0. {
        (value + gap, value)
    } else {
        (value, value - gap)
    })
}

// For independent normals X,Y, the two OU increments per unit volatility
// are x X + (rho + shift) y Y and y Y. Retain the regression shift
// separately to resolve both nearly equal speeds and opposing volatilities.
#[derive(Clone, Copy)]
pub(super) struct OuPair<T> {
    pub(super) x: T,
    pub(super) y: T,
    pub(super) shift: T,
}
impl<T: Real> OuPair<T> {
    pub(super) fn new(a: T, b: T, rho: T, t: T) -> Self {
        let da = decay_ratio(a * (t * 2.));
        let db = decay_ratio(b * (t * 2.));
        let m = (a + b) * t;
        let d = (b - a) * t;
        let (shift, residual) = if rho.val().abs() > 0.9 && d.val().abs() <= 0.25 && m.val() <= 80.
        {
            // Integrate the squared difference divided by d² as
            // exp(-m u) * 2(cosh(d u)-1)/d². Project out exp(-b t u).
            let norm = exponential_difference_square(m, d);
            let d2 = d * d;
            let cross = exponential_b(m, d, 1.);
            let orth = norm - cross * cross / db;
            (
                rho * d * cross / db,
                (T::one() - rho) * (T::one() + rho) * da + rho * rho * d2 * orth,
            )
        } else if rho.val().abs() > 0.9 && a.val().min(b.val()) * t.val() > 35. {
            // The omitted exponential terms are below exp(-70).
            let r = (b - a) / (a + b);
            (
                rho * r,
                da * ((T::one() - rho) * (T::one() + rho) + rho * rho * r * r),
            )
        } else {
            let cross = rho * decay_ratio(m);
            let slope = cross / db;
            (slope - rho, da - cross * slope)
        };
        Self {
            x: (t * residual).sqrt(),
            y: (t * db).sqrt(),
            shift,
        }
    }

    pub(super) fn average_loadings(
        &self,
        a: T,
        b: T,
        sigma: T,
        eta: T,
        rho: T,
        remaining: T,
    ) -> (T, T) {
        let (ax, common) = Self::centered_loadings(a, b, sigma, eta, rho, remaining);
        let x = ax * self.x;
        let y = (common + ax * self.shift) * self.y;
        (x, y)
    }

    // Loadings on the first state less rho times the second, and the second.
    pub(super) fn centered_loadings(a: T, b: T, sigma: T, eta: T, rho: T, remaining: T) -> (T, T) {
        let wa = decay_ratio(a * remaining);
        let wb = decay_ratio(b * remaining);
        let ax = wa * sigma;
        let by = wb * eta;
        let common = if rho.val() < -0.9 && ((b.val() - a.val()) * remaining.val()).abs() <= 0.25 {
            let d = (b - a) * remaining;
            let diff = (eta - sigma) * wa - eta * d * exponential_b(a * remaining, d, 1.);
            diff + ax * (T::one() + rho)
        } else {
            by + ax * rho
        };
        (ax, common)
    }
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
    pub fn b_fn(z: T, tau: f64) -> T {
        decay_ratio(z * tau) * tau
    }

    pub(crate) fn integrated_b_product(a: T, b: T, t: f64) -> T {
        integrated_b_product(a, b, t)
    }

    pub(crate) fn b_difference(z: T, other: T, t: f64) -> T {
        exponential_b(z, other, t)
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
        let (_, parallel, residual) = b_difference_parts(m.a, m.b, m.sigma, m.eta, t, exposure);
        (parallel, residual + (T::one() + self.rho) * cross * 2.)
    }

    pub fn v_fn(&self, t: f64) -> T {
        let diagonal = |k: T| {
            let z = k * t;
            integrated_decay_square(z) * (t * t * t)
        };
        let sum =
            self.sigma * self.sigma * diagonal(self.a) + self.eta * self.eta * diagonal(self.b);
        let cross = self.sigma * self.eta * Self::integrated_b_product(self.a, self.b, t);
        let (p, r) = self.variance_parts(t, sum, cross, |u| (0., u));
        p * p + r
    }
    pub fn a_factor<C: YieldTermStructure<T> + ?Sized>(&self, curve: &C, t: f64, big_t: f64) -> T {
        self.discount_bond(curve, t, big_t, T::zero(), T::zero())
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
        if tau == 0. {
            return T::one();
        }
        let p_u = curve.discount_factor(big_t);
        let p_t = curve.discount_factor(t);
        let adjustment = (self.v_fn(tau) - self.v_fn(big_t) + self.v_fn(t)) * 0.5;
        let exponent = adjustment - Self::b_fn(self.a, tau) * x - Self::b_fn(self.b, tau) * y;
        crate::sv_cheyette::affine_bond_value(p_t, p_u, exponent)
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
        let peak = x.val().abs().max(y.val().abs());
        if peak > 0. && !(1e-100..=1e100).contains(&peak) {
            let pair = OuPair::new(self.a, self.b, self.rho, T::from_f64(expiry));
            let (lx, ly) = pair.average_loadings(
                self.a,
                self.b,
                self.sigma * (-self.a * (start - expiry)).exp(),
                self.eta * (-self.b * (start - expiry)).exp(),
                self.rho,
                T::from_f64(maturity - start),
            );
            return hypot(lx, ly) * (maturity - start).abs();
        }
        let va = Self::b_fn(self.a * 2.0, expiry);
        let vb = Self::b_fn(self.b * 2.0, expiry);
        let cross = Self::b_fn(self.a + self.b, expiry);
        let (p, r) = self.variance_parts(expiry, x * x * va + y * y * vb, x * y * cross, |u| {
            (start - expiry + u, maturity - start)
        });
        projected_std_dev(p, r)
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
        let gap = if (p0.val() - pe.val()).abs() <= f64::EPSILON.sqrt() * pe.val()
            && (1. - strike).abs() < 0.5
        {
            (discount_growth(curve, maturity, p0, expiry, pe) + (1. - strike)) * pe
        } else {
            p0 - pe * strike
        };
        ql_vol::black76_with_difference(p0, pe * strike, gap, sp, T::one(), is_call)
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
    /// standard deviations either side of zero. Physical settlement integrates
    /// all exercise regions analytically along the terminal-bond axis. Cash
    /// settlement uses at least 64 inner nodes without a unique boundary.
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
        let start = swap.swap_times[0];
        let maturity = swap.swap_times[n_payments];
        let physical = swap.settlement == SwaptionSettlement::Physical;
        let model = self.ordered_factors();
        let initial = ois_discount.discount_factor(start) * ratios[0];
        // At tiny yields two quoted discount factors may both round to one.
        let growth = |lo, hi| {
            discount_growth(
                ibor_forward,
                lo,
                ibor_forward.discount_factor(lo),
                hi,
                ibor_forward.discount_factor(hi),
            )
        };
        if n_payments == 1
            || (physical
                && swap.strike == 0.
                && ratios[1..]
                    .iter()
                    .all(|r| r.val() == 1. && !r.has_nonzero_derivative_lanes()))
        {
            let end = ois_discount.discount_factor(maturity);
            let dcf = maturity - start;
            let redemption = swap.strike.mul_add(dcf, 1.);
            let cash = end * redemption;
            let gap = if (initial.val() - end.val()).abs() <= f64::EPSILON.sqrt() * end.val() {
                end * (growth(start, maturity) - swap.strike * dcf)
            } else {
                initial - cash
            };
            let vol = model.bond_ratio_vol(t_exp, start, maturity);
            return one_coupon_option(
                initial,
                cash,
                gap,
                ratios[0],
                vol,
                swap.is_payer,
                swap.settlement,
            ) * swap.notional;
        }
        let coupons: Vec<_> = swap
            .swap_times
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let tau = w[1] - w[0];
                if i + 1 == n_payments {
                    T::from_f64(swap.strike.mul_add(tau, 1.))
                } else {
                    T::one() - ratios[i + 1] + swap.strike * tau
                }
            })
            .collect();
        let n = n_quad.max(24);
        if physical {
            // Under the start-bond measure the start leg is constant. Bond
            // ratios use incremental loadings, including for a deferred start.
            let pair = OuPair::new(model.a, model.b, model.rho, T::from_f64(t_exp));
            let (sigma, eta) = (
                model.sigma * (-model.a * (start - t_exp)).exp(),
                model.eta * (-model.b * (start - t_exp)).exp(),
            );
            let mut bonds = Vec::with_capacity(n_payments);
            let mut gap = CashSum::new(initial);
            for (&ti, &coupon) in swap.swap_times[1..].iter().zip(&coupons) {
                let tau = ti - start;
                let flow = ois_discount.discount_factor(ti) * coupon;
                let (x, y) = pair.average_loadings(
                    model.a,
                    model.b,
                    sigma,
                    eta,
                    model.rho,
                    T::from_f64(tau),
                );
                bonds.push((flow, x * tau, y * tau));
                gap.add(-flow);
            }
            let gap = gap.value();
            if t_exp == 0.
                || bonds
                    .iter()
                    .all(|&(_, x, y)| x.val() == 0. && y.val() == 0.)
            {
                return (if swap.is_payer { gap } else { -gap }).max_val(T::zero()) * swap.notional;
            }
            let rule = gauss_legendre(n);
            let nodes = rule.nodes().iter().zip(rule.weights()).map(|(&x, &w)| {
                let z = x * 6.;
                (z, w * z.norm_pdf())
            });
            return match physical_swaption_pair(&mut bonds, initial, gap, nodes) {
                Ok((p, q)) => (if swap.is_payer { p } else { q }) * swap.notional,
                Err(_) => T::from_f64(f64::NAN),
            };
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
            let (c, s) = (dx / length, dy / length);
            for (_, x, y) in &mut bonds {
                (*x, *y) = (*x * s - *y * c, *x * c + *y * s);
            }
        }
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
            let value = {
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
            y -= residual / slope;
        }
        let (residual, _) = residual_and_slope(y);
        (y.all_lanes_finite()
            && residual.all_lanes_finite()
            && residual.val().abs() <= 1e-11 * start.val().abs().max(1.0))
        .then_some(y)
    }
}

// A single floating coupon and its fixed leg exchange two bonds.
// The par-yield annuity differs from the physical one by the basis ratio.
fn one_coupon_option<T: Real>(
    asset: T,
    cash: T,
    gap: T,
    basis: T,
    vol: T,
    payer: bool,
    settlement: SwaptionSettlement,
) -> T {
    let v = ql_vol::black76_with_difference(asset, cash, gap, vol, T::one(), payer);
    match settlement {
        SwaptionSettlement::Physical => v,
        SwaptionSettlement::CashParYield => v / basis,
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
            let (d0, d1) = (
                ois_discount.discount_factor(w[0]),
                ois_discount.discount_factor(w[1]),
            );
            let (f0, f1) = (
                ibor_forward.discount_factor(w[0]),
                ibor_forward.discount_factor(w[1]),
            );
            if !(d0.val() / d1.val()).is_normal() || !(f0.val() / f1.val()).is_normal() {
                return (log_discount_ratio(ibor_forward, w[0], f0, w[1], f1)
                    - log_discount_ratio(ois_discount, w[0], d0, w[1], d1))
                .exp();
            }
            let d = d0 / d1;
            let f = f0 / f1;
            // Exact unit primal and zero forward jets for a shared curve.
            if f.val() < 0.5 * d.val() {
                f / d
            } else {
                T::one() + (f - d) / d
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
    let rate = floating / annuity;
    let mut discount = start;
    let mut cash_annuity = T::zero();
    for w in times.windows(2) {
        let tau = w[1] - w[0];
        discount /= T::one() + rate * tau;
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
            model.a + (model.b - model.a) * weight / variance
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
            self.rho * Self::b_fn(self.a + self.b, t) / sx
        };
        let residual = (sy - syx) * (sy + syx);
        let orth = if residual.val() > 1e-5 * sy.val() * sy.val() {
            residual.sqrt()
        } else {
            // Different reversions still give distinct states under a single
            // Brownian driver. Center B(b-a,u) before squaring its loading.
            let gap = self.b - self.a;
            let twice = self.a * 2.;
            let mean = Self::b_difference(twice, gap, t) / Self::b_fn(twice, t);
            let mut variance = T::zero();
            integrate_loadings(self.a.val(), t, |u, w| {
                let d = Self::b_fn(gap, u) - mean;
                variance += d * d * (-twice * u).exp() * w;
            });
            let parallel = self.rho * gap * variance.sqrt();
            projected_std_dev(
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
        self.sigma.abs() * Self::b_fn(self.a * 2.0, t).sqrt()
    }
    pub fn sigma_y(&self, t: f64) -> T {
        self.eta.abs() * Self::b_fn(self.b * 2.0, t).sqrt()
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
            self.c = x / length;
            self.s = y / length;
        }
        self
    }

    fn draw(&self, z: f64, u: f64) -> (T, T) {
        let x = self.c * z - self.s * u;
        let y = self.s * z + self.c * u;
        (self.sx * x, self.syx * x + self.syy * y)
    }

    fn coordinates(&self, x: T, y: T) -> (T, T) {
        let z = x / self.sx;
        let u = if self.syy.val() == 0. {
            T::zero()
        } else {
            (y - self.syx * z) / self.syy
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
                let h = a / (a - b);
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
                    let mean = ois_discount.discount_factor(u) / terminal_df;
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
                    let asset = bond(i) * remaining_basis[i];
                    let cash = T::from_f64(bermudan.strike.mul_add(terminal - remaining[i], 1.));
                    one_coupon_option(
                        asset,
                        cash,
                        asset - cash,
                        remaining_basis[i],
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
                    pv = from_hold + (from_exercise - from_hold) * (take / total);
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
/// Fong–Vasicek (1991) under the pricing measure with instantaneous correlation
/// rho. The bond is exp(A − B r + C v), so its variance duration is −C.
/// The continuously compounded yield at zero maturity is the short rate.
/// The fixed-step approximation assumes a finite exponential moment.
pub fn price_fong_vasicek_stochastic_vol_bond<T: Real>(
    s: &FongVasicekStochVolShortRateSpec<T>,
) -> FongVasicekStochVolShortRateReport<T> {
    let t = s.maturity_tau;
    let at = s.rate_mean_reversion_alpha * t;
    let gt = s.vol_mean_reversion_gamma * t;
    let xi = s.vol_of_vol_xi * t * t;
    let vbar = s.long_run_variance_v_bar.max_val(T::zero());
    let v0 = s.initial_variance_v0;
    let (initial, drift) = mean_reverting_weights(at);
    let b = initial * t;
    let mean_rate = initial * s.initial_short_rate_r0 + drift * s.long_run_rate_r_bar;
    let gaussian = integrated_decay_square(at) * 0.5;

    // In units of maturity, c=C/t³ satisfies
    // c' = b²/2 − gamma*t*c + N, N=xi*c*(xi*c/2 − rho*b).
    // Exponential RK4 integrates the linear decay exactly, including stiff
    // variance reversion. The weights integrate a quadratic forcing per step.
    const STEPS: usize = 64;
    const H: f64 = 1. / STEPS as f64;
    let x = gt * H;
    let half = (-x * 0.5).exp();
    let q = decay_ratio(x * 0.5) * (0.5 * H);
    let [m0, m1, m2, ..] = exponential_moments(x);
    let w0 = (m2 * 2. - m1) * H;
    let wh = (m1 - m2) * (2. * H);
    let w1 = (m0 - m1 * 3. + m2 * 2.) * H;
    let loading = |u: f64| decay_ratio(at * u) * u;
    let forcing = |b: T, c: T| {
        let z = xi * c;
        let n = z * (z * 0.5 - s.correlation_rho * b);
        (b * b * 0.5 + n, n)
    };
    let mut c = T::zero();
    let mut nonlinear = T::zero();
    let mut integral = T::zero();
    let mut b0 = T::zero();
    for i in 0..STEPS {
        let bh = loading((i as f64 + 0.5) * H);
        let b1 = loading((i + 1) as f64 * H);
        let (f1, n1) = forcing(b0, c);
        let c2 = half * c + q * f1;
        let (f2, n2) = forcing(bh, c2);
        let c3 = half * c + q * f2;
        let (f3, n3) = forcing(bh, c3);
        let c4 = half * c2 + q * (f3 * 2. - f1);
        let (f4, n4) = forcing(b1, c4);
        integral += (c + (c2 + c3) * 2. + c4) * (H / 6.);
        nonlinear += (n1 + (n2 + n3) * 2. + n4) * (H / 6.);
        c = half * half * c + w0 * f1 + wh * (f2 + f3) + w1 * f4;
        b0 = b1;
    }
    // c(1) + gamma*t*integral(c) = Gaussian contribution + integral(N).
    // Recover the larger term by subtraction so zero reversions are exact.
    let target = if gt.val() < 0.5 {
        let target = gt * integral;
        c = gaussian + nonlinear - target;
        target
    } else {
        gaussian + nonlinear - c
    };
    let y = mean_rate - (v0 * c + vbar * target) * t * t;
    let premium = ((v0 - vbar) * c + vbar * nonlinear) * t * t;
    let c = c * t * t * t;
    FongVasicekStochVolShortRateReport {
        zero_coupon_bond_price: (-y * t).exp(),
        continuously_compounded_yield: y,
        riccati_rate_loading_b: b,
        riccati_variance_loading_c: c,
        riccati_intercept_a: (vbar * target * t * t - drift * s.long_run_rate_r_bar) * t,
        rate_duration_dr: b,
        volatility_duration_dv: -c,
        vasicek_constant_vol_bond_price: ((vbar * gaussian * t * t - mean_rate) * t).exp(),
        stochastic_vol_convexity_premium_bps: premium * 1e4,
    }
}

/// Nine-node approximation inspired by Hunt, Kennedy and Pelsser (2000).
/// The smile tilt preserves each forward mean. The backward step mixes the
/// current node with the unconditional grid mean. This approximates dependence
/// and does not calibrate a full terminal-bond numeraire from digital prices.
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
    let r = hypot(x, T::from_f64(1e-6));
    if x.val() < 0. {
        T::from_f64(0.5e-12) / (r - x)
    } else {
        x * 0.5 + r * 0.5
    }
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
        let ti = s.fixing_times[i].max_val(T::zero());
        let tprev = if i == 0 {
            T::zero()
        } else {
            s.fixing_times[i - 1]
        };
        let dt = (ti - tprev).max_val(T::zero());
        dts.push(dt);
        let scale = (-mean_rev_abs * ti).exp();
        let vol_sqrt_ti_scale = vol * ti.sqrt() * scale;
        let mut rates = Z_GH9.map(|z| vol_sqrt_ti_scale * z + eta * (0.5 * (z * z - 1.)));
        // Normalize the shape, then multiply by the forward. This also
        // defines the smooth zero-forward limit.
        let peak = rates
            .iter()
            .map(|r| r.val())
            .fold(f64::NEG_INFINITY, f64::max);
        let mut norm = T::zero();
        for (rate, w) in rates.iter_mut().zip(W_GH9) {
            *rate = (*rate - peak).exp();
            norm += *rate * w;
        }
        let logistic = |x: T| {
            let tail = if x.val() < 0. { x.exp() } else { (-x).exp() };
            if x.val() < 0. {
                tail / (T::one() + tail)
            } else {
                T::one() / (T::one() + tail)
            }
        };
        let mut conserved = T::zero();
        let mut p = T::zero();
        let mut cap = T::zero();
        let mut fracs = [T::zero(); 9];
        for k in 0..9 {
            let l = f * (rates[k] / norm);
            conserved += T::from_f64(W_GH9[k]) * l;
            let in_low = logistic((l - s.range_lower) * 80.);
            let in_high = logistic((s.range_upper - l) * 80.);
            let frac_k = in_low * in_high;
            fracs[k] = frac_k;
            p += T::from_f64(W_GH9[k]) * frac_k;
            cap += T::from_f64(W_GH9[k]) * hk_smooth_pos(l - f);
        }
        max_err = max_err.max_val((conserved - f).abs());
        fractions.push(p);
        node_fracs.push(fracs);
        let gross = f.mul_add(dt, T::one());
        dfs[i + 1] = dfs[i]
            / if gross.val() > 0. {
                gross
            } else {
                T::one() + f.max_val(T::from_f64(-0.99)) * dt
            };
        caplets.push(dfs[i + 1] * dt * cap);
    }
    let mut noncall = T::zero();
    for i in 0..n {
        noncall += dfs[i + 1] * s.accrual_coupon_rate * dts[i] * fractions[i];
    }
    // The final coupon has no remaining continuation to call.
    let mut next = if n > 0 {
        let amount = dfs[n] * dts[n - 1] * s.accrual_coupon_rate;
        node_fracs[n - 1].map(|p| amount * p)
    } else {
        [T::zero(); 9]
    };
    for i in (0..n.saturating_sub(1)).rev() {
        let dt = dts[i];
        let mut avg = T::zero();
        for k in 0..9 {
            avg += T::from_f64(W_GH9[k]) * next[k];
        }
        let rho = (-mean_rev_abs * dts[i + 1]).exp();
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
    callable = if n < 2 {
        noncall
    } else {
        callable.min_val(noncall).max_val(T::zero())
    };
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
