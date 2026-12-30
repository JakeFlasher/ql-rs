//! Independent square-root credit and liquidity intensities with face-value
//! recovery at default. A positive liquidity intensity discounts cash; it is
//! not another default event.
use crate::{credit_curves::quotient_change, dated_affine_survival::nested_exp_cash};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::{
    CirRiccatiError, cir_riccati, gauss_kronrod_integrate_report_with_relative_tol,
    ou_moments::exponential_moment_values,
};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoCoxAffineDefaultSpec<T: Real = f64> {
    pub risk_free_rate: T,
    pub base_default_hazard: T,
    pub initial_credit_intensity_y0: T,
    pub credit_kappa: T,
    pub credit_theta: T,
    pub credit_sigma: T,
    pub initial_liquidity_intensity_z0: T,
    pub liquidity_kappa: T,
    pub liquidity_theta: T,
    pub liquidity_sigma: T,
    pub recovery_rate: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoCoxAffineDefaultReport<T: Real = f64> {
    pub survival_probability: T,
    pub liquidity_discount_factor: T,
    pub defaultable_zero_coupon_price: T,
    pub recovery_leg_pv: T,
    pub risky_corporate_bond_price: T,
    pub total_yield_spread_bps: T,
    pub pure_credit_spread_bps: T,
    pub pure_liquidity_spread_bps: T,
    pub credit_spread_fraction: T,
}
#[derive(Debug, Error)]
pub enum LandoCoxError {
    #[error("invalid affine intensity, recovery, rate, or horizon")]
    InvalidInput,
    #[error(
        "at zero maturity the spread share has no derivative in the initially zero intensity direction"
    )]
    UnidentifiedFraction,
    #[error("unrepresentable affine credit cash or risk")]
    Numerical,
    #[error(transparent)]
    Affine(#[from] CirRiccatiError),
    #[error(transparent)]
    Quadrature(#[from] ql_math::MathError),
}
type Result<T> = std::result::Result<T, LandoCoxError>;
fn finite<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(LandoCoxError::Numerical)
}
fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0. && !x.has_nonzero_derivative_lanes()
}
fn of(x: f64) -> Wide {
    Wide::from_f64(x)
}

// Contributions are kept separate through any opposing short rate and the
// requested output scale. A mean hazard can round to zero while its time
// integral, quoted basis points, or loss of principal remains representable.
type Part<T> = (Wide, [T; 4]);
fn scalar<T: Real>(x: T) -> Part<T> {
    (of(1.), [x, T::one(), T::one(), T::one()])
}
fn val<T: Real>(p: &Part<T>) -> Wide {
    p.1.iter().fold(p.0, |v, x| v * x.val())
}
fn sum_w<T: Real>(p: &[Part<T>]) -> Wide {
    let (mut h, mut l) = (Wide::ZERO, Wide::ZERO);
    for term in p {
        let x = val(term);
        let z = h + x;
        l = l + if h.exp2 >= x.exp2 {
            (h - z) + x
        } else {
            (x - z) + h
        };
        h = z;
    }
    h + l
}
fn amount<T: Real, const N: usize>(parts: [Part<T>; N], time: T, scale: Wide) -> Result<T> {
    finite(ql_ad::sum_products(
        &parts.map(|(w, [a, b, c, d])| (w * scale, [a, b, c, d, time])),
    ))
}
fn null<T: Real>(p: &[Part<T>]) -> bool {
    p.iter()
        .all(|(w, f)| w.is_zero() || f.iter().any(|&a| passive_zero(a)))
}
#[derive(Clone, Copy)]
struct Factor<T> {
    x: T,
    k: T,
    theta: T,
    sigma: T,
}
#[derive(Clone, Copy)]
struct State<T> {
    mean: [Part<T>; 2],
    forward: [Part<T>; 2],
    drift_after_time: Option<Part<T>>,
}
impl<T: Real> Factor<T> {
    fn flat(self) -> Option<T> {
        if passive_zero(self.x) && (passive_zero(self.theta) || passive_zero(self.k)) {
            return Some(T::zero());
        }
        let at_mean = self.x.val() == self.theta.val()
            && ((!self.x.has_nonzero_derivative_lanes()
                && !self.theta.has_nonzero_derivative_lanes())
                || self.x.shares_recorded_node(&self.theta));
        (passive_zero(self.sigma) && (passive_zero(self.k) || at_mean)).then_some(self.x)
    }
    fn state(self, t: T) -> Result<State<T>> {
        let zero = scalar(T::zero());
        let one = T::one();
        let unit = of(1.);
        if let Some(x) = self.flat() {
            return Ok(State {
                mean: [scalar(x), zero],
                forward: [scalar(x), zero],
                drift_after_time: Some(zero),
            });
        }
        let (u, v) = (self.k * t, self.sigma * t);
        if u.all_lanes_finite() && v.all_lanes_finite() {
            // B(t)/t and ∫B/t² are the unit-time dimensionless coefficients.
            let c = cir_riccati(u, v, one)?;
            Ok(State {
                mean: [
                    (unit, [self.x, c.b, one, one]),
                    (unit, [self.k, self.theta, t, c.integral]),
                ],
                forward: [
                    (unit, [self.x, c.b_prime, one, one]),
                    (unit, [self.k, self.theta, t, c.b]),
                ],
                drift_after_time: Some((unit, [self.k, self.theta, c.integral, one])),
            })
        } else {
            let c = cir_riccati(self.k, self.sigma, t)?;
            let inv = one / t;
            Ok(State {
                mean: [
                    (unit, [self.x, c.b, inv, one]),
                    (unit, [self.k, self.theta, c.integral, inv]),
                ],
                forward: [
                    (unit, [self.x, c.b_prime, one, one]),
                    (unit, [self.k, self.theta, c.b, one]),
                ],
                drift_after_time: None,
            })
        }
    }
}
fn fraction<T: Real, const N: usize, const M: usize>(
    c: [Part<T>; N],
    l: [Part<T>; M],
) -> Result<T> {
    let wc = sum_w(&c);
    let wl = sum_w(&l);
    if wc.is_zero() && wl.is_zero() {
        return Ok(T::one());
    }
    if null(&l) {
        return Ok(T::one());
    }
    if null(&c) {
        return Ok(T::zero());
    }
    let scale = of(1.).scale_exp2(-if (wc - wl).hi < 0. { wl.exp2 } else { wc.exp2 });
    let c = amount(c, T::one(), scale)?;
    let l = amount(l, T::one(), scale)?;
    // Form the small ratio; avoid manufacturing risk from credit/credit.
    if c.val() > l.val() {
        let y = l / c;
        finite(T::one() - y / (T::one() + y))
    } else {
        let y = c / l;
        finite(y / (T::one() + y))
    }
}
// None denotes an exponential smaller than even a second-order f64 jet
// times the finite monetary factors can restore. Never floor S to price spreads.
fn log_factor<T: Real, const N: usize>(rates: [Part<T>; N], t: T) -> Result<Option<T>> {
    if (sum_w(&rates) * t.val() - of(1e6)).hi > 0. {
        return Ok(None);
    }
    Ok(Some(amount(rates, t, of(-1.))?))
}
fn factor<T: Real, const N: usize>(rates: [Part<T>; N], t: T) -> Result<T> {
    let Some(log) = log_factor(rates, t)? else {
        return Ok(T::zero());
    };
    exp_amount(log, Wide::from_log_product(1., log.val()))
}
fn exp_amount<T: Real>(log: T, e: Wide) -> Result<T> {
    if T::derivative_order() > 2 {
        return finite(nested_exp_cash(
            T::one(),
            e,
            log - log.val(),
            Wide::ZERO,
            T::zero(),
        ));
    }
    finite(T::lift_jet2_fn(&[log], e.to_f64(), |_| e, |_, _| e))
}
fn exp_units<T: Real>(log: T) -> Result<(Wide, T)> {
    let e = Wide::from_log_product(1., log.val());
    if !e.hi.is_finite() {
        return Err(LandoCoxError::Numerical);
    }
    let per = of(1.).scale_exp2(e.exp2);
    let z = e.scale_exp2(-e.exp2);
    Ok((per, exp_amount(log, z)?))
}

fn recovered_loss<T: Real>(log: Option<T>, recovery: T) -> Result<T> {
    let Some(log) = log else {
        return Ok(recovery);
    };
    let e = Wide::from_log_product(1., log.val());
    let loss = of(-log.val().exp_m1());
    if T::derivative_order() > 2 {
        return finite(nested_exp_cash(
            recovery,
            loss,
            T::zero(),
            -e,
            log - log.val(),
        ));
    }
    let slope = -e * recovery.val();
    finite(T::lift_jet2_fn(
        &[log, recovery],
        (loss * recovery.val()).to_f64(),
        |i| if i == 0 { slope } else { loss },
        |i, j| match (i, j) {
            (0, 0) => slope,
            (1, 1) => Wide::ZERO,
            _ => -e,
        },
    ))
}

// Flat credit λ and funding f. The leg is R λ A for A=∫exp(−(λ+f)t)dt.
// Differentiate the integral before evaluating it. The ratio (1−Q)/(λ+f)
// would lose the tiny terminal density in its time and credit derivatives.
fn flat_recovery<T: Real>(s: &LandoCoxAffineDefaultSpec<T>, x: T, z: T, total: Wide) -> Result<T> {
    let psi = s.base_default_hazard;
    let r = s.risk_free_rate;
    let lambda = of(psi.val()) + of(x.val());
    let funding = of(r.val()) + of(z.val());
    let t = of(s.maturity.val());
    let u = (total * t).to_f64();
    let q = Wide::from_log_product(1., -u);
    let rr = s.recovery_rate;
    if T::derivative_order() > 2 {
        let dc = (psi - psi.val()) + (x - x.val());
        let df = (r - r.val()) + (z - z.val());
        let du = T::sum_products(&[
            (of(1.), [dc + df, s.maturity]),
            (total, [s.maturity - s.maturity.val(), T::one()]),
        ]);
        if u.abs() <= 1. {
            let a = ql_math::ou_moments::decay_ratio(du + u);
            return finite(T::sum_products(
                &[psi, x].map(|h| (of(1.), [h, s.maturity, rr, a])),
            ));
        }
        // R λ/(λ+f) (1 − exp(−u)). Form the share change from f dλ − λ df
        // so the terminal density survives even at zero funding.
        let share = lambda / total;
        let first = T::sum_products(&[(funding / total / total, [dc]), (-share / total, [df])]);
        let delta = quotient_change(first, dc + df, total);
        let weight = T::sum_products(&[(share, [rr, T::one()]), (of(1.), [rr, delta])]);
        return finite(nested_exp_cash(weight, of(1.) - q, T::zero(), -q, -du));
    }
    let tq = t * q;
    // Moments of order 0, 1, 2. Integrate by parts away from zero.
    let (a, b, c) = if u.abs() <= 1. {
        let m3 = exponential_moment_values(u)[3];
        let c = t * t * t * (q + total * t * m3) / 3.;
        let b = (t * tq + total * c) * 0.5;
        (tq + total * b, b, c)
    } else {
        let a = (of(1.) - q) / total;
        let b = (a - tq) / total;
        (a, b, (b * 2. - t * tq) / total)
    };
    let value = lambda * a;
    let grad = [tq + funding * b, -lambda * b, lambda * q];
    let cross = ((lambda - funding) * c - t * tq) * 0.5;
    let hess = [
        [-t * tq - funding * c, cross, q * (of(1.) - lambda * t)],
        [cross, lambda * c, -lambda * tq],
        [q * (of(1.) - lambda * t), -lambda * tq, -lambda * total * q],
    ];
    // Both credit components and both funding components share sensitivities.
    let axis = [0, 0, 1, 1, 2, 3];
    finite(T::lift_jet2_fn(
        &[psi, x, r, z, s.maturity, rr],
        (value * rr.val()).to_f64(),
        |i| {
            if axis[i] == 3 {
                value
            } else {
                grad[axis[i]] * rr.val()
            }
        },
        |i, j| match (axis[i], axis[j]) {
            (3, 3) => Wide::ZERO,
            (3, k) | (k, 3) => grad[k],
            (a, b) => hess[a][b] * rr.val(),
        },
    ))
}

fn recovery<T: Real>(
    s: &LandoCoxAffineDefaultSpec<T>,
    d: Factor<T>,
    l: Factor<T>,
    credit: [Part<T>; 3],
    liquidity: [Part<T>; 2],
) -> Result<T> {
    if passive_zero(s.recovery_rate) {
        return Ok(T::zero());
    }
    let t = s.maturity;
    let r = s.risk_free_rate;
    let psi = s.base_default_hazard;
    let flat_liquidity = l.flat();
    if passive_zero(r) && flat_liquidity.is_some_and(passive_zero) {
        return recovered_loss(log_factor(credit, t)?, s.recovery_rate);
    }
    let flat_credit = d.flat();
    let rates = [
        scalar(r),
        credit[0],
        credit[1],
        credit[2],
        liquidity[0],
        liquidity[1],
    ];
    let a = sum_w(&rates);
    if let (Some(x), Some(z)) = (flat_credit, flat_liquidity) {
        return flat_recovery(s, x, z, a);
    }
    let horizon = a * t.val();
    // With Q discounted survival, ∫hQ = 1−Q(T)−∫(r+f_liq)Q. This protects
    // small credit derivatives after one decay time when credit dominates.
    // A CIR forward is bounded by max(x,θ) since B′ + κB ≤ 1.
    let credit_floor = of(psi.val()) + of(flat_credit.map_or(0., Real::val));
    let funding_cap =
        of(r.val()) + of(flat_liquidity.map_or(l.x.val().max(l.theta.val()), Real::val));
    let complement = (horizon - of(1.)).hi > 0. && (credit_floor - funding_cap).hi >= 0.;
    // At zero funding, drift and diffusion the credit-only value is exact.
    // Integrate Q−S to keep the funding risk, including live zero CIR inputs.
    let correction = !complement
        && r.val() == -l.x.val()
        && (l.k.val() == 0. || l.theta.val() == l.x.val())
        && (l.sigma.val() == 0. || l.x.val() == 0.);
    // A single maturity-wide rule may entirely miss the front-loaded loss.
    // Split on the fastest credit/liquidity timescale, at either end for
    // negative rates; each subproblem estimates error on its own cash scale.
    let scale = |x: Factor<T>| {
        x.flat().map_or_else(
            || {
                x.x.val()
                    .max(x.theta.val())
                    .max(x.k.val())
                    .max(x.sigma.val())
            },
            Real::val,
        )
    };
    let fastest = r.val().abs().max(psi.val()).max(scale(d)).max(scale(l));
    let extent = of(t.val()) * fastest;
    let levels = if extent.is_zero() {
        0
    } else {
        (extent.exp2 - 1).max(0)
    };
    if levels > 1070 {
        return Err(LandoCoxError::Numerical);
    }
    let mut cut = vec![0., 1.];
    for j in 1..=levels as i32 {
        let z = 2f64.powi(-j);
        cut.push(z);
        if r.val() < 0. && 1. - z < 1. {
            cut.push(1. - z);
        }
    }
    cut.sort_by(f64::total_cmp);
    cut.dedup();
    let mut budget = 120000usize;
    let (mut value, mut rem) = (T::zero(), T::zero());
    for window in cut.windows(2) {
        let start = window[0];
        let width = window[1] - start;
        let at = |q: f64| -> Result<T> {
            let v = t * width.mul_add(q, start);
            let d = d.state(v)?;
            let l = l.state(v)?;
            let rates = [
                scalar(r),
                scalar(psi),
                d.mean[0],
                d.mean[1],
                l.mean[0],
                l.mean[1],
            ];
            let Some(log) = log_factor(rates, v)? else {
                return Ok(T::zero());
            };
            let (unit, mut e) = exp_units(log)?;
            if correction {
                let funding = amount([rates[0], rates[4], rates[5]], v, of(1.))?;
                e *= -funding.exp_m1();
            }
            let source = if complement {
                [scalar(r), l.forward[0], l.forward[1]]
            } else {
                [scalar(psi), d.forward[0], d.forward[1]]
            };
            let cash = source
                .map(|(w, [a, b, c, k])| (w * unit * width, [a, b, c, k, t, s.recovery_rate, e]));
            finite(ql_ad::sum_products(&cash))
        };
        let mut cause = None;
        let report = gauss_kronrod_integrate_report_with_relative_tol(
            |u| {
                at(u).unwrap_or_else(|e| {
                    cause = Some(e);
                    T::from_f64(f64::NAN)
                })
            },
            0.,
            1.,
            1e-14 / (cut.len() - 1) as f64,
            1e-13,
            budget,
        );
        if let Some(e) = cause {
            return Err(e);
        }
        let report = report?;
        budget -= report.evaluations;
        let add = report.value;
        let next = value + add;
        rem += if value.val().abs() >= add.val().abs() {
            (value - next) + add
        } else {
            (add - next) + value
        };
        value = next;
    }
    let leg = value + rem;
    if complement {
        finite(recovered_loss(log_factor(rates, t)?, s.recovery_rate)? - leg)
    } else if correction {
        finite(recovered_loss(log_factor(credit, t)?, s.recovery_rate)? + leg)
    } else {
        finite(leg)
    }
}

/// Prices per unit face. Yield spreads refer to promised zero-coupon cash,
/// not yields on the recovered price. When both initial intensities vanish,
/// their mean-reversion drifts determine the right-hand fraction at maturity
/// zero. With neither source of spread, the display convention is one.
pub fn try_evaluate_lando_cox_affine_default_and_liquidity_decomposition<T: Real>(
    s: &LandoCoxAffineDefaultSpec<T>,
) -> Result<LandoCoxAffineDefaultReport<T>> {
    ql_ad::TapeScope::rollback_on_err(|| evaluate(s))
}

fn evaluate<T: Real>(s: &LandoCoxAffineDefaultSpec<T>) -> Result<LandoCoxAffineDefaultReport<T>> {
    if !s.risk_free_rate.all_lanes_finite()
        || !(0. ..=1.).contains(&s.recovery_rate.val())
        || !s.recovery_rate.all_lanes_finite()
        || [
            s.base_default_hazard,
            s.initial_credit_intensity_y0,
            s.credit_kappa,
            s.credit_theta,
            s.credit_sigma,
            s.initial_liquidity_intensity_z0,
            s.liquidity_kappa,
            s.liquidity_theta,
            s.liquidity_sigma,
            s.maturity,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() < 0.)
    {
        return Err(LandoCoxError::InvalidInput);
    }
    let d = Factor {
        x: s.initial_credit_intensity_y0,
        k: s.credit_kappa,
        theta: s.credit_theta,
        sigma: s.credit_sigma,
    };
    let l = Factor {
        x: s.initial_liquidity_intensity_z0,
        k: s.liquidity_kappa,
        theta: s.liquidity_theta,
        sigma: s.liquidity_sigma,
    };
    let t = s.maturity;
    let r = s.risk_free_rate;
    let cd = d.state(t)?;
    let lq = l.state(t)?;
    let r = scalar(r);
    let psi = scalar(s.base_default_hazard);
    let [c1, c2] = cd.mean;
    let [l1, l2] = lq.mean;
    let credit = [psi, c1, c2];
    let liq = [l1, l2];
    let all = [psi, c1, c2, l1, l2];
    let rec = recovery(s, d, l, credit, liq)?;
    let mut share = None;
    if s.base_default_hazard.val() == 0.
        && d.x.val() == 0.
        && l.x.val() == 0.
        && let (Some(c), Some(lc)) = (cd.drift_after_time, lq.drift_after_time)
    {
        // Both hazard means start at order τ. Cancel it before computing
        // the share; retain any *live* zero initial-state terms divided by τ.
        if [s.base_default_hazard, d.x, l.x]
            .into_iter()
            .all(passive_zero)
        {
            share = Some(fraction([c], [lc])?);
        } else if t.val() == 0. {
            return Err(LandoCoxError::UnidentifiedFraction);
        } else {
            let inv = of(1.) / t.val();
            let unit = of(1.).scale_exp2(inv.exp2);
            let m = inv.scale_exp2(-inv.exp2);
            let iv = finite(if T::derivative_order() > 2 {
                let dt = t - t.val();
                let first = T::sum_products(&[(-m / t.val(), [dt])]);
                quotient_change(first, dt, of(t.val())) + m.to_f64()
            } else {
                T::lift_jet2_fn(
                    &[t],
                    m.to_f64(),
                    |_| -m / t.val(),
                    |_, _| m * 2. / t.val() / t.val(),
                )
            })?;
            let divide = |(w, mut factors): Part<T>| {
                factors[3] = iv;
                (w * unit, factors)
            };
            share = Some(fraction([divide(psi), divide(c1), c], [divide(l1), lc])?);
        }
    }
    let share = match share {
        Some(x) => x,
        None => fraction(credit, liq)?,
    };
    Ok(LandoCoxAffineDefaultReport {
        survival_probability: factor(credit, t)?,
        liquidity_discount_factor: factor(liq, t)?,
        defaultable_zero_coupon_price: factor([r, psi, c1, c2], t)?,
        recovery_leg_pv: rec,
        risky_corporate_bond_price: finite(factor([r, psi, c1, c2, l1, l2], t)? + rec)?,
        total_yield_spread_bps: amount(all, T::one(), of(1e4))?,
        pure_credit_spread_bps: amount(credit, T::one(), of(1e4))?,
        pure_liquidity_spread_bps: amount(liq, T::one(), of(1e4))?,
        credit_spread_fraction: share,
    })
}
/// Compatibility entry point; invalid inputs or unrepresentable results are
/// reported as NaNs. Use the checked variant when the error distinction matters.
pub fn evaluate_lando_cox_affine_default_and_liquidity_decomposition<T: Real>(
    s: &LandoCoxAffineDefaultSpec<T>,
) -> LandoCoxAffineDefaultReport<T> {
    try_evaluate_lando_cox_affine_default_and_liquidity_decomposition(s).unwrap_or_else(|_| {
        let n = T::from_f64(f64::NAN);
        LandoCoxAffineDefaultReport {
            survival_probability: n,
            liquidity_discount_factor: n,
            defaultable_zero_coupon_price: n,
            recovery_leg_pv: n,
            risky_corporate_bond_price: n,
            total_yield_spread_bps: n,
            pure_credit_spread_bps: n,
            pure_liquidity_spread_bps: n,
            credit_spread_fraction: n,
        }
    })
}
