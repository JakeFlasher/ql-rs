//! Discrete geometric-average-price options with fixed observations in log units.
use crate::{
    Complex, ForwardStartError, ForwardStartIntegration, HestonParams,
    forward_heston::{exp_difference, fourier},
    ptd_heston_and_asian::{discrete_asian_black, discrete_asian_log_mgf},
};
mod average_strike;
pub use average_strike::GeometricHestonAverageStrike;
use ql_ad::Real;
use ql_math::{sample_moments::OrderedSum, scaled_math::log_ratio};

#[derive(Clone, Copy, Debug)]
pub struct GeometricHestonAsian<'a> {
    pub spot: f64,
    pub strike: f64,
    pub expiry_time: f64,
    pub payment_time: f64,
    pub discount_expiry: f64,
    pub discount_payment: f64,
    pub observed_count: usize,
    /// Sum of log observed price levels, not the log of a floating-point product.
    pub observed_log_sum: f64,
    pub fixing_times: &'a [f64],
    /// For each unobserved fixing, log(F(0,tᵢ)/spot) from the deterministic carry curves.
    pub fixing_log_carries: &'a [f64],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometricHestonPrice {
    pub price: f64,
    /// Undiscounted expectation of the realized geometric average.
    pub mean_average: f64,
    /// Quadrature estimate in payment-date discounted units, not a certified bound.
    pub estimated_error: f64,
    pub evaluations: usize,
}

impl GeometricHestonAsian<'_> {
    fn check_terms(&self, cfg: ForwardStartIntegration) -> Result<usize, ForwardStartError> {
        let ts = self.fixing_times;
        let n = self
            .observed_count
            .checked_add(ts.len())
            .ok_or(ForwardStartError::InvalidInput)?;
        if n == 0
            || ts.len() != self.fixing_log_carries.len()
            || !self.observed_log_sum.is_finite()
            || (self.observed_count == 0 && self.observed_log_sum != 0.)
            || !self.strike.is_finite()
            || self.strike < 0.
            || !self.expiry_time.is_finite()
            || self.expiry_time < 0.
            || !self.payment_time.is_finite()
            || self.payment_time < self.expiry_time
            || [
                self.discount_expiry,
                self.discount_payment,
                cfg.abs_tolerance,
            ]
            .iter()
            .any(|&v| !v.is_finite() || v <= 0.)
            || !cfg.rel_tolerance.is_finite()
            || cfg.rel_tolerance < 0.
            || cfg.max_evaluations == 0
            || (self.expiry_time == 0. && self.discount_expiry != 1.)
            || (self.expiry_time == self.payment_time
                && self.discount_expiry != self.discount_payment)
            || ts.windows(2).any(|p| p[0] > p[1])
            || ts.iter().zip(self.fixing_log_carries).any(|(&t, &l)| {
                !t.is_finite()
                    || t < 0.
                    || t > self.expiry_time
                    || !l.is_finite()
                    || (t == 0. && l != 0.)
            })
            || ts
                .windows(2)
                .zip(self.fixing_log_carries.windows(2))
                .any(|(t, c)| t[0] == t[1] && c[0] != c[1])
            || (!ts.is_empty() && (!self.spot.is_finite() || self.spot <= 0.))
        {
            return Err(ForwardStartError::InvalidInput);
        }
        Ok(n)
    }

    /// Average all recorded and remaining observations with equal weights,
    /// then take the positive part. Time zero in the remaining schedule means
    /// today's spot; an actual print can instead be included in the observed log sum.
    pub fn price(
        &self,
        p: &HestonParams<f64>,
        is_call: bool,
        cfg: ForwardStartIntegration,
    ) -> Result<GeometricHestonPrice, ForwardStartError> {
        let ts = self.fixing_times;
        let n = self.check_terms(cfg)?;
        let anchor = if ts.is_empty() { 1.0 } else { self.spot };
        let mut carry = average_log_carry(
            anchor,
            self.observed_count,
            self.observed_log_sum,
            self.fixing_log_carries,
        );
        let dynamic = ts.last().is_some_and(|&t| t > 0.);
        if dynamic
            && ([p.v0, p.theta, p.kappa, p.sigma_v]
                .iter()
                .any(|&x| !x.is_finite() || x < 0.)
                || !(-1.0..=1.0).contains(&p.rho))
        {
            return Err(ForwardStartError::InvalidInput);
        }
        let (var, cv_mean) = if dynamic {
            discrete_asian_black(p, n, ts)
        } else {
            (0., 0.)
        };
        let stochastic =
            dynamic && p.sigma_v != 0. && !(p.v0 == 0. && (p.kappa == 0. || p.theta == 0.));
        let lm = if stochastic {
            let z = discrete_asian_log_mgf(p, Complex::one(), n, ts);
            if z.im.abs() > 1e-12 || !z.im.is_finite() {
                return Err(ForwardStartError::Numerical);
            }
            z.re
        } else {
            cv_mean
        };
        carry.add(lm);
        let mean = level(anchor, carry.value());
        let df = self.discount_payment;
        if !mean.is_finite() || mean <= 0. || !var.is_finite() || var < 0. {
            return Err(ForwardStartError::Numerical);
        }
        let output = |v, estimated_error, evaluations| {
            if !f64::is_finite(v) {
                return Err(ForwardStartError::Numerical);
            }
            Ok(GeometricHestonPrice {
                price: v,
                mean_average: mean,
                estimated_error,
                evaluations,
            })
        };
        if self.strike == 0. {
            return output(if is_call { df * mean } else { 0. }, 0., 0);
        }
        carry.add(log_ratio(anchor, self.strike));
        let log_fk = carry.value();
        let diff = if log_fk.abs() < 0.5 {
            self.strike * log_fk.exp_m1()
        } else {
            mean - self.strike
        };
        if !stochastic {
            let sd = deterministic_width(p, n, ts, None, var);
            let value =
                ql_vol::black76_price_with_difference(mean, self.strike, diff, sd, 1., df, is_call);
            return output(value, 0., 0);
        }
        let (price, error, evals) = stochastic_pv(
            p,
            n,
            ts,
            lm,
            var,
            mean,
            self.strike,
            diff,
            log_fk,
            df,
            is_call,
            cfg,
        )?;
        output(price, error, evals)
    }
}

// A variance can underflow when its square root is still a usable option
// width. For G/S_T the stock loading complements the average loading.
// A forward start is the special case G=S_reset.
pub(super) fn deterministic_width<T: Real>(
    p: &HestonParams<T>,
    n: usize,
    times: &[f64],
    terminal: Option<f64>,
    variance: T,
) -> T {
    if variance.val().is_normal() {
        return variance.sqrt();
    }
    let mut previous = 0.;
    let mut v = p.v0;
    let mut width = T::zero();
    for (i, &end) in times.iter().chain(terminal.iter()).enumerate() {
        let dt = end - previous;
        let x = p.kappa * dt;
        let remaining = times.len() - i;
        let count = if terminal.is_some() {
            n - remaining
        } else {
            remaining
        };
        if count > 0 && dt > 0. {
            let mean = crate::heston::mean_reverting_average(v, p.theta, x);
            if mean.val() > 0. {
                let piece = mean.sqrt() * (dt.sqrt() * (count as f64 / n as f64));
                width = if width.val() == 0. {
                    piece
                } else {
                    ql_math::scaled_math::hypot(width, piece)
                };
            }
        }
        v = v * (-x).exp() + p.theta * (-(-x).exp_m1());
        previous = end;
    }
    width
}

// Keep the low-order carry until the strike and stochastic shifts have
// also been added. Either can almost cancel the fixing forwards.
fn average_log_carry(
    spot: f64,
    observed: usize,
    observed_log_sum: f64,
    carries: &[f64],
) -> OrderedSum<f64> {
    let history = (-(observed as f64)).mul_add(spot.ln(), observed_log_sum);
    average_carry(history, observed + carries.len(), carries)
}

pub(super) fn average_carry<T: Real>(history: T, count: usize, carries: &[T]) -> OrderedSum<T> {
    let mut total = OrderedSum::default();
    total.add(history);
    for &c in carries {
        total.add(c);
    }
    let n = T::from_f64(count as f64);
    let rounded = total.value() / n;
    let (high, low) = total.split_value();
    let mut result = OrderedSum::default();
    result.add(rounded);
    result.add(((-rounded).mul_add(n, high) + low) / n);
    result
}

fn level(anchor: f64, log_return: f64) -> f64 {
    let scaled = anchor * log_return.exp();
    if scaled.is_normal() {
        scaled
    } else {
        (anchor.ln() + log_return).exp()
    }
}

// Integration nodes follow the primal scale; the transform and payoff on
// those nodes retain the generic risk lanes for the compatibility interface.
#[allow(clippy::too_many_arguments)]
pub(super) fn stochastic_pv<T: Real>(
    p: &HestonParams<T>,
    n: usize,
    ts: &[f64],
    lm: T,
    var: T,
    mean: T,
    strike: T,
    diff: T,
    log_fk: T,
    df: T,
    is_call: bool,
    cfg: ForwardStartIntegration,
) -> Result<(T, f64, usize), ForwardStartError> {
    exchange_pv(
        |z| discrete_asian_log_mgf(p, z, n, ts) - z * lm,
        p.kappa.val() == 0. || p.theta.val() == 0.,
        var,
        mean,
        strike,
        diff,
        log_fk,
        df,
        is_call,
        cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn exchange_pv<T: Real>(
    log_normalized: impl Fn(Complex<T>) -> Complex<T>,
    slow_tail: bool,
    var: T,
    mean: T,
    strike: T,
    diff: T,
    log_fk: T,
    df: T,
    is_call: bool,
    cfg: ForwardStartIntegration,
) -> Result<(T, f64, usize), ForwardStartError> {
    let sd = var.sqrt();
    let intrinsic = (if is_call { diff } else { -diff }).max_val(T::zero());
    let base =
        df * ql_vol::black76_with_difference(mean, strike, diff, sd, T::one(), diff.val() <= 0.);
    let scale = (mean.sqrt() * strike.sqrt()) * (df / std::f64::consts::PI);
    let tol = cfg.abs_tolerance + cfg.rel_tolerance * (df * intrinsic + base).val();
    let (correction, err, evals) = fourier(
        |y| {
            exp_difference(
                log_normalized(Complex::from_f64(0.5, y)),
                var * (-0.5 * (y * y + 0.25)),
            )
        },
        log_fk,
        sd.val(),
        scale,
        tol,
        if slow_tail { 2 } else { 0 },
        cfg,
    )?;
    let tv = base - correction;
    let lower = df * intrinsic;
    let price = lower + tv;
    let upper = df * if is_call { mean } else { strike };
    if !price.all_lanes_finite() || !err.is_finite() {
        return Err(ForwardStartError::Numerical);
    }
    let violation = (-tv.val())
        .max(0.0)
        .max((price.val() - upper.val()).max(0.0));
    let clamped = if tv.val() < 0.0 {
        let tv_clamped = if tv.has_nonzero_derivative_lanes() {
            tv - T::from_f64(tv.val())
        } else {
            T::zero()
        };
        let c = lower + tv_clamped;
        if c.val() == 0.0 && !c.has_nonzero_derivative_lanes() {
            T::zero()
        } else {
            c
        }
    } else if price.val() > upper.val() {
        if price.has_nonzero_derivative_lanes() || upper.has_nonzero_derivative_lanes() {
            price - T::from_f64(price.val() - upper.val())
        } else {
            T::from_f64(upper.val())
        }
    } else {
        price
    };
    let error = err
        .max(violation)
        .max(4. * f64::EPSILON * (clamped.val().abs() + base.val().abs() + correction.val().abs()));
    let target_tol = cfg.abs_tolerance + cfg.rel_tolerance * clamped.val().abs();
    if violation > target_tol || error > target_tol {
        return Err(ForwardStartError::NoConvergence);
    }
    Ok((clamped, error, evals))
}
