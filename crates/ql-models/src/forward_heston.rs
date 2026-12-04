//! Heston forward starts under deterministic interest and dividend curves.
use crate::{
    Complex, HestonParams, PtdHestonPiece, ptd_heston_and_asian::ptd_riccati_step,
    short_rate::decay_integral_ratio,
};
use ql_ad::Real;
use ql_math::{MathError, gauss_kronrod_integrate_report};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardStartUnits {
    /// Pay (S_T − k S_t)⁺ for a call, or its put counterpart.
    Currency,
    /// Pay (S_T/S_t − k)⁺ per unit notional, or its put counterpart.
    Ratio,
}

#[derive(Clone, Copy, Debug)]
pub struct HestonForwardStart {
    pub spot: f64,
    pub moneyness: f64,
    pub reset_time: f64,
    pub expiry_time: f64,
    pub discount_reset: f64,
    pub discount_expiry: f64,
    pub dividend_discount_reset: f64,
    pub dividend_discount_expiry: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct ForwardStartIntegration {
    /// Absolute tolerance in the requested payoff units.
    pub abs_tolerance: f64,
    pub rel_tolerance: f64,
    pub max_evaluations: usize,
}

impl Default for ForwardStartIntegration {
    fn default() -> Self {
        Self {
            abs_tolerance: 1e-10,
            rel_tolerance: 1e-9,
            max_evaluations: 32768,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardStartPrice {
    pub price: f64,
    /// Embedded quadrature and independent-grid discrepancy, not a certified bound.
    pub estimated_error: f64,
    pub evaluations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ForwardStartError {
    #[error("invalid Heston parameters, trade, discount factors or integration settings")]
    InvalidInput,
    #[error("unrepresentable input-derived value or non-finite characteristic function")]
    Numerical,
    #[error("forward-start integral did not resolve within the requested tolerance and budget")]
    NoConvergence,
}

type Result<T> = std::result::Result<T, ForwardStartError>;
type C = Complex<f64>;

#[derive(Clone, Copy)]
struct Legs {
    asset: f64,
    cash: f64,
    difference: f64,
}

impl HestonForwardStart {
    fn check(
        &self,
        p: &HestonParams<f64>,
        recorded: Option<f64>,
        cfg: ForwardStartIntegration,
    ) -> Result<()> {
        let t = self.reset_time;
        let dt = self.expiry_time - t;
        if [
            self.spot,
            self.moneyness,
            self.discount_reset,
            self.discount_expiry,
            self.dividend_discount_reset,
            self.dividend_discount_expiry,
            cfg.abs_tolerance,
        ]
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.)
            || [t, dt, p.v0, p.theta, p.kappa, p.sigma_v, cfg.rel_tolerance]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
            || !(-1.0..=1.0).contains(&p.rho)
            || cfg.max_evaluations == 0
            || (t == 0. && (self.discount_reset != 1. || self.dividend_discount_reset != 1.))
            || (dt == 0.
                && (self.discount_reset != self.discount_expiry
                    || self.dividend_discount_reset != self.dividend_discount_expiry))
            || recorded.is_some_and(|x| !x.is_finite() || x <= 0. || t != 0.)
        {
            Err(ForwardStartError::InvalidInput)
        } else {
            Ok(())
        }
    }

    fn legs(&self, units: ForwardStartUnits, recorded: Option<f64>, k: f64) -> Result<Legs> {
        let (a, b, c, d, scale, divisor) = if let Some(fix) = recorded {
            (
                self.spot,
                self.dividend_discount_expiry,
                fix,
                self.discount_expiry,
                1.,
                if units == ForwardStartUnits::Currency {
                    1.
                } else {
                    fix
                },
            )
        } else {
            (
                self.dividend_discount_expiry,
                self.discount_reset,
                self.dividend_discount_reset,
                self.discount_expiry,
                if units == ForwardStartUnits::Currency {
                    self.spot
                } else {
                    1.
                },
                if units == ForwardStartUnits::Currency {
                    self.discount_reset
                } else {
                    self.dividend_discount_reset
                },
            )
        };
        let asset = leg(&[a, b, scale], divisor);
        let cash = leg(&[c, d, k, scale], divisor);
        if ![asset, cash].iter().all(|v| v.is_finite() && *v > 0.) {
            return Err(ForwardStartError::Numerical);
        }
        let mut difference = asset - cash;
        // Compute ab - cdk *before* rounding a forward strike to spot
        // moneyness, or subtracting separately discounted cash legs.
        if difference.abs() < 0.5 * cash {
            let cd = c * d;
            let cdk = cd * k;
            let residual = cd.mul_add(k, -cdk) + c.mul_add(d, -cd) * k;
            let net = a.mul_add(b, -cdk) - residual;
            if cd.is_normal() && cdk.is_normal() && net.is_finite() {
                difference = if net == 0. {
                    0.
                } else {
                    leg(&[net.abs(), scale], divisor).copysign(net)
                };
            }
        }
        Ok(Legs {
            asset,
            cash,
            difference,
        })
    }

    /// Price before reset, with deterministic discount factors measured from today.
    pub fn price(
        &self,
        p: &HestonParams<f64>,
        units: ForwardStartUnits,
        is_call: bool,
        integration: ForwardStartIntegration,
    ) -> Result<ForwardStartPrice> {
        self.price_with_reset(p, units, is_call, None, integration)
    }

    /// Price a forward start, or the remaining vanilla after a recorded reset.
    /// For Some(level), reset_time must be zero and the moneyness remains
    /// relative to that level, not to today's spot. Only a *future* cash-unit
    /// reset tilts the reset variance by the stock numeraire.
    pub fn price_with_reset(
        &self,
        p: &HestonParams<f64>,
        units: ForwardStartUnits,
        is_call: bool,
        known_reset: Option<f64>,
        integration: ForwardStartIntegration,
    ) -> Result<ForwardStartPrice> {
        self.check(p, known_reset, integration)?;
        let Legs {
            asset,
            cash,
            difference,
        } = self.legs(units, known_reset, self.moneyness)?;
        let intrinsic = if is_call {
            difference.max(0.)
        } else {
            (-difference).max(0.)
        };
        let upper = if is_call { asset } else { cash };
        let law = Law::new(self, p, units)?;
        if law.variance == 0. {
            return exact(intrinsic);
        }
        let sd = law.variance.sqrt();
        let base = law.survival
            * ql_vol::black76_with_difference(asset, cash, difference, sd, 1., difference <= 0.);
        if p.sigma_v == 0. {
            return exact(intrinsic + base);
        }
        let log_fk = if difference.abs() < 0.5 * cash {
            (difference / cash).ln_1p()
        } else {
            asset.ln() - cash.ln()
        };
        let scale = asset.sqrt() * cash.sqrt() / std::f64::consts::PI;
        let tol = integration.abs_tolerance + integration.rel_tolerance * (intrinsic + base);
        let (corr, quad, used) = fourier(
            |y| law.difference(y),
            log_fk,
            sd,
            scale,
            tol,
            law.log_atom.is_finite(),
            integration,
        )?;
        let tv = base - corr;
        let price = intrinsic + tv;
        let violation = (-tv).max(0.0).max((price - upper).max(0.0));
        let clamped = if tv < 0.0 {
            intrinsic
        } else {
            price.min(upper)
        };
        let target_tol = integration.abs_tolerance + integration.rel_tolerance * clamped.abs();
        if violation > target_tol {
            return Err(ForwardStartError::NoConvergence);
        }
        checked_price(
            clamped,
            quad.max(violation)
                .max(4. * f64::EPSILON * (base.abs() + corr.abs() + clamped.abs())),
            used,
            integration,
        )
    }

    /// Present value of clip(±(S_expiry/S_reset−1), local.0, local.1).
    /// Currency units additionally multiply by S_reset. Set moneyness to 1;
    /// the two original *returns* are used without rounding them to strikes.
    pub fn price_clipped_return(
        &self,
        p: &HestonParams<f64>,
        units: ForwardStartUnits,
        is_call: bool,
        known_reset: Option<f64>,
        local: (f64, f64),
        integration: ForwardStartIntegration,
    ) -> Result<ForwardStartPrice> {
        self.check(p, known_reset, integration)?;
        let (mut lo, mut hi) = local;
        if self.moneyness != 1. || !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(ForwardStartError::InvalidInput);
        }
        let sign = if is_call {
            lo = lo.max(-1.).min(hi);
            1.
        } else {
            hi = hi.min(1.).max(lo);
            -1.
        };
        let m = self.legs(units, known_reset, 1.)?;
        let anchor = m.cash;
        if lo == hi {
            return exact(lo * anchor);
        }
        let law = Law::new(self, p, units)?;
        let ret = m.difference / anchor;
        let intrinsic = (sign * ret).clamp(lo, hi);
        if law.variance == 0. {
            return exact(intrinsic * anchor);
        }
        let width = hi - lo;
        let payment = width * anchor;
        if !payment.is_finite() || payment <= 0. {
            return Err(ForwardStartError::Numerical);
        }
        let sd = law.variance.sqrt();
        let log_f = if ret.abs() < 0.5 {
            ret.ln_1p()
        } else {
            m.asset.ln() - anchor.ln()
        };
        let log_ratio = |offset: f64| {
            let frac = (-offset).mul_add(anchor, m.difference) / anchor / (1. + offset);
            if frac.abs() < 0.5 {
                frac.ln_1p()
            } else {
                log_f - offset.ln_1p()
            }
        };
        // Black control: average its digital over the original return band.
        // Split where the lognormal digital changes, including sharp transitions
        // inside a broad band at very small total variance.
        let mut cuts = vec![0., 1.];
        for z in [-9.0, 0., 9.] {
            let x = (sign * ((1. + ret).mul_add((-0.5 * law.variance + z * sd).exp_m1(), ret))
                - lo)
                / width;
            if x > 0. && x < 1. {
                cuts.push(x);
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        let guide = integration.abs_tolerance
            + integration.rel_tolerance * (anchor * lo.abs().max(hi.abs()));
        let mut used = 0;
        let mut probability = 0.;
        let mut probability_error = 0.;
        let eps = (guide / payment / 16.).min(0.01);
        for pair in cuts.windows(2) {
            let part = gauss_kronrod_integrate_report(
                |u| {
                    let b = sign * width.mul_add(u, lo);
                    let d2 = (log_ratio(b) - 0.5 * law.variance) / sd;
                    0.5 * libm::erfc(-sign * d2 * std::f64::consts::FRAC_1_SQRT_2)
                },
                pair[0],
                pair[1],
                eps / (cuts.len() - 1) as f64,
                integration.max_evaluations - used,
            )
            .map_err(quadrature_error)?;
            probability += part.value;
            probability_error += part.estimated_error;
            used += part.evaluations;
        }
        let atom = law.log_atom.exp();
        let base_prob = law
            .survival
            .mul_add(probability, atom * ((intrinsic - lo) / width));
        let base = anchor * width.mul_add(base_prob, lo);
        let mut err = law.survival * payment * probability_error;
        if p.sigma_v == 0. {
            return checked_price(
                base,
                err.max(4. * f64::EPSILON * (base.abs() + payment * base_prob)),
                used,
                integration,
            );
        }
        // Divided difference of the Lewis strike factor k^(1/2−iy).
        // The small-width limit is (1/2−iy), giving the digital transform.
        let (low, high) = if is_call { (lo, hi) } else { (-hi, -lo) };
        let gap = width / (1.0 + high);
        let lr = if gap < 0.5 {
            (-gap).ln_1p()
        } else {
            low.ln_1p() - high.ln_1p()
        };
        let fk = log_ratio(high);
        let factor = payment * (0.5 * fk).exp() / std::f64::consts::PI;
        let diff = |y: f64| {
            let z = C::new(0.5, -y);
            let shape = if gap == 0. {
                z
            } else if lr == f64::NEG_INFINITY {
                C::from_real(1. / gap)
            } else {
                -exp_difference(z * lr, 0.) / gap
            };
            law.difference(y) * shape
        };
        let mut cfg = integration;
        cfg.max_evaluations -= used;
        let (adjust, e, evals) = fourier(
            diff,
            fk,
            sd,
            factor,
            integration.abs_tolerance + integration.rel_tolerance * base.abs(),
            law.log_atom.is_finite(),
            cfg,
        )?;
        let price = sign.mul_add(adjust, base);
        err += e;
        let lower_bound = anchor * lo;
        let upper_bound = anchor * hi;
        let violation = (lower_bound - price)
            .max(0.0)
            .max((price - upper_bound).max(0.0));
        let clamped = {
            let c = price.clamp(lower_bound, upper_bound);
            if c == 0.0 { 0.0 } else { c }
        };
        let target_tol = integration.abs_tolerance + integration.rel_tolerance * clamped.abs();
        if violation > target_tol {
            return Err(ForwardStartError::NoConvergence);
        }
        checked_price(
            clamped,
            err.max(violation)
                .max(4. * f64::EPSILON * (base.abs() + payment * base_prob + adjust.abs())),
            used + evals,
            integration,
        )
    }
}

fn exact(price: f64) -> Result<ForwardStartPrice> {
    if !price.is_finite() {
        return Err(ForwardStartError::Numerical);
    }
    Ok(ForwardStartPrice {
        price,
        estimated_error: 0.,
        evaluations: 0,
    })
}
fn checked_price(
    price: f64,
    error: f64,
    evaluations: usize,
    cfg: ForwardStartIntegration,
) -> Result<ForwardStartPrice> {
    if !price.is_finite() || !error.is_finite() {
        return Err(ForwardStartError::Numerical);
    }
    if error > cfg.abs_tolerance + cfg.rel_tolerance * price.abs() {
        return Err(ForwardStartError::NoConvergence);
    }
    Ok(ForwardStartPrice {
        price,
        estimated_error: error,
        evaluations,
    })
}

// Post-reset diffusion and the (possibly share-tilted) pre-reset CIR law.
struct Law {
    dt: f64,
    piece: PtdHestonPiece<f64>,
    v0_decay: f64,
    immigration_time: f64,
    lambda: f64,
    log_atom: f64,
    survival: f64,
    variance: f64,
}
impl Law {
    fn new(
        s: &HestonForwardStart,
        p: &HestonParams<f64>,
        units: ForwardStartUnits,
    ) -> Result<Self> {
        let t = s.reset_time;
        let dt = s.expiry_time - t;
        let a = p.kappa * p.theta;
        let b = if units == ForwardStartUnits::Currency {
            p.kappa - p.rho * p.sigma_v
        } else {
            p.kappa
        };
        let clock = t * decay_integral_ratio(b * t);
        let v0_decay = p.v0 * (-b * t).exp();
        let lambda = 0.5 * p.sigma_v * p.sigma_v * clock;
        let kdt = p.kappa * dt;
        let phi = decay_integral_ratio(kdt);
        let complement = if kdt < 1e-4 {
            kdt * (0.5 - kdt * (1. / 6. - kdt / 24.))
        } else {
            1. - phi
        };
        let integrated = dt * ((v0_decay + a * clock) * phi + p.theta * complement);
        let log_atom = if a == 0. && lambda > 0. {
            -v0_decay / lambda
        } else {
            f64::NEG_INFINITY
        };
        let survival = -log_atom.exp_m1();
        let variance = if dt == 0. || (p.v0 == 0. && a == 0.) {
            0.
        } else {
            let v = integrated / survival;
            if !(v.is_finite() && v > 0. && lambda.is_finite()) {
                return Err(ForwardStartError::Numerical);
            }
            v
        };
        Ok(Self {
            dt,
            piece: PtdHestonPiece::from_heston(p),
            v0_decay,
            immigration_time: a * clock,
            lambda,
            log_atom,
            survival,
            variance,
        })
    }
    fn difference(&self, y: f64) -> C {
        let (bv, av) = ptd_riccati_step(&self.piece, self.dt, C::new(y, -0.5), C::zero());
        let beta = bv * self.lambda;
        let one = C::one() - beta;
        // -log(1−beta)/beta is analytic at zero; no division by κ−ρσ.
        let l = if beta.re.hypot(beta.im) < 0.05 {
            (1..=14)
                .rev()
                .fold(C::from_real(1. / 15.), |a, j| a * beta + 1. / j as f64)
        } else {
            -one.ln() / beta
        };
        let log_h = av + bv * (l * self.immigration_time + C::from_real(self.v0_decay) / one);
        let log_bs = -0.5 * self.variance * (y * y + 0.25);
        if self.log_atom.is_finite() {
            exp_difference(log_h, self.log_atom) - self.survival * log_bs.exp()
        } else {
            exp_difference(log_h, log_bs)
        }
    }
}

pub(super) fn fourier<T: Real>(
    difference: impl Fn(f64) -> Complex<T>,
    log_fk: T,
    sd: f64,
    scale: T,
    tol: f64,
    has_atom: bool,
    integration: ForwardStartIntegration,
) -> Result<(T, f64, usize)> {
    if ![sd, scale.val(), tol]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
    {
        return Err(ForwardStartError::Numerical);
    }
    // Map the whole half line twice, at different frequency scales and
    // panel boundaries. Resolve the phase over a characteristic bandwidth.
    let panels_f = 2.0 + (log_fk.val().abs() / sd).ceil();
    if !panels_f.is_finite() || panels_f > integration.max_evaluations as f64 / 30. {
        return Err(ForwardStartError::NoConvergence);
    }
    let panels = panels_f as usize;
    let mut used = 0;
    // An absorbed reset leaves an algebraic continuous tail. For an
    // oscillatory kernel H use I(H)=½∫₀ᵃ e^{imy}Hdy+½I(H−H(·+a)),
    // a=π/|m|, twice. Exact half-period pairing damps the slow tail
    // without dropping it or integrating a spurious deterministic atom.
    let half_period = std::f64::consts::PI / log_fk.val().abs();
    let paired = has_atom && (half_period * sd).is_finite() && half_period * sd < 1e6;
    let cost = if paired { 3 } else { 1 };
    let mut sweep = |s: f64, n: usize| -> Result<(T, f64)> {
        let (mut value, mut err) = (T::zero(), 0.0);
        let cut = if paired {
            (half_period * s) / (1.0 + half_period * s)
        } else {
            1.0
        };
        let integrand = |x: f64| {
            let om = 1. - x;
            let y = (x / om) / s;
            let jac = s / x.mul_add(x, (0.5 * s * om).powi(2));
            let mut h = difference(y);
            if paired {
                let h0 = y.hypot(0.5);
                let shifted = |j: f64| {
                    let v = y + j * half_period;
                    difference(v) * T::from_f64((h0 / v.hypot(0.5)).powi(2))
                };
                let h1 = shifted(1.0);
                let h2 = shifted(2.0);
                h = if x < cut {
                    h - h1 * T::from_f64(0.75) + h2 * T::from_f64(0.25)
                } else {
                    (h - h1 * T::from_f64(2.0) + h2) * T::from_f64(0.25)
                };
            }
            let phase = log_fk * y;
            let (sn, cs) = (phase.sin(), phase.cos());
            scale * h.re.mul_add(cs, -h.im * sn) * jac
        };
        for j in 0..n {
            let lo = j as f64 / n as f64;
            let hi = (j + 1) as f64 / n as f64;
            let split = if lo < cut && cut < hi { cut } else { hi };
            for (left, right) in [(lo, split), (split, hi)] {
                if left == right {
                    continue;
                }
                let report = gauss_kronrod_integrate_report(
                    integrand,
                    left,
                    right,
                    tol / (4. * (n + 1) as f64),
                    (integration.max_evaluations - used) / cost,
                )
                .map_err(|e| {
                    if e == MathError::NonFiniteEvaluation {
                        ForwardStartError::Numerical
                    } else {
                        ForwardStartError::NoConvergence
                    }
                })?;
                used += cost * report.evaluations;
                value += report.value;
                err += report.estimated_error;
            }
        }
        Ok((value, err))
    };
    let (c1, e1) = sweep(sd, panels)?;
    let (c2, e2) = sweep(sd * 1.6, panels + 1)?;
    Ok((c2, (c1 - c2).val().abs().max(e1 + e2), used))
}

fn quadrature_error(e: MathError) -> ForwardStartError {
    if e == MathError::NonFiniteEvaluation {
        ForwardStartError::Numerical
    } else {
        ForwardStartError::NoConvergence
    }
}

fn leg(factors: &[f64], divisor: f64) -> f64 {
    let v = factors.iter().product::<f64>() / divisor;
    if v.is_normal() {
        v
    } else {
        (factors.iter().map(|x| x.ln()).sum::<f64>() - divisor.ln()).exp()
    }
}

pub(super) fn exp_difference<T: Real>(z: Complex<T>, log_real: T) -> Complex<T> {
    let a = z.re - log_real;
    if a.val().abs() < 0.5 && z.im.val().abs() < 0.5 {
        let v = log_real.exp();
        let sine = (z.im * 0.5).sin();
        Complex::new(
            v * a.exp_m1().mul_add(z.im.cos(), -(sine * sine) * 2.),
            z.re.exp() * z.im.sin(),
        )
    } else {
        z.exp() - log_real.exp()
    }
}
