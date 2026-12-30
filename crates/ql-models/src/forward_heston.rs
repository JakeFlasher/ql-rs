//! Heston forward starts under deterministic interest and dividend curves.
use crate::{
    Complex, HestonParams, PtdHestonPiece, ptd_heston_and_asian::ptd_riccati_step,
    short_rate::decay_integral_ratio,
};
use ql_ad::{Real, ScaledJetCoeff};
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

    fn legs(
        &self,
        units: ForwardStartUnits,
        recorded: Option<f64>,
        k: f64,
        log_carry: Option<f64>,
    ) -> Result<Legs> {
        if let Some(growth) = log_carry {
            let [p0, p1, q0, q1] = [
                self.discount_reset,
                self.discount_expiry,
                self.dividend_discount_reset,
                self.dividend_discount_expiry,
            ];
            let implied = (q1.ln() - q0.ln()) - (p1.ln() - p0.ln());
            // Log discounts can be better resolved than their exponentials.
            let tolerance = [p0, p1, q0, q1]
                .into_iter()
                .map(|d| 8. * f64::EPSILON * (1. + d.ln().abs()) + f64::from_bits(1) / d)
                .sum::<f64>();
            if !growth.is_finite()
                || (self.expiry_time == self.reset_time && growth != 0.)
                || (growth - implied).abs() > tolerance
            {
                return Err(ForwardStartError::InvalidInput);
            }
        }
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
        let unit = ScaledJetCoeff::from_f64(1.);
        let w = unit / divisor;
        let asset = f64::sum_products(&[(w, [a, b, scale])]);
        let cash = f64::sum_products(&[(w, [c, d, k, scale])]);
        if ![asset, cash].iter().all(|v| v.is_finite() && *v > 0.) {
            return Err(ForwardStartError::Numerical);
        }
        // Net before rounding the forward or either discounted leg.
        let difference = if let Some(growth) = log_carry.filter(|x| x.abs() < 0.01)
            && (asset - cash).abs() < 0.5 * cash
        {
            let change = growth.exp_m1();
            if let Some(level) = recorded {
                f64::sum_products(&[
                    (w, [self.spot, d, 1.]),
                    (w, [self.spot, d, change]),
                    (-w, [k, level, d]),
                ])
            } else {
                f64::sum_products(&[(w, [c, d, scale, 1. - k]), (w, [c, d, scale, change])])
            }
        } else {
            f64::sum_products(&[(w, [a, b, 1., scale]), (-w, [c, d, k, scale])])
        };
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
        self.price_with_reset_and_log_carry(p, units, is_call, known_reset, None, integration)
    }

    /// Like [Self::price_with_reset], with optional log(Q/P) from the later
    /// of today and reset to expiry. The interval growth must agree with the
    /// supplied discounts and can carry information below their resolution.
    pub fn price_with_reset_and_log_carry(
        &self,
        p: &HestonParams<f64>,
        units: ForwardStartUnits,
        is_call: bool,
        known_reset: Option<f64>,
        log_carry: Option<f64>,
        integration: ForwardStartIntegration,
    ) -> Result<ForwardStartPrice> {
        self.check(p, known_reset, integration)?;
        let Legs {
            asset,
            cash,
            difference,
        } = self.legs(units, known_reset, self.moneyness, log_carry)?;
        let intrinsic = if is_call {
            difference.max(0.)
        } else {
            (-difference).max(0.)
        };
        let upper = if is_call { asset } else { cash };
        let law = Law::new(self, p, units)?;
        if law.width == 0. {
            return exact(intrinsic);
        }
        let sd = law.width;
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
        let (phase, pairs) = law.tail();
        let (corr, quad, used) = fourier(
            |y| law.rotated(y, phase),
            log_fk - phase,
            sd,
            scale,
            tol,
            pairs,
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
        self.price_clipped_return_with_log_carry(
            p,
            units,
            is_call,
            known_reset,
            local,
            None,
            integration,
        )
    }

    /// Like [Self::price_clipped_return], with interval log(Q/P) as in
    /// [Self::price_with_reset_and_log_carry].
    #[allow(clippy::too_many_arguments)]
    pub fn price_clipped_return_with_log_carry(
        &self,
        p: &HestonParams<f64>,
        units: ForwardStartUnits,
        is_call: bool,
        known_reset: Option<f64>,
        local: (f64, f64),
        log_carry: Option<f64>,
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
        let m = self.legs(units, known_reset, 1., log_carry)?;
        let anchor = m.cash;
        if lo == hi {
            return exact(lo * anchor);
        }
        let law = Law::new(self, p, units)?;
        let ret = m.difference / anchor;
        let intrinsic = (sign * ret).clamp(lo, hi);
        if law.width == 0. {
            return exact(intrinsic * anchor);
        }
        let width = hi - lo;
        let payment = width * anchor;
        if !payment.is_finite() || payment <= 0. {
            return Err(ForwardStartError::Numerical);
        }
        let sd = law.width;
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
        let (phase, pairs) = law.tail();
        let diff = |y: f64| {
            let z = C::new(0.5, -y);
            let shape = if gap == 0. {
                z
            } else if lr == f64::NEG_INFINITY {
                C::from_real(1. / gap)
            } else {
                -exp_difference(z * lr, 0.) / gap
            };
            law.rotated(y, phase) * shape
        };
        let mut cfg = integration;
        cfg.max_evaluations -= used;
        let (adjust, e, evals) = fourier(
            diff,
            fk - phase,
            sd,
            factor,
            integration.abs_tolerance + integration.rel_tolerance * base.abs(),
            pairs,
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
    reset: f64,
    tilt: C,
    v0: f64,
    log_atom: f64,
    survival: f64,
    variance: f64,
    width: f64,
}
impl Law {
    fn new(
        s: &HestonForwardStart,
        p: &HestonParams<f64>,
        units: ForwardStartUnits,
    ) -> Result<Self> {
        let t = s.reset_time;
        let dt = s.expiry_time - t;
        let no_source = p.kappa == 0. || p.theta == 0.;
        let b = if units == ForwardStartUnits::Currency {
            p.kappa - p.rho * p.sigma_v
        } else {
            p.kappa
        };
        let x = b * t;
        // For b<0 cancel exp(−bt) in the reset atom before it overflows.
        let clock = t * decay_integral_ratio(x.abs());
        let decay = (-x.max(0.)).exp();
        let log_atom = if no_source && p.sigma_v > 0. && t > 0. {
            let weight = ScaledJetCoeff::from_log_product(-2., -x.max(0.));
            (weight * p.v0 / p.sigma_v / p.sigma_v / clock).to_f64()
        } else {
            f64::NEG_INFINITY
        };
        let survival = -log_atom.exp_m1();
        let immigration = if b == p.kappa {
            p.theta * (-(-x).exp_m1())
        } else {
            p.theta * (p.kappa * clock)
        };
        let reset_mean = p.v0 * decay + immigration;
        let integrated = dt
            * crate::heston::mean_reverting_average(
                reset_mean,
                p.theta * x.min(0.).exp(),
                p.kappa * dt,
            );
        let (variance, width) = if dt == 0. || (p.v0 == 0. && no_source) {
            (0., 0.)
        } else if p.sigma_v == 0. {
            let sd = crate::geometric_heston_asian::deterministic_width(
                p,
                1,
                &[t],
                Some(s.expiry_time),
                integrated,
            );
            if !sd.is_finite() {
                return Err(ForwardStartError::Numerical);
            }
            (integrated, sd)
        } else {
            // Only the Gaussian control and the frequency map use the
            // conditional mean. Bound their width to resolve the Lewis
            // denominator even when the stock-tilted mean is enormous.
            let expected =
                crate::cross_asset_model::apply_log_growth(integrated / survival, -x.min(0.));
            if expected.is_nan() || expected <= 0. {
                return Err(ForwardStartError::Numerical);
            }
            let v = expected.min(16.);
            (v, v.sqrt())
        };
        Ok(Self {
            dt,
            piece: PtdHestonPiece::from_heston(p),
            reset: t,
            tilt: if units == ForwardStartUnits::Currency {
                C::from_f64(0., -1.)
            } else {
                C::zero()
            },
            v0: p.v0,
            log_atom,
            survival,
            variance,
            width,
        })
    }
    // At |ρ|=1 the root in the Heston solution grows as √|y|.
    // Move the remaining linear phase to the Fourier kernel so its
    // half-period pairing damps the slow oscillatory tail.
    fn tail(&self) -> (f64, usize) {
        let p = &self.piece;
        if p.rho.abs() == 1. {
            let initial = if self.reset == 0. { self.v0 } else { 0. };
            let phase = p.rho * (p.kappa * p.theta * self.dt + initial) / p.sigma_v;
            if phase != 0. && phase.abs() < 4. * self.width {
                return (phase, 4);
            }
        }
        (0., if self.log_atom.is_finite() { 2 } else { 0 })
    }
    fn rotated(&self, y: f64, phase: f64) -> C {
        let difference = self.difference(y);
        if phase == 0. {
            difference
        } else {
            difference * C::new(0., phase * y).exp()
        }
    }
    fn difference(&self, y: f64) -> C {
        let (bv, av) = ptd_riccati_step(&self.piece, self.dt, C::new(y, -0.5), C::zero());
        let (d, a) = if self.reset > 0. {
            ptd_riccati_step(&self.piece, self.reset, self.tilt, bv)
        } else {
            (bv, C::zero())
        };
        let log_h = av + a + d * self.v0;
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
    pairs: usize,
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
    // a=π/|m|, twice or four times. Half-period pairing damps the tail
    // without dropping it or integrating a spurious deterministic atom.
    let half_period = std::f64::consts::PI / log_fk.val().abs();
    let paired = pairs > 0 && (half_period * sd).is_finite() && half_period * sd < 1e6;
    let cost = if paired { pairs + 1 } else { 1 };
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
                h = if pairs == 4 {
                    let h3 = shifted(3.0);
                    let h4 = shifted(4.0);
                    if x < cut {
                        h - h1 * T::from_f64(15. / 16.) + h2 * T::from_f64(11. / 16.)
                            - h3 * T::from_f64(5. / 16.)
                            + h4 * T::from_f64(1. / 16.)
                    } else {
                        (h - (h1 + h3) * T::from_f64(4.) + h2 * T::from_f64(6.) + h4)
                            * T::from_f64(1. / 16.)
                    }
                } else if x < cut {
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
