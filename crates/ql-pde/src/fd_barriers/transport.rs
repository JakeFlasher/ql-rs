//! Flat-coefficient transport limit for a log stock with a single absorbing wall.
use super::{FdRebatePayoffMode, FdRebateTiming, FdValuation, OptionType, PdeError};
use ql_ad::{Dual2, Real};

type Jet = Dual2<1>;

#[derive(Copy, Clone)]
pub(super) enum Claim {
    Option {
        strike: f64,
        kind: OptionType,
        knock_in: bool,
    },
    Rebate(FdRebatePayoffMode),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve(
    spot: f64,
    expiry: f64,
    coefficients: Option<(f64, f64, f64)>,
    (nx, reference_vol): (usize, Option<f64>),
    (lo, hi): (Option<f64>, Option<f64>),
    claim: Claim,
    rebate: f64,
    timing: FdRebateTiming,
    rollback: impl FnOnce() -> Result<FdValuation, PdeError>,
) -> Result<FdValuation, PdeError> {
    let rollback = || rollback().and_then(crate::fd_models_ext::finite_valuation);
    let Some((r, q, variance)) = coefficients else {
        return rollback();
    };
    let drift = r - q - 0.5 * variance;
    let var = variance * expiry;
    // A constant local surface can sit on a much broader reference
    // mesh. Use the same one-sided diffusion span to estimate its
    // resolution. The reference span also catches short expiries.
    let t = Dual2::<2>::variable(expiry, 1);
    let mut span = Dual2::from_value(super::REFERENCE_LOG_SPAN);
    if let Some(vol) = reference_vol {
        span = span.max_val(t.sqrt() * super::diffusion_span(vol));
    }
    let dx = span / ((nx - 1) as f64);
    // Fade out the reflection control as both drift and diffusion
    // become resolved on the spatial mesh.
    let scale = (dx * dx / t).max_val(dx * drift.abs());
    let resolution = Dual2::from_value(variance) / scale;
    let mut weight = (-resolution).smooth_heaviside_c2(Dual2::from_value(-10.), 6.);
    if weight.val == 0. {
        return rollback();
    }
    let sd = var.sqrt();
    // Differentiate in relative spot units. Raw log derivatives and
    // products with spot squared may overflow in either cash unit.
    let s = Jet::variable(1., 0);
    let cash_unit = spot;
    let rebate = rebate / cash_unit;
    let dr = (-r * expiry).exp();
    let dq = (-q * expiry).exp();
    let one = Jet::one();
    let zero = Jet::zero();
    let vanilla = |strike: f64, kind: OptionType| {
        ql_vol::black76_undiscounted(
            s * dq,
            Jet::from_value((strike / cash_unit) * dr),
            Jet::from_value(sd),
            one,
            kind.is_call(),
        )
    };
    let pv = if let (None, None, Claim::Option { strike, kind, .. }) = (lo, hi, claim) {
        vanilla(strike, kind)
    } else {
        let (wall, dir) = match (lo, hi) {
            (Some(l), None) => (l, -1.),
            (None, Some(h)) => (h, 1.),
            // Reduce a corridor to one wall only when the opposite wall is
            // remote in both the stock and the cash numeraire.
            (Some(l), Some(h)) => {
                let x = Dual2::<2>::variable(1., 0).ln() + spot.ln();
                let lower = x - l.ln() + t * drift.min(0.);
                let upper = -x + h.ln() - t * (drift + variance).max(0.);
                let far = lower.max_val(upper);
                if var > 0. {
                    weight *= (far / (t * variance).sqrt())
                        .smooth_heaviside_c2(Dual2::from_value(10.), 2.);
                    if weight.val == 0. {
                        return rollback();
                    }
                }
                if lower.val > upper.val {
                    (h, 1.)
                } else {
                    (l, -1.)
                }
            }
            _ => return rollback(),
        };
        let log_distance = if (spot - wall).abs() < 0.5 * wall {
            -((spot - wall) / wall).ln_1p()
        } else {
            wall.ln() - spot.ln()
        };
        let b = (Jet::from_value(log_distance) - s.ln()) * dir;
        let m = dir * drift;
        // Killed log-return CDF at b - gap and its complement. Complete
        // the square before multiplying a large power by a tiny Gaussian tail.
        let below = |mu: f64, gap: f64| {
            let x = (b - mu * expiry - gap) / sd;
            let y = (b + mu * expiry + gap) / sd;
            let image = if y.val >= 0. {
                x.norm_pdf() * (-b * (2. * gap / var)).exp() * ql_math::normal_mills_ratio_ad(y)
            } else {
                (b * (2. * mu / variance)).exp() * (-y).norm_cdf()
            };
            (
                (x.norm_cdf() - image).max_val(zero),
                ((-x).norm_cdf() + image).min_val(one),
            )
        };
        let (survival, touch) = if var == 0. {
            // Compare actual levels. Taking logs can lose an exact expiry hit.
            if dir * (spot * ((r - q) * expiry).exp() - wall) >= 0. {
                (zero, one)
            } else {
                (one, zero)
            }
        } else {
            below(m, 0.)
        };
        let (payoff, mode) = match claim {
            Claim::Rebate(mode) => (zero, mode),
            Claim::Option {
                strike,
                kind,
                knock_in,
            } => {
                let cp = if kind.is_call() { 1. } else { -1. };
                let gap = (dir * (wall / strike).ln()).max(0.);
                let prob = |mu| {
                    let left = below(mu, gap).0;
                    if dir == cp {
                        below(mu, 0.).0 - left
                    } else {
                        left
                    }
                };
                let vanilla = vanilla(strike, kind);
                let ko = if var == 0. {
                    vanilla * survival
                } else {
                    ((s * dq * prob(m + dir * variance) - prob(m) * ((strike / cash_unit) * dr))
                        * cp)
                        .max_val(zero)
                        .min_val(vanilla)
                };
                if knock_in {
                    (vanilla - ko, FdRebatePayoffMode::PayAtExpiryIfNoHit)
                } else {
                    (ko, FdRebatePayoffMode::PayAtHit)
                }
            }
        };
        let mut pv = payoff;
        if rebate != 0. && mode != FdRebatePayoffMode::PayAtHit {
            pv += survival * (rebate * dr);
        }
        if rebate != 0. && mode != FdRebatePayoffMode::PayAtExpiryIfNoHit {
            let hit = if timing == FdRebateTiming::RebateAtExpiry || r == 0. {
                touch * dr
            } else if var == 0. {
                if survival.val > 0. {
                    zero
                } else {
                    (b * (-r / m)).exp()
                }
            } else {
                // Exponential tilting of the first-passage density changes its drift.
                let tilt = (m * m + 2. * r * variance).sqrt();
                if !tilt.is_finite() {
                    return rollback();
                }
                let power = if m >= 0. {
                    -2. * r / (m + tilt)
                } else {
                    (m - tilt) / variance
                };
                (b * power).exp() * below(tilt, 0.).1
            };
            pv += hit * rebate;
        }
        pv
    };
    let theta = r * pv.val - (r - q) * pv.d1[0] - 0.5 * variance * pv.d2[0][0];
    if !pv.all_lanes_finite() || !theta.is_finite() {
        return Err(PdeError::SolverFailed("nonfinite flat barrier limit"));
    }
    let mut value = FdValuation {
        price: cash_unit * pv.val,
        delta: pv.d1[0],
        gamma: pv.d2[0][0] / cash_unit,
        theta: cash_unit * theta,
    };
    if weight.val < 1. {
        let grid = rollback()?;
        let gap = value.price - grid.price;
        value.gamma = grid.gamma
            + weight.val * (value.gamma - grid.gamma)
            + (2. * weight.d1[0] * (value.delta - grid.delta)
                + weight.d2[0][0] * (gap / cash_unit))
                / cash_unit;
        value.delta =
            grid.delta + weight.val * (value.delta - grid.delta) + weight.d1[0] * (gap / cash_unit);
        value.theta = grid.theta + weight.val * (value.theta - grid.theta) - weight.d1[1] * gap;
        value.price = grid.price + weight.val * gap;
    }
    crate::fd_models_ext::finite_valuation(value)
}
