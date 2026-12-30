//! Conditional moments of log returns on a piecewise Heston variance process.
use crate::{PiecewiseTimeDependentHestonModel, PtdHestonPiece};
use ql_ad::{Real, ScaledJetCoeff as W, TapeScope, sum_products};
use ql_math::ou_moments::{decay_moment2, decay_ratio};
mod gram;
use crate::cos::passive_zero;
pub(super) use gram::integrated_variance_terms;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HestonMomentError {
    #[error("invalid Heston model, state or non-increasing time window")]
    Input,
    #[error("Heston return moment or its risk is not representable")]
    Numerical,
}
type Result<T> = std::result::Result<T, HestonMomentError>;
fn finite<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(HestonMomentError::Numerical)
}
fn nonnegative<T: Real>(x: T) -> Result<T> {
    if x.val() < 0. {
        Err(HestonMomentError::Numerical)
    } else {
        finite(x)
    }
}
fn w(x: f64) -> W {
    W::from_f64(x)
}
// Keep the damping in an independent binary scale: exp(-800) alone
// rounds to zero, but exp(-800) times an observed finite state need not.
fn damping<T: Real>(x: T) -> (W, T) {
    let e = W::from_log_product(1., -x.val());
    let scale = w(1.).scale_exp2(e.exp2);
    let z = e.scale_exp2(-e.exp2);
    (scale, T::lift_jet2_fn(&[x], z.to_f64(), |_| -z, |_, _| z))
}
#[allow(clippy::too_many_arguments)]
fn mean_at<T: Real>(p: PtdHestonPiece<T>, m: T, h: f64, x: T, unit: W, e: T, f: T, level: W) -> T {
    if x.val() < 0.5 {
        sum_products(&[(unit, [m, e, T::one()]), (level * h, [p.theta, p.kappa, f])])
    } else {
        sum_products(&[
            (level, [p.theta, T::one()]),
            (unit, [m, e]),
            (-unit * level, [p.theta, e]),
        ])
    }
}
pub(super) fn cir_level<T: Real>(m: T, p: PtdHestonPiece<T>, h: f64) -> T {
    let x = p.kappa * h;
    let (unit, e) = damping(x);
    mean_at(p, m, h, x, unit, e, decay_ratio(x), w(1.))
}
/// The model time of the cursor and the distribution of instantaneous
/// variance there. Future fixing dates generally have random variance.
#[derive(Clone, Debug)]
pub struct HestonReturnProjector<'a, T: Real> {
    model: &'a PiecewiseTimeDependentHestonModel<T>,
    at: f64,
    mean: T,
    variance: T,
    level: W,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HestonReturnMoments<T> {
    pub expected_quadratic_variation: T,
    /// Variance of the *log-price increment*, not variance of the integrated variance.
    pub log_return_variance: T,
}
#[derive(Clone, Copy)]
struct Segment<T: Real> {
    h: f64,
    p: PtdHestonPiece<T>,
    m: T,
    qv: T,
}
impl<'a, T: Real> HestonReturnProjector<'a, T> {
    pub fn new(
        model: &'a PiecewiseTimeDependentHestonModel<T>,
        at: f64,
        observed_variance: T,
    ) -> Result<Self> {
        Self::in_moment_units(model, at, observed_variance, w(1.))
    }
    /// Return all moments (including Var(V), not Var(scale·V)) multiplied by
    /// the specified positive unit. These moments are linear in V0 and all
    /// long-run variance levels. This can preserve otherwise underflowed cash.
    pub fn in_moment_units(
        model: &'a PiecewiseTimeDependentHestonModel<T>,
        at: f64,
        observed_variance: T,
        scale: W,
    ) -> Result<Self> {
        if !scale.hi.is_finite() || scale.hi <= 0. {
            return Err(HestonMomentError::Input);
        }
        model.validate().map_err(|_| HestonMomentError::Input)?;
        if !at.is_finite()
            || at < 0.
            || !observed_variance.all_lanes_finite()
            || observed_variance.val() < 0.
        {
            return Err(HestonMomentError::Input);
        }
        Ok(Self {
            model,
            at,
            mean: TapeScope::rollback_on_err(|| {
                finite(sum_products(&[(scale, [observed_variance])]))
            })?,
            level: scale,
            variance: T::zero(),
        })
    }
    pub fn state_moments(&self) -> (T, T) {
        (self.mean, self.variance)
    }
    fn segments(&self, end: f64) -> Result<impl Iterator<Item = (f64, PtdHestonPiece<T>)> + '_> {
        if !end.is_finite() || end < self.at {
            return Err(HestonMomentError::Input);
        }
        let g = &self.model.time_grid;
        let interior = &g[g.partition_point(|x| *x <= self.at)..g.partition_point(|x| *x <= end)];
        let mut left = self.at;
        Ok(interior
            .iter()
            .copied()
            .chain([end])
            .filter_map(move |right| {
                let h = right - left;
                let p = self.model.piece_at(left);
                left = right;
                (h > 0.).then_some((h, p))
            }))
    }
    // Update E[V], Var(V), E[int V]. The theta terms use 1−e^-x
    // and 1−(1−e^-x)/x locally, including their derivatives at kappa=0.
    fn forward(
        &mut self,
        end: f64,
        second: bool,
        mut keep: Option<&mut Vec<Segment<T>>>,
    ) -> Result<()> {
        let (mut m, mut c) = (self.mean, self.variance);
        let one = T::one();
        for (h, p) in self.segments(end)? {
            let x = finite(p.kappa * h)?;
            let (unit, e) = damping(x);
            let f = decay_ratio(x);
            if let Some(s) = keep.as_mut() {
                let tail = if x.val() < 0.5 {
                    (self.level * w(h) * h, [p.theta, p.kappa, decay_moment2(x)])
                } else {
                    (self.level * h, [p.theta, one - f, one])
                };
                let qv = nonnegative(sum_products(&[(w(h), [m, f, one]), tail]))?;
                s.push(Segment { h, p, m, qv });
            }
            if second {
                let term = if x.val() < 0.5 {
                    (
                        self.level * h * h * 0.5,
                        [p.sigma_v, p.sigma_v, p.theta, p.kappa, f, f],
                    )
                } else {
                    (
                        self.level * h * 0.5,
                        [p.sigma_v, p.sigma_v, p.theta, f, -(-x).exp_m1(), one],
                    )
                };
                c = nonnegative(sum_products(&[
                    (unit * unit, [c, e, e, one, one, one]),
                    (unit * h, [p.sigma_v, p.sigma_v, f, m, e, one]),
                    term,
                ]))?;
            }
            m = nonnegative(mean_at(p, m, h, x, unit, e, f, self.level))?;
        }
        (self.at, self.mean, self.variance) = (end, m, c);
        Ok(())
    }
    /// Advance the variance distribution without adding any pre-start payoff.
    pub fn advance_to(&mut self, to: f64) -> Result<()> {
        TapeScope::rollback_on_err(|| self.forward(to, true, None))
    }
    /// Expected continuous quadratic variation on a forward window. The
    /// second moment, leverage and volatility of variance are not needed.
    pub fn expected_integrated_variance(&self, from: f64, to: f64) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            let mut cur = self.clone();
            cur.forward(from, false, None)?;
            let mut pieces = Vec::new();
            cur.forward(to, false, Some(&mut pieces))?;
            nonnegative(sum_products(
                &pieces.iter().map(|s| (w(1.), [s.qv])).collect::<Vec<_>>(),
            ))
        })
    }
    /// Price a new (uninterrupted) return and move the cursor to its end.
    /// Deterministic log-forward carry belongs to the mean, not to this variance.
    pub fn next_return(&mut self, to: f64) -> Result<HestonReturnMoments<T>> {
        TapeScope::rollback_on_err(|| {
            let mut next = self.clone();
            let mut pieces = Vec::new();
            next.forward(to, true, Some(&mut pieces))?;
            let moments = self.return_moments(&pieces, None)?;
            *self = next;
            Ok(moments)
        })
    }

    pub(crate) fn spot_return(
        model: &'a PiecewiseTimeDependentHestonModel<T>,
        expiry: T,
    ) -> Result<HestonReturnMoments<T>> {
        let mut cur = Self::new(model, 0., model.v0)?;
        let mut pieces = Vec::new();
        if !expiry.has_nonzero_derivative_lanes() {
            cur.forward(expiry.val(), false, Some(&mut pieces))?;
            return cur.return_moments(&pieces, None);
        }

        // At a knot use the piece ending there, as in the characteristic function.
        let i = model
            .time_grid
            .partition_point(|&t| t < expiry.val())
            .saturating_sub(1);
        let start = model.time_grid[i];
        cur.forward(start, false, Some(&mut pieces))?;
        let p = model.piece_at(start);
        let dt = expiry - start;
        let qv = dt * crate::heston::mean_reverting_average(cur.mean, p.theta, p.kappa * dt);
        pieces.push(Segment {
            h: 1.,
            p,
            m: cur.mean,
            qv,
        });
        cur.return_moments(&pieces, Some(dt))
    }

    fn return_moments(
        &self,
        pieces: &[Segment<T>],
        mut final_dt: Option<T>,
    ) -> Result<HestonReturnMoments<T>> {
        let qv = nonnegative(sum_products(
            &pieces.iter().map(|s| (w(1.), [s.qv])).collect::<Vec<_>>(),
        ))?;
        let mut b = T::zero(); // B(u,T) at the right boundary
        let mut y = T::one(); // 1−sigma_right B/2, retained even if B rounds to its asymptote
        let mut last_sigma = T::zero();
        let one = T::one();
        let mut variance = Vec::new();
        for mut s in pieces.iter().rev().copied() {
            let sigma = s.p.sigma_v;
            let time_scale = if let Some(dt) = final_dt.take() {
                // In the terminal piece use unit time with variance dt * V.
                // This keeps expiry risk in T without changing fixed-date scales.
                s.m *= dt;
                s.p.theta *= dt;
                s.p.kappa *= dt;
                s.p.sigma_v *= dt;
                dt
            } else {
                one
            };
            let Segment { h, p, qv, .. } = s;
            let right_y = (last_sigma - p.sigma_v).mul_add(b * 0.5, y);
            if passive_zero(p.sigma_v) {
                variance.push((w(1.), [qv, one, one, one, one, one]));
            } else {
                gram::accumulate(&mut variance, s, b, right_y, self.level);
            }
            let x = p.kappa * h;
            let (unit, e) = damping(x);
            let f = decay_ratio(x);
            y = sum_products(&[(w(h), [p.kappa - p.sigma_v * 0.5, f]), (unit, [e, right_y])]);
            b = sum_products(&[(unit, [e, b]), (w(h), [f, time_scale])]);
            last_sigma = sigma;
        }
        variance.push((w(0.25), [b, b, self.variance, one, one, one]));
        let var = nonnegative(sum_products(&variance))?;
        Ok(HestonReturnMoments {
            expected_quadratic_variation: qv,
            log_return_variance: var,
        })
    }
}
