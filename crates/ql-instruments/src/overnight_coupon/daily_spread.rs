use super::{OvernightAveraging, OvernightCoupon, OvernightCouponError as E, OvernightMarket};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::YieldTermStructure;
type Result<T> = std::result::Result<T, E>;

/// Projected daily-compounded spread coupon, per unit notional and gearing.
/// Sums/products follow the original reset order, including lockout weights.
#[derive(Clone, Debug)]
pub struct DailySpreadAccrual<T: Real = f64> {
    resets: Vec<(T, f64)>,
    scale: f64, // contractual accrual / compounding fraction
    lower: f64,
    annual: bool,
}

impl OvernightCoupon {
    /// Resolve rates once under the given fixing/publication policy. No
    /// subsequent spread trial accesses a fixing history or forwarding curve.
    pub fn daily_spread_accrual<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
    ) -> Result<DailySpreadAccrual<T>> {
        TapeScope::rollback_on_err(|| {
            if market.history.index() != self.index.as_ref() {
                return Err(ql_curves::RateIndexError::WrongHistory.into());
            }
            if self.convention.averaging != OvernightAveraging::Compounded
                || !self.convention.daily_spread
            {
                return Err(E::InvalidConvention);
            }
            let mut resets = Vec::with_capacity(self.resets.len());
            let mut last = None;
            let mut lower = f64::NEG_INFINITY;
            for r in &self.resets {
                let d = r.observation.fixing_date;
                let known =
                    self.index
                        .historical_fixing(d, market.as_of, market.policy, market.history)?;
                let rate = self.applied_fixing(d, known, market, &mut last)?;
                lower = lower.max(factor_floor(
                    rate.val(),
                    if self.index.is_annual_effective() {
                        1.
                    } else {
                        r.weight
                    },
                ));
                // Annual CDI stores business counts, so the full period's
                // power has an exact integer numerator over 252.
                let weight = if self.index.is_annual_effective() {
                    f64::from(
                        self.index
                            .fixing_calendar()
                            .business_days_between(r.weight_start, r.weight_end),
                    )
                } else {
                    r.weight
                };
                resets.push((rate, weight));
            }
            let scale = self.accrual / self.compounding_fraction()?;
            if !scale.is_finite() || scale <= 0. {
                return Err(E::InvalidPeriod);
            }
            Ok(DailySpreadAccrual {
                resets,
                scale,
                lower,
                annual: self.index.is_annual_effective(),
            })
        })
    }
}

// One extra product limb matters even when all daily factors round to one:
// e.g. (1+x)(1−x)−1 = −x². The shared exponent also avoids overflowing a
// cumulative product before multiplying by the coupon accrual scale.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let h = a + b;
    (
        h,
        if a.abs() >= b.abs() {
            (a - h) + b
        } else {
            (b - h) + a
        },
    )
}
fn product(a: Wide, b: Wide) -> Wide {
    a * b
}
fn add(a: Wide, b: Wide) -> Wide {
    a + b
}
fn growth(rate: f64, s: f64, w: f64) -> Wide {
    let (h, l) = two_sum(rate, s);
    if h.is_finite() {
        product(Wide::from_dd_exp2(h, l, 0), Wide::from_f64(w))
    } else {
        product(
            add(Wide::from_f64(rate), Wide::from_f64(s)),
            Wide::from_f64(w),
        )
    }
}
fn gross(rate: f64, s: f64, w: f64, growth: Wide) -> Wide {
    if growth.hi < 0. && (0..=1).contains(&growth.exp2) {
        let (h, l) = two_sum(rate, s);
        let p = h * w;
        if (-2. ..=-0.5).contains(&p) {
            // 1+p is exact here. Cancel these leading terms before adding
            // the two *product* remainders: otherwise a valid last ULP at
            // the strict factor boundary can be rejected as exactly zero.
            let body = add(Wide::from_f64(1. + p), Wide::from_f64(h.mul_add(w, -p)));
            return add(body, product(Wide::from_f64(l), Wide::from_f64(w)));
        }
    }
    add(Wide::from_f64(1.), growth)
}
fn factor(rate: f64, s: f64, w: f64) -> Wide {
    gross(rate, s, w, growth(rate, s, w))
}
pub(super) fn bumped_factor(r: f64, s: f64, bump: f64, w: f64) -> Wide {
    // A spread bump can cancel a huge rate. Combine in rate units first
    // so the gross factor's leading one is not lost before cancellation.
    let (trial, small) = two_sum(s, bump);
    if trial.is_finite() {
        add(
            factor(r, trial, w),
            product(Wide::from_f64(small), Wide::from_f64(w)),
        )
    } else {
        let (rs, lo) = two_sum(r, s);
        if rs.is_finite() {
            add(
                factor(rs, bump, w),
                product(Wide::from_f64(lo), Wide::from_f64(w)),
            )
        } else {
            add(
                factor(r, s, w),
                product(Wide::from_f64(bump), Wide::from_f64(w)),
            )
        }
    }
}

pub(super) fn checked_factor(rate: f64, s: f64, w: f64) -> Result<Wide> {
    let x = factor(rate, s, w);
    if x.hi > 0. && x.hi.is_finite() {
        Ok(x)
    } else {
        Err(E::InvalidGrowth)
    }
}
fn factor_floor(r: f64, w: f64) -> f64 {
    let mut b = -(r.mul_add(w, 1.) / w);
    if !b.is_finite() {
        b = -r - 1. / w;
    }
    if b == f64::NEG_INFINITY {
        return b;
    }
    // The true cut need not be representable. Report the last invalid float,
    // including the case where a small 1/w disappears next to a large fixing.
    while factor(r, b, w).hi > 0. {
        b = b.next_down();
        if !b.is_finite() {
            return b;
        }
    }
    while b.next_up().is_finite() && factor(r, b.next_up(), w).hi <= 0. {
        b = b.next_up();
    }
    b
}
fn finite<U: Real>(x: U) -> Result<U> {
    x.all_lanes_finite().then_some(x).ok_or(E::InvalidValue)
}
fn delta<U: Real>(r: U, s: U, w: f64) -> U {
    (r - r.val()) * w + (s - s.val()) * w
}
// A prefix product can leave the binary64 exponent range even though later
// daily factors bring the coupon and both spread partials back into range.
fn scaled<U: Real>(x: U, k: Wide) -> U {
    if (-1020..=1020).contains(&k.exp2) {
        return x * k.to_f64();
    }
    let v = product(Wide::from_f64(x.val()), k).to_f64();
    U::lift_jet2_fn(&[x], v, |_| k, |_, _| Wide::ZERO)
}
fn normalize<U: Real, const N: usize>(state: &mut [U; N], exponent: &mut i64) {
    let m = state.iter().map(|x| x.val().abs()).fold(0., f64::max);
    if m > 0. && !(2f64.powi(-128)..=2f64.powi(128)).contains(&m) {
        let e = Wide::from_f64(m).exp2;
        for x in state {
            *x = scaled(*x, Wide::from_f64(1.).scale_exp2(-e));
        }
        *exponent += e;
    }
}
fn factor_scale(f: Wide, g: Wide, w: f64) -> i64 {
    let e = f.exp2.max(g.exp2).max(Wide::from_f64(w).exp2);
    if (-256..=256).contains(&e) { 0 } else { e }
}

// Within a factor of two of par, carry P−1 directly: a whole sequence
// of subnormal daily returns can add up to a representable gain.
struct Compound {
    gross: Wide,
    gain: Option<Wide>,
}
impl Compound {
    fn new() -> Self {
        Self {
            gross: Wide::from_f64(1.),
            gain: Some(Wide::ZERO),
        }
    }
    fn apply(&mut self, r: f64, s: f64, w: f64) -> Result<Wide> {
        let z = growth(r, s, w);
        let factor = gross(r, s, w, z);
        if factor.hi <= 0. || !factor.hi.is_finite() {
            return Err(E::InvalidGrowth);
        }
        self.gross = product(self.gross, factor);
        self.gain = if (0..=1).contains(&self.gross.exp2) {
            Some(self.gain.map_or_else(
                || add(self.gross, Wide::from_f64(-1.)),
                |g| add(add(g, z), product(g, z)),
            ))
        } else {
            None
        };
        Ok(factor)
    }
    fn gain(&self) -> Wide {
        self.gain
            .unwrap_or_else(|| add(self.gross, Wide::from_f64(-1.)))
    }
    fn cash(&self, scale: f64) -> Result<f64> {
        finite(product(self.gain(), Wide::from_f64(scale)).to_f64())
    }
}

impl<T: Real> DailySpreadAccrual<T> {
    /// Largest inadmissible representable spread (possibly negative infinity).
    /// The spread must exceed this open lower bound on every applied factor.
    pub fn lower_bound(&self) -> f64 {
        self.lower
    }

    /// Detached unit-face, unit-gearing cash for a scalar root trial.
    pub fn value_at(&self, s: f64) -> Result<f64> {
        self.compound_at(s)?.cash(self.scale)
    }

    fn compound_at(&self, s: f64) -> Result<Compound> {
        if !s.is_finite() {
            return Err(E::InvalidValue);
        }
        if self.annual {
            let mut l = Wide::ZERO;
            for &(r, w) in &self.resets {
                l = l + super::annual::weighted_log(r.val(), s, Wide::from_f64(w) / 252.)?.1;
            }
            let (gross, gain) = super::annual::factors(l)?;
            return Ok(Compound {
                gross,
                gain: Some(gain),
            });
        }
        let mut p = Compound::new();
        for &(r, w) in &self.resets {
            p.apply(r.val(), s, w)?;
        }
        Ok(p)
    }

    /// Cash and its first two partial derivatives with respect to the annual
    /// inside spread. Market/reset AD lanes remain active on all three.
    pub fn cash_jet(&self, s: T) -> Result<(T, T, T)> {
        TapeScope::rollback_on_err(|| {
            if !s.all_lanes_finite() {
                return Err(E::InvalidValue);
            }
            if self.annual {
                return super::annual::coupon_jet(&self.resets, s, self.scale);
            }
            let mut wide = Compound::new();
            let scale = Wide::from_f64(self.scale);
            let mut state = [T::from_f64(self.scale), T::zero(), T::zero()];
            let mut exponent = 0;
            for &(r, w) in &self.resets {
                let f = wide.apply(r.val(), s.val(), w)?;
                let e = factor_scale(f, f, w);
                let weight = Wide::from_f64(w).scale_exp2(-e).to_f64();
                let x = delta(r, s, weight) + f.scale_exp2(-e).to_f64();
                let [p, d, dd] = state;
                state = [
                    p * x,
                    d.mul_add(x, p * weight),
                    dd.mul_add(x, d * (2. * weight)),
                ];
                exponent += e;
                state[0] = (state[0] - state[0].val())
                    + product(wide.gross, scale).scale_exp2(-exponent).to_f64();
                normalize(&mut state, &mut exponent);
            }
            let k = Wide::from_f64(1.).scale_exp2(exponent);
            let [p, d, dd] = state;
            let cash = scaled(p - p.val(), k) + wide.cash(self.scale)?;
            Ok((finite(cash)?, finite(scaled(d, k))?, finite(scaled(dd, k))?))
        })
    }

    /// Exact finite change C(s+bump)−C(s), even when s+bump rounds to s.
    pub fn cash_change(&self, s: T, bump: f64) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            if !s.all_lanes_finite() || !bump.is_finite() {
                return Err(E::InvalidValue);
            }
            self.change(s, bump, |r| r, None)
        })
    }

    /// Detached C(to)−C(from) without subtracting nearly equal coupons or
    /// losing a small destination spread by reconstructing it from a large one.
    pub fn cash_difference_at(&self, from: f64, to: f64) -> Result<f64> {
        if !from.is_finite() || !to.is_finite() {
            return Err(E::InvalidValue);
        }
        self.change(from, to - from, |r| r.val(), Some(to))
    }

    fn change<U: Real>(
        &self,
        s: U,
        bump: f64,
        convert: impl Fn(T) -> U,
        to: Option<f64>,
    ) -> Result<U> {
        if self.annual {
            return super::annual::coupon_change(&self.resets, s, bump, to, convert, self.scale);
        }
        let mut state = [U::from_f64(self.scale), U::zero()];
        let mut exponent = 0;
        for &(rate, w) in &self.resets {
            let r = convert(rate);
            let f = checked_factor(r.val(), s.val(), w)?;
            let shifted = match to {
                Some(end) => checked_factor(r.val(), end, w)?,
                None => bumped_factor(r.val(), s.val(), bump, w),
            };
            if shifted.hi <= 0. || !shifted.hi.is_finite() {
                return Err(E::InvalidGrowth);
            }
            let e = factor_scale(f, shifted, w);
            let weight = Wide::from_f64(w).scale_exp2(-e).to_f64();
            let k = delta(r, s, weight);
            // Positive divided differences: no division by a small factor.
            let [p, divided] = state;
            state = [
                p * (k + f.scale_exp2(-e).to_f64()),
                divided.mul_add(k + shifted.scale_exp2(-e).to_f64(), p * weight),
            ];
            exponent += e;
            normalize(&mut state, &mut exponent);
        }
        let ds = to.map_or_else(
            || Wide::from_f64(bump),
            |end| add(Wide::from_f64(end), -Wide::from_f64(s.val())),
        );
        finite(scaled(state[1], ds.scale_exp2(exponent)))
    }
}

/// Solve Σ weight × coupon_cash(s) = target on the common positive-factor
/// domain. Weights include discounting (and any positive notional factors).
/// An empty or unattainable/unrepresentable root returns None. Sensitivities
/// differentiate the original discounted cash equation at the solution.
pub fn implied_daily_spread<T: Real>(
    periods: &[(T, DailySpreadAccrual<T>)],
    target: T,
) -> Result<Option<T>> {
    match TapeScope::rollback_on_err(|| -> std::result::Result<T, Option<E>> {
        if !target.all_lanes_finite()
            || periods
                .iter()
                .any(|(w, _)| !w.all_lanes_finite() || w.val() <= 0.)
        {
            return Err(Some(E::InvalidValue));
        }
        if periods.is_empty() {
            return Err(None);
        }
        let lower = periods
            .iter()
            .map(|(_, c)| c.lower_bound())
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = periods
            .iter()
            .map(|(w, c)| product(Wide::from_f64(w.val()), Wide::from_f64(c.scale)))
            .collect();
        let principal = weights.iter().copied().fold(Wide::ZERO, add);
        let target_w = Wide::from_f64(target.val());
        let gross_target = add(principal, target_w);
        if gross_target.hi <= 0. {
            return Err(None);
        }
        // Near the loss of all principal, compare positive *gross* factors rather
        // than two coupons whose net cash may both round to minus one.
        let gross = add(principal.scale_exp2(-1), target_w).hi < 0.;
        let exp = periods
            .iter()
            .map(|(w, _)| Wide::from_f64(w.val()).exp2)
            .max()
            .unwrap();
        let residual = |s: f64| -> Option<Wide> {
            if !s.is_finite() || s <= lower {
                return None;
            }
            let mut v = if gross { -gross_target } else { -target_w };
            for ((_, c), &w) in periods.iter().zip(&weights) {
                let p = c.compound_at(s).ok()?;
                v = add(v, product(w, if gross { p.gross } else { p.gain() }));
            }
            Some(v.scale_exp2(-exp))
        };
        let eval = |s| {
            residual(s).and_then(|v| {
                let r = v.to_f64();
                r.is_finite().then_some(if r == 0. && !v.is_zero() {
                    f64::from_bits(1).copysign(v.hi)
                } else {
                    r
                })
            })
        };
        let first = lower.next_up();
        let edge = eval(first);
        if edge.is_some_and(|x| x > 0.) {
            return Err(None);
        }
        let anchor = if edge == Some(0.) || eval(0.).is_none() {
            first
        } else {
            0.
        };
        let Some(initial) = eval(anchor) else {
            return Err(None);
        };
        let Ok(dx) =
            ql_math::solve_monotone_spread_brent(initial, -initial.signum(), 190, (), |shift| {
                Ok(eval(anchor + shift))
            })
        else {
            return Err(None);
        };
        let root = anchor + dx;
        let norm = Wide::from_f64(1.).scale_exp2(-exp);
        let mut f = -scaled(target, norm);
        let mut slope = T::zero();
        let mut curvature = 0.;
        for (weight, c) in periods {
            let Ok((v, a, b)) = c.cash_jet(T::from_f64(root)) else {
                return Err(None);
            };
            let w = scaled(*weight, norm);
            f = w.mul_add(v, f);
            slope = w.mul_add(a, slope);
            curvature = w.val().mul_add(b.val(), curvature);
        }
        let fx = slope.val();
        if !(fx > 0. && fx.is_finite()) {
            return Err(None);
        }
        let Some(r) = residual(root) else {
            return Err(None);
        };
        let error = ((f - f.val()) + r.to_f64()) / fx;
        if !error.all_lanes_finite() || error.val().abs() > 1e-11 * root.abs().max(1.) {
            return Err(None);
        }
        // Lift the displacement from the solved spread. A huge absolute
        // spread is not a singularity of the normalized local slope.
        let lifted = ql_ad::try_ift_lift_1d(0., |_| error, slope / fx, curvature / fx)
            .ok()
            .map(|d| d + root)
            .filter(|x| x.all_lanes_finite() && eval(x.val()).is_some());
        lifted.ok_or(None)
    }) {
        Ok(x) => Ok(Some(x)),
        Err(None) => Ok(None),
        Err(Some(e)) => Err(e),
    }
}
