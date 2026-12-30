//! Locally clipped equity returns accumulated in cash at a common payment date.
use crate::dated_heston_forward_start::per_unit;
use crate::{DatedForwardStartError, HestonEquityMarket};
use ql_ad::ScaledJetCoeff as Wide;
use ql_instruments::{DatedEquityIndex, EquityFixings, EquityReturnType, OptionType};
use ql_math::sample_moments::OrderedSum;
use ql_math::scaled_math::log_ratio;
use ql_mc::{HestonQeError, HestonQeStep, PhiloxRng};
use ql_models::{ForwardStartIntegration, ForwardStartPrice, ForwardStartUnits};
use ql_time::Date;
use thiserror::Error;

#[derive(Clone, Copy, Debug)]
pub struct CliquetBounds {
    /// Clip each signed return before applying its reset-level scaling.
    pub local: (f64, f64),
    /// Clip the final aggregate in the specified payoff units, before notional.
    pub global: Option<(f64, f64)>,
}

#[derive(Clone, Copy, Debug)]
pub struct CliquetMonteCarlo {
    pub steps_per_interval: usize,
    pub pairs: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct DatedHestonCliquet {
    index: DatedEquityIndex,
    resets: Vec<Date>,
    payment: Date,
    side: OptionType,
    units: ForwardStartUnits,
    local: (f64, f64),
    global: Option<(f64, f64)>,
    notional: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CliquetMcPrice {
    pub price: f64,
    /// Sampling error over independent antithetic pairs, excluding QE time discretization error.
    pub standard_error: f64,
    pub pairs: usize,
}

#[derive(Debug, Error)]
pub enum HestonCliquetError {
    #[error(transparent)]
    Trade(#[from] DatedForwardStartError),
    #[error(transparent)]
    Path(#[from] HestonQeError),
    #[error("invalid cliquet terms or simulation budget")]
    Invalid,
    #[error("a global clip on stochastic coupons requires the joint return law")]
    GlobalClip,
    #[error("unrepresentable cliquet result")]
    Numerical,
}
type Result<T> = std::result::Result<T, HestonCliquetError>;

impl DatedHestonCliquet {
    /// Each coupon clips ±(S_end/S_start−1). In currency units it is then
    /// multiplied by S_start. The optional global clip acts on the sum before
    /// notional scaling. Quotes may be signed; there is no principal redemption.
    pub fn new(
        index: DatedEquityIndex,
        resets: Vec<Date>,
        payment: Date,
        side: OptionType,
        units: ForwardStartUnits,
        bounds: CliquetBounds,
        notional: f64,
    ) -> Result<Self> {
        let CliquetBounds { local, global } = bounds;
        let valid = |(l, u): (f64, f64)| l.is_finite() && u.is_finite() && l <= u;
        if resets.len() < 2
            || resets.windows(2).any(|p| p[0] >= p[1])
            || resets[resets.len() - 1] > payment
            || resets.iter().any(|d| !index.is_valid_fixing_date(*d))
            || index.return_type() != EquityReturnType::Price
            || !(notional > 0. && notional.is_finite())
            || !valid(local)
            || !global.is_none_or(valid)
        {
            return Err(HestonCliquetError::Invalid);
        }
        // A positive index cannot lose more than its entire initial value.
        let local = match side {
            OptionType::Call => (local.0.max(-1.).min(local.1), local.1),
            OptionType::Put => (local.0, local.1.min(1.).max(local.0)),
        };
        Ok(Self {
            index,
            resets,
            payment,
            side,
            units,
            local,
            global,
            notional,
        })
    }
    fn sign(&self) -> f64 {
        if self.side.is_call() { 1. } else { -1. }
    }
    fn coupon(&self, ret: f64, anchor: f64) -> f64 {
        let r = (self.sign() * ret).clamp(self.local.0, self.local.1);
        if self.units == ForwardStartUnits::Currency {
            r * anchor
        } else {
            r
        }
    }
    fn finish(&self, sum: f64) -> f64 {
        self.global.map_or(sum, |(l, u)| sum.clamp(l, u))
    }
    // A flat global clip, or a flat return coupon on a ratio notional,
    // makes the cash contractual even before any reset is observed.
    fn known_cash(&self) -> Option<f64> {
        if let Some((l, u)) = self.global
            && l == u
        {
            return Some(l);
        }
        if self.local == (0., 0.) {
            return Some(self.finish(0.));
        }
        if self.units == ForwardStartUnits::Ratio {
            let n = (self.resets.len() - 1) as f64;
            let (lo, hi) = (self.finish(n * self.local.0), self.finish(n * self.local.1));
            if lo == hi {
                return Some(lo);
            }
        }
        None
    }
    fn paid(&self, t: Date, include_payment_today: bool) -> bool {
        self.payment < t || (self.payment == t && !include_payment_today)
    }
    fn history(
        &self,
        t: Date,
        market: &HestonEquityMarket<'_>,
        fix: &EquityFixings,
    ) -> Result<(usize, Option<f64>, f64)> {
        if fix.index() != &self.index {
            return Err(HestonCliquetError::Invalid);
        }
        let mut known = self.resets.partition_point(|d| *d <= t);
        if self.local.0 == self.local.1 && self.units == ForwardStartUnits::Currency {
            // The final fixed multiple uses only the last reset anchor.
            known = known.min(self.resets.len() - 1);
        }
        let mut prev = None;
        let mut sum = OrderedSum::default();
        for &d in &self.resets[..known] {
            let x = market.observation(t, d, fix)?;
            if let Some(y) = prev {
                let ret = (x - y) / y;
                let signed = self.sign() * ret;
                if self.units == ForwardStartUnits::Currency
                    && self.local.0 < self.local.1
                    && (self.local.0..=self.local.1).contains(&signed)
                {
                    // An unclipped coupon is the difference of the two prints.
                    sum.add_pair(self.sign() * x, -self.sign() * y);
                } else {
                    sum.add(self.coupon(ret, y));
                }
            }
            prev = Some(x);
        }
        Ok((known, prev, finite(sum.value())?))
    }

    fn remaining_bounds(&self, known: usize, prev: Option<f64>, sum: f64) -> (f64, f64) {
        let count = self.resets.len() - known.max(1);
        let factor = if self.units == ForwardStartUnits::Ratio {
            count as f64
        } else if count == 0 {
            0.
        } else if count == 1
            && let Some(anchor) = prev
        {
            anchor
        } else {
            // Future reset levels are positive but not bounded above.
            return (
                if self.local.0 >= 0. {
                    sum
                } else {
                    f64::NEG_INFINITY
                },
                if self.local.1 <= 0. {
                    sum
                } else {
                    f64::INFINITY
                },
            );
        };
        (
            factor.mul_add(self.local.0, sum),
            factor.mul_add(self.local.1, sum),
        )
    }

    fn discount(&self, t: Date, m: &HestonEquityMarket<'_>) -> Result<f64> {
        if self.payment == t {
            return Ok(1.);
        }
        Ok(m.funding
            .relative_discount(t, self.payment)
            .map_err(DatedForwardStartError::from)?)
    }

    /// Exact local cap/floor replication in forward-start options. This uses
    /// linearity of expectation, not independence of the coupon intervals.
    pub fn price_local(
        &self,
        t: Date,
        m: &HestonEquityMarket<'_>,
        fix: &EquityFixings,
        include_payment_today: bool,
        num: ForwardStartIntegration,
    ) -> Result<ForwardStartPrice> {
        let mut out = ForwardStartPrice {
            price: 0.,
            estimated_error: 0.,
            evaluations: 0,
        };
        if self.paid(t, include_payment_today) {
            return Ok(out);
        }
        if fix.index() != &self.index {
            return Err(HestonCliquetError::Invalid);
        }
        if let Some(cash) = self.known_cash() {
            out.price =
                finite((Wide::from_f64(self.notional) * self.discount(t, m)? * cash).to_f64())?;
            return Ok(out);
        }
        let (known, prev, sum) = self.history(t, m, fix)?;
        let discount = Wide::from_f64(self.notional) * self.discount(t, m)?;
        let (low, high) = self.remaining_bounds(known, prev, sum);
        if self.finish(low) == self.finish(high) {
            out.price = finite((discount * self.finish(low)).to_f64())?;
            return Ok(out);
        }
        if let Some((l, u)) = self.global
            && (l > low || u < high)
        {
            return Err(HestonCliquetError::GlobalClip);
        }
        if !(m.spot > 0. && m.spot.is_finite()) {
            return Err(HestonCliquetError::Invalid);
        }
        let open = &self.resets[known.saturating_sub(1)..];
        let count = (open.len() - 1) as f64;
        if !(num.abs_tolerance.is_finite()
            && num.abs_tolerance > 0.
            && num.rel_tolerance.is_finite()
            && num.rel_tolerance >= 0.
            && num.max_evaluations > 0)
        {
            return Err(HestonCliquetError::Invalid);
        }
        let mut used = 0usize;
        let mut abs = num.abs_tolerance;
        let mut rel = num.rel_tolerance;
        for _ in 0..2 {
            let mut pv = discount * sum;
            out.estimated_error = 0.;
            for pair in open.windows(2) {
                let (start, end) = (pair[0], pair[1]);
                let scale = Wide::from_f64(self.notional)
                    * m.funding
                        .relative_discount(end, self.payment)
                        .map_err(DatedForwardStartError::from)?;
                let budget = num.max_evaluations - used;
                if budget == 0 {
                    return Err(DatedForwardStartError::Engine(
                        ql_models::ForwardStartError::NoConvergence,
                    )
                    .into());
                }
                let cfg = per_unit(
                    ForwardStartIntegration {
                        abs_tolerance: (abs / count).max(f64::from_bits(1)),
                        rel_tolerance: rel,
                        max_evaluations: budget,
                    },
                    scale,
                )?;
                let (leg, growth) = m.live_interval(t, start, end, 1.)?;
                let anchor = if start <= t { prev } else { None };
                let v = leg
                    .price_clipped_return_with_log_carry(
                        &m.params,
                        self.units,
                        self.side.is_call(),
                        anchor,
                        self.local,
                        Some(growth),
                        cfg,
                    )
                    .map_err(DatedForwardStartError::from)?;
                pv = pv + scale * v.price;
                out.estimated_error += (scale * v.estimated_error).to_f64();
                used = used
                    .checked_add(v.evaluations)
                    .ok_or(HestonCliquetError::Numerical)?;
            }
            out.price = finite(pv.to_f64())?;
            finite(out.estimated_error)?;
            let target = num
                .rel_tolerance
                .mul_add(out.price.abs(), num.abs_tolerance);
            if out.estimated_error <= target {
                out.evaluations = used;
                return Ok(out);
            }
            // Individual signed coupons may cancel. Allocate the tighter
            // portfolio target to their absolute errors on a second pass.
            abs = target * 0.5;
            rel = 0.;
        }
        Err(DatedForwardStartError::Engine(ql_models::ForwardStartError::NoConvergence).into())
    }

    /// Price with one joint Heston path per scenario. Each supplied subdivision
    /// count applies to every remaining observation interval, including time
    /// to the first future reset. Standard error is not time-grid bias.
    pub fn price_mc(
        &self,
        t: Date,
        m: &HestonEquityMarket<'_>,
        fix: &EquityFixings,
        include_payment_today: bool,
        simulation: CliquetMonteCarlo,
    ) -> Result<CliquetMcPrice> {
        let CliquetMonteCarlo {
            steps_per_interval,
            pairs,
            seed,
        } = simulation;
        let fixed = |x| {
            Ok(CliquetMcPrice {
                price: finite(x)?,
                standard_error: 0.,
                pairs: 0,
            })
        };
        if self.paid(t, include_payment_today) {
            return fixed(0.);
        }
        if fix.index() != &self.index {
            return Err(HestonCliquetError::Invalid);
        }
        if let Some(cash) = self.known_cash() {
            return fixed((Wide::from_f64(self.notional) * self.discount(t, m)? * cash).to_f64());
        }
        let (known, prev, sum) = self.history(t, m, fix)?;
        let scale = Wide::from_f64(self.notional) * self.discount(t, m)?;
        let (low, high) = self.remaining_bounds(known, prev, sum);
        if self.finish(low) == self.finish(high) {
            return fixed((scale * self.finish(low)).to_f64());
        }
        let end_dates = &self.resets[known..];
        if pairs < 2
            || steps_per_interval == 0
            || end_dates
                .len()
                .checked_mul(steps_per_interval)
                .is_none_or(|n| n > u32::MAX as usize)
            || !(m.spot.is_finite() && m.spot > 0.)
        {
            return Err(HestonCliquetError::Invalid);
        }
        let mut steps = Vec::with_capacity(end_dates.len());
        let (mut from, mut time) = (t, 0.);
        for &end in end_dates {
            let to = m.model_clock.year_fraction(t, end, None, None);
            let (_, _, growth) = m.carry(from, end)?;
            steps.push(HestonQeStep::new(
                &m.params,
                (to - time) / steps_per_interval as f64,
                growth / steps_per_interval as f64,
            )?);
            from = end;
            time = to;
        }
        let rng = PhiloxRng::new(seed);
        let mut moments = ql_mc::MonteCarloMoments::default();
        let first_gap = prev.map_or(0., |p| log_ratio(m.spot, p));
        for p in 0..pairs {
            let mut s = [prev.unwrap_or(m.spot); 2];
            let mut v = [m.params.v0; 2];
            let mut initial = OrderedSum::default();
            initial.add(sum);
            let mut cash = [initial; 2];
            let mut counter = 0;
            for (h, step) in steps.iter().enumerate() {
                let mut log_return = [if h == 0 { first_gap } else { 0. }; 2];
                for _ in 0..steps_per_interval {
                    let z = rng.normal4(p as u64, counter);
                    counter += 1;
                    for (j, sign) in [(0, 1.), (1, -1.)] {
                        let (lr, nv) = step.advance(v[j], z[0] * sign, z[1] * sign)?;
                        log_return[j] += lr;
                        v[j] = nv;
                    }
                }
                for j in 0..2 {
                    if known > 0 || h > 0 {
                        cash[j].add(self.coupon(log_return[j].exp_m1(), s[j]));
                    }
                    if self.units == ForwardStartUnits::Currency && h + 1 < steps.len() {
                        let inc = log_return[j];
                        s[j] = finite(if inc.abs() > 700. {
                            (s[j].ln() + inc).exp()
                        } else {
                            s[j] * inc.exp()
                        })?;
                        if s[j] <= 0. {
                            return Err(HestonCliquetError::Numerical);
                        }
                    }
                }
            }
            let [a, b] = cash.map(|x| self.finish(x.value()));
            let df = scale.to_f64();
            if df.is_normal() {
                moments.push_discounted_pair(a, b, df)
            } else {
                let pair = Wide::from_f64(a) + Wide::from_f64(b);
                moments.push((pair * scale * 0.5).to_f64())
            }
            .map_err(|_| HestonCliquetError::Numerical)?;
        }
        let (price, standard_error) = moments
            .estimate()
            .map_err(|_| HestonCliquetError::Numerical)?;
        Ok(CliquetMcPrice {
            price,
            standard_error,
            pairs,
        })
    }
}
fn finite(x: f64) -> Result<f64> {
    x.is_finite()
        .then_some(x)
        .ok_or(HestonCliquetError::Numerical)
}
