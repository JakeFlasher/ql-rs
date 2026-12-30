//! Per-unit cumulative CPI cap/floor premiums. Interpolate normalized European
//! payoffs at constant gross strike/forward, not annual vols or YoY optionlets.
use crate::{CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiIndex};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct CpiPremiumBasis {
    /// All premiums and discount factors are present values at this date.
    pub reference_date: Date,
    /// Common original contract start; all forward ratios use its known base CPI.
    pub start_date: Date,
    pub index: MonthlyCpiIndex,
    pub lag_months: u32,
    pub interpolation: CpiInterpolation,
    /// Applied to start_date and the contractual (not payment) maturity.
    pub strike_clock: DayCounter,
}

#[derive(Clone, Copy, Debug)]
pub struct CpiPremiumTerm<T> {
    pub maturity: Date,
    pub payment: Date,
    /// Forward of the contractual, lagged reference CPI / known base, under
    /// this payment's measure. Not an annual inflation swap rate.
    pub forward_ratio: T,
    pub payment_discount: T,
}
#[derive(Clone, Copy, Debug)]
pub struct CpiPremiumQuote<T> {
    pub annual_strike: f64,
    pub is_cap: bool,
    /// Discounted currency per one unit notional, not basis points.
    pub premium: T,
}
#[derive(Clone, Debug)]
pub struct CpiPremiumSlice<T> {
    pub term: CpiPremiumTerm<T>,
    pub quotes: Vec<CpiPremiumQuote<T>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpiPremiumWings {
    /// Gross strike/forward must lie in each contributing slice.
    Bounded,
    /// Extend each end secant until its OTM premium reaches zero; thereafter
    /// only intrinsic remains. No maturity extrapolation in either policy.
    LinearToIntrinsic,
}
#[derive(Clone, Copy, Debug)]
pub struct CpiUnitPremiums<T> {
    pub cap: T,
    pub floor: T,
}
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CpiPremiumError {
    #[error("invalid CPI premium term, strike, discount or quote")]
    InvalidInput,
    #[error("duplicate CPI maturity or quote")]
    Duplicate,
    #[error("overlapping CPI cap and floor premiums violate parity")]
    Parity,
    #[error("CPI premium slice violates payoff bounds, vertical spreads or convexity")]
    StaticArbitrage,
    #[error("outside the supported CPI premium domain")]
    OutsideDomain,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
}
use CpiPremiumError as E;
#[derive(Clone, Copy, Debug)]
struct Point<T> {
    x: T,
    log_strike: f64,
    quote: CpiPremiumQuote<T>,
    cap: T,
    floor: T,
}
#[derive(Clone, Debug)]
struct Smile<T> {
    term: CpiPremiumTerm<T>,
    years: f64,
    points: Vec<Point<T>>,
}
#[derive(Clone, Debug)]
pub struct CpiPremiumSurface<T> {
    basis: CpiPremiumBasis,
    slices: Vec<Smile<T>>,
    wings: CpiPremiumWings,
}
fn positive<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.
}
// Keep the small tail digital in its original coordinates. Subtracting
// one from every put slope can erase an entire butterfly.
pub(super) enum PremiumSlope {
    Cap(f64),
    Floor(f64),
}
impl PremiumSlope {
    pub(super) fn advance(
        &mut self,
        [ca, pa]: [f64; 2],
        [cb, pb]: [f64; 2],
        width: f64,
        floor_side: bool,
        tol: f64,
    ) -> bool {
        let previous = match *self {
            Self::Floor(s) if !floor_side => s - 1.,
            Self::Floor(s) | Self::Cap(s) => s,
        };
        let (outer, inner, slope) = if floor_side {
            (pa, pb, (pb - pa) / width)
        } else {
            (cb, ca, (cb - ca) / width)
        };
        *self = if floor_side {
            Self::Floor(slope)
        } else {
            Self::Cap(slope)
        };
        // A positive tail payoff needs nonzero probability past its strike.
        (outer == 0. || outer < inner)
            && (!floor_side || cb == 0. || slope < 1.)
            && slope.is_finite()
            && slope.abs() <= 1. + tol
            && slope + tol * slope.abs().max(previous.abs()) >= previous
    }
}
impl CpiPremiumBasis {
    fn years<T: Real>(&self, t: CpiPremiumTerm<T>) -> Result<f64, E> {
        let end = CpiObservation::resolve(t.maturity, self.lag_months, self.interpolation)?;
        let y = self
            .strike_clock
            .year_fraction(self.start_date, t.maturity, None, None);
        if t.maturity <= self.reference_date
            || t.payment <= self.reference_date
            || end.latest_month() > self.index.availability_month(t.payment)?
            || !positive(t.forward_ratio)
            || !positive(t.payment_discount)
            || !positive(t.forward_ratio * t.payment_discount)
            || !(y > 0. && y.is_finite())
        {
            return Err(E::InvalidInput);
        }
        Ok(y)
    }
}
fn strike<T: Real>(k: T, y: f64, f: T) -> Result<(T, T, T), E> {
    if !k.all_lanes_finite() || k.val() <= -1. {
        return Err(E::InvalidInput);
    }
    let log_strike = k.ln_1p() * y;
    let mut log_m = log_strike - f.ln();
    // As in CpiGrowth::strike_gap, honor an exact non-unit gross tie.
    // Around one the annual strike itself can be smaller than one ulp.
    if f.val() != 1. && log_strike.val().exp() == f.val() {
        log_m -= T::from_f64(log_m.val());
    }
    let m = log_m.exp();
    if !positive(m) {
        return Err(E::InvalidInput);
    }
    Ok((m, log_m.exp_m1(), log_strike))
}
// Use the contract's net growth when forming 1 + growth erases part
// of the spread. Otherwise keep both gross levels for exact cash parity.
pub(crate) fn strike_terms<T: Real>(forward: T, log_strike: f64) -> (T, Option<T>) {
    let gross = T::from_f64(log_strike.exp());
    let growth = crate::dated_zciis::CpiGrowth {
        gross: forward,
        net: forward - 1.,
    };
    let gap = growth.strike_gap(gross, T::from_f64(log_strike.exp_m1()));
    (
        gross,
        (gap.val() != forward.val() - gross.val()).then_some(gap),
    )
}

impl<T: Real> CpiPremiumQuote<T> {
    fn payoffs(self, term: CpiPremiumTerm<T>, log_strike: f64) -> CpiUnitPremiums<T> {
        let df = term.payment_discount;
        let (k, gap) = strike_terms(term.forward_ratio, log_strike);
        let (f, k) = gap.map_or((term.forward_ratio, k), |d| (d, T::zero()));
        let (a, b) = if self.is_cap { (f, k) } else { (k, f) };
        let one = ScaledJetCoeff::from_f64(1.);
        let other = if self.premium.val() == df.val() * (a.val() - b.val()) {
            self.premium - df * (a - b)
        } else {
            T::sum_products(&[
                (one, [self.premium, T::one()]),
                (-one, [df, a]),
                (one, [df, b]),
            ])
        };
        let (cap, floor) = if self.is_cap {
            (self.premium, other)
        } else {
            (other, self.premium)
        };
        CpiUnitPremiums { cap, floor }
    }
}
impl<T: Real> Point<T> {
    // At a common forward, subtract the log strikes before forming K/F.
    // Even K/F - 1 can coincide at adjacent strikes away from a unit forward.
    fn offset(self, x: T, log_strike: T) -> T {
        if (log_strike.val() - self.log_strike).abs() <= 0.5 {
            self.x * (log_strike - self.log_strike).exp_m1()
        } else {
            x - self.x
        }
    }
}

fn lerp<T: Real>(a: T, b: T, w: T) -> T {
    // Preserve a tiny premium even at the right endpoint of a steep slice.
    if w.val() > 0.5 {
        b + (a - b) * (T::one() - w)
    } else {
        a + (b - a) * w
    }
}
impl<T: Real> Smile<T> {
    fn new(mut slice: CpiPremiumSlice<T>, years: f64, wings: CpiPremiumWings) -> Result<Self, E> {
        let t = slice.term;
        let scale = t.payment_discount * t.forward_ratio;
        let mut points = Vec::new();
        slice
            .quotes
            .sort_by(|a, b| a.annual_strike.total_cmp(&b.annual_strike));
        for group in slice
            .quotes
            .chunk_by(|a, b| a.annual_strike == b.annual_strike)
        {
            let (x, delta, log_strike) =
                strike(T::from_f64(group[0].annual_strike), years, t.forward_ratio)?;
            let mut c = None;
            let mut p = None;
            for q in group {
                if !q.premium.all_lanes_finite() || q.premium.val() < 0. {
                    return Err(E::InvalidInput);
                }
                let cell = if q.is_cap { &mut c } else { &mut p };
                if cell.replace(*q).is_some() {
                    return Err(E::Duplicate);
                }
            }
            if let (Some(c), Some(p)) = (c, p) {
                let (c, p) = (c.premium / scale, p.premium / scale);
                let residual = c - p + delta;
                if residual.val().abs()
                    > 128.
                        * f64::EPSILON
                        * (c.val() + p.val() + delta.val().abs()).max(f64::MIN_POSITIVE)
                {
                    return Err(E::Parity);
                }
            }
            // In a redundant overlap the OTM quote supplies the independent
            // market tangent (cap at ATM). No fictitious second quote risk.
            let quote = if delta.val() >= 0. { c.or(p) } else { p.or(c) }.ok_or(E::InvalidInput)?;
            let cash = quote.payoffs(t, log_strike.val());
            let (cap, floor) = (cash.cap / scale, cash.floor / scale);
            if !cap.all_lanes_finite()
                || !floor.all_lanes_finite()
                || cap.val() < 0.
                || floor.val() < 0.
                || cap.val() > 1. + 8. * f64::EPSILON
                || floor.val() > x.val() * (1. + 8. * f64::EPSILON)
            {
                return Err(E::StaticArbitrage);
            }
            points.push(Point {
                x,
                log_strike: log_strike.val(),
                quote,
                cap,
                floor,
            });
        }
        let first = points.first().ok_or(E::InvalidInput)?;
        if points.len() == 1 && wings != CpiPremiumWings::Bounded {
            return Err(E::OutsideDomain);
        }
        // Anchor at zero gross strike, where normalized (cap, floor) = (1, 0).
        let log_f = t.forward_ratio.val().ln();
        let mut prev = if first.log_strike <= log_f {
            PremiumSlope::Floor(first.floor.val() / first.x.val())
        } else {
            PremiumSlope::Cap((first.cap.val() - 1.) / first.x.val())
        };
        for ab in points.windows(2) {
            let (a, b) = (ab[0], ab[1]);
            let dx = a.x.val() * (b.log_strike - a.log_strike).exp_m1();
            let dx = if dx.is_finite() {
                dx
            } else {
                b.x.val() - a.x.val()
            };
            if dx <= 0. || !dx.is_finite() {
                return Err(E::InvalidInput);
            }
            if !prev.advance(
                [a.cap.val(), a.floor.val()],
                [b.cap.val(), b.floor.val()],
                dx,
                b.log_strike <= log_f,
                64. * f64::EPSILON,
            ) {
                return Err(E::StaticArbitrage);
            }
        }
        Ok(Self {
            term: t,
            years,
            points,
        })
    }

    fn original_quote(&self, term: CpiPremiumTerm<T>, k: T) -> Option<&Point<T>> {
        if k.has_nonzero_derivative_lanes()
            || !self
                .term
                .forward_ratio
                .same_value_and_risk(&term.forward_ratio)
            || !self
                .term
                .payment_discount
                .same_value_and_risk(&term.payment_discount)
        {
            return None;
        }
        let i = self
            .points
            .partition_point(|p| p.quote.annual_strike < k.val());
        self.points
            .get(i)
            .filter(|p| p.quote.annual_strike == k.val())
    }

    // Return OTM normalized premium for THIS query sign so time interpolation
    // too can preserve a tiny OTM tail without subtracting two intrinsic prices.
    fn otm(&self, x: T, delta: T, log_strike: T, forward: T, w: CpiPremiumWings) -> Result<T, E> {
        // An identical recorded forward cancels exactly, including on a
        // bounded one-point smile. Equal primals alone cannot establish that.
        let log_k = if self.term.forward_ratio.same_value_and_risk(&forward) {
            log_strike
        } else {
            log_strike + ql_math::scaled_math::log_ratio(self.term.forward_ratio, forward)
        };
        let put = delta.val() < 0.;
        let v = |n: Point<T>| if put { n.floor } else { n.cap };
        let p = &self.points;
        let n = p.len();
        if n == 1 {
            let dx = log_k - p[0].log_strike;
            return if dx.val() == 0. && !dx.has_nonzero_derivative_lanes() {
                Ok(v(p[0]))
            } else {
                Err(E::OutsideDomain)
            };
        }
        let below = log_k.val() < p[0].log_strike;
        let above = log_k.val() > p[n - 1].log_strike;
        if (below || above) && w == CpiPremiumWings::Bounded {
            return Err(E::OutsideDomain);
        }
        let i = p
            .partition_point(|a| a.log_strike <= log_k.val())
            .clamp(1, n - 1)
            - 1;
        let (a, b) = (p[i], p[i + 1]);
        let weight = a.offset(x, log_k) / a.offset(b.x, T::from_f64(b.log_strike));
        let premium = if below {
            let floor = lerp(a.floor, b.floor, weight).max_val(T::zero());
            if put { floor } else { floor - delta }
        } else if above {
            let cap = lerp(a.cap, b.cap, weight).max_val(T::zero());
            if put { cap + delta } else { cap }
        } else {
            lerp(v(a), v(b), weight)
        };
        let limit = if put { x.val() } else { 1. };
        if !premium.all_lanes_finite()
            || premium.val() < 0.
            || premium.val() > limit * (1. + 8. * f64::EPSILON)
        {
            return Err(E::StaticArbitrage);
        }
        Ok(premium)
    }
}
impl<T: Real> CpiPremiumSurface<T> {
    pub fn new(
        basis: CpiPremiumBasis,
        mut slices: Vec<CpiPremiumSlice<T>>,
        wings: CpiPremiumWings,
    ) -> Result<Self, E> {
        TapeScope::rollback_on_err(|| {
            let start =
                CpiObservation::resolve(basis.start_date, basis.lag_months, basis.interpolation)?;
            if slices.is_empty()
                || basis.start_date > basis.reference_date
                || start.latest_month() > basis.index.availability_month(basis.reference_date)?
            {
                return Err(E::InvalidInput);
            }
            slices.sort_by_key(|s| s.term.maturity);
            let mut smiles: Vec<Smile<T>> = Vec::with_capacity(slices.len());
            for s in slices {
                let y = basis.years(s.term)?;
                if let Some(prev) = smiles.last() {
                    if prev.term.maturity == s.term.maturity {
                        return Err(E::Duplicate);
                    }
                    if prev.years >= y {
                        return Err(E::InvalidInput);
                    }
                }
                smiles.push(Smile::new(s, y, wings)?);
            }
            Ok(Self {
                basis,
                slices: smiles,
                wings,
            })
        })
    }

    /// Exact original dated quote term, never a synthetic interpolated payment.
    pub fn pillar_term(&self, maturity: Date) -> Option<CpiPremiumTerm<T>> {
        let i = self
            .slices
            .binary_search_by_key(&maturity, |s| s.term.maturity)
            .ok()?;
        Some(self.slices[i].term)
    }
    pub fn basis(&self) -> &CpiPremiumBasis {
        &self.basis
    }

    /// Sticky forward-moneyness transfer: blend the normalized smiles in
    /// contract years using the supplied term's own forward and payment DF.
    /// At an existing maturity keep its contractual payment date. A quote is
    /// not a valuation of a seasoned trade or an alternate base/lag/notional.
    pub fn unit_premiums(
        &self,
        term: CpiPremiumTerm<T>,
        annual_strike: T,
    ) -> Result<CpiUnitPremiums<T>, E> {
        self.unit_premiums_and_side(term, annual_strike)
            .map(|(prices, _)| prices)
    }

    // Strip the original side in cash units at a quoted strike. Elsewhere
    // use the interpolated OTM side, including at a moved forward.
    pub(crate) fn unit_premiums_and_side(
        &self,
        term: CpiPremiumTerm<T>,
        annual_strike: T,
    ) -> Result<(CpiUnitPremiums<T>, bool), E> {
        TapeScope::rollback_on_err(|| {
            let y = self.basis.years(term)?;
            let (x, delta, log_k) = strike(annual_strike, y, term.forward_ratio)?;
            let prices = &self.slices;
            let otm = match prices.binary_search_by_key(&term.maturity, |s| s.term.maturity) {
                Ok(i) => {
                    let smile = &prices[i];
                    if smile.term.payment != term.payment {
                        return Err(E::InvalidInput);
                    }
                    if let Some(p) = smile.original_quote(term, annual_strike) {
                        return Ok((p.quote.payoffs(term, p.log_strike), p.quote.is_cap));
                    }
                    smile.otm(x, delta, log_k, term.forward_ratio, self.wings)?
                }
                Err(i) if i > 0 && i < prices.len() => {
                    let (a, b) = (&prices[i - 1], &prices[i]);
                    let w = (y - a.years) / (b.years - a.years);
                    if !(0.0..=1.0).contains(&w) {
                        return Err(E::InvalidInput);
                    }
                    lerp(
                        a.otm(x, delta, log_k, term.forward_ratio, self.wings)?,
                        b.otm(x, delta, log_k, term.forward_ratio, self.wings)?,
                        T::from_f64(w),
                    )
                }
                Err(_) => return Err(E::OutsideDomain),
            };
            let scale = term.payment_discount * term.forward_ratio;
            let (c, p) = if delta.val() < 0. {
                (otm - delta, otm)
            } else {
                (otm, otm + delta)
            };
            let result = CpiUnitPremiums {
                cap: c * scale,
                floor: p * scale,
            };
            if !(result.cap.all_lanes_finite() && result.floor.all_lanes_finite()) {
                return Err(E::InvalidInput);
            }
            Ok((result, delta.val() >= 0.))
        })
    }
}
