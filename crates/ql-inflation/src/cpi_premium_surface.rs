//! Per-unit cumulative CPI cap/floor premiums. Interpolate normalized European
//! payoffs at constant gross strike/forward, not annual vols or YoY optionlets.
use crate::{CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiIndex};
use ql_ad::{Real, TapeScope};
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
fn strike<T: Real>(k: T, y: f64, f: T) -> Result<(T, T), E> {
    if !k.all_lanes_finite() || k.val() <= -1. {
        return Err(E::InvalidInput);
    }
    let log_m = k.ln_1p() * y - f.ln();
    let m = log_m.exp();
    if !positive(m) {
        return Err(E::InvalidInput);
    }
    Ok((m, log_m.exp_m1()))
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
            let (x, delta) = strike(T::from_f64(group[0].annual_strike), years, t.forward_ratio)?;
            let mut c = None;
            let mut p = None;
            for q in group {
                if !q.premium.all_lanes_finite() || q.premium.val() < 0. {
                    return Err(E::InvalidInput);
                }
                let cell = if q.is_cap { &mut c } else { &mut p };
                if cell.replace(q.premium / scale).is_some() {
                    return Err(E::Duplicate);
                }
            }
            if let (Some(c), Some(p)) = (c, p) {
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
            let (cap, floor) = if (delta.val() >= 0. && c.is_some()) || p.is_none() {
                let c = c.ok_or(E::InvalidInput)?;
                (c, c + delta)
            } else {
                let p = p.ok_or(E::InvalidInput)?;
                (p - delta, p)
            };
            if !cap.all_lanes_finite()
                || !floor.all_lanes_finite()
                || cap.val() < 0.
                || floor.val() < 0.
                || cap.val() > 1. + 8. * f64::EPSILON
                || floor.val() > x.val() * (1. + 8. * f64::EPSILON)
            {
                return Err(E::StaticArbitrage);
            }
            points.push(Point { x, cap, floor });
        }
        let first = points.first().ok_or(E::InvalidInput)?;
        if points.len() == 1 && wings != CpiPremiumWings::Bounded {
            return Err(E::OutsideDomain);
        }
        // Slope of the normalized call from K/F=0, where C/(DF*F)=1.
        let mut prev = if first.x.val() < 1. {
            (first.floor / first.x).val() - 1.
        } else {
            ((first.cap - T::one()) / first.x).val()
        };
        for ab in points.windows(2) {
            let (a, b) = (ab[0], ab[1]);
            let dx = b.x - a.x;
            if dx.val() <= 0. || !dx.all_lanes_finite() {
                return Err(E::InvalidInput);
            }
            let slope = if b.x.val() <= 1. {
                ((b.floor - a.floor) / dx).val() - 1.
            } else {
                ((b.cap - a.cap) / dx).val()
            };
            let tol = 64. * f64::EPSILON;
            if !slope.is_finite() || slope + tol < prev || slope > tol || slope < -1. - tol {
                return Err(E::StaticArbitrage);
            }
            prev = slope;
        }
        if points.len() > 1 && prev >= 0. && points.last().unwrap().cap.val() > 0. {
            return Err(E::StaticArbitrage);
        }
        Ok(Self {
            term: t,
            years,
            points,
        })
    }

    // Return OTM normalized premium for THIS query sign so time interpolation
    // too can preserve a tiny OTM tail without subtracting two intrinsic prices.
    fn otm(&self, x: T, delta: T, w: CpiPremiumWings) -> Result<T, E> {
        let put = delta.val() < 0.;
        let v = |n: Point<T>| if put { n.floor } else { n.cap };
        let p = &self.points;
        let n = p.len();
        if n == 1 {
            let dx = x - p[0].x;
            return if dx.val() == 0. && !dx.has_nonzero_derivative_lanes() {
                Ok(v(p[0]))
            } else {
                Err(E::OutsideDomain)
            };
        }
        let below = x.val() < p[0].x.val();
        let above = x.val() > p[n - 1].x.val();
        if (below || above) && w == CpiPremiumWings::Bounded {
            return Err(E::OutsideDomain);
        }
        let i = p.partition_point(|a| a.x.val() <= x.val()).clamp(1, n - 1) - 1;
        let (a, b) = (p[i], p[i + 1]);
        let weight = (x - a.x) / (b.x - a.x);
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
        TapeScope::rollback_on_err(|| {
            let y = self.basis.years(term)?;
            let (x, delta) = strike(annual_strike, y, term.forward_ratio)?;
            let prices = &self.slices;
            let otm = match prices.binary_search_by_key(&term.maturity, |s| s.term.maturity) {
                Ok(i) => {
                    if prices[i].term.payment != term.payment {
                        return Err(E::InvalidInput);
                    }
                    prices[i].otm(x, delta, self.wings)?
                }
                Err(i) if i > 0 && i < prices.len() => {
                    let (a, b) = (&prices[i - 1], &prices[i]);
                    let w = (y - a.years) / (b.years - a.years);
                    if !(0.0..=1.0).contains(&w) {
                        return Err(E::InvalidInput);
                    }
                    lerp(
                        a.otm(x, delta, self.wings)?,
                        b.otm(x, delta, self.wings)?,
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
            Ok(result)
        })
    }
}
