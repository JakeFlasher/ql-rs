//! Arbitrage-checked YoY cap/floor term-price surface and piecewise YoY optionlet
//! volatility stripper across fixing observation dates.
//!
//! Matches and strengthens QuantLib's `YoYCapFloorTermPriceSurface`,
//! `InterpolatedYoYOptionletStripper`, and `KInterpolatedYoYOptionletVolatilitySurface`
//! (`ql/experimental/inflation/`), preserving the full strike union, YoY swap parity,
//! vertical/butterfly static-arbitrage checks, bilinear/spline queries, and exact
//! `Dual` / `Dual2` implicit-function-theorem (IFT) sensitivities.
use crate::{
    CpiInterpolation, CpiObservation, DatedCpiError, DatedYoyCapFloor, DatedYoyCapFloorError,
    MonthlyCpiIndex, YoyHistory, YoyObservation, YoySwapIndex, YoyVolModel,
    yoy_vol_observation_date,
};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{CashflowDiscount, SwapPayment, SwapValuationDates, YieldTermStructure};
use ql_math::{Interpolator1D, LinearInterpolator, NaturalCubicSpline, brent_solve};
use ql_time::{Date, DayCounter, Period, Schedule};
use ql_vol::OptionletError;
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct YoyTermPriceBasis {
    pub reference_date: Date,
    pub index: MonthlyCpiIndex,
    pub lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub clock: DayCounter,
}

#[derive(Clone, Copy, Debug)]
pub struct YoyTermPriceQuote<T: Real = f64> {
    pub annual_strike: f64,
    pub is_cap: bool,
    /// Discounted currency per unit notional (`N = 1`), not basis points.
    pub unit_price: T,
}

#[derive(Clone, Debug)]
pub struct YoyTermPriceSlice<T: Real = f64> {
    pub maturity: Date,
    /// Present-value annuity $\sum_p P(t_p^{\text{pay}}) \tau_p > 0$ of the underlying YoY leg.
    pub annuity: T,
    /// Par YoY swap rate $S_j$ for this maturity; if `None`, inferred from overlapping
    /// or intersecting cap and floor quotes via put-call-swap parity $C - P = A(S - K)$.
    pub atm_swap_rate: Option<T>,
    pub quotes: Vec<YoyTermPriceQuote<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YoyPriceInterpolation {
    Bilinear,
    Spline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YoyPriceWings {
    Bounded,
    /// Extend outer strike secants until OTM time value reaches zero, leaving pure intrinsic.
    LinearToIntrinsic,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YoyUnitPrices<T: Real = f64> {
    pub cap: T,
    pub floor: T,
    pub annuity: T,
    pub atm_swap_rate: T,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum YoyTermPriceError {
    #[error("invalid YoY term-price basis, maturity, annuity, strike, or quote")]
    InvalidInput,
    #[error("duplicate YoY maturity or duplicate cap/floor quote at one strike")]
    Duplicate,
    #[error("overlapping YoY cap and floor quotes violate YoY swap parity")]
    Parity,
    #[error("YoY term-price slice violates intrinsic bounds, vertical spreads, or convexity")]
    StaticArbitrage,
    #[error("queried maturity or strike is outside the supported YoY term-price domain")]
    OutsideDomain,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
}

#[derive(Clone, Copy, Debug)]
struct YoySlicePoint<T> {
    strike: f64,
    cap: T,
    floor: T,
}

#[derive(Clone, Debug)]
struct CheckedYoySlice<T: Real> {
    maturity: Date,
    years: f64,
    annuity: T,
    atm_swap_rate: T,
    points: Vec<YoySlicePoint<T>>,
}

#[derive(Clone, Debug)]
pub struct YoyCapFloorTermPriceSurface<T: Real = f64> {
    basis: YoyTermPriceBasis,
    slices: Vec<CheckedYoySlice<T>>,
    strikes: Vec<f64>,
    cap_strikes: Vec<f64>,
    floor_strikes: Vec<f64>,
    interpolation: YoyPriceInterpolation,
    wings: YoyPriceWings,
}

fn lerp<T: Real>(a: T, b: T, w: T) -> T {
    if w.val() > 0.5 {
        b + (a - b) * (T::one() - w)
    } else {
        a + (b - a) * w
    }
}

fn infer_atm_from_quotes<T: Real>(
    annuity: T,
    grouped: &[(f64, Option<T>, Option<T>)],
) -> Result<T, YoyTermPriceError> {
    // 1. Direct overlap at any strike K: C - P = A * (S - K) => S = K + (C - P) / A.
    for &(k, c, p) in grouped {
        if let (Some(c), Some(p)) = (c, p) {
            let s = T::from_f64(k) + (c - p) / annuity;
            if s.all_lanes_finite() && s.val() > -1.0 {
                return Ok(s);
            }
            return Err(YoyTermPriceError::InvalidInput);
        }
    }
    // 2. Disjoint floor strikes and cap strikes: intersect end secants of C(K) and P(K).
    let floors: Vec<(f64, T)> = grouped
        .iter()
        .filter_map(|&(k, _, p)| p.map(|v| (k, v)))
        .collect();
    let caps: Vec<(f64, T)> = grouped
        .iter()
        .filter_map(|&(k, c, _)| c.map(|v| (k, v)))
        .collect();
    if floors.len() < 2 || caps.len() < 2 {
        return Err(YoyTermPriceError::Parity);
    }
    let f_interp = LinearInterpolator::try_new(
        floors.iter().map(|&(k, _)| k).collect(),
        floors.iter().map(|&(_, v)| v).collect(),
    )
    .map_err(|_| YoyTermPriceError::InvalidInput)?;
    let c_interp = LinearInterpolator::try_new(
        caps.iter().map(|&(k, _)| k).collect(),
        caps.iter().map(|&(_, v)| v).collect(),
    )
    .map_err(|_| YoyTermPriceError::InvalidInput)?;

    let mut min_s = -1.0_f64;
    for &(k, p) in &floors {
        min_s = min_s.max(k - p.val() / annuity.val());
    }
    let mut max_s = f64::INFINITY;
    for &(k, c) in &caps {
        max_s = max_s.min(k + c.val() / annuity.val());
    }
    if !min_s.is_finite() || !max_s.is_finite() || min_s > max_s + 1e-12 {
        return Err(YoyTermPriceError::Parity);
    }
    let lo = min_s - 0.05;
    let hi = max_s + 0.05;
    let root = brent_solve(
        |k| c_interp.eval(T::from_f64(k)).val() - f_interp.eval(T::from_f64(k)).val(),
        lo,
        hi,
        1e-14,
        200,
    )
    .map_err(|_| YoyTermPriceError::Parity)?;
    if root <= -1.0 {
        return Err(YoyTermPriceError::Parity);
    }
    // Lift S via 1D IFT on C(S) - P(S) = 0.
    let dc = c_interp.derivative(T::from_f64(root)).val();
    let df = f_interp.derivative(T::from_f64(root)).val();
    let denom = dc - df;
    if !denom.is_finite() || denom.abs() <= 1e-14 {
        return Err(YoyTermPriceError::Parity);
    }
    let mut s = T::from_f64(root);
    let passes = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..passes {
        let diff = c_interp.eval(s) - f_interp.eval(s);
        s -= (diff - T::from_f64(diff.val())) / denom;
    }
    Ok(s)
}

impl<T: Real> CheckedYoySlice<T> {
    fn build(
        mut slice: YoyTermPriceSlice<T>,
        years: f64,
        wings: YoyPriceWings,
    ) -> Result<(Self, Vec<f64>, Vec<f64>), YoyTermPriceError> {
        use YoyTermPriceError as E;
        let a_ann = slice.annuity;
        if !a_ann.all_lanes_finite() || a_ann.val() <= 0. || slice.quotes.is_empty() {
            return Err(E::InvalidInput);
        }
        slice
            .quotes
            .sort_by(|x, y| x.annual_strike.total_cmp(&y.annual_strike));
        let mut grouped = Vec::new();
        let mut cap_ks = Vec::new();
        let mut floor_ks = Vec::new();
        for group in slice
            .quotes
            .chunk_by(|x, y| x.annual_strike == y.annual_strike)
        {
            let k = group[0].annual_strike;
            if !k.is_finite() || k <= -1.0 {
                return Err(E::InvalidInput);
            }
            let mut c = None;
            let mut p = None;
            for q in group {
                if !q.unit_price.all_lanes_finite() || q.unit_price.val() < 0.0 {
                    return Err(E::InvalidInput);
                }
                let slot = if q.is_cap { &mut c } else { &mut p };
                if slot.replace(q.unit_price).is_some() {
                    return Err(E::Duplicate);
                }
            }
            if c.is_some() {
                cap_ks.push(k);
            }
            if p.is_some() {
                floor_ks.push(k);
            }
            grouped.push((k, c, p));
        }

        let atm = match slice.atm_swap_rate {
            Some(s) => {
                if !s.all_lanes_finite() || s.val() <= -1.0 {
                    return Err(E::InvalidInput);
                }
                s
            }
            None => infer_atm_from_quotes(a_ann, &grouped)?,
        };

        let mut points = Vec::with_capacity(grouped.len());
        for (k, c, p) in grouped {
            let swap_pv = a_ann * (atm - T::from_f64(k));
            if let (Some(c), Some(p)) = (c, p) {
                let res = (c - p) - swap_pv;
                let scale = (c.val() + p.val() + swap_pv.val().abs() + a_ann.val()).max(1.0);
                if res.val().abs() > 256.0 * f64::EPSILON * scale {
                    return Err(E::Parity);
                }
            }
            let (cap, floor) = if (k >= atm.val() && c.is_some()) || p.is_none() {
                let c = c.ok_or(E::InvalidInput)?;
                (c, c - swap_pv)
            } else {
                let p = p.ok_or(E::InvalidInput)?;
                (p + swap_pv, p)
            };
            let tol = 128.0 * f64::EPSILON * a_ann.val().max(1.0);
            let intrinsic_cap = swap_pv.val().max(0.0);
            let intrinsic_floor = (-swap_pv.val()).max(0.0);
            // Gross strike upper bound on floor: since YoY rate > -100%, (K - Y)^+ < 1 + K.
            let max_floor = a_ann.val() * (1.0 + k);
            if !cap.all_lanes_finite()
                || !floor.all_lanes_finite()
                || cap.val() + tol < intrinsic_cap
                || floor.val() + tol < intrinsic_floor
                || floor.val() > max_floor * (1.0 + 128.0 * f64::EPSILON) + tol
            {
                return Err(E::StaticArbitrage);
            }
            points.push(YoySlicePoint {
                strike: k,
                cap: cap.max_val(T::zero()),
                floor: floor.max_val(T::zero()),
            });
        }

        if points.len() == 1 && wings != YoyPriceWings::Bounded {
            return Err(E::OutsideDomain);
        }

        // Enforce rate & gross-strike monotonicity (-A <= dC/dK <= 0, 0 <= dP/dK <= A)
        // and butterfly convexity across the full strike union.
        let tol_slope = 256.0 * f64::EPSILON;
        let mut prev_slope = -1.0 - tol_slope;
        for ab in points.windows(2) {
            let (pa, pb) = (ab[0], ab[1]);
            let dk = pb.strike - pa.strike;
            if !dk.is_finite() || dk <= 0.0 {
                return Err(E::InvalidInput);
            }
            let denom = a_ann.val() * dk;
            let slope = if pb.strike <= atm.val() {
                (pb.floor.val() - pa.floor.val()) / denom - 1.0
            } else {
                (pb.cap.val() - pa.cap.val()) / denom
            };
            if !slope.is_finite()
                || slope < -1.0 - tol_slope
                || slope > tol_slope
                || slope + tol_slope < prev_slope
            {
                return Err(E::StaticArbitrage);
            }
            prev_slope = slope;
        }

        Ok((
            Self {
                maturity: slice.maturity,
                years,
                annuity: a_ann,
                atm_swap_rate: atm,
                points,
            },
            cap_ks,
            floor_ks,
        ))
    }

    fn eval_at_strike(
        &self,
        k: T,
        interp: YoyPriceInterpolation,
        wings: YoyPriceWings,
    ) -> Result<(T, T), YoyTermPriceError> {
        use YoyTermPriceError as E;
        if !k.all_lanes_finite() || k.val() <= -1.0 {
            return Err(E::InvalidInput);
        }
        let swap_pv = self.annuity * (self.atm_swap_rate - k);
        let n = self.points.len();
        if n == 1 {
            let dk = k - T::from_f64(self.points[0].strike);
            if dk.val().abs() <= 1e-15 && !dk.has_nonzero_derivative_lanes() {
                return Ok((self.points[0].cap, self.points[0].floor));
            }
            return Err(E::OutsideDomain);
        }
        let below = k.val() < self.points[0].strike;
        let above = k.val() > self.points[n - 1].strike;
        if (below || above) && wings == YoyPriceWings::Bounded {
            return Err(E::OutsideDomain);
        }
        if below {
            let (a, b) = (self.points[0], self.points[1]);
            let w = (k - T::from_f64(a.strike)) / (b.strike - a.strike);
            let floor = lerp(a.floor, b.floor, w).max_val(T::zero());
            return Ok((floor + swap_pv, floor));
        }
        if above {
            let (a, b) = (self.points[n - 2], self.points[n - 1]);
            let w = (k - T::from_f64(a.strike)) / (b.strike - a.strike);
            let cap = lerp(a.cap, b.cap, w).max_val(T::zero());
            return Ok((cap, cap - swap_pv));
        }
        let put_side = k.val() < self.atm_swap_rate.val();
        match interp {
            YoyPriceInterpolation::Bilinear | YoyPriceInterpolation::Spline if n == 2 => {
                let (a, b) = (self.points[0], self.points[1]);
                let w = (k - T::from_f64(a.strike)) / (b.strike - a.strike);
                if put_side {
                    let floor = lerp(a.floor, b.floor, w);
                    Ok((floor + swap_pv, floor))
                } else {
                    let cap = lerp(a.cap, b.cap, w);
                    Ok((cap, cap - swap_pv))
                }
            }
            YoyPriceInterpolation::Bilinear => {
                let i = self
                    .points
                    .partition_point(|p| p.strike <= k.val())
                    .clamp(1, n - 1)
                    - 1;
                let (a, b) = (self.points[i], self.points[i + 1]);
                let w = (k - T::from_f64(a.strike)) / (b.strike - a.strike);
                if put_side {
                    let floor = lerp(a.floor, b.floor, w);
                    Ok((floor + swap_pv, floor))
                } else {
                    let cap = lerp(a.cap, b.cap, w);
                    Ok((cap, cap - swap_pv))
                }
            }
            YoyPriceInterpolation::Spline => {
                let xs: Vec<f64> = self.points.iter().map(|p| p.strike).collect();
                // NaturalCubicSpline is exact on linear functions, so C_spline - P_spline == swap_pv!
                if put_side {
                    let ys: Vec<T> = self.points.iter().map(|p| p.floor).collect();
                    let sp = NaturalCubicSpline::try_new(xs, ys).map_err(|_| E::InvalidInput)?;
                    let floor = sp.eval(k).max_val((-swap_pv).max_val(T::zero()));
                    Ok((floor + swap_pv, floor))
                } else {
                    let ys: Vec<T> = self.points.iter().map(|p| p.cap).collect();
                    let sp = NaturalCubicSpline::try_new(xs, ys).map_err(|_| E::InvalidInput)?;
                    let cap = sp.eval(k).max_val(swap_pv.max_val(T::zero()));
                    Ok((cap, cap - swap_pv))
                }
            }
        }
    }
}

fn dedup_sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(|a, b| a.total_cmp(b));
    v.dedup_by(|a, b| (*a - *b).abs() <= 1e-14);
    v
}

impl<T: Real> YoyCapFloorTermPriceSurface<T> {
    pub fn new(
        basis: YoyTermPriceBasis,
        mut slices: Vec<YoyTermPriceSlice<T>>,
        interpolation: YoyPriceInterpolation,
        wings: YoyPriceWings,
    ) -> Result<Self, YoyTermPriceError> {
        TapeScope::rollback_on_err(|| {
            use YoyTermPriceError as E;
            if slices.is_empty() {
                return Err(E::InvalidInput);
            }
            slices.sort_by_key(|s| s.maturity);
            let mut checked: Vec<CheckedYoySlice<T>> = Vec::with_capacity(slices.len());
            let mut all_cap_ks = Vec::new();
            let mut all_floor_ks = Vec::new();
            for s in slices {
                let obs =
                    CpiObservation::resolve(s.maturity, basis.lag_months, basis.interpolation)?;
                let years = basis
                    .clock
                    .year_fraction(basis.reference_date, s.maturity, None, None);
                if s.maturity <= basis.reference_date
                    || obs.latest_month() > basis.index.availability_month(s.maturity)?
                    || !years.is_finite()
                    || years <= 0.0
                {
                    return Err(E::InvalidInput);
                }
                if let Some(prev) = checked.last() {
                    if prev.maturity == s.maturity {
                        return Err(E::Duplicate);
                    }
                    if prev.years >= years {
                        return Err(E::InvalidInput);
                    }
                }
                let (cs, c_ks, f_ks) = CheckedYoySlice::build(s, years, wings)?;
                all_cap_ks.extend(c_ks);
                all_floor_ks.extend(f_ks);
                checked.push(cs);
            }
            let cap_strikes = dedup_sorted(all_cap_ks);
            let floor_strikes = dedup_sorted(all_floor_ks);
            let mut union_ks = cap_strikes.clone();
            union_ks.extend_from_slice(&floor_strikes);
            let strikes = dedup_sorted(union_ks);
            Ok(Self {
                basis,
                slices: checked,
                strikes,
                cap_strikes,
                floor_strikes,
                interpolation,
                wings,
            })
        })
    }

    /// Build from QuantLib-style separate cap and floor unit-price grids (`cap_prices[strike_idx][mat_idx]`,
    /// `floor_prices[strike_idx][mat_idx]`), keeping the full strike union and verifying parity at overlaps.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cap_floor_grids(
        basis: YoyTermPriceBasis,
        maturities: &[Date],
        annuities: &[T],
        atm_swap_rates: Option<&[T]>,
        cap_strikes: &[f64],
        floor_strikes: &[f64],
        cap_prices: &[Vec<T>],
        floor_prices: &[Vec<T>],
        interpolation: YoyPriceInterpolation,
        wings: YoyPriceWings,
    ) -> Result<Self, YoyTermPriceError> {
        use YoyTermPriceError as E;
        let m = maturities.len();
        if m == 0
            || annuities.len() != m
            || atm_swap_rates.is_some_and(|s| s.len() != m)
            || cap_prices.len() != cap_strikes.len()
            || floor_prices.len() != floor_strikes.len()
            || (cap_strikes.is_empty() && floor_strikes.is_empty())
            || cap_prices.iter().any(|row| row.len() != m)
            || floor_prices.iter().any(|row| row.len() != m)
        {
            return Err(E::InvalidInput);
        }
        let mut slices = Vec::with_capacity(m);
        for j in 0..m {
            let mut quotes = Vec::with_capacity(cap_strikes.len() + floor_strikes.len());
            for (i, &k) in cap_strikes.iter().enumerate() {
                quotes.push(YoyTermPriceQuote {
                    annual_strike: k,
                    is_cap: true,
                    unit_price: cap_prices[i][j],
                });
            }
            for (i, &k) in floor_strikes.iter().enumerate() {
                quotes.push(YoyTermPriceQuote {
                    annual_strike: k,
                    is_cap: false,
                    unit_price: floor_prices[i][j],
                });
            }
            slices.push(YoyTermPriceSlice {
                maturity: maturities[j],
                annuity: annuities[j],
                atm_swap_rate: atm_swap_rates.map(|s| s[j]),
                quotes,
            });
        }
        Self::new(basis, slices, interpolation, wings)
    }

    pub fn basis(&self) -> &YoyTermPriceBasis {
        &self.basis
    }
    pub fn strikes(&self) -> &[f64] {
        &self.strikes
    }
    pub fn cap_strikes(&self) -> &[f64] {
        &self.cap_strikes
    }
    pub fn floor_strikes(&self) -> &[f64] {
        &self.floor_strikes
    }
    pub fn min_strike(&self) -> f64 {
        self.strikes[0]
    }
    pub fn max_strike(&self) -> f64 {
        *self.strikes.last().unwrap()
    }
    pub fn maturities(&self) -> Vec<Date> {
        self.slices.iter().map(|s| s.maturity).collect()
    }
    pub fn atm_yoy_swap_date_rates(&self) -> Vec<(Date, T)> {
        self.slices
            .iter()
            .map(|s| (s.maturity, s.atm_swap_rate))
            .collect()
    }

    pub fn atm_yoy_swap_rate(&self, maturity: Date) -> Result<T, YoyTermPriceError> {
        TapeScope::rollback_on_err(|| {
            use YoyTermPriceError as E;
            if let Ok(i) = self.slices.binary_search_by_key(&maturity, |s| s.maturity) {
                return Ok(self.slices[i].atm_swap_rate);
            }
            let y = self
                .basis
                .clock
                .year_fraction(self.basis.reference_date, maturity, None, None);
            if !y.is_finite()
                || y < self.slices[0].years
                || y > self.slices.last().unwrap().years
                || self.slices.len() < 2
            {
                return Err(E::OutsideDomain);
            }
            let xs: Vec<f64> = self.slices.iter().map(|s| s.years).collect();
            let ys: Vec<T> = self.slices.iter().map(|s| s.atm_swap_rate).collect();
            match self.interpolation {
                YoyPriceInterpolation::Bilinear | YoyPriceInterpolation::Spline
                    if xs.len() == 2 =>
                {
                    Ok(LinearInterpolator::try_new(xs, ys)
                        .map_err(|_| E::InvalidInput)?
                        .eval(T::from_f64(y)))
                }
                YoyPriceInterpolation::Bilinear => Ok(LinearInterpolator::try_new(xs, ys)
                    .map_err(|_| E::InvalidInput)?
                    .eval(T::from_f64(y))),
                YoyPriceInterpolation::Spline => Ok(NaturalCubicSpline::try_new(xs, ys)
                    .map_err(|_| E::InvalidInput)?
                    .eval(T::from_f64(y))),
            }
        })
    }

    pub fn unit_prices(
        &self,
        maturity: Date,
        annual_strike: T,
    ) -> Result<YoyUnitPrices<T>, YoyTermPriceError> {
        TapeScope::rollback_on_err(|| {
            use YoyTermPriceError as E;
            if !annual_strike.all_lanes_finite() || annual_strike.val() <= -1.0 {
                return Err(E::InvalidInput);
            }
            if let Ok(i) = self.slices.binary_search_by_key(&maturity, |s| s.maturity) {
                let s = &self.slices[i];
                let (cap, floor) =
                    s.eval_at_strike(annual_strike, self.interpolation, self.wings)?;
                return Ok(YoyUnitPrices {
                    cap,
                    floor,
                    annuity: s.annuity,
                    atm_swap_rate: s.atm_swap_rate,
                });
            }
            let y = self
                .basis
                .clock
                .year_fraction(self.basis.reference_date, maturity, None, None);
            if !y.is_finite()
                || self.slices.len() < 2
                || y < self.slices[0].years
                || y > self.slices.last().unwrap().years
            {
                return Err(E::OutsideDomain);
            }
            match self.interpolation {
                YoyPriceInterpolation::Bilinear => {
                    let idx = self
                        .slices
                        .partition_point(|s| s.years <= y)
                        .clamp(1, self.slices.len() - 1)
                        - 1;
                    let (sa, sb) = (&self.slices[idx], &self.slices[idx + 1]);
                    let w = T::from_f64((y - sa.years) / (sb.years - sa.years));
                    let (ca, fa) =
                        sa.eval_at_strike(annual_strike, self.interpolation, self.wings)?;
                    let (cb, fb) =
                        sb.eval_at_strike(annual_strike, self.interpolation, self.wings)?;
                    let ann = lerp(sa.annuity, sb.annuity, w);
                    let float_pv = lerp(
                        sa.annuity * sa.atm_swap_rate,
                        sb.annuity * sb.atm_swap_rate,
                        w,
                    );
                    let atm = float_pv / ann;
                    let swap_pv = float_pv - ann * annual_strike;
                    if annual_strike.val() < atm.val() {
                        let floor = lerp(fa, fb, w).max_val((-swap_pv).max_val(T::zero()));
                        Ok(YoyUnitPrices {
                            cap: floor + swap_pv,
                            floor,
                            annuity: ann,
                            atm_swap_rate: atm,
                        })
                    } else {
                        let cap = lerp(ca, cb, w).max_val(swap_pv.max_val(T::zero()));
                        Ok(YoyUnitPrices {
                            cap,
                            floor: cap - swap_pv,
                            annuity: ann,
                            atm_swap_rate: atm,
                        })
                    }
                }
                YoyPriceInterpolation::Spline => {
                    let ts: Vec<f64> = self.slices.iter().map(|s| s.years).collect();
                    let mut caps = Vec::with_capacity(self.slices.len());
                    let mut floors = Vec::with_capacity(self.slices.len());
                    let mut anns = Vec::with_capacity(self.slices.len());
                    let mut floats = Vec::with_capacity(self.slices.len());
                    for s in &self.slices {
                        let (c, f) =
                            s.eval_at_strike(annual_strike, self.interpolation, self.wings)?;
                        caps.push(c);
                        floors.push(f);
                        anns.push(s.annuity);
                        floats.push(s.annuity * s.atm_swap_rate);
                    }
                    let ty = T::from_f64(y);
                    let ann = NaturalCubicSpline::try_new(ts.clone(), anns)
                        .map_err(|_| E::InvalidInput)?
                        .eval(ty);
                    let float_pv = NaturalCubicSpline::try_new(ts.clone(), floats)
                        .map_err(|_| E::InvalidInput)?
                        .eval(ty);
                    if ann.val() <= 0.0 || !ann.all_lanes_finite() {
                        return Err(E::InvalidInput);
                    }
                    let atm = float_pv / ann;
                    let swap_pv = float_pv - ann * annual_strike;
                    if annual_strike.val() < atm.val() {
                        let floor = NaturalCubicSpline::try_new(ts, floors)
                            .map_err(|_| E::InvalidInput)?
                            .eval(ty)
                            .max_val((-swap_pv).max_val(T::zero()));
                        Ok(YoyUnitPrices {
                            cap: floor + swap_pv,
                            floor,
                            annuity: ann,
                            atm_swap_rate: atm,
                        })
                    } else {
                        let cap = NaturalCubicSpline::try_new(ts, caps)
                            .map_err(|_| E::InvalidInput)?
                            .eval(ty)
                            .max_val(swap_pv.max_val(T::zero()));
                        Ok(YoyUnitPrices {
                            cap,
                            floor: cap - swap_pv,
                            annuity: ann,
                            atm_swap_rate: atm,
                        })
                    }
                }
            }
        })
    }

    pub fn cap_price(&self, maturity: Date, annual_strike: T) -> Result<T, YoyTermPriceError> {
        Ok(self.unit_prices(maturity, annual_strike)?.cap)
    }

    pub fn floor_price(&self, maturity: Date, annual_strike: T) -> Result<T, YoyTermPriceError> {
        Ok(self.unit_prices(maturity, annual_strike)?.floor)
    }

    pub fn otm_price(&self, maturity: Date, annual_strike: T) -> Result<T, YoyTermPriceError> {
        let p = self.unit_prices(maturity, annual_strike)?;
        Ok(if annual_strike.val() > p.atm_swap_rate.val() {
            p.cap
        } else {
            p.floor
        })
    }
}

// ============================================================================
// YoY Optionlet Stripper & Stripped YoY Optionlet Volatility Surface
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YoyStrikeInterpolation {
    Linear,
    CubicSpline,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YoyOptionletStripperConfig {
    /// Initial slope $s$ for unobserved front volatilities before the first pillar $t_1$:
    /// $\sigma(t_0) = \sigma(t_1) (1 - s (t_1 - t_0))$ (QuantLib `InterpolatedYoYOptionletStripper`).
    /// `0.0` holds optionlet volatility flat across $[t_0, t_1]$.
    pub initial_slope: f64,
    pub strike_interpolation: YoyStrikeInterpolation,
    pub flat_extrapolate_time: bool,
    pub flat_extrapolate_strike: bool,
}

impl Default for YoyOptionletStripperConfig {
    fn default() -> Self {
        Self {
            initial_slope: 0.0,
            strike_interpolation: YoyStrikeInterpolation::Linear,
            flat_extrapolate_time: true,
            flat_extrapolate_strike: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YoyOptionletNode<T: Real = f64> {
    pub observation_date: Date,
    pub expiry: f64,
    pub volatility: T,
}

#[derive(Debug, Error)]
pub enum YoyOptionletStripError {
    #[error("invalid YoY optionlet stripper configuration or schedule ladder")]
    InvalidConfig,
    #[error("maturity {0} adds no live stochastic YoY optionlet beyond prior pillars")]
    NonIdentifyingMaturity(Date),
    #[error("negative marginal optionlet time value at maturity {maturity}, strike {strike}")]
    NegativeTimeValue { maturity: Date, strike: f64 },
    #[error("term price exceeds model upper bound at maturity {maturity}, strike {strike}")]
    PriceAboveBound { maturity: Date, strike: f64 },
    #[error("optionlet volatility solver failed at maturity {maturity}, strike {strike}")]
    NoConvergence { maturity: Date, strike: f64 },
    #[error(transparent)]
    Surface(#[from] YoyTermPriceError),
    #[error(transparent)]
    CapFloor(#[from] DatedYoyCapFloorError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}

#[derive(Clone, Debug)]
pub struct StrippedYoyOptionletSurface<T: Real = f64> {
    vol_base_date: Date,
    vol_clock: DayCounter,
    model: YoyVolModel<T>,
    strikes: Vec<f64>,
    pillar_dates: Vec<Date>,
    pillar_times: Vec<f64>,
    strike_curves: Vec<LinearInterpolator<T>>,
    config: YoyOptionletStripperConfig,
}

impl<T: Real> StrippedYoyOptionletSurface<T> {
    pub fn vol_base_date(&self) -> Date {
        self.vol_base_date
    }
    pub fn vol_clock(&self) -> &DayCounter {
        &self.vol_clock
    }
    pub fn model(&self) -> YoyVolModel<T> {
        self.model
    }
    pub fn strikes(&self) -> &[f64] {
        &self.strikes
    }
    pub fn min_strike(&self) -> f64 {
        self.strikes[0]
    }
    pub fn max_strike(&self) -> f64 {
        *self.strikes.last().unwrap()
    }
    /// Observation dates including `vol_base_date` at index `0`.
    pub fn pillar_dates(&self) -> &[Date] {
        &self.pillar_dates
    }
    pub fn pillar_times(&self) -> &[f64] {
        &self.pillar_times
    }
    /// Calibrated `(observation_date, expiry, volatility)` nodes for strike index `strike_idx`.
    pub fn nodes_for_strike(&self, strike_idx: usize) -> Option<Vec<YoyOptionletNode<T>>> {
        let curve = self.strike_curves.get(strike_idx)?;
        Some(
            self.pillar_dates
                .iter()
                .zip(&self.pillar_times)
                .zip(&curve.y)
                .map(|((&d, &t), &v)| YoyOptionletNode {
                    observation_date: d,
                    expiry: t,
                    volatility: v,
                })
                .collect(),
        )
    }

    /// Volatility slice `(strike, volatility)` at `observation_date` (QuantLib `Dslice`).
    pub fn slice(&self, observation_date: Date) -> Result<Vec<(f64, T)>, OptionletError> {
        let t = self.checked_time(observation_date)?;
        let tt = T::from_f64(t);
        Ok(self
            .strikes
            .iter()
            .zip(&self.strike_curves)
            .map(|(&k, c)| (k, c.eval(tt)))
            .collect())
    }

    fn checked_time(&self, observation_date: Date) -> Result<f64, OptionletError> {
        if observation_date < self.vol_base_date {
            return if self.config.flat_extrapolate_time {
                Ok(0.0)
            } else {
                Err(OptionletError::InvalidInput)
            };
        }
        let t = self
            .vol_clock
            .year_fraction(self.vol_base_date, observation_date, None, None);
        if !t.is_finite() || t < 0.0 {
            return Err(OptionletError::InvalidInput);
        }
        let max_t = *self.pillar_times.last().unwrap();
        if !self.config.flat_extrapolate_time && t > max_t + 1e-12 {
            return Err(OptionletError::InvalidInput);
        }
        Ok(t)
    }

    /// Evaluate annual YoY optionlet volatility at `(vol_observation_date, effective_strike)`.
    /// Directly compatible with [`DatedYoyCapFloor::price`] and [`crate::CappedFlooredYoyCoupon::price`].
    pub fn volatility(&self, observation_date: Date, strike: T) -> Result<T, OptionletError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(OptionletError::InvalidInput);
            }
            if !self.config.flat_extrapolate_strike
                && (strike.val() < self.min_strike() - 1e-12
                    || strike.val() > self.max_strike() + 1e-12)
            {
                return Err(OptionletError::InvalidInput);
            }
            let t = T::from_f64(self.checked_time(observation_date)?);
            let ys: Vec<T> = self.strike_curves.iter().map(|c| c.eval(t)).collect();
            let sigma = if self.strikes.len() == 1 {
                ys[0]
            } else {
                let k_eval = if self.config.flat_extrapolate_strike {
                    strike
                        .max_val(T::from_f64(self.min_strike()))
                        .min_val(T::from_f64(self.max_strike()))
                } else {
                    strike
                };
                match self.config.strike_interpolation {
                    YoyStrikeInterpolation::Linear => {
                        LinearInterpolator::try_new(self.strikes.clone(), ys)
                            .map_err(|_| OptionletError::InvalidInput)?
                            .with_flat_extrapolation(self.config.flat_extrapolate_strike)
                            .eval(k_eval)
                    }
                    YoyStrikeInterpolation::CubicSpline if self.strikes.len() == 2 => {
                        LinearInterpolator::try_new(self.strikes.clone(), ys)
                            .map_err(|_| OptionletError::InvalidInput)?
                            .with_flat_extrapolation(self.config.flat_extrapolate_strike)
                            .eval(k_eval)
                    }
                    YoyStrikeInterpolation::CubicSpline => {
                        NaturalCubicSpline::try_new(self.strikes.clone(), ys)
                            .map_err(|_| OptionletError::InvalidInput)?
                            .eval(k_eval)
                    }
                }
            };
            (sigma.all_lanes_finite() && sigma.val() >= 0.0)
                .then_some(sigma)
                .ok_or(OptionletError::Numerical)
        })
    }
}

#[derive(Clone, Copy)]
struct ResolvedStripCoupon<T> {
    obs_date: Date,
    expiry: f64,
    is_fixed: bool,
    forward: T,
    weight: T,
}

#[derive(Clone)]
struct ResolvedStripLeg<T> {
    maturity: Date,
    coupons: Vec<ResolvedStripCoupon<T>>,
    pillar_obs_date: Date,
    pillar_expiry: f64,
}

pub struct YoyStripLegSpec<'a> {
    pub index: YoySwapIndex,
    pub yoy_tenor: Period,
    pub yoy_clock: DayCounter,
    pub yoy_payment: SwapPayment<'a>,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
}

pub struct YoyOptionletStripper;

impl YoyOptionletStripper {
    /// Strip strike-by-strike piecewise-linear optionlet volatility curves across fixing
    /// observation dates from a [`YoyCapFloorTermPriceSurface`], using the supplied unit-notional
    /// YoY coupon schedules (one per surface maturity, in increasing maturity order).
    #[allow(clippy::too_many_arguments)]
    pub fn strip_surface<T: Real, D: YieldTermStructure<T> + ?Sized>(
        surface: &YoyCapFloorTermPriceSurface<T>,
        schedules: &[Schedule],
        leg_spec: &YoyStripLegSpec<'_>,
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: YoyVolModel<T>,
        vol_base_date: Date,
        vol_clock: &DayCounter,
        forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
        forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
        config: YoyOptionletStripperConfig,
    ) -> Result<StrippedYoyOptionletSurface<T>, YoyOptionletStripError> {
        TapeScope::rollback_on_err(|| {
            let mats = surface.maturities();
            if schedules.len() != mats.len() {
                return Err(YoyOptionletStripError::InvalidConfig);
            }
            let mut strike_targets: Vec<(f64, Vec<(bool, T)>)> =
                Vec::with_capacity(surface.strikes().len());
            for &k in surface.strikes() {
                let kt = T::from_f64(k);
                let mut row = Vec::with_capacity(mats.len());
                for &m in &mats {
                    let p = surface.unit_prices(m, kt)?;
                    let is_call = k >= p.atm_swap_rate.val();
                    let target = if is_call { p.cap } else { p.floor };
                    row.push((is_call, target));
                }
                strike_targets.push((k, row));
            }
            Self::strip_targets(
                &mats,
                schedules,
                leg_spec,
                &strike_targets,
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                model,
                vol_base_date,
                vol_clock,
                forecast_yoy,
                forecast_cpi,
                config,
            )
        })
    }

    /// Strip directly from explicit term YoY cap/floor unit-price quotes at one or more strikes.
    /// Each entry in `strike_quotes` is `(annual_strike, Vec<(is_cap, unit_price)>` aligned with `maturities`).
    #[allow(clippy::too_many_arguments)]
    pub fn strip_term_quotes<T: Real, D: YieldTermStructure<T> + ?Sized>(
        maturities: &[Date],
        schedules: &[Schedule],
        leg_spec: &YoyStripLegSpec<'_>,
        strike_quotes: &[(f64, Vec<(bool, T)>)],
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: YoyVolModel<T>,
        vol_base_date: Date,
        vol_clock: &DayCounter,
        forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
        forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
        config: YoyOptionletStripperConfig,
    ) -> Result<StrippedYoyOptionletSurface<T>, YoyOptionletStripError> {
        TapeScope::rollback_on_err(|| {
            if maturities.is_empty()
                || schedules.len() != maturities.len()
                || strike_quotes.is_empty()
                || strike_quotes.windows(2).any(|w| w[0].0 >= w[1].0)
                || strike_quotes
                    .iter()
                    .any(|(k, qs)| !k.is_finite() || *k <= -1.0 || qs.len() != maturities.len())
            {
                return Err(YoyOptionletStripError::InvalidConfig);
            }
            Self::strip_targets(
                maturities,
                schedules,
                leg_spec,
                strike_quotes,
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                model,
                vol_base_date,
                vol_clock,
                forecast_yoy,
                forecast_cpi,
                config,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn strip_targets<T: Real, D: YieldTermStructure<T> + ?Sized>(
        maturities: &[Date],
        schedules: &[Schedule],
        leg_spec: &YoyStripLegSpec<'_>,
        strike_targets: &[(f64, Vec<(bool, T)>)],
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: YoyVolModel<T>,
        vol_base_date: Date,
        vol_clock: &DayCounter,
        mut forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
        mut forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
        config: YoyOptionletStripperConfig,
    ) -> Result<StrippedYoyOptionletSurface<T>, YoyOptionletStripError> {
        if !dates.valid(as_of, discount.reference_date())
            || !config.initial_slope.is_finite()
            || !leg_spec.index.accepts(history)
        {
            return Err(YoyOptionletStripError::InvalidConfig);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)
            .map_err(DatedYoyCapFloorError::from)?;

        let mut legs: Vec<ResolvedStripLeg<T>> = Vec::with_capacity(maturities.len());
        let mut prev_pillar_time = 0.0_f64;
        let mut prev_pillar_date = vol_base_date;
        for (&mat, sched) in maturities.iter().zip(schedules) {
            let refs = sched
                .floating_coupon_reference_periods(leg_spec.yoy_tenor, sched.convention)
                .map_err(DatedYoyCapFloorError::from)?;
            let mut coupons = Vec::with_capacity(refs.len());
            for (w, (a, b)) in sched.dates().windows(2).zip(refs) {
                let pay = leg_spec
                    .yoy_payment
                    .pay(w[1])
                    .map_err(DatedYoyCapFloorError::from)?;
                let tau = leg_spec
                    .yoy_clock
                    .year_fraction(w[0], w[1], Some(a), Some(b));
                if pay <= w[0] || !tau.is_finite() || tau <= 0.0 {
                    return Err(YoyOptionletStripError::InvalidConfig);
                }
                if !dates.entitled(pay) {
                    continue;
                }
                let obs = YoyObservation::resolve(
                    w[1],
                    leg_spec.observation_lag_months,
                    leg_spec.interpolation,
                )
                .map_err(DatedYoyCapFloorError::from)?;
                if obs.latest_month()
                    > leg_spec
                        .index
                        .cpi_index()
                        .availability_month(pay)
                        .map_err(DatedYoyCapFloorError::from)?
                {
                    return Err(YoyOptionletStripError::InvalidConfig);
                }
                let obs_date = yoy_vol_observation_date(
                    w[1],
                    leg_spec.observation_lag_months,
                    leg_spec.interpolation,
                )
                .map_err(DatedYoyCapFloorError::from)?;
                let used_forecast = std::cell::Cell::new(false);
                let fwd = match &mut forecast_cpi {
                    None => obs.rate(as_of, history, |d| {
                        used_forecast.set(true);
                        forecast_yoy(d)
                    })?,
                    Some(fc) => obs.rate_with_cpi_forecast(
                        as_of,
                        history,
                        |d| {
                            used_forecast.set(true);
                            forecast_yoy(d)
                        },
                        |d| {
                            used_forecast.set(true);
                            (**fc)(d)
                        },
                    )?,
                };
                let is_fixed = !used_forecast.get();
                let expiry = if !is_fixed && obs_date > vol_base_date {
                    let t = vol_clock.year_fraction(vol_base_date, obs_date, None, None);
                    if !t.is_finite() || t <= 0.0 {
                        return Err(YoyOptionletStripError::InvalidConfig);
                    }
                    t
                } else {
                    0.0
                };
                let df = disc.at(pay).map_err(DatedYoyCapFloorError::from)?;
                coupons.push(ResolvedStripCoupon {
                    obs_date,
                    expiry,
                    is_fixed,
                    forward: fwd,
                    weight: df * tau,
                });
            }
            let Some(last_live) = coupons.iter().rev().find(|c| !c.is_fixed && c.expiry > 0.0)
            else {
                return Err(YoyOptionletStripError::NonIdentifyingMaturity(mat));
            };
            if last_live.obs_date <= prev_pillar_date || last_live.expiry <= prev_pillar_time {
                return Err(YoyOptionletStripError::NonIdentifyingMaturity(mat));
            }
            prev_pillar_date = last_live.obs_date;
            prev_pillar_time = last_live.expiry;
            legs.push(ResolvedStripLeg {
                maturity: mat,
                pillar_obs_date: last_live.obs_date,
                pillar_expiry: last_live.expiry,
                coupons,
            });
        }

        let alpha0 = 1.0 - config.initial_slope * legs[0].pillar_expiry;
        if !alpha0.is_finite() || alpha0 <= 0.0 {
            return Err(YoyOptionletStripError::InvalidConfig);
        }

        let mut pillar_dates = Vec::with_capacity(legs.len() + 1);
        let mut pillar_times = Vec::with_capacity(legs.len() + 1);
        pillar_dates.push(vol_base_date);
        pillar_times.push(0.0);
        for leg in &legs {
            pillar_dates.push(leg.pillar_obs_date);
            pillar_times.push(leg.pillar_expiry);
        }

        let scalar_model = match model {
            YoyVolModel::Black => YoyVolModel::Black,
            YoyVolModel::ShiftedBlack { shift } => YoyVolModel::ShiftedBlack { shift: shift.val() },
            YoyVolModel::Bachelier => YoyVolModel::Bachelier,
        };
        let dual_model = match model {
            YoyVolModel::Black => YoyVolModel::Black,
            YoyVolModel::ShiftedBlack { shift } => YoyVolModel::ShiftedBlack {
                shift: Dual::<1>::from_value(shift.val()),
            },
            YoyVolModel::Bachelier => YoyVolModel::Bachelier,
        };

        let mut strikes = Vec::with_capacity(strike_targets.len());
        let mut strike_curves = Vec::with_capacity(strike_targets.len());

        for (k, targets) in strike_targets {
            let k_val = *k;
            let k_t = T::from_f64(k_val);
            let mut knots_t: Vec<T> = Vec::with_capacity(legs.len() + 1);

            for (j, (leg, &(is_call, target))) in legs.iter().zip(targets).enumerate() {
                if !target.all_lanes_finite() || target.val() < 0.0 {
                    return Err(YoyOptionletStripError::InvalidConfig);
                }
                let mat = leg.maturity;
                let t_prev = pillar_times[j];
                let t_curr = pillar_times[j + 1];

                // Compute fixed prefix PV (fixed/zero-expiry coupons + live coupons <= t_prev).
                let mut fixed_prefix_ad = T::zero();
                let mut marginal_indices = Vec::new();
                let prev_interp = if j > 0 {
                    Some(
                        LinearInterpolator::try_new(
                            pillar_times[..=j].to_vec(),
                            knots_t[..=j].to_vec(),
                        )
                        .map_err(|_| YoyOptionletStripError::InvalidConfig)?,
                    )
                } else {
                    None
                };

                for (idx, c) in leg.coupons.iter().enumerate() {
                    if c.is_fixed || c.expiry == 0.0 {
                        let intr = (if is_call {
                            c.forward - k_t
                        } else {
                            k_t - c.forward
                        })
                        .max_val(T::zero());
                        fixed_prefix_ad = intr.mul_add(c.weight, fixed_prefix_ad);
                    } else if j > 0 && c.expiry <= t_prev + 1e-15 {
                        let sig = prev_interp.as_ref().unwrap().eval(T::from_f64(c.expiry));
                        let unit = model.unit_price(c.forward, k_t, c.expiry, sig, is_call)?;
                        fixed_prefix_ad = unit.mul_add(c.weight, fixed_prefix_ad);
                    } else {
                        marginal_indices.push(idx);
                    }
                }
                if marginal_indices.is_empty() {
                    return Err(YoyOptionletStripError::NonIdentifyingMaturity(mat));
                }

                let v_prev_val = if j > 0 { knots_t[j].val() } else { 0.0 };
                let eval_marginal_scalar = |v_curr: f64| -> Result<f64, OptionletError> {
                    let mut sum = 0.0;
                    for &idx in &marginal_indices {
                        let c = &leg.coupons[idx];
                        let sig = if j == 0 {
                            let w = c.expiry / t_curr;
                            v_curr * ((1.0 - w) * alpha0 + w)
                        } else {
                            let w = (c.expiry - t_prev) / (t_curr - t_prev);
                            (1.0 - w) * v_prev_val + w * v_curr
                        };
                        let u = scalar_model.unit_price(
                            c.forward.val(),
                            k_val,
                            c.expiry,
                            sig,
                            is_call,
                        )?;
                        sum = u.mul_add(c.weight.val(), sum);
                    }
                    Ok(sum)
                };
                let eval_marginal_dual1 = |v_curr: f64| -> Result<Dual<1>, OptionletError> {
                    let v_var = Dual::<1>::variable(v_curr, 0);
                    let mut sum = Dual::<1>::zero();
                    for &idx in &marginal_indices {
                        let c = &leg.coupons[idx];
                        let sig = if j == 0 {
                            let w = c.expiry / t_curr;
                            v_var * ((1.0 - w) * alpha0 + w)
                        } else {
                            let w = (c.expiry - t_prev) / (t_curr - t_prev);
                            Dual::from_value((1.0 - w) * v_prev_val) + v_var * w
                        };
                        let u = dual_model.unit_price(
                            Dual::from_value(c.forward.val()),
                            Dual::from_value(k_val),
                            c.expiry,
                            sig,
                            is_call,
                        )?;
                        sum += u * c.weight.val();
                    }
                    Ok(sum)
                };

                let min_total = fixed_prefix_ad.val() + eval_marginal_scalar(0.0)?;
                let scale = target.val().abs().max(min_total.abs()).max(1e-8);
                let tol = 512.0 * f64::EPSILON * scale;
                if target.val() + tol < min_total {
                    return Err(YoyOptionletStripError::NegativeTimeValue {
                        maturity: mat,
                        strike: k_val,
                    });
                }

                let vj_lifted = if (target.val() - min_total).abs() <= tol {
                    T::zero()
                } else {
                    let rem_target = target.val() - fixed_prefix_ad.val();
                    let mut hi = v_prev_val.max(0.02);
                    while eval_marginal_scalar(hi)? < rem_target {
                        hi *= 2.0;
                        if hi > 64.0 {
                            return Err(YoyOptionletStripError::PriceAboveBound {
                                maturity: mat,
                                strike: k_val,
                            });
                        }
                    }
                    let mut root = brent_solve(
                        |v| eval_marginal_scalar(v).unwrap_or(f64::NAN) - rem_target,
                        0.0,
                        hi,
                        1e-14,
                        200,
                    )
                    .map_err(|_| YoyOptionletStripError::NoConvergence {
                        maturity: mat,
                        strike: k_val,
                    })?;

                    for _ in 0..3 {
                        let jet = eval_marginal_dual1(root)?;
                        let res = jet.val - rem_target;
                        if !jet.all_lanes_finite() || jet.d[0] <= 0.0 {
                            break;
                        }
                        root = (root - res / jet.d[0]).clamp(0.0, hi);
                    }
                    let check_jet = eval_marginal_dual1(root)?;
                    let slope = check_jet.d[0];
                    if !check_jet.all_lanes_finite()
                        || (check_jet.val - rem_target).abs() > 1e-11 * (1.0 + scale)
                        || slope <= 1e-16 * scale
                    {
                        return Err(YoyOptionletStripError::NoConvergence {
                            maturity: mat,
                            strike: k_val,
                        });
                    }

                    lift_stripped_vol(
                        root,
                        slope,
                        |vj| {
                            let mut m_pv = T::zero();
                            for &idx in &marginal_indices {
                                let c = &leg.coupons[idx];
                                let sig = if j == 0 {
                                    let w = c.expiry / t_curr;
                                    vj * ((1.0 - w) * alpha0 + w)
                                } else {
                                    let w = (c.expiry - t_prev) / (t_curr - t_prev);
                                    knots_t[j] * (1.0 - w) + vj * w
                                };
                                let u = model.unit_price(c.forward, k_t, c.expiry, sig, is_call)?;
                                m_pv = u.mul_add(c.weight, m_pv);
                            }
                            Ok((fixed_prefix_ad + m_pv) - target)
                        },
                        || YoyOptionletStripError::NoConvergence {
                            maturity: mat,
                            strike: k_val,
                        },
                    )?
                };

                if j == 0 {
                    knots_t.push(vj_lifted * alpha0);
                }
                knots_t.push(vj_lifted);
            }

            let curve = LinearInterpolator::try_new(pillar_times.clone(), knots_t)
                .map_err(|_| YoyOptionletStripError::InvalidConfig)?
                .with_flat_extrapolation(config.flat_extrapolate_time);
            strikes.push(k_val);
            strike_curves.push(curve);
        }

        Ok(StrippedYoyOptionletSurface {
            vol_base_date,
            vol_clock: vol_clock.clone(),
            model,
            strikes,
            pillar_dates,
            pillar_times,
            strike_curves,
            config,
        })
    }
}

/// Convenience helper to evaluate a [`DatedYoyCapFloor`] against a [`StrippedYoyOptionletSurface`].
#[allow(clippy::too_many_arguments)]
pub fn price_yoy_capfloor_with_stripped_surface<T: Real, D: YieldTermStructure<T> + ?Sized>(
    capfloor: &DatedYoyCapFloor<T>,
    stripped: &StrippedYoyOptionletSurface<T>,
    as_of: Date,
    history: YoyHistory<'_>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
    forecast_yoy: impl FnMut(Date) -> Result<T, DatedYoyCapFloorError>,
    forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, DatedYoyCapFloorError>>,
) -> Result<crate::DatedYoyCapFloorValue<T>, DatedYoyCapFloorError> {
    capfloor.price(
        as_of,
        history,
        discount,
        discount_clock,
        dates,
        stripped.model(),
        stripped.vol_base_date(),
        stripped.vol_clock(),
        forecast_yoy,
        forecast_cpi,
        |d, k| stripped.volatility(d, k),
    )
}

// A centered implicit Newton update retains the original market lanes. The
// second pass accounts for mixed quote/forward/discount/volatility curvature.
pub(crate) fn lift_stripped_vol<T: Real, E>(
    root: f64,
    slope: f64,
    mut residual: impl FnMut(T) -> Result<T, E>,
    error: impl Fn() -> E,
) -> Result<T, E> {
    let mut v = T::from_f64(root);
    for _ in 0..if T::needs_second_order() { 2 } else { 1 } {
        let diff = residual(v)?;
        if !diff.all_lanes_finite() {
            return Err(error());
        }
        let delta = diff - T::from_f64(diff.val());
        if !T::needs_second_order() && !delta.has_nonzero_derivative_lanes() {
            break;
        }
        v -= delta / slope;
    }
    if v.all_lanes_finite() {
        Ok(v)
    } else {
        Err(error())
    }
}
