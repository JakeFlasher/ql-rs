//! Arbitrage-checked YoY cap/floor term-price surface and piecewise YoY optionlet
//! volatility stripper across fixing observation dates.
//!
//! Matches and strengthens QuantLib's `YoYCapFloorTermPriceSurface`,
//! `InterpolatedYoYOptionletStripper`, and `KInterpolatedYoYOptionletVolatilitySurface`
//! (`ql/experimental/inflation/`), preserving the full strike union, YoY swap parity,
//! vertical/butterfly static-arbitrage checks, bilinear/spline queries, and exact
//! `Dual` / `Dual2` implicit-function-theorem (IFT) sensitivities.
use crate::cpi_premium_surface::PremiumSlope;
use crate::dated_yoy_capfloor::{YoyRateSum, optionlet_expiry, resolve_coupon_rate};
use crate::{
    CpiInterpolation, CpiObservation, DatedCpiError, DatedYoyCapFloor, DatedYoyCapFloorError,
    MonthlyCpiIndex, YoyHistory, YoySwapIndex, YoyVolModel, yoy_vol_observation_date,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{
    CashflowDiscount, SwapPayment, SwapValuationDates, YieldTermStructure, curve_time,
};
use ql_math::{
    Interpolator1D, LinearInterpolator, NaturalCubicSpline, brent_solve, try_brent_solve,
};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule};
use ql_vol::{OptionletError, OptionletModel};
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
    /// Natural cubic on admissible intervals. Retain the secant across
    /// a strike or maturity interval if the cubic would admit a negative
    /// digital or butterfly. Both sides use the same interpolation.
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
    quoted_cap: bool,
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
    spline: Option<StrikeSpline<T>>,
}

#[derive(Clone, Debug)]
struct StrikeSpline<T: Real> {
    cap: NaturalCubicSpline<T>,
    floor: NaturalCubicSpline<T>,
    cubic: Vec<Option<[f64; 2]>>,
}

#[derive(Clone, Debug)]
pub struct YoyCapFloorTermPriceSurface<T: Real = f64> {
    basis: YoyTermPriceBasis,
    slices: Vec<CheckedYoySlice<T>>,
    strikes: Vec<f64>,
    cap_strikes: Vec<f64>,
    floor_strikes: Vec<f64>,
    cubic_time: Vec<bool>,
    wings: YoyPriceWings,
}

fn lerp<T: Real>(a: T, b: T, w: T) -> T {
    if w.val() > 0.5 {
        b + (a - b) * (T::one() - w)
    } else {
        a + (b - a) * w
    }
}

// A gross CPI ratio is nonnegative. Scale each tolerance by its own
// payoff bound even when the annual rate is very close to -100%.
fn within_gross_bounds<T: Real>(annuity: T, forward: T, strike: f64, cap: T, floor: T) -> bool {
    let bound = |rate: f64| annuity.val() * (1. + rate) * (1. + 256. * f64::EPSILON);
    cap.val() <= bound(forward.val()) && floor.val() <= bound(strike)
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
    // Both branches are affine in strike. Keep the live secant slopes so one
    // centered correction gives the exact intersection at every derivative order.
    let s = T::from_f64(root);
    let denom = c_interp.derivative(s) - f_interp.derivative(s);
    if root <= -1. || !denom.all_lanes_finite() || denom.val().abs() <= 1e-14 * annuity.val() {
        return Err(YoyTermPriceError::Parity);
    }
    let r = c_interp.eval(s) - f_interp.eval(s);
    let atm = s - (r - r.val()) / denom;
    atm.all_lanes_finite()
        .then_some(atm)
        .ok_or(YoyTermPriceError::InvalidInput)
}

impl<T: Real> CheckedYoySlice<T> {
    fn build(
        mut slice: YoyTermPriceSlice<T>,
        years: f64,
        interpolation: YoyPriceInterpolation,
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
                let scale = c
                    .val()
                    .max(p.val())
                    .max(swap_pv.val().abs())
                    .max(a_ann.val());
                if res.val().abs() > 256.0 * f64::EPSILON * scale {
                    return Err(E::Parity);
                }
            }
            let quoted_cap = (k >= atm.val() && c.is_some()) || p.is_none();
            let (cap, floor) = if quoted_cap {
                let c = c.ok_or(E::InvalidInput)?;
                (c, c - swap_pv)
            } else {
                let p = p.ok_or(E::InvalidInput)?;
                (p + swap_pv, p)
            };
            let tol = 128.0 * f64::EPSILON * a_ann.val();
            let intrinsic_cap = swap_pv.val().max(0.0);
            let intrinsic_floor = (-swap_pv.val()).max(0.0);
            if !cap.all_lanes_finite()
                || !floor.all_lanes_finite()
                || cap.val() + tol < intrinsic_cap
                || floor.val() + tol < intrinsic_floor
                || !within_gross_bounds(a_ann, atm, k, cap, floor)
            {
                return Err(E::StaticArbitrage);
            }
            points.push(YoySlicePoint {
                strike: k,
                quoted_cap,
                cap: cap.max_val(T::zero()),
                floor: floor.max_val(T::zero()),
            });
        }

        if points.len() == 1 && wings != YoyPriceWings::Bounded {
            return Err(E::OutsideDomain);
        }

        // Strike slopes are normalized by the PV annuity. Include the
        // gross zero-strike anchor in the first convexity test.
        let first = points[0];
        let mut prev = if first.strike <= atm.val() {
            PremiumSlope::Floor(first.floor.val() / a_ann.val() / (1. + first.strike))
        } else {
            PremiumSlope::Cap(
                (first.cap.val() / a_ann.val() - (1. + atm.val())) / (1. + first.strike),
            )
        };
        for ab in points.windows(2) {
            let (a, b) = (ab[0], ab[1]);
            let dk = b.strike - a.strike;
            if !dk.is_finite() || dk <= 0. {
                return Err(E::InvalidInput);
            }
            if !prev.advance(
                [a.cap.val(), a.floor.val()],
                [b.cap.val(), b.floor.val()],
                a_ann.val() * dk,
                b.strike <= atm.val(),
                256. * f64::EPSILON,
            ) {
                return Err(E::StaticArbitrage);
            }
        }

        let mut result = Self {
            maturity: slice.maturity,
            years,
            annuity: a_ann,
            atm_swap_rate: atm,
            points,
            spline: None,
        };
        if interpolation == YoyPriceInterpolation::Spline && result.points.len() > 2 {
            result.spline = Some(result.strike_spline(wings)?);
        }
        Ok((result, cap_ks, floor_ks))
    }

    fn secant(&self, i: usize) -> f64 {
        let (a, b) = (self.points[i], self.points[i + 1]);
        let h = b.strike - a.strike;
        if b.strike <= self.atm_swap_rate.val() {
            (b.floor.val() - a.floor.val()) / h - self.annuity.val()
        } else {
            (b.cap.val() - a.cap.val()) / h
        }
    }

    fn strike_spline(&self, wings: YoyPriceWings) -> Result<StrikeSpline<T>, YoyTermPriceError> {
        let points = &self.points;
        let n = points.len();
        let xs: Vec<_> = points.iter().map(|p| p.strike).collect();
        let cap = NaturalCubicSpline::try_new(xs.clone(), points.iter().map(|p| p.cap).collect())
            .map_err(|_| YoyTermPriceError::InvalidInput)?;
        let floor = NaturalCubicSpline::try_new(xs, points.iter().map(|p| p.floor).collect())
            .map_err(|_| YoyTermPriceError::InvalidInput)?;
        // The second derivative is affine in a cell. Limit both end
        // derivatives against the neighboring secants to preserve convexity
        // even at a junction of cubic and linear cells.
        let cubic = (0..n - 1)
            .map(|i| {
                if wings == YoyPriceWings::LinearToIntrinsic
                    && ((i == 0 && points[0].floor.val() > 0.)
                        || (i + 2 == n && points[n - 1].cap.val() > 0.))
                {
                    return None;
                }
                let left = if i == 0 {
                    points[0].floor.val() / (1. + points[0].strike) - self.annuity.val()
                } else {
                    self.secant(i - 1)
                };
                let right = if i + 2 == n { 0. } else { self.secant(i + 1) };
                let slope = self.secant(i);
                let h = points[i + 1].strike - points[i].strike;
                let second = if points[i + 1].strike <= self.atm_swap_rate.val() {
                    &floor.second
                } else {
                    &cap.second
                };
                let moments = [second[i].val(), second[i + 1].val()];
                let [l, r] = moments.map(|m| m * h / 6.);
                (l >= 0. && r >= 0. && slope - 2. * l - r >= left && slope + l + 2. * r <= right)
                    .then_some(moments)
            })
            .collect();
        Ok(StrikeSpline { cap, floor, cubic })
    }

    fn eval_at_strike(&self, k: T, wings: YoyPriceWings) -> Result<(T, T), YoyTermPriceError> {
        use YoyTermPriceError as E;
        if !k.all_lanes_finite() || k.val() <= -1.0 {
            return Err(E::InvalidInput);
        }
        let swap_pv = self.annuity * (self.atm_swap_rate - k);
        let n = self.points.len();
        if n == 1 {
            let dk = k - T::from_f64(self.points[0].strike);
            if dk.val() == 0. && !dk.has_nonzero_derivative_lanes() {
                return Ok((self.points[0].cap, self.points[0].floor));
            }
            return Err(E::OutsideDomain);
        }
        let below = k.val() < self.points[0].strike;
        let above = k.val() > self.points[n - 1].strike;
        if (below || above) && wings == YoyPriceWings::Bounded {
            return Err(E::OutsideDomain);
        }
        let put_side = below || (!above && k.val() < self.atm_swap_rate.val());
        let premium = |p: &YoySlicePoint<T>| if put_side { p.floor } else { p.cap };
        let i = self
            .points
            .partition_point(|p| p.strike <= k.val())
            .clamp(1, n - 1)
            - 1;
        let price = if let Some(s) = &self.spline
            && !below
            && !above
            && s.cubic[i].is_some()
        {
            if put_side {
                s.floor.eval(k)
            } else {
                s.cap.eval(k)
            }
        } else {
            let xs = [self.points[i].strike, self.points[i + 1].strike];
            LinearInterpolator::eval_with(&xs, k, |j| premium(&self.points[i + j]))
        };
        if !price.all_lanes_finite() {
            return Err(E::InvalidInput);
        }
        let price = price.max_val(T::zero());
        Ok(if put_side {
            (price + swap_pv, price)
        } else {
            (price, price - swap_pv)
        })
    }

    // Outside the smile the extrapolated time value vanishes at these
    // strikes. They are additional kinks of the call and floor prices.
    fn wing_zeros(&self) -> [f64; 2] {
        let p = &self.points;
        let n = p.len();
        let zero = |x: f64, y: f64, v: f64, w: f64| {
            if v == 0. {
                x
            } else {
                x - v * ((y - x) / (w - v))
            }
        };
        [
            zero(p[0].strike, p[1].strike, p[0].floor.val(), p[1].floor.val()),
            zero(
                p[n - 1].strike,
                p[n - 2].strike,
                p[n - 1].cap.val(),
                p[n - 2].cap.val(),
            ),
        ]
    }

    // One-sided call slope and curvature. Interior curvature is linear
    // between adjacent strike knots, slope jumps encode discrete mass.
    fn derivatives(&self, k: f64, right: bool) -> (f64, f64) {
        let p = &self.points;
        let before = |x: f64| x < k || (right && x == k);
        let j = p.partition_point(|p| before(p.strike));
        if j == 0 {
            return (
                if before(self.wing_zeros()[0]) {
                    self.secant(0)
                } else {
                    -self.annuity.val()
                },
                0.,
            );
        }
        if j == p.len() {
            return (
                if before(self.wing_zeros()[1]) {
                    0.
                } else {
                    self.secant(j - 2)
                },
                0.,
            );
        }
        let i = j - 1;
        let slope = self.secant(i);
        let Some([a, b]) = self.spline.as_ref().and_then(|s| s.cubic[i]) else {
            return (slope, 0.);
        };
        let h = p[j].strike - p[i].strike;
        let w = (k - p[i].strike) / h;
        (
            slope + h / 6. * ((1. - 3. * (1. - w).powi(2)) * a + (3. * w * w - 1.) * b),
            lerp(a, b, w),
        )
    }
}

// Natural splines in maturity can give negative weights to entire smiles.
// Test each interval once for all strikes, so par, annuity and the two
// premiums always agree on which maturity weights they use.
fn admissible_time_cells<T: Real>(
    slices: &[CheckedYoySlice<T>],
    strikes: &[f64],
    wings: YoyPriceWings,
) -> Result<Vec<bool>, YoyTermPriceError> {
    let ts: Vec<_> = slices.iter().map(|s| s.years).collect();
    let mut ok = vec![true; ts.len() - 1];
    let mut require = |ys: Vec<f64>| {
        if ys.iter().all(|y| *y == 0.) {
            return;
        }
        let Ok(q) = NaturalCubicSpline::try_new(ts.clone(), ys) else {
            ok.fill(false);
            return;
        };
        for (i, pass) in ok.iter_mut().enumerate() {
            if !*pass {
                continue;
            }
            let step = (ts[i + 1] - ts[i]) / 3.;
            let values = [
                q.y[i],
                q.eval(ts[i] + step),
                q.eval(ts[i + 1] - step),
                q.y[i + 1],
            ];
            let tolerance =
                256. * f64::EPSILON * values.into_iter().map(f64::abs).fold(0., f64::max);
            if values.iter().any(|v| !v.is_finite() || *v < -tolerance)
                || crate::cpi_vol_surface::cubic_minimum(values)
                    .is_some_and(|x| q.eval(ts[i] + step * x) < -tolerance)
            {
                *pass = false;
            }
        }
    };
    require(slices.iter().map(|s| s.annuity.val()).collect());
    let mut knots = strikes.to_vec();
    let bounded = wings == YoyPriceWings::Bounded;
    if bounded {
        let min = slices
            .iter()
            .map(|s| s.points[0].strike)
            .fold(f64::NEG_INFINITY, f64::max);
        let max = slices
            .iter()
            .map(|s| s.points.last().unwrap().strike)
            .fold(f64::INFINITY, f64::min);
        knots.retain(|&k| min <= k && k <= max);
    } else {
        knots.extend(
            slices
                .iter()
                .flat_map(|s| s.wing_zeros())
                .filter(|k| k.is_finite()),
        );
        knots = dedup_sorted(knots);
    }
    for (i, &k) in knots.iter().enumerate() {
        let mut check: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(slices.len()));
        for s in slices {
            let (mut cap, mut floor) = (0., 0.);
            let (left, ml) = if bounded && i == 0 {
                floor = TapeScope::probe(|| {
                    s.eval_at_strike(T::from_f64(k), wings).map(|p| p.1.val())
                })?;
                (floor / (1. + k) - s.annuity.val(), 0.)
            } else {
                s.derivatives(k, false)
            };
            let (right, mr) = if bounded && i + 1 == knots.len() {
                cap = TapeScope::probe(|| {
                    s.eval_at_strike(T::from_f64(k), wings).map(|p| p.0.val())
                })?;
                (0., 0.)
            } else {
                s.derivatives(k, true)
            };
            let jump = if (right - left).abs() <= 256. * f64::EPSILON * s.annuity.val() {
                0.
            } else {
                right - left
            };
            for (ys, v) in check.iter_mut().zip([jump, ml, mr, cap, floor]) {
                ys.push(v);
            }
        }
        for ys in check {
            require(ys);
        }
    }
    Ok(ok)
}

struct YoyTerm<'a, T: Real> {
    slices: &'a [CheckedYoySlice<T>],
    years: f64,
}

impl<T: Real> YoyTerm<'_, T> {
    fn interpolate(
        &self,
        mut f: impl FnMut(&CheckedYoySlice<T>) -> Result<T, YoyTermPriceError>,
    ) -> Result<T, YoyTermPriceError> {
        match self.slices {
            [s] => f(s),
            [a, b] => {
                let w = T::from_f64((self.years - a.years) / (b.years - a.years));
                Ok(lerp(f(a)?, f(b)?, w))
            }
            slices => {
                let ts = slices.iter().map(|s| s.years).collect();
                let ys = slices.iter().map(f).collect::<Result<_, _>>()?;
                Ok(NaturalCubicSpline::try_new(ts, ys)
                    .map_err(|_| YoyTermPriceError::InvalidInput)?
                    .eval(T::from_f64(self.years)))
            }
        }
    }

    fn annuity_and_rate(&self) -> Result<(T, T), YoyTermPriceError> {
        if let [s] = self.slices {
            return Ok((s.annuity, s.atm_swap_rate));
        }
        let ann = self.interpolate(|s| Ok(s.annuity))?;
        if !ann.all_lanes_finite() || ann.val() <= 0. {
            return Err(YoyTermPriceError::InvalidInput);
        }
        // Normalize before interpolation, so a large annuity need not be multiplied
        // by the gross level before its offsetting strike is known.
        let rate = self.interpolate(|s| {
            Ok(ql_math::scaled_math::mul_ratio(
                s.atm_swap_rate,
                s.annuity,
                ann,
            ))
        })?;
        (rate.all_lanes_finite() && rate.val() > -1.)
            .then_some((ann, rate))
            .ok_or(YoyTermPriceError::InvalidInput)
    }
}

fn dedup_sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(|a, b| a.total_cmp(b));
    v.dedup();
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
                let (cs, c_ks, f_ks) = CheckedYoySlice::build(s, years, interpolation, wings)?;
                all_cap_ks.extend(c_ks);
                all_floor_ks.extend(f_ks);
                checked.push(cs);
            }
            let cap_strikes = dedup_sorted(all_cap_ks);
            let floor_strikes = dedup_sorted(all_floor_ks);
            let mut union_ks = cap_strikes.clone();
            union_ks.extend_from_slice(&floor_strikes);
            let strikes = dedup_sorted(union_ks);
            let cubic_time = if interpolation == YoyPriceInterpolation::Spline && checked.len() > 2
            {
                admissible_time_cells(&checked, &strikes, wings)?
            } else {
                Vec::new()
            };
            Ok(Self {
                basis,
                slices: checked,
                strikes,
                cap_strikes,
                floor_strikes,
                cubic_time,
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

    fn term(&self, maturity: Date) -> Result<YoyTerm<'_, T>, YoyTermPriceError> {
        if let Ok(i) = self.slices.binary_search_by_key(&maturity, |s| s.maturity) {
            let slice = &self.slices[i];
            return Ok(YoyTerm {
                slices: std::slice::from_ref(slice),
                years: slice.years,
            });
        }
        let years = curve_time(&self.basis.clock, self.basis.reference_date, maturity);
        if !years.is_finite()
            || self.slices.len() < 2
            || years < self.slices[0].years
            || years > self.slices.last().unwrap().years
        {
            return Err(YoyTermPriceError::OutsideDomain);
        }
        let i = self
            .slices
            .partition_point(|s| s.years <= years)
            .clamp(1, self.slices.len() - 1);
        let slices = if self.cubic_time.get(i - 1) == Some(&true) {
            &self.slices[..]
        } else {
            &self.slices[i - 1..=i]
        };
        Ok(YoyTerm { slices, years })
    }

    /// The par rate implied by the interpolated floating cash and annuity.
    pub fn atm_yoy_swap_rate(&self, maturity: Date) -> Result<T, YoyTermPriceError> {
        TapeScope::rollback_on_err(|| Ok(self.term(maturity)?.annuity_and_rate()?.1))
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
            let term = self.term(maturity)?;
            // Limiting a cubic must not enlarge its bounded quote domain.
            if self.wings == YoyPriceWings::Bounded
                && !self.cubic_time.is_empty()
                && term.slices.len() == 2
                && self.slices.iter().any(|s| {
                    annual_strike.val() < s.points[0].strike
                        || annual_strike.val() > s.points.last().unwrap().strike
                        || (s.points.len() == 1 && annual_strike.has_nonzero_derivative_lanes())
                })
            {
                return Err(E::OutsideDomain);
            }
            let (annuity, atm_swap_rate) = term.annuity_and_rate()?;
            let put_side = annual_strike.val() < atm_swap_rate.val();
            let price = term.interpolate(|s| {
                let (cap, floor) = s.eval_at_strike(annual_strike, self.wings)?;
                Ok(if put_side { floor } else { cap })
            })?;
            let parity = annuity * (atm_swap_rate - annual_strike);
            if !price.all_lanes_finite() || !parity.all_lanes_finite() {
                return Err(E::InvalidInput);
            }
            let otm = price.max_val(T::zero());
            let (cap, floor) = if put_side {
                (otm + parity, otm)
            } else {
                (otm, otm - parity)
            };
            if !cap.all_lanes_finite() || !floor.all_lanes_finite() {
                return Err(E::InvalidInput);
            }
            if !within_gross_bounds(annuity, atm_swap_rate, annual_strike.val(), cap, floor) {
                return Err(E::StaticArbitrage);
            }
            Ok(YoyUnitPrices {
                cap,
                floor,
                annuity,
                atm_swap_rate,
            })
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
        let t = curve_time(&self.vol_clock, self.vol_base_date, observation_date);
        if !t.is_finite() || t < 0.0 {
            return Err(OptionletError::InvalidInput);
        }
        let max_t = *self.pillar_times.last().unwrap();
        if !self.config.flat_extrapolate_time && t > max_t {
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
                && (strike.val() < self.min_strike() || strike.val() > self.max_strike())
            {
                return Err(OptionletError::InvalidInput);
            }
            let t = T::from_f64(self.checked_time(observation_date)?);
            let n = self.strikes.len();
            let k = if self.config.flat_extrapolate_strike {
                strike
                    .max_val(T::from_f64(self.min_strike()))
                    .min_val(T::from_f64(self.max_strike()))
            } else {
                strike
            };
            let sigma = if n == 1 {
                self.strike_curves[0].eval(t)
            } else if n == 2 || self.config.strike_interpolation == YoyStrikeInterpolation::Linear {
                LinearInterpolator::eval_with(&self.strikes, k, |i| self.strike_curves[i].eval(t))
            } else {
                let ys = self.strike_curves.iter().map(|c| c.eval(t)).collect();
                NaturalCubicSpline::try_new(self.strikes.clone(), ys)
                    .map_err(|_| OptionletError::InvalidInput)?
                    .eval(k)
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
    forward: T,
    weight: T,
}

// For each newly exposed coupon, volatility is affine in the next pillar.
// Use the same price and summation order for the root, vega and AD residual.
struct MarginalCoupon<T> {
    coupon: ResolvedStripCoupon<T>,
    intercept: T,
    slope: f64,
}

// A single newly exposed coupon uses the shared optionlet inverse. A
// sparse maturity couples several optionlets through their next pillar.
fn fit_marginal<T: Real>(
    pieces: &[MarginalCoupon<T>],
    model: YoyVolModel<T>,
    strike: f64,
    maturity: Date,
    (call, target): (bool, T),
    fixed: T,
    initial: f64,
) -> Result<T, YoyOptionletStripError> {
    use YoyOptionletStripError as E;
    let problem = || E::NoConvergence { maturity, strike };
    let above = || E::PriceAboveBound { maturity, strike };
    let model = model.to_optionlet_model();
    let scalar = match model {
        OptionletModel::Normal => OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift } => {
            OptionletModel::ShiftedLognormal { shift: shift.val() }
        }
    };
    // Retain the distance to the finite Black upper bound, even if an
    // individual coupon already rounds to it. Weight before summation.
    let mark = |pillar: f64| -> Result<_, OptionletError> {
        let (mut value, mut slope) = (Wide::ZERO, Wide::ZERO);
        for p in pieces {
            let c = p.coupon;
            let sigma = p.intercept.val() + pillar * p.slope;
            let (time_value, vega) =
                scalar.time_value_and_vega(c.forward.val(), strike, c.expiry, sigma)?;
            value = value + time_value * c.weight.val();
            slope = slope + vega * c.weight.val() * p.slope;
        }
        Ok((value, slope))
    };
    // Subtract intrinsic only after forming the gap in extended range.
    // The cash quote can be one representable step below the Black cap.
    let intrinsic = pieces.iter().fold(Wide::ZERO, |sum, p| {
        let c = p.coupon;
        let gap = Wide::from_f64(c.forward.val()) - Wide::from_f64(strike);
        let value = if call { gap } else { -gap };
        if value.hi > 0. {
            sum + value * c.weight.val()
        } else {
            sum
        }
    });
    let min_total = (Wide::from_f64(fixed.val()) + intrinsic + mark(0.)?.0).to_f64();
    if !fixed.all_lanes_finite() || !min_total.is_finite() {
        return Err(E::InvalidConfig);
    }
    let tol = 512. * f64::EPSILON * target.val().max(min_total);
    if target.val() + tol < min_total {
        return Err(E::NegativeTimeValue { maturity, strike });
    }
    let marginal = Wide::from_f64(target.val()) - Wide::from_f64(fixed.val());
    let mut remaining = marginal - intrinsic;
    if let OptionletModel::ShiftedLognormal { shift } = scalar {
        if strike + shift == 0. && target.val() <= min_total {
            return Err(OptionletError::NotIdentified.into());
        }
        let (mut displayed, mut cash_cap, mut model_cap) = (Wide::ZERO, Wide::ZERO, Wide::ZERO);
        for p in pieces {
            let c = p.coupon;
            let (f, weight) = (c.forward.val(), c.weight.val());
            let bound = if call { f } else { strike };
            displayed = displayed + Wide::from_f64(bound + shift) * weight;
            cash_cap = cash_cap + (Wide::from_f64(bound) + Wide::from_f64(shift)) * weight;
            model_cap = model_cap + Wide::from_f64(f.min(strike) + shift) * weight;
        }
        let distance = cash_cap - marginal;
        if target.val() >= (Wide::from_f64(fixed.val()) + displayed).to_f64() || distance.hi <= 0. {
            return Err(above());
        }
        // The raw time-value solver measures the tail from rounded
        // shifted strikes. Match the market's cash shortfall at saturation.
        if shift != 0. && (distance - model_cap * 1e-6).hi <= 0. {
            remaining = model_cap - distance;
        }
    }
    let at_lower = target.val() <= min_total;
    let root = if at_lower {
        0.
    } else if let [piece] = pieces {
        let c = piece.coupon;
        scalar
            .implied_from_time_value(
                c.forward.val(),
                strike,
                c.expiry,
                remaining / c.weight.val(),
            )
            .map_err(|e| {
                if e == OptionletError::PriceBounds {
                    above()
                } else {
                    E::from(e)
                }
            })?
    } else {
        let error = |v| -> Result<f64, E> {
            Ok((mark(v)?.0 - remaining).to_f64().clamp(-f64::MAX, f64::MAX))
        };
        let mut hi = initial.max(0.02);
        while error(hi)? < 0. {
            if hi == f64::MAX {
                return Err(problem());
            }
            hi = (2. * hi).min(f64::MAX);
        }
        try_brent_solve(error, 0., hi, 0., 200, |_| problem())?
    };
    let (price, slope) = mark(root)?;
    if !price.hi.is_finite()
        || !slope.hi.is_finite()
        || (!at_lower && ((price - remaining) / remaining).to_f64().abs() > 1e-11)
    {
        return Err(problem());
    }
    let residual = |pillar: T| {
        let mut pv = T::zero();
        for p in pieces {
            let c = p.coupon;
            let vol = p.intercept + pillar * p.slope;
            pv += model.discounted_price(
                c.forward,
                T::from_f64(strike),
                None,
                c.expiry,
                vol,
                c.weight,
                call,
            )?;
        }
        Ok((fixed + pv) - target)
    };
    if at_lower && slope.is_zero() {
        // Intrinsic away from ATM has no moving-premium inverse.
        if residual(T::zero())?.has_nonzero_derivative_lanes() {
            return Err(problem());
        }
        return Ok(T::zero());
    }
    if slope.hi <= 0. {
        return Err(problem());
    }
    lift_stripped_vol(root, slope.to_f64(), residual, problem)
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
    /// A single quote calibrates its original side. At overlaps and interpolated
    /// strikes use the OTM premium, with the cap at ATM.
    /// Maturities label the terminal accrual dates, raw or calendar-adjusted.
    /// The discounted annuity and par rate must match the resolved underlying.
    /// A mismatch cannot reprice both sides and returns [`YoyOptionletStripError::InvalidConfig`].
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
            let basis = surface.basis();
            if schedules.len() != mats.len()
                || as_of != basis.reference_date
                || leg_spec.index.cpi_index() != &basis.index
                || leg_spec.observation_lag_months != basis.lag_months
                || leg_spec.interpolation != basis.interpolation
            {
                return Err(YoyOptionletStripError::InvalidConfig);
            }
            let mut strike_targets: Vec<(f64, Vec<(bool, T)>)> =
                Vec::with_capacity(surface.strikes().len());
            for &k in surface.strikes() {
                let kt = T::from_f64(k);
                let mut row = Vec::with_capacity(mats.len());
                for s in &surface.slices {
                    let i = s.points.partition_point(|p| p.strike < k);
                    // Preserve the actual premium when the supplied par
                    // and the projection use independent sensitivity lanes.
                    let (is_call, cap, floor) =
                        if let Some(p) = s.points.get(i).filter(|p| p.strike == k) {
                            (p.quoted_cap, p.cap, p.floor)
                        } else {
                            let p = surface.unit_prices(s.maturity, kt)?;
                            (k >= p.atm_swap_rate.val(), p.cap, p.floor)
                        };
                    row.push((is_call, if is_call { cap } else { floor }));
                }
                strike_targets.push((k, row));
            }
            Self::strip_targets(
                &mats,
                schedules,
                leg_spec,
                Some(&surface.slices),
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
    /// Each entry in `strike_quotes` is `(annual_strike, Vec<(is_cap, unit_price)>)` aligned with `maturities`.
    /// A zero displaced strike does not identify a Black volatility. Black time
    /// value must be strictly below its finite bound. Bachelier has no such cap.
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
                || maturities.windows(2).any(|w| w[0] >= w[1])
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
                None,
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
        surface: Option<&[CheckedYoySlice<T>]>,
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
            let end = sched
                .dates()
                .last()
                .ok_or(YoyOptionletStripError::InvalidConfig)?;
            // The final roll may differ from the regular convention.
            // Retain raw labels that roll to the scheduled endpoint.
            if *end != mat {
                let roll = if *end > mat {
                    BusinessDayConvention::Following
                } else {
                    BusinessDayConvention::Preceding
                };
                if sched
                    .calendar
                    .try_adjust(mat, roll)
                    .map_err(DatedYoyCapFloorError::from)?
                    != *end
                {
                    return Err(YoyOptionletStripError::InvalidConfig);
                }
            }
            let mut rates = YoyRateSum::<f64>::new();
            let rows = leg_spec.index.resolve_coupons(
                sched,
                leg_spec.yoy_tenor,
                &leg_spec.yoy_clock,
                leg_spec.yoy_payment,
                leg_spec.observation_lag_months,
                leg_spec.interpolation,
                DatedYoyCapFloorError::InvalidTerms,
                |_, end, c| {
                    if !dates.entitled(c.payment_date) {
                        return Ok(None);
                    }
                    let obs_date = yoy_vol_observation_date(
                        end,
                        leg_spec.observation_lag_months,
                        leg_spec.interpolation,
                    )?;
                    let (forward, is_fixed) = resolve_coupon_rate(
                        c.observation,
                        as_of,
                        history,
                        &mut forecast_yoy,
                        &mut forecast_cpi,
                    )?;
                    let expiry = optionlet_expiry(is_fixed, obs_date, vol_base_date, vol_clock)?;
                    let weight = disc.at(c.payment_date)? * c.accrual_fraction;
                    if !weight.all_lanes_finite() || weight.val() <= 0. {
                        return Err(DatedYoyCapFloorError::InvalidValue);
                    }
                    if surface.is_some() {
                        rates.add(weight.val(), forward.val());
                    }
                    Ok(Some(ResolvedStripCoupon {
                        obs_date,
                        expiry,
                        forward,
                        weight,
                    }))
                },
            )?;
            let coupons: Vec<_> = rows.into_iter().flatten().collect();
            if let Some(slices) = surface
                && let Some(par) = rates.par
            {
                // Market levels must coincide; the quotes can have independent risk axes.
                let quote = &slices[legs.len()];
                let tolerance = 256. * f64::EPSILON;
                if !rates.annuity.is_finite()
                    || !par.is_finite()
                    || (rates.annuity - quote.annuity.val()).abs() > tolerance * quote.annuity.val()
                    || (par - quote.atm_swap_rate.val()).abs() > tolerance * par.abs().max(1.)
                {
                    return Err(YoyOptionletStripError::InvalidConfig);
                }
            }
            let Some(last_live) = coupons.iter().rev().find(|c| c.expiry > 0.0) else {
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

                let mut fixed_prefix_ad = T::zero();
                let mut marginal = Vec::new();
                for &c in &leg.coupons {
                    if c.expiry > 0. && c.expiry <= t_prev {
                        let sig = LinearInterpolator::eval_with(
                            &pillar_times[..=j],
                            T::from_f64(c.expiry),
                            |i| knots_t[i],
                        );
                        fixed_prefix_ad += model.to_optionlet_model().discounted_price(
                            c.forward, k_t, None, c.expiry, sig, c.weight, is_call,
                        )?;
                        continue;
                    }
                    if c.expiry == 0. {
                        let gap = if is_call {
                            c.forward - k_t
                        } else {
                            k_t - c.forward
                        };
                        fixed_prefix_ad = gap.max_val(T::zero()).mul_add(c.weight, fixed_prefix_ad);
                        continue;
                    }
                    let w = (c.expiry - t_prev) / (t_curr - t_prev);
                    let (intercept, slope) = if w == 1. {
                        (T::zero(), 1.)
                    } else if j == 0 {
                        (T::zero(), (1. - w) * alpha0 + w)
                    } else {
                        (knots_t[j] * (1. - w), w)
                    };
                    marginal.push(MarginalCoupon {
                        coupon: c,
                        intercept,
                        slope,
                    });
                }
                if marginal.is_empty() {
                    return Err(YoyOptionletStripError::NonIdentifyingMaturity(mat));
                }
                let initial = knots_t.last().map_or(0., |v| v.val());
                let vj_lifted = fit_marginal(
                    &marginal,
                    model,
                    k_val,
                    mat,
                    (is_call, target),
                    fixed_prefix_ad,
                    initial,
                )?;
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

// Preserve the checked scalar root while lifting quote, forward and discount risk.
pub(crate) fn lift_stripped_vol<T: Real, E>(
    root: f64,
    slope: f64,
    mut residual: impl FnMut(T) -> Result<T, E>,
    error: impl Fn() -> E,
) -> Result<T, E> {
    ql_ad::try_ift_lift_1d_fallible(
        root,
        slope,
        |v| {
            let r = residual(v)?;
            Ok(r - r.val())
        },
        |_| error(),
    )
}
