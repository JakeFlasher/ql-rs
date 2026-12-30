//! Bounded-support European call repair using the convex envelopes of Davis & Hobson,
//! *The Range of Traded Option Prices* (2007), §§3–4. The objective here is minimum
//! uniform bid/ask widening in forward units.

use ql_ad::{ScaledJetCoeff, sum_products};
use thiserror::Error;

mod bounds;
pub use bounds::*;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CallQuoteRepairError {
    #[error("invalid European call quotes: {0}")]
    InvalidInput(&'static str),
    #[error("unrepresentable call repair: {0}")]
    Numerical(&'static str),
}

use CallQuoteRepairError::{InvalidInput, Numerical};

/// Bid and ask are undiscounted premiums per unit of underlying.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallQuote {
    pub strike: f64,
    pub bid: f64,
    pub ask: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallQuoteSlice {
    pub expiry: f64,
    pub forward: f64,
    pub quotes: Vec<CallQuote>,
}

/// A discrete law of S(T)/F(T). The atoms reproduce the piecewise-linear call curve.
#[derive(Clone, Debug, PartialEq)]
pub struct RepairedCallSlice {
    pub expiry: f64,
    pub forward: f64,
    /// Fitted undiscounted premiums in original units and input strike order.
    pub call_prices: Vec<f64>,
    /// Increasing support points, including zero if it carries mass.
    pub normalized_strikes: Vec<f64>,
    /// Strictly positive masses paired with `normalized_strikes`.
    pub probabilities: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallQuoteRepair {
    /// Each bid can decrease and each ask can increase by this amount times its forward.
    pub normalized_widening: f64,
    pub slices: Vec<RepairedCallSlice>,
}

/// Repair irregular European call grids for a nonnegative martingale S(T)/F(T)
/// supported on [0, `normalized_cap`]. This assumes deterministic carry. The cap
/// is a modeling assumption and can itself force a widening.
///
/// Expiries and strikes must be strictly increasing within their respective axes.
/// Returns the greatest compatible call curve at each expiry for the smallest
/// common normalized widening, up to floating-point rounding. A zero widening
/// certifies feasibility of the original bands. The fit can lie away from mids.
pub fn repair_call_quotes(
    slices: &[CallQuoteSlice],
    normalized_cap: f64,
) -> Result<CallQuoteRepair, CallQuoteRepairError> {
    if slices.is_empty() || !normalized_cap.is_finite() || normalized_cap <= 1.0 {
        return Err(InvalidInput("need expiries and a finite support cap > 1"));
    }
    if slices.windows(2).any(|s| s[0].expiry >= s[1].expiry) {
        return Err(InvalidInput("expiries must increase"));
    }
    let rows = slices
        .iter()
        .map(|s| normalized_quotes(s, normalized_cap))
        .collect::<Result<Vec<_>, _>>()?;

    let mut fitted = Vec::with_capacity(rows.len());
    let mut hull = Vec::new();
    let mut scratch = Vec::new();
    let mut feasible = |width: f64, save: bool| -> Result<bool, CallQuoteRepairError> {
        hull.clear();
        hull.extend([(0.0, 1.0), (normalized_cap, 0.0)]);
        // Earlier calls are bounded above by every later ask. Their greatest convex
        // minorant is nested, so checking bids against it is necessary and sufficient.
        for (row, slice) in rows.iter().zip(slices).rev() {
            scratch.clear();
            let mut j = 0;
            for q in row {
                while hull[j].0 < q.strike {
                    push_vertex(&mut scratch, hull[j]);
                    j += 1;
                }
                let mut price = (q.ask + width).min(1.0);
                if price < 1.0 - q.strike {
                    return Ok(false);
                }
                if hull[j].0 == q.strike {
                    price = price.min(hull[j].1);
                    j += 1;
                }
                push_vertex(&mut scratch, (q.strike, price));
            }
            for &point in &hull[j..] {
                push_vertex(&mut scratch, point);
            }
            std::mem::swap(&mut hull, &mut scratch);
            let mut prices = Vec::with_capacity(if save { row.len() } else { 0 });
            let mut interval = 0;
            for q in row {
                while hull[interval + 1].0 < q.strike {
                    interval += 1;
                }
                let (x, y) = hull[interval];
                let (z, w) = hull[interval + 1];
                let price = (w + (y - w) * ((z - q.strike) / (z - x))).max(1.0 - q.strike);
                if q.bid - price > width {
                    return Ok(false);
                }
                if save {
                    let raw = slice.quotes[prices.len()];
                    let time = price - (1. - q.strike).max(0.);
                    let extrinsic = time * slice.forward;
                    if (extrinsic / slice.forward - time).abs() > 8.0 * f64::EPSILON * time {
                        return Err(Numerical("premium underflow"));
                    }
                    let mut cash = (slice.forward - raw.strike).max(0.) + extrinsic;
                    if width == 0.0 {
                        cash = cash.clamp(raw.bid, raw.ask);
                    }
                    prices.push(cash);
                }
            }
            if save {
                let (normalized_strikes, probabilities) = marginal(&hull, row, slice, width)?;
                fitted.push(RepairedCallSlice {
                    expiry: slice.expiry,
                    forward: slice.forward,
                    call_prices: prices,
                    normalized_strikes,
                    probabilities,
                });
            }
        }
        Ok(true)
    };

    // The upper bracket allows the intrinsic curve. Bisect the ordered positive
    // float encodings so even very small wing premiums retain relative precision.
    let width = if feasible(0.0, false)? {
        rounded_calendar_width(slices, &rows)
    } else {
        let upper = rows.iter().flatten().map(|q| q.bid).fold(1.0_f64, f64::max);
        let (mut lo, mut hi) = (0_u64, upper.to_bits());
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if feasible(f64::from_bits(mid), false)? {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        f64::from_bits(hi)
    };
    if !feasible(width, true)? {
        return Err(Numerical("inconsistent repair bounds"));
    }
    fitted.reverse();
    Ok(CallQuoteRepair {
        normalized_widening: width,
        slices: fitted,
    })
}

// Preserve the spread before dividing each price by its own forward.
// If the true normalized strikes differ, a violation requires both the
// call and the parity-equivalent put to be dearer at the earlier expiry.
fn calendar_spreads(f: f64, a: CallQuote, g: f64, b: CallQuote) -> (f64, f64) {
    if a.bid == f - a.strike && b.ask == g - b.strike {
        return (0., 0.);
    }
    let scale = ScaledJetCoeff::from_f64(1.) / f / g;
    let early = (scale, [a.bid, g]);
    let late = (-scale, [b.ask, f]);
    let call = sum_products(&[early, late]);
    let put = sum_products(&[early, late, (scale, [a.strike, g]), (-scale, [b.strike, f])]);
    (call, put)
}

// Equal rounded prices can hide a crossed calendar. Track the cheapest
// later ask at each shared strike, including across intermediate wide bands.
fn rounded_calendar_width(slices: &[CallQuoteSlice], rows: &[Vec<CallQuote>]) -> f64 {
    if slices.len() == 1 {
        return 0.;
    }
    let mut asks = std::collections::BTreeMap::new();
    let mut gap = 0_f64;
    for (s, row) in slices.iter().zip(rows).rev() {
        let f = s.forward;
        for (&q, &raw) in row.iter().zip(&s.quotes) {
            let best = asks.entry(q.strike.to_bits()).or_insert((q.ask, f, raw));
            let (price, g, later) = *best;
            if q.bid == price && (f != g || raw.bid > later.ask) {
                let (call, put) = calendar_spreads(f, raw, g, later);
                gap = gap.max(call.min(put));
            }
            let ask = CallQuote {
                bid: raw.ask,
                ..raw
            };
            if q.ask < price
                || (q.ask == price
                    && (f != g || raw.ask < later.ask)
                    && calendar_spreads(f, ask, g, later).0 < 0.)
            {
                *best = (q.ask, f, raw);
            }
        }
    }
    gap * 0.5
}

fn normalized_quotes(
    slice: &CallQuoteSlice,
    cap: f64,
) -> Result<Vec<CallQuote>, CallQuoteRepairError> {
    let f = slice.forward;
    if !slice.expiry.is_finite()
        || slice.expiry <= 0.0
        || !f.is_finite()
        || f <= 0.0
        || slice.quotes.is_empty()
    {
        return Err(InvalidInput(
            "require positive expiries, positive forwards and nonempty slices",
        ));
    }
    let normalize = |v: f64| {
        let x = v / f;
        if !x.is_finite() || (x * f - v).abs() > 8.0 * f64::EPSILON * v {
            Err(Numerical("forward normalization"))
        } else {
            Ok(x)
        }
    };
    let mut row = Vec::with_capacity(slice.quotes.len());
    let mut prev = 0.0;
    for &CallQuote { strike, bid, ask } in &slice.quotes {
        if !strike.is_finite()
            || strike <= prev
            || !bid.is_finite()
            || !ask.is_finite()
            || bid < 0.0
            || ask < bid
        {
            return Err(InvalidInput(
                "require increasing positive strikes and finite 0 <= bid <= ask",
            ));
        }
        prev = strike;
        let x = normalize(strike)?;
        if x >= cap {
            return Err(InvalidInput("strike/forward must be below the support cap"));
        }
        if row.last().is_some_and(|p: &CallQuote| p.strike >= x) {
            return Err(Numerical("normalized strikes coincide"));
        }
        // (F-K)/F and 1-K/F can differ by many premium ulps near ATM.
        // Normalize time value in contract units on both sides of the
        // band. Even one ulp can carry mass between adjacent strikes.
        let premium = |v| {
            let y = normalize(v)?;
            Ok(if strike < f {
                (1. - x) + (v - (f - strike)) / f
            } else {
                y
            })
        };
        row.push(CallQuote {
            strike: x,
            bid: premium(bid)?,
            ask: premium(ask)?,
        });
    }
    Ok(row)
}

type Point = (f64, f64);

// Keep the smaller tail directly. At the money a call worth 1e-20 can imply
// a genuine 1e-20 atom at zero, even though 1 - 1e-20 rounds to one.
#[derive(Clone, Copy)]
struct Tails {
    put: f64,
    call: f64,
}

fn tails(a: Point, b: Point) -> Tails {
    let dx = b.0 - a.0;
    let call = (a.1 - b.1) / dx;
    if call > 0.5 && a.0 < 1.0 {
        let put_value = |(k, c): Point| {
            if k < 0.5 && c != 1.0 - k {
                k - (1.0 - c)
            } else {
                c - (1.0 - k)
            }
        };
        let put = (put_value(b) - put_value(a)) / dx;
        Tails {
            put,
            call: 1.0 - put,
        }
    } else {
        Tails {
            put: 1.0 - call,
            call,
        }
    }
}

// A premium v * (1 - k) represents intrinsic as (forward, strike/forward)
// and a quoted premium as (price, 0). Contract the determinant before rounding.
fn orientation([x, y, z]: [f64; 3], [a, b, c]: [(f64, f64); 3], scale: ScaledJetCoeff) -> f64 {
    let w = scale / (y - x) / (z - y);
    let terms = |(v, k), u, t| {
        [
            (w, [v, u, 1.]),
            (-w, [v, t, 1.]),
            (-w, [v, u, k]),
            (w, [v, t, k]),
        ]
    };
    let rows = [terms(a, z, y), terms(b, x, z), terms(c, y, x)];
    sum_products(rows.as_flattened())
}

fn jump(a: Point, b: Point, c: Point) -> f64 {
    let left = (a.1 - b.1) / (b.0 - a.0);
    let right = (b.1 - c.1) / (c.0 - b.0);
    let snapped = |(k, v): Point| k < 0.5 && v == 1.0 - k && 1.0 - v != k;
    // Limit cancellation in the fast path to six bits.
    let scale = left.abs().max(right.abs());
    if scale.is_normal()
        && (left - right).abs() > scale / 64.0
        && ![a, b, c].into_iter().any(snapped)
    {
        return left - right;
    }
    let prices = [a, b, c].map(|p| if snapped(p) { (1., p.0) } else { (p.1, 0.) });
    orientation([a.0, b.0, c.0], prices, ScaledJetCoeff::from_f64(1.))
}

// Exact calls at every interior grid point. Dividing each premium by F
// separately can erase the entire butterfly even with well-spaced strikes.
fn strip_masses(grid: &[f64], slice: &CallQuoteSlice) -> Option<Vec<f64>> {
    let f = slice.forward;
    let last = grid.len() - 1;
    let price = |i: usize| {
        if i == 0 {
            return (f, grid[0]);
        }
        if i == last {
            return (0., 0.);
        }
        let q = slice.quotes[i - 1];
        if q.strike < f && q.bid == f - q.strike {
            (f, grid[i])
        } else {
            (q.bid, 0.)
        }
    };
    // Scale up before the contraction to detect lost subnormal probabilities.
    const UP: f64 = f64::from_bits(2046 << 52);
    let scale = ScaledJetCoeff::from_f64(UP) / f;
    (0..=last)
        .map(|i| {
            let v = if i == 0 {
                // The first put spread, with zero put at the left endpoint.
                let (c, k) = price(1);
                let w = scale / (grid[1] - grid[0]);
                sum_products(&[(w, [c, 1.]), (-w, [c, k]), (-w, [f, 1.]), (w, [f, grid[1]])])
            } else if i == last {
                let (c, k) = price(i - 1);
                let w = scale / (grid[i] - grid[i - 1]);
                sum_products(&[(w, [c, 1.]), (-w, [c, k])])
            } else {
                let idx = [i - 1, i, i + 1];
                orientation(idx.map(|j| grid[j]), idx.map(price), scale)
            };
            let p = v / UP;
            ((0.0..=1.0).contains(&p) && (p * UP - v).abs() <= 8. * f64::EPSILON * v).then_some(p)
        })
        .collect()
}

fn push_vertex(hull: &mut Vec<Point>, point: Point) {
    while hull.len() >= 2 {
        let n = hull.len();
        if jump(hull[n - 2], hull[n - 1], point) > 0.0 {
            break;
        }
        hull.pop();
    }
    hull.push(point);
}

fn marginal(
    hull: &[Point],
    row: &[CallQuote],
    slice: &CallQuoteSlice,
    width: f64,
) -> Result<(Vec<f64>, Vec<f64>), CallQuoteRepairError> {
    // Contract-unit butterflies can carry mass even when the normalized
    // premiums are collinear. Retain every extra knot imposed by later asks.
    if width == 0. && slice.quotes.iter().all(|q| q.bid == q.ask) {
        let mut grid = Vec::with_capacity(row.len() + 2);
        grid.push(0.);
        let mut next = 1;
        for q in row {
            grid.push(q.strike);
            if q.strike == hull[next].0 {
                next += 1;
            }
        }
        grid.push(hull[hull.len() - 1].0);
        if next + 1 == hull.len()
            && let Some(mass) = strip_masses(&grid, slice)
        {
            return Ok(grid.into_iter().zip(mass).filter(|&(_, p)| p > 0.).unzip());
        }
    }
    let (mut support, mut mass) = (Vec::new(), Vec::new());
    let mut left = Tails {
        put: 0.0,
        call: 1.0,
    };
    for (i, &point) in hull.iter().enumerate() {
        let right = hull.get(i + 1).map_or(
            Tails {
                put: 1.0,
                call: 0.0,
            },
            |&next| tails(point, next),
        );
        let p = if i == 0 {
            right.put
        } else if let Some(&next) = hull.get(i + 1) {
            jump(hull[i - 1], point, next)
        } else {
            left.call
        };
        if !p.is_finite() || !(0.0..=1.0).contains(&p) || (right.call == 0.0 && point.1 > 0.0) {
            return Err(Numerical("invalid probability slope"));
        }
        if right.call.is_subnormal() {
            let (x, y) = hull[i + 1];
            if (right.call * (x - point.0) - (point.1 - y)).abs() > 8.0 * f64::EPSILON * point.1 {
                return Err(Numerical("probability underflow"));
            }
        }
        if p > 0.0 {
            support.push(point.0);
            mass.push(p);
        }
        left = right;
    }
    Ok((support, mass))
}

// Both pricing APIs return detached f64 reports, even when the payoff
// closes over active risk factors.
fn payoff_table(x: &[f64], y: &[f64], payoff: impl Fn(f64, f64) -> f64) -> Vec<Vec<f64>> {
    ql_ad::TapeScope::probe(|| {
        x.iter()
            .map(|&s| y.iter().map(|&t| payoff(s, t)).collect())
            .collect()
    })
}

impl RepairedCallSlice {
    /// Undiscounted two-date payoff bounds conditional on the two fitted laws.
    /// The payoff receives spot levels in original units. The hedge delta is
    /// per unit of normalized spot S/F. Other fits inside the bid/ask bands or
    /// other support caps may produce different bounds.
    pub fn payoff_bounds(
        &self,
        later: &Self,
        payoff: impl Fn(f64, f64) -> f64,
    ) -> Result<ql_ad::TransportBounds, ql_ad::TransportError> {
        use ql_ad::TransportError::InvalidInput;
        if self.expiry >= later.expiry {
            return Err(InvalidInput("expected two expiries in increasing order"));
        }
        let spots = |s: &Self| {
            let x = &s.normalized_strikes;
            let p = &s.probabilities;
            let mean = x.iter().zip(p).map(|(x, p)| x * p).sum::<f64>();
            if !s.expiry.is_finite()
                || s.expiry <= 0.
                || !s.forward.is_finite()
                || s.forward <= 0.
                || x.len() != p.len()
                || !mean.is_finite()
                || (mean - 1.).abs() > 1e-12
                || x.windows(2).any(|w| w[0] >= w[1])
                || p.iter().any(|&v| v <= 0. || !v.is_finite())
                || (p.iter().sum::<f64>() - 1.).abs() > 1e-12
            {
                return Err(InvalidInput(
                    "expected normalized call marginals with unit mean",
                ));
            }
            x.iter()
                .map(|&z| {
                    let level = s.forward * z;
                    if z < 0. || !level.is_finite() || (level == 0. && z > 0.) {
                        Err(InvalidInput("invalid fitted spot level"))
                    } else {
                        Ok(level)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let (x, y) = (spots(self)?, spots(later)?);
        let table = payoff_table(&x, &y, payoff);
        ql_ad::try_transport_bounds(
            &self.probabilities,
            &later.probabilities,
            &table,
            Some((&self.normalized_strikes, &later.normalized_strikes)),
        )
    }
}
