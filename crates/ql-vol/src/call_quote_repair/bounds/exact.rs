//! Complete strips fix both laws by call-spread differences. In three cases
//! the martingale constraint also determines the entire coupling.
use super::super::strip_masses;
use super::{
    CallBandBounds, CallBandOptimum, CallQuoteSlice, Coeff, Infeasible, Numerical, TransportError,
    sum_products,
};
use ql_ad::{TransportOptimum, try_transport_bounds};

#[derive(Clone, Copy)]
enum Law {
    Point(usize),
    Equal,
    Endpoints,
}

pub(super) fn bounds(
    grid: &[f64],
    slices: [&CallQuoteSlice; 2],
    levels: &[Vec<f64>; 2],
    table: &[Vec<f64>],
) -> Result<Option<CallBandBounds>, TransportError> {
    for (t, s) in slices.iter().enumerate() {
        if s.quotes.len() + 2 != grid.len()
            || s.quotes
                .iter()
                .enumerate()
                .any(|(i, q)| q.bid != q.ask || q.strike != levels[t][i + 1])
        {
            return Ok(None);
        }
    }
    let [first, last] = slices;
    let (Some(p), Some(q)) = (strip_masses(grid, first), strip_masses(grid, last)) else {
        // Even when tiny slope jumps cannot be recovered, no call can
        // exceed its chord between the two extreme states.
        let (lo, hi) = (grid[0], grid[grid.len() - 1]);
        for (t, s) in slices.iter().enumerate() {
            let top = levels[t][grid.len() - 1];
            for c in &s.quotes {
                let price = Coeff::from_f64(c.bid);
                let strike = Coeff::from_f64(c.strike);
                let cap = Coeff::from_f64(top);
                if sum_products(&[
                    (price, [hi]),
                    (-price, [lo]),
                    (strike, [1.]),
                    (-strike, [lo]),
                    (-cap, [1.]),
                    (cap, [lo]),
                ]) > 0.
                {
                    return Err(Infeasible);
                }
            }
        }
        return Ok(None);
    };
    // Two rounded quotients can agree even when the earlier call is dearer.
    let scale = Coeff::from_f64(1.) / first.forward / last.forward;
    let mut same = true;
    for (a, b) in first.quotes.iter().zip(&last.quotes) {
        if a.bid == first.forward - a.strike && b.bid == last.forward - b.strike {
            continue;
        }
        let early = (scale, [a.bid, last.forward]);
        let late = (-scale, [b.bid, first.forward]);
        let diff = sum_products(&[early, late]);
        if diff > 0. {
            // F*x rounds in contract units. An earlier call at a slightly
            // lower normalized strike may cost more by the strike gap.
            if sum_products(&[
                early,
                late,
                (scale, [a.strike, last.forward]),
                (-scale, [b.strike, first.forward]),
            ]) > 0.
            {
                return Err(Infeasible);
            }
            return Ok(None);
        }
        same &= diff == 0.;
    }
    let n = grid.len();
    let law = if let Some(k) = grid
        .iter()
        .position(|&x| x == 1.)
        .filter(|&k| p[k] == 1. && p.iter().filter(|&&m| m > 0.).count() == 1)
    {
        Law::Point(k)
    } else if same && p == q {
        Law::Equal
    } else if q[0] > 0. && q[n - 1] > 0. && q[1..n - 1].iter().all(|&x| x == 0.) {
        Law::Endpoints
    } else {
        return Ok(None);
    };
    let plans = try_transport_bounds(&p, &q, table, Some((grid, grid)))?;
    let convert = |plan: TransportOptimum, sign| {
        let value = plan.value;
        let mut opt = law.replicate(plan, grid, slices, table, sign);
        opt.check(grid, slices, levels, table, sign)?;
        if (opt.value - value).abs() > 1e-8 * value.abs() {
            return Err(Numerical);
        }
        opt.value = value;
        Ok(opt)
    };
    Ok(Some(CallBandBounds {
        lower: convert(plans.lower, -1.)?,
        upper: convert(plans.upper, 1.)?,
    }))
}

impl Law {
    // On the forced paths the claim reduces to a single-date payoff. Off
    // support, add a zero-cost position that bounds the residual on every cell.
    fn replicate(
        self,
        plan: TransportOptimum,
        grid: &[f64],
        slices: [&CallQuoteSlice; 2],
        table: &[Vec<f64>],
        sign: f64,
    ) -> CallBandOptimum {
        let n = grid.len();
        let (lo, hi) = (grid[0], grid[n - 1]);
        let mut calls = [vec![0.; n], vec![0.; n]];
        let mut delta = vec![0.; n];
        let mut initial = 0.;
        let mut v = vec![0.; n];
        let mut m = 0_f64;
        // Powers of two leave room to sum offsetting call positions exactly.
        let power = |x: f64| {
            if x == 0. {
                0.
            } else {
                sign * 2_f64.powf(x.log2().floor() + 1.)
            }
        };
        match self {
            Law::Point(k) => {
                // A zero-premium ATM straddle covers deviations from x=1.
                v.copy_from_slice(&table[k]);
                for (i, &x) in grid.iter().enumerate() {
                    if i != k {
                        for (a, b) in table[i].iter().zip(&v) {
                            m = m.max((a - b).abs() / (x - 1.).abs());
                        }
                    }
                }
                initial = if k == 0 { power(m) } else { -power(m) };
                calls[0][k] = -2. * initial;
            }
            Law::Equal => {
                // Each unit of the calendar strip with delta 1/2-i covers
                // at least |y-x|/2, and pays zero along the diagonal.
                for (i, &x) in grid.iter().enumerate() {
                    v[i] = table[i][i];
                    for (j, &y) in grid.iter().enumerate() {
                        if i != j {
                            m = m.max((table[i][j] - v[i]).abs() / (y - x).abs() * 2.);
                        }
                    }
                }
                // Scale by both significands before converting to contracts.
                let [a, b] = slices.map(|s| {
                    f64::from_bits((s.forward.to_bits() & ((1 << 52) - 1)) | 1_f64.to_bits())
                });
                let h = power(m / (a * b)) * (a * b);
                for (i, d) in delta.iter_mut().enumerate() {
                    *d = h * (0.5 - i as f64);
                }
                calls[0][1..].fill(-h);
                calls[1][1..].fill(h);
            }
            Law::Endpoints => {
                // The row chord matches both endpoints. A triangular terminal
                // payoff covers the residual and vanishes at those endpoints.
                let k = n / 2;
                let peak = grid[k];
                for (i, &x) in grid.iter().enumerate() {
                    delta[i] = (table[i][n - 1] - table[i][0]) / (hi - lo);
                    v[i] = delta[i].mul_add(x - lo, table[i][0]);
                    for (j, &y) in grid.iter().enumerate().take(n - 1).skip(1) {
                        let tent = ((hi - peak) * (y - lo)).min((peak - lo) * (hi - y));
                        m = m.max((table[i][j] - delta[i].mul_add(y - x, v[i])).abs() / tent);
                    }
                }
                let h = power(m);
                initial = h * (hi - peak);
                calls[1][k] = -h * (hi - lo);
                for d in &mut delta {
                    *d += initial;
                }
            }
        }
        for (row, s) in calls.iter_mut().zip(slices) {
            for w in row {
                *w /= s.forward;
            }
        }
        let t = usize::from(matches!(self, Law::Point(_)));
        // A one-sided claim worth zero vanishes on the support. Round its
        // off-support amounts outwards in contract units to avoid paying
        // a residual premium for a nominally free butterfly.
        if plan.value == 0. && table.iter().flatten().all(|&z| sign * z >= 0.) {
            let f = slices[t].forward;
            for z in &mut v {
                *z = f * power(z.abs() / f);
            }
        }
        let stock = interpolate(grid, &v, slices[t].forward, &mut calls[t]);
        initial += stock;
        if t == 1 {
            delta.fill(stock);
        }

        // Finance the rounded contracts at actual premiums. Repricing the
        // resulting hedge must still recover the net claim value.
        let mut budget = vec![(Coeff::from_f64(plan.value), [1.])];
        let mut positions = |t: usize| {
            let holdings = &calls[t][1..n - 1];
            for (&h, q) in holdings.iter().zip(&slices[t].quotes) {
                budget.push((Coeff::from_f64(-h), [q.bid]));
            }
            holdings.to_vec()
        };
        let earlier_calls = positions(0);
        let later_calls = positions(1);
        CallBandOptimum {
            value: 0.,
            coupling: plan.coupling,
            cash: sum_products(&budget),
            initial_delta: initial,
            delta,
            earlier_calls,
            later_calls,
        }
    }
}

// The leftmost call is equivalent to stock and cash on the grid.
fn interpolate(grid: &[f64], v: &[f64], forward: f64, weights: &mut [f64]) -> f64 {
    let last = grid.len() - 1;
    // On general grids use the ordinary slope jumps. Rounding a butterfly
    // multiplier cannot make both wings exact for arbitrary spacings.
    const EXTRA_BITS: u32 = 10;
    let short = |x: f64| x.to_bits().trailing_zeros() >= f64::MANTISSA_DIGITS - EXTRA_BITS;
    if last == 2 || !grid.windows(2).all(|p| short(p[1] - p[0])) {
        let slope = |i: usize| (v[i + 1] - v[i]) / (grid[i + 1] - grid[i]);
        for (i, weight) in weights.iter_mut().enumerate().take(last).skip(1) {
            *weight += (slope(i) - slope(i - 1)) / forward;
        }
        return slope(0);
    }
    // Interpolate with a chord and local butterflies on short dyadic grids.
    let slope = (v[last] - v[0]) / (grid[last] - grid[0]);
    for i in 1..last {
        let a = grid[i] - grid[i - 1];
        let b = grid[i + 1] - grid[i];
        let height = v[i] - slope.mul_add(grid[i] - grid[0], v[0]);
        let z = height / (a * b) / forward;
        // Round once, reserving low bits for the products with both widths.
        // Rounding three legs independently can leave a tail larger than the claim.
        let z = if z.is_normal() {
            let unit = 1_u64 << EXTRA_BITS;
            f64::from_bits((z.to_bits() + unit / 2) & !(unit - 1))
        } else {
            z
        };
        weights[i - 1] += z * b;
        weights[i] -= z * (a + b);
        weights[i + 1] += z * a;
    }
    slope + weights[0] * forward
}
