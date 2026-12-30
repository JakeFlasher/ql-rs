//! Linearized binding branch of the Jermann–Quadrini production economy.

use ql_ad::{Real, ScaledJetCoeff};
use ql_math::checked_small_solve;
use std::array::from_fn;

use super::JermannQuadriniFinancialShocksConfig;

const BETA: f64 = 0.9825;
const TAX: f64 = 0.35;
const THETA: f64 = 0.36;
const DELTA: f64 = 0.025;
const HOURS: f64 = 0.30;
const HOUSEHOLD: f64 = 1. / BETA;
const BORROW: f64 = (1. - TAX) / BETA + TAX;

type Matrix<T> = [[T; 4]; 4];

fn add<T: Real>(a: Matrix<T>, b: Matrix<T>) -> Matrix<T> {
    from_fn(|i| from_fn(|j| a[i][j] + b[i][j]))
}

fn product<T: Real>(a: Matrix<T>, b: Matrix<T>) -> Matrix<T> {
    from_fn(|i| from_fn(|j| (0..4).fold(T::zero(), |s, k| a[i][k].mul_add(b[k][j], s))))
}

fn transpose<T: Real>(a: Matrix<T>) -> Matrix<T> {
    from_fn(|i| from_fn(|j| a[j][i]))
}

fn inverse<T: Real>(a: Matrix<T>, identity: Matrix<T>) -> Option<Matrix<T>> {
    let mut cols = identity;
    for row in &mut cols {
        *row = checked_small_solve(a, *row)?;
    }
    Some(transpose(cols))
}

// For states x, controls y write x' = A x + B E[y'], y = C x + D E[y'].
// Eliminate the middle date to double the horizon at each step.
fn policy<T: Real>(
    states: Matrix<T>,
    controls: Matrix<T>,
    now_x: Matrix<T>,
    now_y: Matrix<T>,
    leads_x: Matrix<T>,
    leads_y: Matrix<T>,
) -> Option<Matrix<T>> {
    let id: Matrix<T> = from_fn(|i| from_fn(|j| if i == j { T::one() } else { T::zero() }));
    let neg_id = id.map(|row| row.map(|x| -x));
    let inv = inverse(add(now_y, product(leads_x, controls)), neg_id)?;
    let mut c = product(inv, add(now_x, product(leads_x, states)));
    let mut d = product(inv, leads_y);
    let mut a = add(states, product(controls, c));
    let mut b = product(controls, d);
    for _ in 0..24 {
        if a.iter().chain(&d).flatten().all(|x| x.val().abs() < 1e-14) {
            return Some(c);
        }
        let m = inverse(add(product(b, c), neg_id), neg_id)?;
        let mx = product(m, a);
        let my = product(m, product(b, d));
        let dc = product(d, c);
        (a, b, c, d) = (
            product(a, mx),
            add(b, product(a, my)),
            add(c, product(dc, mx)),
            add(product(d, d), product(dc, my)),
        );
    }
    None
}

pub(super) fn steady_wedge<T: Real>(xi: T) -> Option<T> {
    if !xi.all_lanes_finite() || xi.val() <= 0. || xi.val() > 1. {
        return None;
    }
    let mu = T::from_f64(TAX * (1. - BETA) / (BORROW * BETA)) / xi;
    mu.all_lanes_finite().then_some(mu)
}

pub(super) fn risk<T: Real>(
    spec: &JermannQuadriniFinancialShocksConfig<T>,
    mu: T,
) -> Option<(T, T)> {
    let xi = spec.enforcement_capacity_xi;
    let kappa = spec.equity_payout_adjustment_cost;
    let gamma = spec.risk_aversion_gamma;
    let shocks = [spec.tfp_shock_volatility, spec.financial_shock_volatility];
    if !(mu.val() < 1.
        && kappa.val() >= 0.
        && kappa.all_lanes_finite()
        && gamma.val() > 0.
        && gamma.all_lanes_finite()
        && shocks.iter().all(|s| s.val() >= 0. && s.all_lanes_finite()))
    {
        return None;
    }
    let one = T::one();
    let share = one - mu;
    let ky = share * THETA / ((one - xi * mu) / BETA - (1. - DELTA));
    let output = ky.powf(THETA / (1. - THETA)) * HOURS;
    let capital = output * ky;
    let consumption = output - capital * DELTA;
    let debt = (capital - output / xi) * HOUSEHOLD;
    let dividend = consumption - share * output * (1. - THETA) - debt * (1. - 1. / BORROW);
    if !(dividend.val() > 0. && consumption.val() > 0.) {
        return None;
    }

    // States are capital and debt levels, log productivity and log enforcement.
    // Controls are consumption, dividends, labor wedge and log gross interest.
    let column = |j| {
        let [k, b, z, e, c, d, w, r] = from_fn(|i| if i == j { one } else { T::zero() });
        let productivity = z + k * THETA / capital;
        let utility = gamma * c / consumption;
        let hours = (productivity - w / share - utility) / (THETA + HOURS / (1. - HOURS));
        let y = output * (productivity + hours * (1. - THETA));
        let wage_bill = (share * y - output * w) * (1. - THETA);
        let next_k = k * (1. - DELTA) + y - c;
        let next_b = (next_k - (y - output * e) / xi) * HOUSEHOLD + debt * r;
        let transition = [
            next_k,
            next_b,
            z * 0.9457 - e * 0.0091,
            z * 0.0321 + e * 0.9703,
        ];

        // Budget, household Euler, debt FOC net of Euler, capital FOC.
        let budget = d - c + wage_bill + b - next_b / BORROW
            + debt * r * ((1. - TAX) * HOUSEHOLD / (BORROW * BORROW));
        let marginal = d * kappa * 2.;
        let enforcement = xi * (w + mu * e);
        let debt_foc = marginal + enforcement - r * (TAX * HOUSEHOLD / (BORROW * BORROW));
        let capital_foc = (one - xi * mu) * (marginal - r) + enforcement;
        let mpk = (share * (y / output - k / capital) - w) * (BETA * THETA) / ky;
        let now = [budget, r + utility, debt_foc, capital_foc];
        let leads = [
            T::zero(),
            -utility,
            -marginal,
            mpk - (one - xi * mu) * marginal,
        ];
        [transition, now, leads]
    };
    let columns: [[[T; 4]; 3]; 8] = from_fn(column);
    let block =
        |row: usize, base: usize| from_fn(|i: usize| from_fn(|j: usize| columns[base + j][row][i]));
    let (a, b) = (block(0, 0), block(0, 4));
    let h = policy(a, b, block(1, 0), block(1, 4), block(2, 0), block(2, 4))?;

    // Log cum-dividend value net of marginal utility solves a discounted
    // linear recursion under the closed-loop state transition.
    let f = add(a, product(b, h));
    let sdf = h[0].map(|c| gamma * c / consumption);
    let effective: [T; 4] = from_fn(|i| (h[1][i] / dividend - sdf[i]) * (1. - BETA));
    let m = from_fn(|i| from_fn(|j| (if i == j { one } else { T::zero() }) - f[j][i] * BETA));
    let net = checked_small_solve(m, effective)?;
    let [z, e] = [2, 3].map(|j| (sdf[j] + net[j]) * shocks[j - 2] * HOUSEHOLD);
    let vol = if z.val() == 0. && e.val() == 0. {
        T::zero()
    } else {
        ql_math::scaled_math::hypot(z, e)
    };
    let bp = ScaledJetCoeff::from_f64(10_000.);
    let premium = T::sum_products(&[(bp, [z, sdf[2], shocks[0]]), (bp, [e, sdf[3], shocks[1]])]);
    if !(vol.all_lanes_finite() && premium.all_lanes_finite()) {
        return None;
    }
    Some((vol, premium))
}
