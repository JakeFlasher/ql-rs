//! Bansal–Kiku–Yaron (2012), monthly Table 1 and equations (3)–(12).

use super::{BansalKikuYaronLrrConfig as Config, BansalKikuYaronLrrReport as Report};
use ql_ad::{Dual, Real, TapeScope, try_ift_lift_1d_iterated};

const DISCOUNT: f64 = 0.9989;
const MEAN: f64 = 0.0015; // Equal mean log consumption and dividend growth.
const GROWTH: f64 = 0.038;
const VAR: f64 = 0.0072 * 0.0072;
const VOL: f64 = 0.0000028;
const CASH: f64 = 2.6;
const IDIO: f64 = 5.96;
const BP: f64 = 12. * 10_000.;

// Solve for the Campbell–Shiller coefficient directly. At the mean
// log ratio z, (1−k)z−k0 = log k. Only lift the converged root onto the tape.
fn coefficient<T: Real, const N: usize>(
    args: [T; N],
    scalar: fn(Dual<1>, [Dual<1>; N]) -> Dual<1>,
    residual: fn(T, [T; N]) -> T,
) -> Option<T> {
    let values = args.map(|x| Dual::from_value(x.val()));
    let eval = |x| {
        let r = scalar(Dual::variable(x, 0), values);
        (r.val, r.d[0])
    };
    // Approach unit discount from below to bracket the lowest positive
    // price. Two crossings can lie between probes, straddling a maximum.
    let mut lo = f64::MIN_POSITIVE.sqrt();
    let mut rising = true;
    let hi = loop {
        let hi = 0.5 * (1. + lo);
        let (y, dy) = eval(hi);
        if y >= 0. {
            break hi;
        }
        if rising && dy < 0. {
            let peak = ql_math::brent_solve(|x| eval(x).1, lo, hi, f64::EPSILON, 100).ok()?;
            if eval(peak).0 >= 0. {
                break peak;
            }
        }
        if hi == 1. {
            return None;
        }
        rising = dy > 0.;
        lo = hi;
    };
    let k = ql_math::newton_safe_solve_with_guess(
        eval,
        lo,
        hi,
        DISCOUNT.clamp(lo, hi),
        f64::EPSILON,
        100,
    )
    .ok()?;
    let slope = eval(k).1;
    if slope <= 0. {
        return None;
    }
    let k = try_ift_lift_1d_iterated(k, slope, |x| residual(x, args)).ok()?;
    (k.val() > 0. && k.val() < 1.).then_some(k)
}

fn square<T: Real>(x: T) -> T {
    x * x
}

fn exposures<T: Real>(k: T, rho: T, nu: T, g: T) -> [T; 3] {
    let q = k * GROWTH / (-k).mul_add(rho, T::one());
    let f = T::one() + square(q);
    let volatility = g * k * f * 0.5 * VOL / (-k).mul_add(nu, T::one());
    [q, f, volatility]
}

// Here g = γ−1 and u = 1−1/ψ. Cancelling θ before evaluation gives the
// continuous unit-EIS limit without setting any risk price to zero.
fn wealth<T: Real>(k: T, [rho, nu, g, u]: [T; 4]) -> T {
    let [_, f, v] = exposures(k, rho, nu, g);
    k.ln() - DISCOUNT.ln() - u * (T::from_f64(MEAN) - g * (f * VAR + square(v)) * 0.5)
}

fn market_loadings<T: Real>(k: T, [rho, nu, _, growth, le, _, m2, gap]: [T; 8]) -> [T; 3] {
    let beta_e = growth * k * GROWTH / (-k).mul_add(rho, T::one());
    // Equation (3)'s orthogonal dividend innovation contributes to the
    // Euler variance even though it has zero price in the SDF.
    let variance = square(gap) + square(beta_e - le) + IDIO * IDIO;
    let beta_w = k * (m2 + variance * 0.5) * VOL / (-k).mul_add(nu, T::one());
    [beta_e, beta_w, variance]
}

fn market<T: Real>(k: T, args: [T; 8]) -> T {
    let [_, beta_w, variance] = market_loadings(k, args);
    k.ln() - args[2] - (variance * VAR + square(beta_w - args[5])) * 0.5
}

pub(super) fn evaluate<T: Real>(cfg: &Config<T>) -> Report<T> {
    let rho = cfg.expected_growth_persistence_rho;
    let nu = cfg.stochastic_volatility_persistence_nu;
    let gamma = cfg.risk_aversion_gamma;
    let psi = cfg.intertemporal_substitution_psi;
    let phi = cfg.dividend_leverage_phi;
    let nan = T::from_f64(f64::NAN);
    let mut report = Report {
        wealth_consumption_growth_loading: nan,
        long_run_growth_premium_bps: nan,
        volatility_of_consumption_premium_bps: nan,
        total_lrr_equity_premium_bps: nan,
    };
    if ![rho, nu, gamma, psi].iter().all(Real::all_lanes_finite)
        || !(0. ..1.).contains(&rho.val())
        || !(0. ..1.).contains(&nu.val())
        || gamma.val() <= 0.
        || psi.val() <= 0.
    {
        return report;
    }
    let Ok((k, g, u, a1)) = TapeScope::rollback_on_err(|| {
        let g = gamma - 1.;
        let u = T::one() - T::one() / psi;
        let k = coefficient([rho, nu, g, u], wealth, wealth).ok_or(())?;
        let a1 = u / (-k).mul_add(rho, T::one());
        a1.all_lanes_finite().then_some((k, g, u, a1)).ok_or(())
    }) else {
        return report;
    };
    report.wealth_consumption_growth_loading = a1;
    if !phi.all_lanes_finite() || phi.val() < 0. {
        return report;
    }
    let Ok([long, vol, total]) = TapeScope::rollback_on_err(|| {
        let [q, f, v] = exposures(k, rho, nu, g);
        let mean = k.ln() - square(g) * (f * VAR + square(v)) * 0.5;
        let wedge = gamma - T::one() / psi;
        let le = wedge * q;
        let lw = -wedge * v;
        let m2 = -g * wedge * f * 0.5;
        let args = [
            rho,
            nu,
            mean,
            phi - 1. + u,
            le,
            lw,
            m2,
            T::from_f64(CASH) - gamma,
        ];
        let km = coefficient(args, market, market).ok_or(())?;
        let [be, bw, _] = market_loadings(km, args);
        let long = le * be * (VAR * BP);
        let vol = lw * bw * BP;
        let premiums = [long, vol, gamma * (CASH * VAR * BP) + long + vol];
        premiums
            .iter()
            .all(Real::all_lanes_finite)
            .then_some(premiums)
            .ok_or(())
    }) else {
        return report;
    };
    report.long_run_growth_premium_bps = long;
    report.volatility_of_consumption_premium_bps = vol;
    report.total_lrr_equity_premium_bps = total;
    report
}
