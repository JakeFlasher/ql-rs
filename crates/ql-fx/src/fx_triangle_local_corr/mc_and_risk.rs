//! 8-lane `F64x8` / `PhiloxRng` antithetic correlated path Monte Carlo simulator
//! for 3-currency FX triangle local-correlation exotics, plus 9-pillar 3-pair
//! cross-vega & correlation-skew AD risk analytics (Vanna-Volga & SABR).

use super::calibration::{
    CalibratedFxTriangleLocalCorr, FxTriangleCalibrationConfig,
    try_calibrate_fx_triangle_local_corr, validate_calibrated_surface,
};
use super::exotic_adi::{
    FxTriangleAdiConfig, FxTriangleAdiReport, FxTriangleKnockOutDirection, FxTrianglePayoff,
    RainbowKind, TriangleBarrierMonitoring, try_price_fx_triangle_exotic_adi,
};
use super::{
    FxTriangleError, FxTriangleMarket, MAX_TRIANGLE_MC_PATHS, MAX_TRIANGLE_MC_STEPS, TerminalLeg,
    build_time_knots, cash_product, linear_bracket,
};
use crate::FxSmileQuote;
use crate::fx_slv_tarf_adi::FxVannaVolgaDupireSurface;
use crate::sabr_fx_smile::{FxMarketSmileQuotes, SabrFxDeltaConvention, SabrFxDeltaSmileSection};
use core::simd::Select;
use core::simd::prelude::{SimdFloat, SimdPartialOrd};
use ql_ad::{F64x8, Real, SimdReal, TapeScope, TapeVar};
use ql_math::sample_moments::{AntitheticMean, AntitheticStats};
use ql_math::scaled_math::log_ratio;
use ql_mc::PhiloxRng;

/// Configuration for the 8-lane `F64x8` / `PhiloxRng` antithetic triangle MC simulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FxTriangleMcConfig {
    /// Total simulated paths (antithetic pairs + optional single unpaired draw if odd).
    pub n_paths: usize,
    /// Time steps per year (minimum `8`, capped by [`MAX_TRIANGLE_MC_STEPS`]).
    pub steps_per_year: usize,
    /// Deterministic Philox4x32-10 seed.
    pub seed: u64,
}

impl Default for FxTriangleMcConfig {
    fn default() -> Self {
        Self {
            n_paths: 65_536,
            steps_per_year: 120,
            seed: 2026_0506,
        }
    }
}

/// Monte Carlo valuation estimate and antithetic standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxTriangleMcReport {
    pub price: f64,
    pub std_error: f64,
    pub paths_simulated: usize,
    pub time_steps: usize,
}

/// Interpolate only the spatial nodes visited by this batch. The time
/// interpolation remains first, without a new surface per simulation step.
#[inline]
fn interpolate(grid: &[f64], slices: &[Vec<f64>], (it, wt): (usize, f64), u: F64x8) -> F64x8 {
    let (a, b) = (&slices[it], &slices[it + 1]);
    let at = |i: usize| a[i] * (1. - wt) + b[i] * wt;
    F64x8::from_array(u.to_array().map(|x| {
        let (lo, w) = linear_bracket(grid, x);
        at(lo) * (1. - w) + at(lo + 1) * w
    }))
}

struct McStep {
    time_bracket: (usize, f64),
    sqrt_dt: f64,
    observe: bool,
    barrier_start: f64,
    barrier_end: f64,
}

#[inline]
fn bridge_survival(d0: F64x8, d1: F64x8, std_dev: F64x8) -> F64x8 {
    let zero = F64x8::splat(0.);
    let alive = d0.simd_gt(zero) & d1.simd_gt(zero);
    // Standardize before multiplying so small positive variances need no floor.
    let exponent = F64x8::splat(-2.) * (d0 / std_dev) * (d1 / std_dev);
    let survival = -F64x8::from_array(exponent.simd_min(zero).to_array().map(f64::exp_m1));
    alive.select(survival, zero)
}

/// Evaluate terminal payoff in `F64x8` (domestic currency $C_0$, excluding barrier factor).
#[inline(always)]
fn eval_payoff_simd8(
    payoff: &FxTrianglePayoff<f64>,
    x_spot: F64x8,
    y_spot: F64x8,
    z_spot: F64x8,
    y0: f64,
) -> F64x8 {
    let zero = F64x8::splat(0.0);
    match *payoff {
        FxTrianglePayoff::LegXVanilla { strike, is_call } => {
            let k = F64x8::splat(strike);
            if is_call {
                (x_spot - k).simd_max(zero)
            } else {
                (k - x_spot).simd_max(zero)
            }
        }
        FxTrianglePayoff::LegYVanilla { strike, is_call } => {
            let k = F64x8::splat(strike);
            if is_call {
                (y_spot - k).simd_max(zero)
            } else {
                (k - y_spot).simd_max(zero)
            }
        }
        FxTrianglePayoff::CrossPairVanilla {
            strike_z, is_call, ..
        } => {
            let k = F64x8::splat(strike_z);
            if is_call {
                (x_spot - k * y_spot).simd_max(zero)
            } else {
                (k * y_spot - x_spot).simd_max(zero)
            }
        }
        FxTrianglePayoff::MargrabeExchange { weight_x, weight_y } => {
            (F64x8::splat(weight_x) * x_spot - F64x8::splat(weight_y) * y_spot).simd_max(zero)
        }
        FxTrianglePayoff::DualCurrencyRainbow {
            kind,
            is_call,
            scale_x,
            scale_y,
            strike,
            notional,
        } => {
            let a = F64x8::splat(scale_x) * x_spot;
            let b = F64x8::splat(scale_y) * y_spot;
            let ext = match kind {
                RainbowKind::BestOf => a.simd_max(b),
                RainbowKind::WorstOf => a.simd_min(b),
            };
            let k = F64x8::splat(strike);
            let intr = if is_call {
                (ext - k).simd_max(zero)
            } else {
                (k - ext).simd_max(zero)
            };
            F64x8::splat(notional) * intr
        }
        FxTrianglePayoff::CompositeFxBasket {
            weight_x,
            weight_y,
            strike,
            is_call,
            notional,
        } => {
            let b = F64x8::splat(weight_x) * x_spot + F64x8::splat(weight_y) * y_spot;
            let k = F64x8::splat(strike);
            let intr = if is_call {
                (b - k).simd_max(zero)
            } else {
                (k - b).simd_max(zero)
            };
            F64x8::splat(notional) * intr
        }
        FxTrianglePayoff::QuantoCrossBasket {
            weight_z,
            weight_y,
            strike,
            is_call,
            quanto_fx_rate,
            notional,
        } => {
            let b = F64x8::splat(weight_z) * z_spot
                + F64x8::splat(weight_y) * (y_spot / F64x8::splat(y0));
            let k = F64x8::splat(strike);
            let intr = if is_call {
                (b - k).simd_max(zero)
            } else {
                (k - b).simd_max(zero)
            };
            if (notional * quanto_fx_rate).is_normal() {
                F64x8::splat(notional * quanto_fx_rate) * intr
            } else {
                F64x8::from_array(
                    intr.to_array()
                        .map(|x| cash_product(notional, quanto_fx_rate, x)),
                )
            }
        }
        FxTrianglePayoff::CrossPairKnockOut {
            strike_z,
            is_call,
            notional,
            ..
        } => {
            let k = F64x8::splat(strike_z);
            let intr = if is_call {
                (x_spot - k * y_spot).simd_max(zero)
            } else {
                (k * y_spot - x_spot).simd_max(zero)
            };
            F64x8::splat(notional) * intr
        }
        FxTrianglePayoff::DualCurrencyCorridorDigital {
            lower_x,
            upper_x,
            lower_y,
            upper_y,
            notional,
        } => {
            let in_x =
                x_spot.simd_ge(F64x8::splat(lower_x)) & x_spot.simd_le(F64x8::splat(upper_x));
            let in_y =
                y_spot.simd_ge(F64x8::splat(lower_y)) & y_spot.simd_le(F64x8::splat(upper_y));
            (in_x & in_y).select(F64x8::splat(notional), zero)
        }
    }
}

/// Price a 3-currency FX triangle exotic via 8-lane `F64x8` / `PhiloxRng` antithetic
/// correlated Monte Carlo simulation using the calibrated local-vol and local-correlation
/// surfaces, with exact intra-step Brownian-bridge survival for continuous barriers.
pub fn try_price_fx_triangle_exotic_mc(
    cal: &CalibratedFxTriangleLocalCorr<f64>,
    payoff: &FxTrianglePayoff<f64>,
    cfg: &FxTriangleMcConfig,
) -> Result<FxTriangleMcReport, FxTriangleError> {
    validate_calibrated_surface(cal)?;
    payoff.validate(cal.expiry)?;
    if cfg.n_paths == 0
        || cfg.n_paths > MAX_TRIANGLE_MC_PATHS
        || cfg.steps_per_year == 0
        || cfg.steps_per_year > MAX_TRIANGLE_MC_STEPS
    {
        return Err(FxTriangleError::InvalidInput(
            "invalid FX triangle Monte Carlo configuration",
        ));
    }

    const TOO_MANY_STEPS: FxTriangleError =
        FxTriangleError::InvalidInput("MC time step count exceeds MAX_TRIANGLE_MC_STEPS");
    let expiry = cal.expiry;
    let y0 = cal.market.spot_y;

    // Build MC time grid aligned to any discrete barrier observation times.
    let base_steps = (expiry * cfg.steps_per_year as f64).ceil().max(8.0);
    if base_steps > MAX_TRIANGLE_MC_STEPS as f64 {
        return Err(TOO_MANY_STEPS);
    }
    let mc_knots = build_time_knots(
        &cal.market,
        expiry,
        base_steps as usize,
        payoff,
        MAX_TRIANGLE_MC_STEPS,
    )?;
    let ko_info = match payoff {
        FxTrianglePayoff::CrossPairKnockOut {
            barrier_y,
            barrier_dir,
            monitoring,
            ..
        } => Some((
            *barrier_y,
            *barrier_dir,
            matches!(monitoring, TriangleBarrierMonitoring::Continuous),
        )),
        _ => None,
    };
    let n_steps = mc_knots.len() - 1;
    if n_steps == 0 {
        return Err(TOO_MANY_STEPS);
    }
    if let Some((barrier_y, dir, continuous)) = ko_info
        && (continuous || mc_knots[0].1)
    {
        let breached = match dir {
            FxTriangleKnockOutDirection::UpAndOut => y0 >= barrier_y,
            FxTriangleKnockOutDirection::DownAndOut => y0 <= barrier_y,
        };
        if breached {
            return Ok(FxTriangleMcReport {
                price: 0.0,
                std_error: 0.0,
                paths_simulated: cfg.n_paths,
                time_steps: 0,
            });
        }
    }

    let mut steps = Vec::with_capacity(n_steps);
    let mut barrier_start = ko_info.map_or(0., |(h, _, _)| log_ratio(h, y0));
    for &[(t0, _), (t1, observe)] in mc_knots.array_windows() {
        let dt = t1 - t0;
        let barrier_end = if let Some((h, _, continuous)) = ko_info
            && (continuous || observe)
        {
            let fy = cal.market.forward_y(t1);
            if !fy.is_finite() || fy <= 0. {
                return Err(FxTriangleError::NonFiniteOutput);
            }
            log_ratio(h, fy)
        } else {
            0.
        };
        steps.push(McStep {
            time_bracket: linear_bracket(&cal.times, t0.midpoint(t1)),
            sqrt_dt: dt.sqrt(),
            observe,
            barrier_start,
            barrier_end,
        });
        barrier_start = barrier_end;
    }

    let fwd_x_t = cal.market.forward_x(expiry);
    let fwd_y_t = cal.market.forward_y(expiry);
    let fwd_z_t = cal.market.forward_z(expiry);
    let is_quanto = matches!(payoff, FxTrianglePayoff::QuantoCrossBasket { .. });
    let scale = if payoff.settles_in_pivot_c2() {
        cal.market.df_c0(expiry) / y0
    } else {
        cal.market.df_c0(expiry)
    };
    let rng = PhiloxRng::new(cfg.seed);

    let n_paths = cfg.n_paths;
    let n_pairs = n_paths.div_ceil(2);
    let n_batches = n_pairs.div_ceil(8);
    let zero = F64x8::splat(0.0);
    let one = F64x8::splat(1.0);
    let half = F64x8::splat(0.5);
    // Keep the historical pairwise order for price and use independent
    // pair observations, plus a possible singleton, for sampling error.
    let mut mean = AntitheticMean::new(true);
    let mut stats = AntitheticStats::new(true);

    for b in 0..n_batches {
        let mut xp = zero;
        let mut yp = zero;
        let mut surv_p = one;

        let mut xa = zero;
        let mut ya = zero;
        let mut surv_a = one;

        for (m, step) in steps.iter().enumerate() {
            let z1 = rng.normal_simd8(4 * b as u64, m as u32);
            let z2 = rng.normal_simd8(4 * b as u64 + 2, m as u32);

            // Work in step standard deviations so annualized variance need
            // never be formed, even on an extremely short clock.
            let sq_dt = F64x8::splat(step.sqrt_dt);
            let step_pair = |x: &mut F64x8, y: &mut F64x8, antithetic: bool| {
                let time = step.time_bracket;
                let sx = interpolate(&cal.x_grid, &cal.sig_x_slices, time, *x) * sq_dt;
                let sy = interpolate(&cal.y_grid, &cal.sig_y_slices, time, *y) * sq_dt;
                let rho = interpolate(&cal.z_grid, &cal.rho_loc_slices, time, *x - *y);
                let residual = <F64x8 as SimdReal>::sqrt((one - rho * rho).simd_max(zero));
                let zx = sx * z1;
                let zy = sy * (rho * z1 + residual * z2);
                *x += -half * sx * sx + if antithetic { -zx } else { zx };
                *y += -half * sy * sy + if antithetic { -zy } else { zy };
                sy
            };
            let (yp_prev, ya_prev) = (yp, ya);
            let sy_p = step_pair(&mut xp, &mut yp, false);
            let sy_a = step_pair(&mut xa, &mut ya, true);

            // Barrier survival updates (continuous Brownian-bridge or discrete check).
            if let Some((_, dir, is_continuous)) = ko_info {
                let yb0 = F64x8::splat(step.barrier_start);
                let yb1 = F64x8::splat(step.barrier_end);
                if is_continuous {
                    let (d0_p, d1_p, d0_a, d1_a) = match dir {
                        FxTriangleKnockOutDirection::UpAndOut => {
                            (yb0 - yp_prev, yb1 - yp, yb0 - ya_prev, yb1 - ya)
                        }
                        FxTriangleKnockOutDirection::DownAndOut => {
                            (yp_prev - yb0, yp - yb1, ya_prev - yb0, ya - yb1)
                        }
                    };
                    surv_p *= bridge_survival(d0_p, d1_p, sy_p);
                    surv_a *= bridge_survival(d0_a, d1_a, sy_a);
                } else if step.observe {
                    let alive_p = match dir {
                        FxTriangleKnockOutDirection::UpAndOut => yp.simd_lt(yb1),
                        FxTriangleKnockOutDirection::DownAndOut => yp.simd_gt(yb1),
                    };
                    let alive_a = match dir {
                        FxTriangleKnockOutDirection::UpAndOut => ya.simd_lt(yb1),
                        FxTriangleKnockOutDirection::DownAndOut => ya.simd_gt(yb1),
                    };
                    surv_p = alive_p.select(surv_p, zero);
                    surv_a = alive_a.select(surv_a, zero);
                }
            }
        }

        let x_spot_p = F64x8::splat(fwd_x_t) * <F64x8 as SimdReal>::exp(xp);
        let y_spot_p = F64x8::splat(fwd_y_t) * <F64x8 as SimdReal>::exp(yp);
        let z_spot_p = if is_quanto {
            F64x8::splat(fwd_z_t) * <F64x8 as SimdReal>::exp(xp - yp)
        } else {
            zero
        };

        let x_spot_a = F64x8::splat(fwd_x_t) * <F64x8 as SimdReal>::exp(xa);
        let y_spot_a = F64x8::splat(fwd_y_t) * <F64x8 as SimdReal>::exp(ya);
        let z_spot_a = if is_quanto {
            F64x8::splat(fwd_z_t) * <F64x8 as SimdReal>::exp(xa - ya)
        } else {
            zero
        };

        // Check finiteness of simulated log-states and spots BEFORE payoff `.simd_max(zero)`
        // clamping so overflow/NaN is never silently masked to zero.
        let p_ok_mask = xp.is_finite()
            & yp.is_finite()
            & x_spot_p.is_finite()
            & y_spot_p.is_finite()
            & z_spot_p.is_finite()
            & surv_p.is_finite();
        let a_ok_mask = xa.is_finite()
            & ya.is_finite()
            & x_spot_a.is_finite()
            & y_spot_a.is_finite()
            & z_spot_a.is_finite()
            & surv_a.is_finite();
        if !(p_ok_mask & a_ok_mask).all() {
            let p_ok = p_ok_mask.to_array();
            let a_ok = a_ok_mask.to_array();
            for lane in 0..8 {
                let pair_idx = 8 * b + lane;
                if pair_idx >= n_pairs {
                    break;
                }
                if !p_ok[lane] || (2 * pair_idx + 1 < n_paths && !a_ok[lane]) {
                    return Err(FxTriangleError::NonFiniteOutput);
                }
            }
        }

        let terminal = |x: F64x8, y: F64x8, sx: F64x8, sy: F64x8, sz: F64x8, surv: F64x8| {
            let threshold = F64x8::splat(f64::EPSILON.sqrt());
            let tiny = |u: F64x8| u.simd_lt(threshold) & u.simd_gt(-threshold);
            let near = tiny(x) | tiny(y) | tiny(x - y);
            let mut pay = eval_payoff_simd8(payoff, sx, sy, sz, y0);
            if near.any() {
                for (i, adjust) in near.to_array().into_iter().enumerate() {
                    if adjust {
                        let a = TerminalLeg::new(fwd_x_t, x[i]);
                        let b = TerminalLeg::new(fwd_y_t, y[i]);
                        pay[i] = payoff.terminal_cashflow_c0(a, b, fwd_z_t, y0);
                    }
                }
            }
            (F64x8::splat(scale) * surv * pay).to_array()
        };
        let pay_p = terminal(xp, yp, x_spot_p, y_spot_p, z_spot_p, surv_p);
        let pay_a = terminal(xa, ya, x_spot_a, y_spot_a, z_spot_a, surv_a);

        for lane in 0..8 {
            let pair_idx = 8 * b + lane;
            if pair_idx >= n_pairs {
                break;
            }
            let pair = [pay_p[lane], pay_a[lane]];
            for &value in pair.iter().take(n_paths - 2 * pair_idx) {
                mean.push(value);
                stats
                    .push(value)
                    .map_err(|_| FxTriangleError::NonFiniteOutput)?;
            }
        }
    }
    let mean = mean
        .finish()
        .map_err(|_| FxTriangleError::NonFiniteOutput)?;
    let (_, std_error) = stats
        .finish()
        .map_err(|_| FxTriangleError::NonFiniteOutput)?;
    if !mean.is_finite() {
        return Err(FxTriangleError::NonFiniteOutput);
    }

    Ok(FxTriangleMcReport {
        price: mean,
        std_error,
        paths_simulated: n_paths,
        time_steps: n_steps,
    })
}

// =============================================================================
// 9-Pillar 3-Pair Cross-Vega & Correlation-Skew AD Sensitivity Analytics
// =============================================================================

/// Smile-model backend for calibrating the 3-pair triangle from 9 market pillars
/// `(ATM, 25D-RR, 25D-BF)` on legs `X`, `Y`, and cross `Z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FxTriangleSmileBackend {
    /// Direct Vanna–Volga Dupire surfaces ([`FxVannaVolgaDupireSurface`]).
    VannaVolga,
    /// Calibrated Hagan SABR FX delta-smile sections ([`SabrFxDeltaSmileSection`])
    /// with fixed CEV exponent `beta` and FX delta quotation convention.
    Sabr {
        beta_x: f64,
        beta_y: f64,
        beta_z: f64,
        delta_convention: SabrFxDeltaConvention,
    },
}

/// 9 market volatility quote pillars for the 3-currency FX triangle:
/// `[X (EURJPY), Y (USDJPY), Z (EURUSD)]`, each given by `(atm_vol, rr_25d, bf_25d)`.
#[derive(Clone, Copy, Debug)]
pub struct FxTriangleNinePillarQuotes<T: Real = f64> {
    pub leg_x: FxSmileQuote<T>,
    pub leg_y: FxSmileQuote<T>,
    pub cross_z: FxSmileQuote<T>,
}

/// Generic `<T: Real>` end-to-end calibration and backward 2D HV-ADI valuation from 9 market smile pillars.
///
/// Works seamlessly with `f64`, `Dual<N>`, `Dual2<N>`, and `TapeVar` (chaining through either
/// [`FxVannaVolgaDupireSurface`] or IFT-calibrated [`SabrFxDeltaSmileSection`]).
#[allow(clippy::too_many_arguments)]
pub fn try_calibrate_and_price_triangle_from_quotes<T: Real>(
    spot_x: T,
    spot_y: T,
    r0_dom: T,
    r1_base: T,
    r2_pivot: T,
    expiry: f64,
    quotes: &FxTriangleNinePillarQuotes<T>,
    backend: FxTriangleSmileBackend,
    payoff: &FxTrianglePayoff<T>,
    cal_cfg: &FxTriangleCalibrationConfig,
    adi_cfg: &FxTriangleAdiConfig,
) -> Result<(CalibratedFxTriangleLocalCorr<T>, FxTriangleAdiReport<T>), FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        if !expiry.is_finite() || expiry <= 0.0 {
            return Err(FxTriangleError::InvalidInput(
                "expiry must be finite and strictly positive",
            ));
        }
        let market =
            FxTriangleMarket::try_from_flat_rates(spot_x, spot_y, r0_dom, r1_base, r2_pivot)?;
        let spot_z = market.spot_z();
        let cal = match backend {
            FxTriangleSmileBackend::VannaVolga => {
                let lv_x = FxVannaVolgaDupireSurface::try_from_quotes(
                    spot_x,
                    r0_dom,
                    r1_base,
                    vec![(expiry, quotes.leg_x)],
                )
                .map_err(|_| FxTriangleError::LocalVolFailed("invalid leg X VV surface"))?;
                let lv_y = FxVannaVolgaDupireSurface::try_from_quotes(
                    spot_y,
                    r0_dom,
                    r2_pivot,
                    vec![(expiry, quotes.leg_y)],
                )
                .map_err(|_| FxTriangleError::LocalVolFailed("invalid leg Y VV surface"))?;
                let lv_z = FxVannaVolgaDupireSurface::try_from_quotes(
                    spot_z,
                    r2_pivot,
                    r1_base,
                    vec![(expiry, quotes.cross_z)],
                )
                .map_err(|_| FxTriangleError::LocalVolFailed("invalid cross Z VV surface"))?;
                try_calibrate_fx_triangle_local_corr(&market, expiry, &lv_x, &lv_y, &lv_z, cal_cfg)?
            }
            FxTriangleSmileBackend::Sabr {
                beta_x,
                beta_y,
                beta_z,
                delta_convention,
            } => {
                let to_q = |q: FxSmileQuote<T>| {
                    FxMarketSmileQuotes::three_point(q.atm_vol, q.rr_25d, q.bf_25d)
                };
                let t_real = T::from_f64(expiry);
                let sx = SabrFxDeltaSmileSection::try_calibrate(
                    spot_x,
                    r0_dom,
                    r1_base,
                    t_real,
                    T::from_f64(beta_x),
                    delta_convention,
                    &to_q(quotes.leg_x),
                )
                .map_err(|_| FxTriangleError::LocalVolFailed("leg X SABR calibration failed"))?
                .smile;
                let sy = SabrFxDeltaSmileSection::try_calibrate(
                    spot_y,
                    r0_dom,
                    r2_pivot,
                    t_real,
                    T::from_f64(beta_y),
                    delta_convention,
                    &to_q(quotes.leg_y),
                )
                .map_err(|_| FxTriangleError::LocalVolFailed("leg Y SABR calibration failed"))?
                .smile;
                let sz = SabrFxDeltaSmileSection::try_calibrate(
                    spot_z,
                    r2_pivot,
                    r1_base,
                    t_real,
                    T::from_f64(beta_z),
                    delta_convention,
                    &to_q(quotes.cross_z),
                )
                .map_err(|_| FxTriangleError::LocalVolFailed("cross Z SABR calibration failed"))?
                .smile;
                try_calibrate_fx_triangle_local_corr(&market, expiry, &sx, &sy, &sz, cal_cfg)?
            }
        };
        let adi_rep = try_price_fx_triangle_exotic_adi(&cal, payoff, adi_cfg)?;
        Ok((cal, adi_rep))
    })
}

/// Complete 9-pillar 3-pair cross-vega and local-correlation skew sensitivity report
/// computed in a single reverse-mode AAD pass ([`TapeVar`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxTriangleNinePillarRiskReport {
    pub price: f64,
    /// `[dV/dATM_X, dV/dRR25_X, dV/dBF25_X]`
    pub leg_x_quote_vegas: [f64; 3],
    /// `[dV/dATM_Y, dV/dRR25_Y, dV/dBF25_Y]`
    pub leg_y_quote_vegas: [f64; 3],
    /// `[dV/dATM_Z, dV/dRR25_Z, dV/dBF25_Z]`
    pub cross_z_quote_vegas: [f64; 3],
    /// Spot ATM triangle-implied correlation $(\sigma_X^2 + \sigma_Y^2 - \sigma_Z^2)/(2\sigma_X\sigma_Y)$.
    pub implied_atm_corr: f64,
    /// Exact correlation-level sensitivity holding $\sigma_X, \sigma_Y$ fixed:
    /// $\partial V / \partial \rho_{\mathrm{ATM}} = -(\sigma_X \sigma_Y / \sigma_Z)\,\partial V / \partial \sigma_{Z,\mathrm{ATM}}$.
    pub corr_level_sensitivity: f64,
    /// Cross-pair risk-reversal vega $\partial V / \partial \mathrm{RR}_{25, Z}$ (correlation-skew sensitivity).
    pub corr_skew_sensitivity_rr25: f64,
    /// Cross-pair butterfly vega $\partial V / \partial \mathrm{BF}_{25, Z}$ (correlation-curvature sensitivity).
    pub corr_convexity_sensitivity_bf25: f64,
    /// Exact sensitivities of midpoint ATM local correlation $\rho_{\mathrm{loc}}(T/2, 0)$ to all 9 pillars
    /// ordered `[ATM_X, RR_X, BF_X, ATM_Y, RR_Y, BF_Y, ATM_Z, RR_Z, BF_Z]`.
    pub local_corr_atm_sensitivities: [f64; 9],
    /// Exact sensitivities of midpoint local-correlation slope $\partial_z \rho_{\mathrm{loc}}(T/2, 0)$ to all 9 pillars.
    pub local_corr_skew_sensitivities: [f64; 9],
}

/// Compute all 9 triangle cross-vega quote sensitivities and local-correlation level/skew
/// sensitivities in an isolated reverse-mode [`TapeScope`] recording (zero tape leaks on error).
#[allow(clippy::too_many_arguments)]
pub fn try_compute_fx_triangle_nine_pillar_risk(
    spot_x: f64,
    spot_y: f64,
    r0_dom: f64,
    r1_base: f64,
    r2_pivot: f64,
    expiry: f64,
    quotes: &FxTriangleNinePillarQuotes<f64>,
    backend: FxTriangleSmileBackend,
    payoff: &FxTrianglePayoff<f64>,
    cal_cfg: &FxTriangleCalibrationConfig,
    adi_cfg: &FxTriangleAdiConfig,
) -> Result<FxTriangleNinePillarRiskReport, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        let _guard = TapeScope::guard();
        let vars = TapeScope::with_active(|t| {
            [
                t.input(quotes.leg_x.atm_vol),
                t.input(quotes.leg_x.rr_25d),
                t.input(quotes.leg_x.bf_25d),
                t.input(quotes.leg_y.atm_vol),
                t.input(quotes.leg_y.rr_25d),
                t.input(quotes.leg_y.bf_25d),
                t.input(quotes.cross_z.atm_vol),
                t.input(quotes.cross_z.rr_25d),
                t.input(quotes.cross_z.bf_25d),
            ]
        });
        let q_ad = FxTriangleNinePillarQuotes {
            leg_x: FxSmileQuote {
                atm_vol: vars[0],
                rr_25d: vars[1],
                bf_25d: vars[2],
            },
            leg_y: FxSmileQuote {
                atm_vol: vars[3],
                rr_25d: vars[4],
                bf_25d: vars[5],
            },
            cross_z: FxSmileQuote {
                atm_vol: vars[6],
                rr_25d: vars[7],
                bf_25d: vars[8],
            },
        };
        let pay_ad = payoff.map_real(TapeVar::from_f64);
        let (cal, adi_rep) = try_calibrate_and_price_triangle_from_quotes(
            TapeVar::from_f64(spot_x),
            TapeVar::from_f64(spot_y),
            TapeVar::from_f64(r0_dom),
            TapeVar::from_f64(r1_base),
            TapeVar::from_f64(r2_pivot),
            expiry,
            &q_ad,
            backend,
            &pay_ad,
            cal_cfg,
            adi_cfg,
        )?;

        let grad_price =
            TapeScope::try_gradient_from(adi_rep.price).ok_or(FxTriangleError::NonFiniteOutput)?;
        let leg_x_quote_vegas = [
            grad_price.gradient(vars[0]),
            grad_price.gradient(vars[1]),
            grad_price.gradient(vars[2]),
        ];
        let leg_y_quote_vegas = [
            grad_price.gradient(vars[3]),
            grad_price.gradient(vars[4]),
            grad_price.gradient(vars[5]),
        ];
        let cross_z_quote_vegas = [
            grad_price.gradient(vars[6]),
            grad_price.gradient(vars[7]),
            grad_price.gradient(vars[8]),
        ];

        // Local-correlation ATM & skew sensitivities at midpoint slice t = T/2.
        let t_mid = 0.5 * expiry;
        let dz_probe = (0.25 * quotes.cross_z.atm_vol * t_mid.sqrt()).max(1e-2);
        let rho_atm = cal.local_corr(t_mid, 0.0);
        let rho_skew =
            (cal.local_corr(t_mid, dz_probe) - cal.local_corr(t_mid, -dz_probe)) / (2.0 * dz_probe);

        let grad_rho_atm =
            TapeScope::try_gradient_from(rho_atm).ok_or(FxTriangleError::NonFiniteOutput)?;
        let grad_rho_skew =
            TapeScope::try_gradient_from(rho_skew).ok_or(FxTriangleError::NonFiniteOutput)?;
        let local_corr_atm_sensitivities = std::array::from_fn(|k| grad_rho_atm.gradient(vars[k]));
        let local_corr_skew_sensitivities =
            std::array::from_fn(|k| grad_rho_skew.gradient(vars[k]));

        let (sx, sy, sz) = (
            quotes.leg_x.atm_vol,
            quotes.leg_y.atm_vol,
            quotes.cross_z.atm_vol,
        );
        let implied_atm_corr = super::calibration::implied_corr(sx, sy, sz);
        let corr_level_sensitivity =
            -ql_math::scaled_math::mul_ratio(sx, sy, sz) * cross_z_quote_vegas[0];

        let report = FxTriangleNinePillarRiskReport {
            price: adi_rep.price.val(),
            leg_x_quote_vegas,
            leg_y_quote_vegas,
            cross_z_quote_vegas,
            implied_atm_corr,
            corr_level_sensitivity,
            corr_skew_sensitivity_rr25: cross_z_quote_vegas[1],
            corr_convexity_sensitivity_bf25: cross_z_quote_vegas[2],
            local_corr_atm_sensitivities,
            local_corr_skew_sensitivities,
        };
        if !report.price.is_finite()
            || !report.implied_atm_corr.is_finite()
            || !report.corr_level_sensitivity.is_finite()
            || report.leg_x_quote_vegas.iter().any(|v| !v.is_finite())
            || report.leg_y_quote_vegas.iter().any(|v| !v.is_finite())
            || report.cross_z_quote_vegas.iter().any(|v| !v.is_finite())
            || report
                .local_corr_atm_sensitivities
                .iter()
                .any(|v| !v.is_finite())
            || report
                .local_corr_skew_sensitivities
                .iter()
                .any(|v| !v.is_finite())
        {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        Ok(report)
    })
}
