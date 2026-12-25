//! 8-lane `F64x8` / `PhiloxRng` antithetic correlated path Monte Carlo simulator
//! for 3-currency FX triangle local-correlation exotics, plus 9-pillar 3-pair
//! cross-vega & correlation-skew AD risk analytics (Vanna-Volga & SABR).

use super::calibration::{
    CalibratedFxTriangleLocalCorr, FxTriangleCalibrationConfig,
    try_calibrate_fx_triangle_local_corr, validate_calibrated_surface,
};
use super::exotic_adi::{
    FxTriangleAdiConfig, FxTriangleAdiReport, FxTrianglePayoff, KnockOutDirection, RainbowKind,
    TriangleBarrierMonitoring, try_price_fx_triangle_exotic_adi,
};
use super::{
    FxTriangleError, FxTriangleMarket, MAX_TRIANGLE_MC_PATHS, MAX_TRIANGLE_MC_STEPS, linear_bracket,
};
use crate::FxSmileQuote;
use crate::fx_slv_tarf_adi::FxVannaVolgaDupireSurface;
use crate::sabr_fx_smile::{FxMarketSmileQuotes, SabrFxDeltaConvention, SabrFxDeltaSmileSection};
use core::simd::Select;
use core::simd::prelude::{SimdFloat, SimdPartialOrd};
use ql_ad::{F64x8, Real, SimdReal, TapeScope, TapeVar};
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

/// Fast 8-lane linear interpolation on a calibrated 1D time-slice table (`f64`).
#[inline(always)]
fn interp_1d_simd8(grid: &[f64], vals: &[f64], u: F64x8) -> F64x8 {
    let n = grid.len();
    let arr = u.to_array();
    let mut out = [0.0_f64; 8];
    let lo_g = grid[0];
    let hi_g = grid[n - 1];
    for lane in 0..8 {
        let x = arr[lane];
        if x <= lo_g {
            out[lane] = vals[0];
        } else if x >= hi_g {
            out[lane] = vals[n - 1];
        } else {
            let hi = grid.partition_point(|&nd| nd < x).clamp(1, n - 1);
            let lo = hi - 1;
            let w = (x - grid[lo]) / (grid[hi] - grid[lo]);
            out[lane] = vals[lo] * (1.0 - w) + vals[hi] * w;
        }
    }
    F64x8::from_array(out)
}

/// Evaluate terminal payoff in `F64x8` (domestic currency $C_0$, excluding barrier factor).
#[inline(always)]
fn eval_payoff_simd8(
    payoff: &FxTrianglePayoff<f64>,
    x_spot: F64x8,
    y_spot: F64x8,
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
            let b =
                F64x8::splat(weight_z) * (x_spot / y_spot) + F64x8::splat(weight_y / y0) * y_spot;
            let k = F64x8::splat(strike);
            let intr = if is_call {
                (b - k).simd_max(zero)
            } else {
                (k - b).simd_max(zero)
            };
            F64x8::splat(notional * quanto_fx_rate) * intr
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

    let expiry = cal.expiry;
    let y0 = cal.market.spot_y;

    // Immediate breach shortcut for continuous cross-pair knock-out.
    if let FxTrianglePayoff::CrossPairKnockOut {
        barrier_y,
        barrier_dir,
        monitoring: TriangleBarrierMonitoring::Continuous,
        ..
    } = payoff
    {
        let breached = match barrier_dir {
            KnockOutDirection::UpAndOut => y0 >= *barrier_y,
            KnockOutDirection::DownAndOut => y0 <= *barrier_y,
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

    // Build MC time grid aligned to any discrete barrier observation times.
    let base_steps = ((expiry * cfg.steps_per_year as f64).ceil() as usize).max(8);
    let discrete_times: &[f64] = match payoff {
        FxTrianglePayoff::CrossPairKnockOut {
            monitoring: TriangleBarrierMonitoring::Discrete { times },
            ..
        } => times.as_slice(),
        _ => &[],
    };
    let mut knots = Vec::with_capacity(base_steps + discrete_times.len() + 2);
    knots.push(0.0);
    for m in 1..base_steps {
        knots.push(expiry * (m as f64 / base_steps as f64));
    }
    for &td in discrete_times {
        knots.push(td);
    }
    knots.push(expiry);
    knots.sort_by(|a, b| a.total_cmp(b));
    let mut mc_times = Vec::with_capacity(knots.len());
    for t in knots {
        if mc_times
            .last()
            .is_none_or(|&prev| t - prev > 1e-12 * expiry)
        {
            mc_times.push(t);
        }
    }
    if let Some(last) = mc_times.last_mut() {
        *last = expiry;
    }
    let n_steps = mc_times.len() - 1;
    if n_steps == 0 || n_steps > MAX_TRIANGLE_MC_STEPS {
        return Err(FxTriangleError::InvalidInput(
            "MC time step count exceeds MAX_TRIANGLE_MC_STEPS",
        ));
    }

    // Precompute time-interpolated local-vol and local-correlation tables at each MC step midpoint.
    let mut step_sig_x = Vec::with_capacity(n_steps);
    let mut step_sig_y = Vec::with_capacity(n_steps);
    let mut step_rho = Vec::with_capacity(n_steps);
    let mut step_dt = Vec::with_capacity(n_steps);
    let mut step_sqrt_dt = Vec::with_capacity(n_steps);
    let mut step_is_obs = Vec::with_capacity(n_steps);
    let mut step_y_bar_lo = Vec::with_capacity(n_steps);
    let mut step_y_bar_hi = Vec::with_capacity(n_steps);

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

    for m in 0..n_steps {
        let (t0, t1) = (mc_times[m], mc_times[m + 1]);
        let tm = 0.5 * (t0 + t1);
        let dt = t1 - t0;
        let (it, wt) = linear_bracket(&cal.times, tm);
        let om = 1.0 - wt;
        step_sig_x.push(
            cal.sig_x_slices[it]
                .iter()
                .zip(cal.sig_x_slices[it + 1].iter())
                .map(|(&a, &b)| a * om + b * wt)
                .collect::<Vec<_>>(),
        );
        step_sig_y.push(
            cal.sig_y_slices[it]
                .iter()
                .zip(cal.sig_y_slices[it + 1].iter())
                .map(|(&a, &b)| a * om + b * wt)
                .collect::<Vec<_>>(),
        );
        step_rho.push(
            cal.rho_loc_slices[it]
                .iter()
                .zip(cal.rho_loc_slices[it + 1].iter())
                .map(|(&a, &b)| a * om + b * wt)
                .collect::<Vec<_>>(),
        );
        step_dt.push(dt);
        step_sqrt_dt.push(dt.sqrt());
        let is_obs = discrete_times
            .iter()
            .any(|&td| (t1 - td).abs() <= 1e-10 * expiry.max(1.0));
        step_is_obs.push(is_obs);
        if let Some((barrier_y, _, _)) = ko_info {
            step_y_bar_lo.push((barrier_y / cal.market.forward_y(t0)).ln());
            step_y_bar_hi.push((barrier_y / cal.market.forward_y(t1)).ln());
        } else {
            step_y_bar_lo.push(0.0);
            step_y_bar_hi.push(0.0);
        }
    }

    let fwd_x_t = cal.market.forward_x(expiry);
    let fwd_y_t = cal.market.forward_y(expiry);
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
    let neg_two = F64x8::splat(-2.0);
    let eps_var = F64x8::splat(1e-24);

    // Exact equal-weight accumulation across all `n_paths` (including odd final draw).
    let mut sum_paths = 0.0_f64;
    let mut full_pair_avgs = Vec::with_capacity(n_paths / 2);
    let mut unpaired_val: Option<f64> = None;

    for b in 0..n_batches {
        let mut xp = zero;
        let mut yp = zero;
        let mut surv_p = one;

        let mut xa = zero;
        let mut ya = zero;
        let mut surv_a = one;

        for m in 0..n_steps {
            let z1 = rng.normal_simd8(4 * b as u64, m as u32);
            let z2 = rng.normal_simd8(4 * b as u64 + 2, m as u32);
            let dt_v = F64x8::splat(step_dt[m]);
            let sq_dt = F64x8::splat(step_sqrt_dt[m]);
            let sx_tab = &step_sig_x[m];
            let sy_tab = &step_sig_y[m];
            let r_tab = &step_rho[m];

            // Primal 8-lane step.
            let sx_p = interp_1d_simd8(&cal.x_grid, sx_tab, xp);
            let sy_p = interp_1d_simd8(&cal.y_grid, sy_tab, yp);
            let rho_p = interp_1d_simd8(&cal.z_grid, r_tab, xp - yp);
            let rho_cp = <F64x8 as SimdReal>::sqrt((one - rho_p * rho_p).simd_max(zero));
            let yp_prev = yp;
            xp += -half * sx_p * sx_p * dt_v + sx_p * sq_dt * z1;
            yp += -half * sy_p * sy_p * dt_v + sy_p * sq_dt * (rho_p * z1 + rho_cp * z2);

            // Antithetic 8-lane step (-z1, -z2).
            let sx_a = interp_1d_simd8(&cal.x_grid, sx_tab, xa);
            let sy_a = interp_1d_simd8(&cal.y_grid, sy_tab, ya);
            let rho_a = interp_1d_simd8(&cal.z_grid, r_tab, xa - ya);
            let rho_ca = <F64x8 as SimdReal>::sqrt((one - rho_a * rho_a).simd_max(zero));
            let ya_prev = ya;
            xa += -half * sx_a * sx_a * dt_v - sx_a * sq_dt * z1;
            ya += -half * sy_a * sy_a * dt_v - sy_a * sq_dt * (rho_a * z1 + rho_ca * z2);

            // Barrier survival updates (continuous Brownian-bridge or discrete check).
            if let Some((_, dir, is_continuous)) = ko_info {
                let yb0 = F64x8::splat(step_y_bar_lo[m]);
                let yb1 = F64x8::splat(step_y_bar_hi[m]);
                if is_continuous {
                    let (d0_p, d1_p, d0_a, d1_a) = match dir {
                        KnockOutDirection::UpAndOut => {
                            (yb0 - yp_prev, yb1 - yp, yb0 - ya_prev, yb1 - ya)
                        }
                        KnockOutDirection::DownAndOut => {
                            (yp_prev - yb0, yp - yb1, ya_prev - yb0, ya - yb1)
                        }
                    };
                    let alive_p = d0_p.simd_gt(zero) & d1_p.simd_gt(zero);
                    let var_p = (sy_p * sy_p * dt_v).simd_max(eps_var);
                    let hit_p = <F64x8 as SimdReal>::exp((neg_two * d0_p * d1_p) / var_p);
                    surv_p *= alive_p.select((one - hit_p).simd_max(zero), zero);

                    let alive_a = d0_a.simd_gt(zero) & d1_a.simd_gt(zero);
                    let var_a = (sy_a * sy_a * dt_v).simd_max(eps_var);
                    let hit_a = <F64x8 as SimdReal>::exp((neg_two * d0_a * d1_a) / var_a);
                    surv_a *= alive_a.select((one - hit_a).simd_max(zero), zero);
                } else if step_is_obs[m] {
                    let alive_p = match dir {
                        KnockOutDirection::UpAndOut => yp.simd_lt(yb1),
                        KnockOutDirection::DownAndOut => yp.simd_gt(yb1),
                    };
                    let alive_a = match dir {
                        KnockOutDirection::UpAndOut => ya.simd_lt(yb1),
                        KnockOutDirection::DownAndOut => ya.simd_gt(yb1),
                    };
                    surv_p = alive_p.select(surv_p, zero);
                    surv_a = alive_a.select(surv_a, zero);
                }
            }
        }

        let x_spot_p = F64x8::splat(fwd_x_t) * <F64x8 as SimdReal>::exp(xp);
        let y_spot_p = F64x8::splat(fwd_y_t) * <F64x8 as SimdReal>::exp(yp);
        let pay_p =
            (F64x8::splat(scale) * surv_p * eval_payoff_simd8(payoff, x_spot_p, y_spot_p, y0))
                .to_array();

        let x_spot_a = F64x8::splat(fwd_x_t) * <F64x8 as SimdReal>::exp(xa);
        let y_spot_a = F64x8::splat(fwd_y_t) * <F64x8 as SimdReal>::exp(ya);
        let pay_a =
            (F64x8::splat(scale) * surv_a * eval_payoff_simd8(payoff, x_spot_a, y_spot_a, y0))
                .to_array();

        for lane in 0..8 {
            let pair_idx = 8 * b + lane;
            if pair_idx >= n_pairs {
                break;
            }
            if 2 * pair_idx + 1 < n_paths {
                let p1 = pay_p[lane];
                let p2 = pay_a[lane];
                sum_paths += p1 + p2;
                full_pair_avgs.push(0.5 * (p1 + p2));
            } else {
                let p1 = pay_p[lane];
                sum_paths += p1;
                unpaired_val = Some(p1);
            }
        }
    }

    let mean = sum_paths / n_paths as f64;
    let std_error = if n_pairs <= 1 {
        0.0
    } else {
        let mut ss = 0.0_f64;
        for &avg in &full_pair_avgs {
            let d = avg - mean;
            ss += 4.0 * d * d;
        }
        if let Some(last) = unpaired_val {
            let d = last - mean;
            ss += d * d;
        }
        let n_f = n_paths as f64;
        let bessel = n_pairs as f64 / (n_pairs - 1) as f64;
        ((ss * bessel) / (n_f * n_f)).max(0.0).sqrt()
    };

    if !mean.is_finite() || !std_error.is_finite() {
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

/// Lift an `f64` payoff into a constant `TapeVar` payoff for reverse-mode AAD quote risk.
fn lift_payoff_to_tape(payoff: &FxTrianglePayoff<f64>) -> FxTrianglePayoff<TapeVar> {
    let c = TapeVar::from_f64;
    match payoff {
        FxTrianglePayoff::LegXVanilla { strike, is_call } => FxTrianglePayoff::LegXVanilla {
            strike: c(*strike),
            is_call: *is_call,
        },
        FxTrianglePayoff::LegYVanilla { strike, is_call } => FxTrianglePayoff::LegYVanilla {
            strike: c(*strike),
            is_call: *is_call,
        },
        FxTrianglePayoff::CrossPairVanilla {
            strike_z,
            is_call,
            settle_in_pivot_c2,
        } => FxTrianglePayoff::CrossPairVanilla {
            strike_z: c(*strike_z),
            is_call: *is_call,
            settle_in_pivot_c2: *settle_in_pivot_c2,
        },
        FxTrianglePayoff::MargrabeExchange { weight_x, weight_y } => {
            FxTrianglePayoff::MargrabeExchange {
                weight_x: c(*weight_x),
                weight_y: c(*weight_y),
            }
        }
        FxTrianglePayoff::DualCurrencyRainbow {
            kind,
            is_call,
            scale_x,
            scale_y,
            strike,
            notional,
        } => FxTrianglePayoff::DualCurrencyRainbow {
            kind: *kind,
            is_call: *is_call,
            scale_x: c(*scale_x),
            scale_y: c(*scale_y),
            strike: c(*strike),
            notional: c(*notional),
        },
        FxTrianglePayoff::CompositeFxBasket {
            weight_x,
            weight_y,
            strike,
            is_call,
            notional,
        } => FxTrianglePayoff::CompositeFxBasket {
            weight_x: c(*weight_x),
            weight_y: c(*weight_y),
            strike: c(*strike),
            is_call: *is_call,
            notional: c(*notional),
        },
        FxTrianglePayoff::QuantoCrossBasket {
            weight_z,
            weight_y,
            strike,
            is_call,
            quanto_fx_rate,
            notional,
        } => FxTrianglePayoff::QuantoCrossBasket {
            weight_z: c(*weight_z),
            weight_y: c(*weight_y),
            strike: c(*strike),
            is_call: *is_call,
            quanto_fx_rate: c(*quanto_fx_rate),
            notional: c(*notional),
        },
        FxTrianglePayoff::CrossPairKnockOut {
            strike_z,
            is_call,
            barrier_y,
            barrier_dir,
            monitoring,
            settle_in_pivot_c2,
            notional,
        } => FxTrianglePayoff::CrossPairKnockOut {
            strike_z: c(*strike_z),
            is_call: *is_call,
            barrier_y: c(*barrier_y),
            barrier_dir: *barrier_dir,
            monitoring: monitoring.clone(),
            settle_in_pivot_c2: *settle_in_pivot_c2,
            notional: c(*notional),
        },
        FxTrianglePayoff::DualCurrencyCorridorDigital {
            lower_x,
            upper_x,
            lower_y,
            upper_y,
            notional,
        } => FxTrianglePayoff::DualCurrencyCorridorDigital {
            lower_x: c(*lower_x),
            upper_x: c(*upper_x),
            lower_y: c(*lower_y),
            upper_y: c(*upper_y),
            notional: c(*notional),
        },
    }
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
        let pay_ad = lift_payoff_to_tape(payoff);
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
        let implied_atm_corr = (sx * sx + sy * sy - sz * sz) / (2.0 * sx * sy);
        let corr_level_sensitivity = -(sx * sy / sz) * cross_z_quote_vegas[0];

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
