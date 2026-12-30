//! Spot & forward-starting credit index CDS and synthetic CDO tranche pricers
//! (`SpotAttachmentForwardWindow` and `IncrementalLossReset`) plus the companion
//! deterministic Gillespie/CTMC and continuous jump-diffusion Monte Carlo verifier.

use super::{
    DiscountOps, LgdOps, MAX_MARKOV_MC_EVENTS_PER_PATH, MAX_MARKOV_MC_PATHS, MResult,
    MarkovDiscountCurve, MarkovLossSmileError, MarkovLossSmileModel, MarkovLossSolverConfig,
    ModelOps, SpatialDiscretization, StepOperator, SweepScratch, build_model_time_grid,
    build_spatial_discretization, build_time_grid, expect_state_vec, find_nearest_grid_knot,
    forward_macro_step, resolve_coupon_periods, resolve_period_grid_indices, step_payment_time,
    tranche_layer_loss,
};
use crate::ProtectionSide;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::sample_moments::{AntitheticStats, SampleError};

// ============================================================================
// 1. Spot & Forward-Starting Index CDS and CDO Tranche Pricers
// ============================================================================

/// Subordination convention for forward-starting CDO tranches ($T_s > 0$) and tranche swaptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardTrancheConvention {
    /// Attachment and detachment apply to cumulative pool loss $L_t$; cashflows cover $[T_s, T_m]$.
    SpotAttachmentForwardWindow,
    /// Subordination resets at $T_s$: tranche absorbs incremental loss $(L_t - L_{T_s}) \cap [A, D]$.
    IncrementalLossReset,
}

/// Spot ($T_s = 0$) or forward-starting ($T_s > 0$) credit index CDS specification.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovIndexCdsSpec<T = f64> {
    pub side: ProtectionSide,
    pub notional: T,
    pub start_time: f64,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub running_spread: T,
    pub settles_accrual: bool,
}

/// Valuation report returned by [`price_markov_index_cds`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkovIndexCdsReport<T = f64> {
    pub protection_leg_pv: T,
    pub scheduled_premium_pv: T,
    pub accrual_on_default_pv: T,
    pub risky_annuity: T,
    pub npv: T,
    pub fair_spread: T,
    pub expected_loss_at_maturity: T,
}

/// Spot ($T_s = 0$) or forward-starting ($T_s > 0$) synthetic CDO tranche specification.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovCdoTrancheSpec<T = f64> {
    pub side: ProtectionSide,
    /// Reference pool notional (tranche face is `notional * (detachment - attachment)`).
    pub notional: T,
    pub attachment: T,
    pub detachment: T,
    pub start_time: f64,
    pub forward_convention: ForwardTrancheConvention,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub running_spread: T,
    pub upfront_fraction: T,
    pub settles_accrual: bool,
}

/// Valuation report returned by [`price_markov_cdo_tranche`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkovCdoTrancheReport<T = f64> {
    pub protection_leg_pv: T,
    pub scheduled_premium_pv: T,
    pub accrual_on_default_pv: T,
    pub risky_annuity: T,
    pub upfront_pv: T,
    pub npv: T,
    pub fair_running_spread: T,
    pub fair_upfront_fraction: T,
    /// Expected tranche loss earned by maturity per unit reference pool notional.
    pub expected_tranche_loss_at_maturity: T,
}

// Use the smaller of cumulative and still-attainable loss. At a late
// forward start both cumulative values may already round to the same cap.
fn earned<T: Real>([before, left]: [T; 2], [after, right]: [T; 2]) -> T {
    if after.val() > left.val() {
        left - right
    } else {
        after - before
    }
}

fn remaining_losses<T: Real>(losses: &[T]) -> Vec<T> {
    let cap = losses[losses.len() - 1];
    losses.iter().map(|&x| cap - x).collect()
}

fn fee_pv<T: Real>(face: T, rate: T, units: T) -> T {
    if (face.val() * rate.val()).is_normal() {
        face * rate * units
    } else {
        T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [face, rate, units])])
    }
}

fn coupon_grid<T: Real>(
    model: &MarkovLossSmileModel<T>,
    spatial: &SpatialDiscretization<T>,
    periods: &[(f64, f64, f64)],
    cfg: &MarkovLossSolverConfig,
) -> MResult<(Vec<f64>, usize, Vec<usize>)> {
    let start = periods[0].0;
    let maturity = periods[periods.len() - 1].1;
    let mut knots = vec![start];
    knots.extend(periods.iter().map(|p| p.1));
    let grid = build_model_time_grid(model, spatial, maturity, &knots, cfg, false)?;
    let first = find_nearest_grid_knot(&grid, start, "start time missing from PDE grid")?;
    let payments =
        resolve_period_grid_indices(&grid, periods, "payment time missing from PDE grid")?;
    Ok((grid, first, payments))
}

/// Price a spot ($T_s = 0$) or forward-starting ($T_s > 0$) credit index CDS via the
/// 2D forward Fokker–Planck PDE solver.
pub fn price_markov_index_cds<T: Real>(
    model: &MarkovLossSmileModel<T>,
    spec: &MarkovIndexCdsSpec<T>,
    discount: &MarkovDiscountCurve<T>,
    cfg: &MarkovLossSolverConfig,
) -> MResult<MarkovIndexCdsReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate_inner()?;
        discount.validate_inner()?;
        cfg.validate_for_model(&model.spread_factor)?;
        if !spec.notional.all_lanes_finite()
            || spec.notional.val() <= 0.0
            || !spec.running_spread.all_lanes_finite()
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid index CDS notional or spread".into(),
            ));
        }
        let periods = resolve_coupon_periods(
            spec.start_time,
            &spec.payment_times,
            &spec.accrual_fractions,
        )?;
        let maturity = *spec.payment_times.last().unwrap();
        let n_pool = model.pool_size;
        let spatial = build_spatial_discretization(
            &model.spread_factor,
            n_pool,
            model.reference_horizon(maturity),
            cfg,
        )?;
        let (_, cum_losses) = model.downturn_lgd.loss_schedule_inner(n_pool);
        let m = spatial.x_grid.len();
        let inv_n = 1.0 / n_pool as f64;
        let def_frac: Vec<T> = (0..=n_pool)
            .map(|n| T::from_f64(n as f64 * inv_n))
            .collect();
        let surv_not: Vec<T> = (0..=n_pool)
            .map(|n| T::from_f64((n_pool - n) as f64 * inv_n))
            .collect();

        let (grid, start_idx, cpn_indices) = coupon_grid(model, &spatial, &periods, cfg)?;

        let mut p = spatial.init_state_vector(n_pool);
        let mut scratch = SweepScratch::new(p.len());
        let attainable = remaining_losses(&cum_losses);
        let expected = |p: &[T]| {
            let [l, r, d, s] = expect_state_vec(
                p,
                [&cum_losses, &attainable, &def_frac, &surv_not],
                0,
                n_pool,
                m,
            );
            ([l, r], [d, s])
        };
        let (mut prev_loss, mut prev_def) = expected(&p);
        let (mut u_prot, mut u_sched, mut u_aod, mut cpn_ptr) =
            (T::zero(), T::zero(), T::zero(), 0usize);

        for (step_idx, w) in grid.windows(2).enumerate() {
            let (t_l, t_r) = (w[0], w[1]);
            let grid_idx = step_idx + 1;
            let sl_idx = model.slice_index_for_step(t_r);
            forward_macro_step(
                &spatial,
                &model.slices[sl_idx].rates_by_default_count,
                n_pool,
                0,
                n_pool,
                (t_l, t_r),
                cfg.integrator,
                &mut p,
                &mut scratch,
            )?;
            let (cur_loss, cur_def) = expected(&p);
            if grid_idx > start_idx {
                let t_pay = step_payment_time(t_l, t_r, cfg.protection_timing);
                let df_pay = discount.discount_factor_inner(t_pay);
                u_prot += df_pay * earned(prev_loss, cur_loss);
                if spec.settles_accrual && cpn_ptr < periods.len() {
                    let (ps, pe, alpha) = periods[cpn_ptr];
                    u_aod +=
                        df_pay * earned(prev_def, cur_def) * (alpha * (t_pay - ps) / (pe - ps));
                }
            }
            while cpn_ptr < periods.len() && cpn_indices[cpn_ptr] == grid_idx {
                let (_, pe, alpha) = periods[cpn_ptr];
                u_sched += discount.discount_factor_inner(pe) * cur_def[1] * alpha;
                cpn_ptr += 1;
            }
            prev_loss = cur_loss;
            prev_def = cur_def;
        }

        let u_ann = u_sched + u_aod;
        if !u_ann.all_lanes_finite() || u_ann.val() <= 0.0 {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "index CDS risky annuity <= 0".into(),
            ));
        }
        let prot_pv = spec.notional * u_prot;
        let sched_pv = fee_pv(spec.notional, spec.running_spread, u_sched);
        let aod_pv = fee_pv(spec.notional, spec.running_spread, u_aod);
        let ann_pv = spec.notional * u_ann;
        let net = prot_pv - (sched_pv + aod_pv);
        let npv = if spec.side == ProtectionSide::Buyer {
            net
        } else {
            -net
        };
        let fair_spread = u_prot / u_ann;
        if ![
            prot_pv,
            sched_pv,
            aod_pv,
            ann_pv,
            npv,
            fair_spread,
            prev_loss[0],
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "non-finite index CDS valuation".into(),
            ));
        }
        Ok(MarkovIndexCdsReport {
            protection_leg_pv: prot_pv,
            scheduled_premium_pv: sched_pv,
            accrual_on_default_pv: aod_pv,
            risky_annuity: ann_pv,
            npv,
            fair_spread,
            expected_loss_at_maturity: prev_loss[0],
        })
    })
}

/// Price a spot ($T_s = 0$) or forward-starting ($T_s > 0$: `SpotAttachmentForwardWindow` or
/// `IncrementalLossReset`) synthetic CDO tranche on $[A, D]$.
pub fn price_markov_cdo_tranche<T: Real>(
    model: &MarkovLossSmileModel<T>,
    spec: &MarkovCdoTrancheSpec<T>,
    discount: &MarkovDiscountCurve<T>,
    cfg: &MarkovLossSolverConfig,
) -> MResult<MarkovCdoTrancheReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate_inner()?;
        discount.validate_inner()?;
        cfg.validate_for_model(&model.spread_factor)?;
        if ![
            spec.notional,
            spec.attachment,
            spec.detachment,
            spec.running_spread,
            spec.upfront_fraction,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            || spec.notional.val() <= 0.0
            || spec.attachment.val() < 0.0
            || spec.detachment.val() <= spec.attachment.val()
            || spec.detachment.val() > 1.0
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid CDO tranche inputs".into(),
            ));
        }
        let periods = resolve_coupon_periods(
            spec.start_time,
            &spec.payment_times,
            &spec.accrual_fractions,
        )?;
        let maturity = *spec.payment_times.last().unwrap();
        let n_pool = model.pool_size;
        let spatial = build_spatial_discretization(
            &model.spread_factor,
            n_pool,
            model.reference_horizon(maturity),
            cfg,
        )?;
        let (_, cum_losses) = model.downturn_lgd.loss_schedule_inner(n_pool);
        let m = spatial.x_grid.len();
        let width = spec.detachment - spec.attachment;

        let (grid, start_idx, cpn_indices) = coupon_grid(model, &spatial, &periods, cfg)?;

        let (u_prot, u_sched, u_aod, etl_earned) = if start_idx == 0
            || spec.forward_convention == ForwardTrancheConvention::SpotAttachmentForwardWindow
        {
            let tr_loss: Vec<T> = cum_losses
                .iter()
                .map(|&l| tranche_layer_loss(l, spec.attachment, spec.detachment))
                .collect();
            let tr_out: Vec<T> = tr_loss.iter().map(|&tl| width - tl).collect();
            let mut p = spatial.init_state_vector(n_pool);
            let mut scratch = SweepScratch::new(p.len());
            let attainable = remaining_losses(&tr_loss);
            let expected = |p: &[T]| expect_state_vec(p, [&tr_loss, &attainable], 0, n_pool, m);
            let mut prev_tl = expected(&p);
            let mut tl_start = prev_tl;
            let (mut up, mut us, mut ua, mut cpn_ptr) = (T::zero(), T::zero(), T::zero(), 0usize);

            for (step_idx, w) in grid.windows(2).enumerate() {
                let (t_l, t_r) = (w[0], w[1]);
                let grid_idx = step_idx + 1;
                let sl_idx = model.slice_index_for_step(t_r);
                forward_macro_step(
                    &spatial,
                    &model.slices[sl_idx].rates_by_default_count,
                    n_pool,
                    0,
                    n_pool,
                    (t_l, t_r),
                    cfg.integrator,
                    &mut p,
                    &mut scratch,
                )?;
                let cur_tl = expected(&p);
                if grid_idx == start_idx {
                    tl_start = cur_tl;
                }
                if grid_idx > start_idx {
                    let t_pay = step_payment_time(t_l, t_r, cfg.protection_timing);
                    let df_pay = discount.discount_factor_inner(t_pay);
                    let d_tl = earned(prev_tl, cur_tl);
                    up += df_pay * d_tl;
                    if spec.settles_accrual && cpn_ptr < periods.len() {
                        let (ps, pe, alpha) = periods[cpn_ptr];
                        ua += df_pay * d_tl * (alpha * (t_pay - ps) / (pe - ps));
                    }
                }
                while cpn_ptr < periods.len() && cpn_indices[cpn_ptr] == grid_idx {
                    let (_, pe, alpha) = periods[cpn_ptr];
                    us += discount.discount_factor_inner(pe)
                        * expect_state_vec(&p, [&tr_out], 0, n_pool, m)[0]
                        * alpha;
                    cpn_ptr += 1;
                }
                prev_tl = cur_tl;
            }
            (up, us, ua, earned(tl_start, prev_tl))
        } else {
            // IncrementalLossReset: advance to T_s, pre-factor forward steps on [T_s, T_m] once,
            // and propagate conditional rows n_0..=N for each starting default count n_0.
            let mut p_ts = spatial.init_state_vector(n_pool);
            let mut scratch = SweepScratch::new(p_ts.len());
            let ts_idx = start_idx;
            for k in 0..ts_idx {
                let (t_l, t_r) = (grid[k], grid[k + 1]);
                let sl_idx = model.slice_index_for_step(t_r);
                forward_macro_step(
                    &spatial,
                    &model.slices[sl_idx].rates_by_default_count,
                    n_pool,
                    0,
                    n_pool,
                    (t_l, t_r),
                    cfg.integrator,
                    &mut p_ts,
                    &mut scratch,
                )?;
            }
            let mut fwd_ops = Vec::with_capacity(grid.len() - 1 - ts_idx);
            for k in ts_idx..(grid.len() - 1) {
                let (t_l, t_r) = (grid[k], grid[k + 1]);
                let sl_idx = model.slice_index_for_step(t_r);
                fwd_ops.push(StepOperator::build(
                    &spatial,
                    &model.slices[sl_idx].rates_by_default_count,
                    sl_idx,
                    n_pool,
                    n_pool,
                    t_l,
                    t_r,
                    cfg.integrator,
                    false,
                    T::one(),
                    T::one(),
                )?);
            }

            let (mut up, mut us, mut ua, mut etl_tot) =
                (T::zero(), T::zero(), T::zero(), T::zero());
            let mut p_cond = vec![T::zero(); (n_pool + 1) * m];
            let mut tr_loss = vec![T::zero(); n_pool + 1];
            let mut tr_out = vec![T::zero(); n_pool + 1];
            let mut attainable = vec![T::zero(); n_pool + 1];

            for n0 in 0..=n_pool {
                let row_slice = &p_ts[n0 * m..(n0 + 1) * m];
                let row_mass = row_slice.iter().copied().fold(T::zero(), |a, b| a + b);
                if row_mass.val() == 0.0
                    && !row_mass.has_nonzero_derivative_lanes()
                    && row_slice.iter().all(|x| !x.has_nonzero_derivative_lanes())
                {
                    continue;
                }
                let max_inc = cum_losses[n_pool] - cum_losses[n0];
                if max_inc.val() <= spec.attachment.val()
                    && !max_inc.has_nonzero_derivative_lanes()
                    && !spec.attachment.has_nonzero_derivative_lanes()
                {
                    for &(_, pe, alpha) in &periods {
                        us += discount.discount_factor_inner(pe) * row_mass * width * alpha;
                    }
                    continue;
                }
                let l0 = cum_losses[n0];
                for n in n0..=n_pool {
                    let tl =
                        tranche_layer_loss(cum_losses[n] - l0, spec.attachment, spec.detachment);
                    tr_loss[n] = tl;
                    tr_out[n] = width - tl;
                }
                for x in &mut p_cond[n0 * m..] {
                    *x = T::zero();
                }
                p_cond[n0 * m..(n0 + 1) * m].copy_from_slice(row_slice);

                for n in n0..=n_pool {
                    attainable[n] = tr_loss[n_pool] - tr_loss[n];
                }
                let (mut prev_tl, mut cpn_ptr) = ([T::zero(), row_mass * tr_loss[n_pool]], 0usize);
                for (op_idx, op) in fwd_ops.iter().enumerate() {
                    let grid_idx = ts_idx + op_idx + 1;
                    op.apply_forward(
                        &spatial,
                        &model.slices[op.slice_idx].rates_by_default_count,
                        n_pool,
                        n0,
                        n_pool,
                        &mut p_cond,
                        &mut scratch,
                    );
                    let cur_tl = expect_state_vec(&p_cond, [&tr_loss, &attainable], n0, n_pool, m);
                    let t_pay = step_payment_time(op.t_l, op.t_r, cfg.protection_timing);
                    let df_pay = discount.discount_factor_inner(t_pay);
                    let d_tl = earned(prev_tl, cur_tl);
                    up += df_pay * d_tl;
                    if spec.settles_accrual && cpn_ptr < periods.len() {
                        let (ps, pe, alpha) = periods[cpn_ptr];
                        ua += df_pay * d_tl * (alpha * (t_pay - ps) / (pe - ps));
                    }
                    while cpn_ptr < periods.len() && cpn_indices[cpn_ptr] == grid_idx {
                        let (_, pe, alpha) = periods[cpn_ptr];
                        us += discount.discount_factor_inner(pe)
                            * expect_state_vec(&p_cond, [&tr_out], n0, n_pool, m)[0]
                            * alpha;
                        cpn_ptr += 1;
                    }
                    prev_tl = cur_tl;
                }
                etl_tot += prev_tl[0];
            }
            (up, us, ua, etl_tot)
        };

        let u_ann = u_sched + u_aod;
        let upfront_base = width * discount.discount_factor_inner(spec.start_time);
        if !u_ann.all_lanes_finite()
            || u_ann.val() <= 0.0
            || !upfront_base.all_lanes_finite()
            || upfront_base.val() <= 0.0
        {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "CDO tranche annuity or upfront base <= 0".into(),
            ));
        }
        let prot_pv = spec.notional * u_prot;
        let sched_pv = fee_pv(spec.notional, spec.running_spread, u_sched);
        let aod_pv = fee_pv(spec.notional, spec.running_spread, u_aod);
        let ann_pv = spec.notional * u_ann;
        let upfront_pv = fee_pv(spec.notional, spec.upfront_fraction, upfront_base);
        let net = prot_pv - (sched_pv + aod_pv) - upfront_pv;
        let npv = if spec.side == ProtectionSide::Buyer {
            net
        } else {
            -net
        };
        let fair_running_spread = (u_prot - spec.upfront_fraction * upfront_base) / u_ann;
        let fair_upfront_fraction = (u_prot - spec.running_spread * u_ann) / upfront_base;
        if ![
            prot_pv,
            sched_pv,
            aod_pv,
            ann_pv,
            upfront_pv,
            npv,
            fair_running_spread,
            fair_upfront_fraction,
            etl_earned,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "non-finite CDO tranche valuation".into(),
            ));
        }
        Ok(MarkovCdoTrancheReport {
            protection_leg_pv: prot_pv,
            scheduled_premium_pv: sched_pv,
            accrual_on_default_pv: aod_pv,
            risky_annuity: ann_pv,
            upfront_pv,
            npv,
            fair_running_spread,
            fair_upfront_fraction,
            expected_tranche_loss_at_maturity: etl_earned,
        })
    })
}

// ============================================================================
// 2. Companion Gillespie / CTMC & Continuous Jump-Diffusion Monte Carlo Verifier
// ============================================================================

/// Simulation mode for [`simulate_markov_loss_mc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkovMcMode {
    /// Exact continuous-time Gillespie simulation of the discrete-space CTMC $(N_t, J_t)$.
    /// With one moving node the event clock integrates its deterministic intensity link.
    ExactCtmcGillespie,
    /// Exact OU transitions with midpoint intensities and jumps decayed to the step end.
    /// The default-time approximation depends on the step size.
    ContinuousJumpDiffusion { time_steps_per_year: usize },
}

/// Configuration for the companion deterministic Monte Carlo verifier.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovMcConfig {
    pub mode: MarkovMcMode,
    pub num_paths: usize,
    pub seed: u64,
    pub horizon: f64,
    pub forward_start_time: Option<f64>,
    pub tranches: Vec<(f64, f64)>,
    pub solver_cfg: MarkovLossSolverConfig,
    pub max_events_per_path: usize,
}

impl Default for MarkovMcConfig {
    fn default() -> Self {
        Self {
            mode: MarkovMcMode::ExactCtmcGillespie,
            num_paths: 40_000,
            seed: 2026_1224,
            horizon: 5.0,
            forward_start_time: None,
            tranches: Vec::new(),
            solver_cfg: MarkovLossSolverConfig::default(),
            max_events_per_path: MAX_MARKOV_MC_EVENTS_PER_PATH,
        }
    }
}

/// Summary statistics and standard errors returned by [`simulate_markov_loss_mc`].
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovMcReport {
    pub num_paths: usize,
    pub mean_default_count: f64,
    pub se_default_count: f64,
    pub mean_cumulative_loss: f64,
    pub se_cumulative_loss: f64,
    pub mean_spread_factor: f64,
    pub se_spread_factor: f64,
    pub spot_tranche_etls: Vec<(f64, f64)>,
    pub forward_reset_tranche_etls: Vec<(f64, f64)>,
    pub forward_spot_window_tranche_etls: Vec<(f64, f64)>,
}

#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Self-contained deterministic SplitMix64 PRNG with bijective per-path stream decorrelation.
struct SplitMix64 {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMix64 {
    #[inline]
    fn for_path(seed: u64, path: u64) -> Self {
        let mixed = splitmix64_mix(
            seed ^ splitmix64_mix(path.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        );
        Self {
            state: mixed,
            spare_normal: None,
        }
    }

    #[inline]
    fn next_u01(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let bits = splitmix64_mix(self.state) >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let r = (-2.0 * self.next_u01().ln()).sqrt();
        let ang = std::f64::consts::TAU * self.next_u01();
        self.spare_normal = Some(r * ang.sin());
        r * ang.cos()
    }
}

fn sample_error(error: SampleError) -> MarkovLossSmileError {
    MarkovLossSmileError::NonFiniteResult(error.to_string())
}

/// Companion deterministic Monte Carlo verifier supporting exact continuous-time Gillespie
/// CTMC simulation and continuous-space OU jump-diffusion simulation.
pub fn simulate_markov_loss_mc(
    model: &MarkovLossSmileModel<f64>,
    cfg: &MarkovMcConfig,
) -> MResult<MarkovMcReport> {
    model.validate_inner()?;
    if cfg.num_paths == 0 {
        return Err(MarkovLossSmileError::InvalidInput(
            "num_paths must be >= 1".into(),
        ));
    }
    if cfg.num_paths > MAX_MARKOV_MC_PATHS {
        return Err(MarkovLossSmileError::GridCapExceeded(format!(
            "num_paths {} exceeds MAX_MARKOV_MC_PATHS {}",
            cfg.num_paths, MAX_MARKOV_MC_PATHS
        )));
    }
    if cfg.max_events_per_path > MAX_MARKOV_MC_EVENTS_PER_PATH {
        return Err(MarkovLossSmileError::GridCapExceeded(format!(
            "max_events_per_path {} exceeds MAX_MARKOV_MC_EVENTS_PER_PATH {}",
            cfg.max_events_per_path, MAX_MARKOV_MC_EVENTS_PER_PATH
        )));
    }
    if !cfg.horizon.is_finite()
        || cfg.horizon < 0.0
        || cfg.max_events_per_path == 0
        || cfg
            .forward_start_time
            .is_some_and(|ts| !ts.is_finite() || ts <= 0.0 || ts >= cfg.horizon)
        || cfg
            .tranches
            .iter()
            .any(|&(a, d)| !a.is_finite() || !d.is_finite() || a < 0.0 || d <= a || d > 1.0)
    {
        return Err(MarkovLossSmileError::InvalidInput(
            "invalid MC configuration".into(),
        ));
    }

    let (_, cum_losses) = model.downturn_lgd.loss_schedule_inner(model.pool_size);
    let n_pool = model.pool_size;
    let has_fwd = cfg.forward_start_time.is_some();
    let independent = || AntitheticStats::new(false);
    let mut count = independent();
    let mut loss = independent();
    let mut factor = independent();
    let stats = |n| {
        std::iter::repeat_with(independent)
            .take(n)
            .collect::<Vec<_>>()
    };
    let n = cfg.tranches.len();
    let n_fwd = if has_fwd { n } else { 0 };
    let mut spot = stats(n);
    let mut reset = stats(n_fwd);
    let mut window = stats(n_fwd);
    let mut record = |n: usize, x: f64, n_ts: usize| -> Result<(), SampleError> {
        let lf = cum_losses[n];
        let l_ts = cum_losses[n_ts];
        count.push(n as f64)?;
        loss.push(lf)?;
        factor.push(x)?;
        for (i, &(a, d)) in cfg.tranches.iter().enumerate() {
            let tl = tranche_layer_loss(lf, a, d);
            spot[i].push(tl)?;
            if has_fwd {
                reset[i].push(tranche_layer_loss(lf - l_ts, a, d))?;
                window[i].push(tl - tranche_layer_loss(l_ts, a, d))?;
            }
        }
        Ok(())
    };

    let frequency = match cfg.mode {
        // Zero retains just the mandatory knots for exact event simulation.
        MarkovMcMode::ExactCtmcGillespie => 0,
        MarkovMcMode::ContinuousJumpDiffusion {
            time_steps_per_year: 0,
        } => {
            return Err(MarkovLossSmileError::InvalidInput(
                "time_steps_per_year must be >= 1".into(),
            ));
        }
        MarkovMcMode::ContinuousJumpDiffusion {
            time_steps_per_year,
        } => time_steps_per_year,
    };
    let mut knots: Vec<_> = model.slices.iter().map(|s| s.maturity).collect();
    knots.extend(cfg.forward_start_time);
    let grid = build_time_grid(0., cfg.horizon, &knots, frequency, None, &[])?;
    let ts_idx = cfg
        .forward_start_time
        .map(|ts| find_nearest_grid_knot(&grid, ts, "MC forward_start_time knot missing"))
        .transpose()?;

    match cfg.mode {
        MarkovMcMode::ExactCtmcGillespie => {
            cfg.solver_cfg.validate_for_model(&model.spread_factor)?;
            let spatial = build_spatial_discretization(
                &model.spread_factor,
                n_pool,
                model.reference_horizon(cfg.horizon),
                &cfg.solver_cfg,
            )?;
            let intervals = grid
                .windows(2)
                .map(|w| {
                    let rates =
                        &model.slices[model.slice_index_for_step(w[1])].rates_by_default_count;
                    Ok((w[1] - w[0], rates, spatial.first_link(w[0], w[1])?))
                })
                .collect::<MResult<Vec<_>>>()?;
            let terminal_x = spatial.nodes_at(cfg.horizon)?;
            let (j0, w0, j1, _) = spatial.init_weights;
            for path in 0..cfg.num_paths as u64 {
                let mut rng = SplitMix64::for_path(cfg.seed, path);
                let mut n = 0usize;
                let mut j = if rng.next_u01() < w0 || w0 == 1. {
                    j0
                } else {
                    j1
                };
                let (mut events, mut n_ts) = (0usize, 0usize);

                for (step_idx, &(mut remaining, rates, psi0)) in intervals.iter().enumerate() {
                    while remaining > 0. {
                        let (dr, ur) = (spatial.d_rate[j], spatial.u_rate[j]);
                        let lam = if n < n_pool {
                            let psi = if j == 0 { psi0 } else { spatial.psi[j] };
                            (n_pool - n) as f64 * rates[n] * psi
                        } else {
                            0.0
                        };
                        let r_tot = dr + ur + lam;
                        if !r_tot.is_finite() {
                            return Err(MarkovLossSmileError::NonFiniteResult(
                                "CTMC event rate".into(),
                            ));
                        }
                        if r_tot <= 0.0 {
                            break;
                        }
                        let dt = -rng.next_u01().ln() / r_tot;
                        if dt >= remaining {
                            break;
                        }
                        remaining -= dt;
                        events += 1;
                        if events > cfg.max_events_per_path {
                            return Err(MarkovLossSmileError::PathEventCapExceeded(
                                cfg.max_events_per_path,
                            ));
                        }
                        let pick = rng.next_u01() * r_tot;
                        // A rounded upper endpoint still selects a positive-rate event.
                        if pick < dr || (ur == 0. && lam == 0.) {
                            j -= 1;
                        } else if pick < dr + ur || lam == 0. {
                            j += 1;
                        } else {
                            n += 1;
                            let (k0, kw0, k1, _) = spatial.jump_rows[j];
                            j = if rng.next_u01() < kw0 || kw0 == 1. {
                                k0
                            } else {
                                k1
                            };
                        }
                    }
                    if ts_idx == Some(step_idx + 1) {
                        n_ts = n;
                    }
                }
                record(n, terminal_x[j], n_ts).map_err(sample_error)?;
            }
        }
        MarkovMcMode::ContinuousJumpDiffusion { .. } => {
            let sf = &model.spread_factor;
            let steps = grid
                .windows(2)
                .map(|w| {
                    let dt = w[1] - w[0];
                    let rates =
                        &model.slices[model.slice_index_for_step(w[1])].rates_by_default_count;
                    let decay = (-sf.mean_reversion * dt).exp();
                    let std = super::ou_horizon_std(sf.mean_reversion, sf.volatility, dt);
                    (dt, rates, decay, std)
                })
                .collect::<Vec<_>>();

            for path in 0..cfg.num_paths as u64 {
                let mut rng = SplitMix64::for_path(cfg.seed, path);
                let (mut n, mut x, mut events, mut n_ts) =
                    (0usize, sf.initial_factor, 0usize, 0usize);
                for (step_idx, &(dt, rates, dec, std_ou)) in steps.iter().enumerate() {
                    let mean = if dec.is_normal() {
                        x * dec
                    } else {
                        super::weighted_exp(-sf.mean_reversion * dt, x)
                    };
                    let x_next_ou = mean + std_ou * rng.next_normal();
                    let (mut rem, mut x_eff, mut jump_dx) = (dt, x.midpoint(x_next_ou), 0.0_f64);
                    while rem > 0.0 && n < n_pool {
                        let lam = (n_pool - n) as f64 * rates[n] * sf.link.eval_inner(x_eff)?;
                        if !lam.is_finite() {
                            return Err(MarkovLossSmileError::NonFiniteResult(
                                "jump intensity".into(),
                            ));
                        }
                        if lam <= 0.0 {
                            break;
                        }
                        let wait = -rng.next_u01().ln() / lam;
                        if wait >= rem {
                            break;
                        }
                        rem -= wait;
                        events += 1;
                        if events > cfg.max_events_per_path {
                            return Err(MarkovLossSmileError::PathEventCapExceeded(
                                cfg.max_events_per_path,
                            ));
                        }
                        n += 1;
                        jump_dx += super::weighted_exp(-sf.mean_reversion * rem, sf.default_jump);
                        x_eff += sf.default_jump;
                    }
                    x = x_next_ou + jump_dx;
                    if ts_idx == Some(step_idx + 1) {
                        n_ts = n;
                    }
                }
                record(n, x, n_ts).map_err(sample_error)?;
            }
        }
    }

    let (mean_default_count, se_default_count) = count.finish().map_err(sample_error)?;
    let (mean_cumulative_loss, se_cumulative_loss) = loss.finish().map_err(sample_error)?;
    let (mean_spread_factor, se_spread_factor) = factor.finish().map_err(sample_error)?;
    let finish = |stats: Vec<AntitheticStats>| {
        stats
            .into_iter()
            .map(|s| s.finish().map_err(sample_error))
            .collect::<MResult<Vec<_>>>()
    };
    Ok(MarkovMcReport {
        num_paths: cfg.num_paths,
        mean_default_count,
        se_default_count,
        mean_cumulative_loss,
        se_cumulative_loss,
        mean_spread_factor,
        se_spread_factor,
        spot_tranche_etls: finish(spot)?,
        forward_reset_tranche_etls: finish(reset)?,
        forward_spot_window_tranche_etls: finish(window)?,
    })
}

// ============================================================================
// 3. 1D-IFT Black & Bachelier Implied Spread Volatilities
// ============================================================================

/// Option side for credit index options and CDO tranche swaptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkovOptionSide {
    /// Right to buy protection at strike spread $s_K$ (benefits from spread widening).
    Payer,
    /// Right to sell protection at strike spread $s_K$ (benefits from spread tightening).
    Receiver,
}

fn spread_iv<T: Real>(
    black: bool,
    side: MarkovOptionSide,
    f: T,
    k: T,
    annuity: T,
    expiry: f64,
    price: T,
) -> MResult<T> {
    TapeScope::rollback_on_err(|| {
        if !expiry.is_finite()
            || expiry <= 0.
            || annuity.val() <= 0.
            || ![f, k, annuity, price].iter().all(Real::all_lanes_finite)
            || (black && (f.val() <= 0. || k.val() <= 0.))
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid spread IV inputs, expiry or RPV01".into(),
            ));
        }
        let payer = side == MarkovOptionSide::Payer;
        let (asset, strike) = if payer { (f, k) } else { (k, f) };
        let gap = asset - strike;
        let intrinsic = gap.val().max(0.) * annuity.val();
        if price.val() <= intrinsic || (black && price.val() >= asset.val() * annuity.val()) {
            return Err(MarkovLossSmileError::ArbitrageViolation(
                "spread price outside the open implied volatility bounds".into(),
            ));
        }
        // Remove intrinsic in cash units before dividing by the risky annuity.
        let (time_value, call) = if gap.val() > 0. {
            ((-gap).mul_add(annuity, price), !payer)
        } else {
            (price, payer)
        };
        let premium = time_value / annuity;
        let t = T::from_f64(expiry);
        let vol = if black {
            ql_vol::implied_black_vol(f, k, t, premium, call)
        } else {
            ql_vol::implied_normal_vol(f, k, t, premium, call)
        }
        .map_err(|e| MarkovLossSmileError::ConvergenceFailure(e.to_string()))?;
        if !vol.all_lanes_finite() || vol.val() <= 0. {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "non-finite or non-positive spread IV".into(),
            ));
        }
        // The vega floor is in units of RPV01 * sqrt(t) (and F for Black).
        let width = vol.val() * expiry.sqrt();
        let d = if black {
            ql_math::scaled_math::log_ratio(f.val(), k.val()) / width + width * 0.5
        } else {
            (f.val() - k.val()) / width
        };
        if !d.is_finite() || d.norm_pdf() <= 1e-14 {
            return Err(MarkovLossSmileError::SingularCalibrationJacobian(
                "implied vol vega below numerical floor".into(),
            ));
        }
        Ok(vol)
    })
}

/// Invert a Black spread premium strictly between intrinsic and its upper bound.
pub fn invert_black_spread_implied_vol<T: Real>(
    side: MarkovOptionSide,
    forward_spread: T,
    strike_spread: T,
    forward_rpv01: T,
    expiry: f64,
    option_price: T,
) -> MResult<T> {
    spread_iv(
        true,
        side,
        forward_spread,
        strike_spread,
        forward_rpv01,
        expiry,
        option_price,
    )
}

/// Invert a Bachelier spread premium strictly above intrinsic.
pub fn invert_bachelier_spread_implied_vol<T: Real>(
    side: MarkovOptionSide,
    forward_spread: T,
    strike_spread: T,
    forward_rpv01: T,
    expiry: f64,
    option_price: T,
) -> MResult<T> {
    spread_iv(
        false,
        side,
        forward_spread,
        strike_spread,
        forward_rpv01,
        expiry,
        option_price,
    )
}
