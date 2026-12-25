//! Spot & forward-starting credit index CDS and synthetic CDO tranche pricers
//! (`SpotAttachmentForwardWindow` and `IncrementalLossReset`) plus the companion
//! deterministic Gillespie/CTMC and continuous jump-diffusion Monte Carlo verifier.

use super::{
    DiscountOps, LgdOps, MAX_MARKOV_MC_EVENTS_PER_PATH, MAX_MARKOV_MC_PATHS, MResult,
    MarkovDiscountCurve, MarkovLossSmileError, MarkovLossSmileModel, MarkovLossSolverConfig,
    ModelOps, StepOperator, SweepScratch, build_model_time_grid, build_spatial_discretization,
    build_time_grid, expect_state_vec, find_nearest_grid_knot, forward_macro_step,
    resolve_coupon_periods, step_payment_time, tranche_layer_loss,
};
use crate::ProtectionSide;
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_math::brent_solve;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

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

        let mut extra = vec![spec.start_time];
        extra.extend_from_slice(&spec.payment_times);
        let grid = build_model_time_grid(model, &spatial, maturity, &extra, cfg, false)?;
        let start_idx = find_nearest_grid_knot(
            &grid,
            spec.start_time,
            "index CDS start_time missing from PDE grid",
        )?;
        let mut cpn_indices = Vec::with_capacity(periods.len());
        for &(_, pe, _) in &periods {
            cpn_indices.push(find_nearest_grid_knot(
                &grid,
                pe,
                "index CDS payment knot missing from PDE grid",
            )?);
        }

        let mut p = spatial.init_state_vector(n_pool);
        let mut scratch = SweepScratch::new(p.len());
        let mut prev_loss = expect_state_vec(&p, &cum_losses, 0, n_pool, m);
        let mut prev_def = expect_state_vec(&p, &def_frac, 0, n_pool, m);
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
                t_r - t_l,
                cfg.integrator,
                &mut p,
                &mut scratch,
            )?;
            let cur_loss = expect_state_vec(&p, &cum_losses, 0, n_pool, m);
            let cur_def = expect_state_vec(&p, &def_frac, 0, n_pool, m);
            if grid_idx > start_idx {
                let t_pay = step_payment_time(t_l, t_r, cfg.protection_timing);
                let df_pay = discount.discount_factor_inner(t_pay);
                u_prot += df_pay * (cur_loss - prev_loss);
                if spec.settles_accrual && cpn_ptr < periods.len() {
                    let (ps, pe, alpha) = periods[cpn_ptr];
                    u_aod += df_pay * (cur_def - prev_def) * (alpha * (t_pay - ps) / (pe - ps));
                }
            }
            while cpn_ptr < periods.len() && cpn_indices[cpn_ptr] == grid_idx {
                let (_, pe, alpha) = periods[cpn_ptr];
                u_sched += discount.discount_factor_inner(pe)
                    * expect_state_vec(&p, &surv_not, 0, n_pool, m)
                    * alpha;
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
        let sched_pv = spec.notional * spec.running_spread * u_sched;
        let aod_pv = spec.notional * spec.running_spread * u_aod;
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
            prev_loss,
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
            expected_loss_at_maturity: prev_loss,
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

        let mut extra = vec![spec.start_time];
        extra.extend_from_slice(&spec.payment_times);
        let grid = build_model_time_grid(model, &spatial, maturity, &extra, cfg, false)?;
        let start_idx = find_nearest_grid_knot(
            &grid,
            spec.start_time,
            "CDO tranche start_time missing from PDE grid",
        )?;
        let mut cpn_indices = Vec::with_capacity(periods.len());
        for &(_, pe, _) in &periods {
            cpn_indices.push(find_nearest_grid_knot(
                &grid,
                pe,
                "CDO tranche payment knot missing from PDE grid",
            )?);
        }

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
            let mut prev_tl = expect_state_vec(&p, &tr_loss, 0, n_pool, m);
            let mut tl_start = if start_idx == 0 { prev_tl } else { T::zero() };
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
                    t_r - t_l,
                    cfg.integrator,
                    &mut p,
                    &mut scratch,
                )?;
                let cur_tl = expect_state_vec(&p, &tr_loss, 0, n_pool, m);
                if grid_idx == start_idx {
                    tl_start = cur_tl;
                }
                if grid_idx > start_idx {
                    let t_pay = step_payment_time(t_l, t_r, cfg.protection_timing);
                    let df_pay = discount.discount_factor_inner(t_pay);
                    let d_tl = cur_tl - prev_tl;
                    up += df_pay * d_tl;
                    if spec.settles_accrual && cpn_ptr < periods.len() {
                        let (ps, pe, alpha) = periods[cpn_ptr];
                        ua += df_pay * d_tl * (alpha * (t_pay - ps) / (pe - ps));
                    }
                }
                while cpn_ptr < periods.len() && cpn_indices[cpn_ptr] == grid_idx {
                    let (_, pe, alpha) = periods[cpn_ptr];
                    us += discount.discount_factor_inner(pe)
                        * expect_state_vec(&p, &tr_out, 0, n_pool, m)
                        * alpha;
                    cpn_ptr += 1;
                }
                prev_tl = cur_tl;
            }
            (up, us, ua, prev_tl - tl_start)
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
                    t_r - t_l,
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

                let (mut prev_tl, mut cpn_ptr) = (T::zero(), 0usize);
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
                    let cur_tl = expect_state_vec(&p_cond, &tr_loss, n0, n_pool, m);
                    let t_pay = step_payment_time(op.t_l, op.t_r, cfg.protection_timing);
                    let df_pay = discount.discount_factor_inner(t_pay);
                    let d_tl = cur_tl - prev_tl;
                    up += df_pay * d_tl;
                    if spec.settles_accrual && cpn_ptr < periods.len() {
                        let (ps, pe, alpha) = periods[cpn_ptr];
                        ua += df_pay * d_tl * (alpha * (t_pay - ps) / (pe - ps));
                    }
                    while cpn_ptr < periods.len() && cpn_indices[cpn_ptr] == grid_idx {
                        let (_, pe, alpha) = periods[cpn_ptr];
                        us += discount.discount_factor_inner(pe)
                            * expect_state_vec(&p_cond, &tr_out, n0, n_pool, m)
                            * alpha;
                        cpn_ptr += 1;
                    }
                    prev_tl = cur_tl;
                }
                etl_tot += prev_tl;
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
        let sched_pv = spec.notional * spec.running_spread * u_sched;
        let aod_pv = spec.notional * spec.running_spread * u_aod;
        let ann_pv = spec.notional * u_ann;
        let upfront_pv = spec.notional * spec.upfront_fraction * upfront_base;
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
    ExactCtmcGillespie,
    /// Continuous-space exact OU stepping + Poisson default thinning + upward jump $\Delta X = \gamma_J$.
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

#[inline]
fn mean_and_se(sum: f64, sum2: f64, n: usize) -> (f64, f64) {
    let nf = n as f64;
    let mean = sum / nf;
    let var = if n > 1 {
        ((sum2 - nf * mean * mean) / (nf - 1.0)).max(0.0)
    } else {
        0.0
    };
    (mean, (var / nf).sqrt())
}

struct McAccum {
    sum_n: f64,
    sum2_n: f64,
    sum_l: f64,
    sum2_l: f64,
    sum_x: f64,
    sum2_x: f64,
    spot_s: Vec<f64>,
    spot_s2: Vec<f64>,
    rst_s: Vec<f64>,
    rst_s2: Vec<f64>,
    win_s: Vec<f64>,
    win_s2: Vec<f64>,
}

impl McAccum {
    fn new(n_tr: usize) -> Self {
        Self {
            sum_n: 0.0,
            sum2_n: 0.0,
            sum_l: 0.0,
            sum2_l: 0.0,
            sum_x: 0.0,
            sum2_x: 0.0,
            spot_s: vec![0.0; n_tr],
            spot_s2: vec![0.0; n_tr],
            rst_s: vec![0.0; n_tr],
            rst_s2: vec![0.0; n_tr],
            win_s: vec![0.0; n_tr],
            win_s2: vec![0.0; n_tr],
        }
    }

    fn record(
        &mut self,
        n: usize,
        lf: f64,
        xf: f64,
        l_ts: f64,
        has_fwd: bool,
        tranches: &[(f64, f64)],
    ) {
        let nf = n as f64;
        self.sum_n += nf;
        self.sum2_n += nf * nf;
        self.sum_l += lf;
        self.sum2_l += lf * lf;
        self.sum_x += xf;
        self.sum2_x += xf * xf;
        for (i, &(a, d)) in tranches.iter().enumerate() {
            let tl = tranche_layer_loss(lf, a, d);
            self.spot_s[i] += tl;
            self.spot_s2[i] += tl * tl;
            if has_fwd {
                let tr_rst = tranche_layer_loss(lf - l_ts, a, d);
                let tr_win = tl - tranche_layer_loss(l_ts, a, d);
                self.rst_s[i] += tr_rst;
                self.rst_s2[i] += tr_rst * tr_rst;
                self.win_s[i] += tr_win;
                self.win_s2[i] += tr_win * tr_win;
            }
        }
    }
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
    let mut acc = McAccum::new(cfg.tranches.len());

    match cfg.mode {
        MarkovMcMode::ExactCtmcGillespie => {
            cfg.solver_cfg.validate_for_model(&model.spread_factor)?;
            let spatial = build_spatial_discretization(
                &model.spread_factor,
                n_pool,
                model.reference_horizon(cfg.horizon),
                &cfg.solver_cfg,
            )?;
            let mut segs = vec![0.0_f64, cfg.horizon];
            for sl in &model.slices {
                if sl.maturity > 1e-13 && sl.maturity < cfg.horizon - 1e-13 {
                    segs.push(sl.maturity);
                }
            }
            if let Some(ts) = cfg.forward_start_time {
                segs.push(ts);
            }
            segs.sort_by(f64::total_cmp);
            segs.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            let ts_idx = cfg
                .forward_start_time
                .map(|ts| find_nearest_grid_knot(&segs, ts, "MC forward_start_time knot missing"))
                .transpose()?;

            let (j0, w0, j1, _) = spatial.init_weights;
            for path in 0..cfg.num_paths as u64 {
                let mut rng = SplitMix64::for_path(cfg.seed, path);
                let mut n = 0usize;
                let mut j = if rng.next_u01() < w0 { j0 } else { j1 };
                let (mut events, mut n_ts) = (0usize, 0usize);

                for (step_idx, w) in segs.windows(2).enumerate() {
                    let (mut t, t_end) = (w[0], w[1]);
                    let rates =
                        &model.slices[model.slice_index_for_step(t_end)].rates_by_default_count;
                    while t < t_end {
                        let (dr, ur) = (spatial.d_rate[j], spatial.u_rate[j]);
                        let lam = if n < n_pool {
                            (n_pool - n) as f64 * rates[n] * spatial.psi[j]
                        } else {
                            0.0
                        };
                        let r_tot = dr + ur + lam;
                        if r_tot <= 0.0 {
                            break;
                        }
                        let dt = -rng.next_u01().ln() / r_tot;
                        if t + dt >= t_end {
                            break;
                        }
                        t += dt;
                        events += 1;
                        if events > cfg.max_events_per_path {
                            return Err(MarkovLossSmileError::PathEventCapExceeded(
                                cfg.max_events_per_path,
                            ));
                        }
                        let pick = rng.next_u01() * r_tot;
                        if pick < dr {
                            j -= 1;
                        } else if pick < dr + ur {
                            j += 1;
                        } else {
                            n += 1;
                            let (k0, kw0, k1, _) = spatial.jump_rows[j];
                            j = if rng.next_u01() < kw0 { k0 } else { k1 };
                        }
                    }
                    if ts_idx == Some(step_idx + 1) {
                        n_ts = n;
                    }
                }
                acc.record(
                    n,
                    cum_losses[n],
                    spatial.x_grid[j],
                    cum_losses[n_ts],
                    has_fwd,
                    &cfg.tranches,
                );
            }
        }
        MarkovMcMode::ContinuousJumpDiffusion {
            time_steps_per_year,
        } => {
            if time_steps_per_year == 0 {
                return Err(MarkovLossSmileError::InvalidInput(
                    "time_steps_per_year must be >= 1".into(),
                ));
            }
            let mut knots: Vec<f64> = model
                .slices
                .iter()
                .filter(|s| s.maturity < cfg.horizon)
                .map(|s| s.maturity)
                .collect();
            if let Some(ts) = cfg.forward_start_time {
                knots.push(ts);
            }
            let grid = build_time_grid(0.0, cfg.horizon, &knots, time_steps_per_year, None, &[])?;
            let ts_idx = cfg
                .forward_start_time
                .map(|ts| find_nearest_grid_knot(&grid, ts, "MC forward_start_time knot missing"))
                .transpose()?;
            let sf = &model.spread_factor;

            for path in 0..cfg.num_paths as u64 {
                let mut rng = SplitMix64::for_path(cfg.seed, path);
                let (mut n, mut x, mut events, mut n_ts) =
                    (0usize, sf.initial_factor, 0usize, 0usize);
                for (step_idx, w) in grid.windows(2).enumerate() {
                    let dt = w[1] - w[0];
                    let rates =
                        &model.slices[model.slice_index_for_step(w[1])].rates_by_default_count;
                    let (dec, std_ou) = if sf.mean_reversion > 1e-12 {
                        let d = (-sf.mean_reversion * dt).exp();
                        (
                            d,
                            ((sf.volatility * sf.volatility) * (1.0 - d * d)
                                / (2.0 * sf.mean_reversion))
                                .max(0.0)
                                .sqrt(),
                        )
                    } else {
                        (1.0, sf.volatility * dt.sqrt())
                    };
                    let x_next_ou = x * dec + std_ou * rng.next_normal();
                    let (mut rem, mut x_eff, mut jump_dx) = (dt, 0.5 * (x + x_next_ou), 0.0_f64);
                    while rem > 0.0 && n < n_pool {
                        let lam = (n_pool - n) as f64 * rates[n] * sf.link.eval_inner(x_eff)?;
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
                        jump_dx += sf.default_jump * (-sf.mean_reversion * rem).exp();
                        x_eff += sf.default_jump;
                    }
                    x = x_next_ou + jump_dx;
                    if ts_idx == Some(step_idx + 1) {
                        n_ts = n;
                    }
                }
                acc.record(
                    n,
                    cum_losses[n],
                    x,
                    cum_losses[n_ts],
                    has_fwd,
                    &cfg.tranches,
                );
            }
        }
    }

    let (mean_default_count, se_default_count) = mean_and_se(acc.sum_n, acc.sum2_n, cfg.num_paths);
    let (mean_cumulative_loss, se_cumulative_loss) =
        mean_and_se(acc.sum_l, acc.sum2_l, cfg.num_paths);
    let (mean_spread_factor, se_spread_factor) = mean_and_se(acc.sum_x, acc.sum2_x, cfg.num_paths);
    let n_tr = cfg.tranches.len();
    Ok(MarkovMcReport {
        num_paths: cfg.num_paths,
        mean_default_count,
        se_default_count,
        mean_cumulative_loss,
        se_cumulative_loss,
        mean_spread_factor,
        se_spread_factor,
        spot_tranche_etls: (0..n_tr)
            .map(|i| mean_and_se(acc.spot_s[i], acc.spot_s2[i], cfg.num_paths))
            .collect(),
        forward_reset_tranche_etls: if has_fwd {
            (0..n_tr)
                .map(|i| mean_and_se(acc.rst_s[i], acc.rst_s2[i], cfg.num_paths))
                .collect()
        } else {
            Vec::new()
        },
        forward_spot_window_tranche_etls: if has_fwd {
            (0..n_tr)
                .map(|i| mean_and_se(acc.win_s[i], acc.win_s2[i], cfg.num_paths))
                .collect()
        } else {
            Vec::new()
        },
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

fn black_price_derivs<T: Real>(
    is_payer: bool,
    f: T,
    k: T,
    rpv01: T,
    t: f64,
    sig: T,
) -> (T, T, f64) {
    let st = t.sqrt();
    let std = sig * st;
    let sgn = if is_payer { T::one() } else { -T::one() };
    let rel_diff = (f.val() - k.val()) / k.val();
    let log_fk = if rel_diff.abs() <= 1e-4 {
        ((f - k) / k).ln_1p()
    } else {
        (f / k).ln()
    };
    let d1 = (log_fk + std * std * 0.5) / std;
    let d2 = d1 - std;
    let price = rpv01 * sgn * (f * (sgn * d1).norm_cdf() - k * (sgn * d2).norm_cdf());
    let vega = rpv01 * f * (d1.norm_pdf() * st);
    (price, vega, vega.val() * d1.val() * d2.val() / sig.val())
}

fn bachelier_price_derivs<T: Real>(
    is_payer: bool,
    f: T,
    k: T,
    rpv01: T,
    t: f64,
    sig: T,
) -> (T, T, f64) {
    let st = t.sqrt();
    let std = sig * st;
    let sgn = if is_payer { T::one() } else { -T::one() };
    let diff = f - k;
    let d = diff / std;
    let pdf = d.norm_pdf();
    let price = rpv01 * (sgn * diff * (sgn * d).norm_cdf() + std * pdf);
    let vega = rpv01 * (pdf * st);
    (price, vega, vega.val() * d.val() * d.val() / sig.val())
}

fn solve_and_lift_iv<T: Real>(
    p0: f64,
    price_scale: f64,
    vega_floor: f64,
    (mut lo, mut hi, min_lo, max_hi): (f64, f64, f64, f64),
    eval_f64: impl Fn(f64) -> (f64, f64, f64),
    eval_ad: impl Fn(T) -> (T, T, f64),
    option_price: T,
) -> MResult<T> {
    let res = |s: f64| eval_f64(s).0 - p0;
    while res(lo) > 0.0 && lo > min_lo {
        lo *= 0.1;
    }
    while res(hi) < 0.0 && hi < max_hi {
        hi *= 2.0;
    }
    if !(res(lo) <= 0.0 && res(hi) >= 0.0) {
        return Err(MarkovLossSmileError::ConvergenceFailure(
            "implied vol root not bracketed".into(),
        ));
    }
    let mut sig = brent_solve(res, lo, hi, 1e-15, 200)
        .map_err(|e| MarkovLossSmileError::ConvergenceFailure(e.to_string()))?;
    for _ in 0..3 {
        let (pv, vg, _) = eval_f64(sig);
        if vg > 1e-18 {
            let cand = sig - (pv - p0) / vg;
            if cand >= lo && cand <= hi && cand.is_finite() {
                sig = cand;
            }
        }
    }
    let (pv_fin, vg_fin, _) = eval_f64(sig);
    if !pv_fin.is_finite() || (pv_fin - p0).abs() > 1e-8 * price_scale.max(1e-14) {
        return Err(MarkovLossSmileError::ConvergenceFailure(
            "implied vol root did not converge to target price".into(),
        ));
    }
    if !vg_fin.is_finite() || vg_fin <= vega_floor {
        return Err(MarkovLossSmileError::SingularCalibrationJacobian(
            "implied vol vega below numerical floor".into(),
        ));
    }
    let (_, vega_t, vomma) = eval_ad(T::from_f64(sig));
    let lifted = try_ift_lift_1d(sig, |s| eval_ad(s).0 - option_price, vega_t, vomma)
        .map_err(|e| MarkovLossSmileError::SingularCalibrationJacobian(e.to_string()))?;
    if !lifted.all_lanes_finite() || lifted.val() <= 0.0 {
        return Err(MarkovLossSmileError::NonFiniteResult(
            "non-finite or non-positive lifted implied vol".into(),
        ));
    }
    Ok(lifted)
}

/// Invert Black (lognormal) spread implied volatility, lifting exact `<T: Real>` derivatives
/// via [`ql_ad::try_ift_lift_1d`].
pub fn invert_black_spread_implied_vol<T: Real>(
    side: MarkovOptionSide,
    forward_spread: T,
    strike_spread: T,
    forward_rpv01: T,
    expiry: f64,
    option_price: T,
) -> MResult<T> {
    TapeScope::rollback_on_err(|| {
        if !expiry.is_finite()
            || expiry <= 0.0
            || ![forward_spread, strike_spread, forward_rpv01, option_price]
                .iter()
                .all(|x| x.all_lanes_finite())
            || forward_spread.val() <= 0.0
            || strike_spread.val() <= 0.0
            || forward_rpv01.val() <= 0.0
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "Black implied vol requires expiry > 0, F > 0, K > 0, RPV01 > 0".into(),
            ));
        }
        let is_payer = side == MarkovOptionSide::Payer;
        let (f0, k0, r0, p0) = (
            forward_spread.val(),
            strike_spread.val(),
            forward_rpv01.val(),
            option_price.val(),
        );
        let intr = if is_payer {
            (f0 - k0).max(0.0) * r0
        } else {
            (k0 - f0).max(0.0) * r0
        };
        let upper = if is_payer { f0 * r0 } else { k0 * r0 };
        let sc = upper.max(1e-14);
        if p0 <= intr + 1e-14 * sc || p0 >= upper - 1e-14 * sc {
            return Err(MarkovLossSmileError::ArbitrageViolation(format!(
                "Black option price {p0:.6e} outside ({intr:.6e}, {upper:.6e})"
            )));
        }
        solve_and_lift_iv(
            p0,
            upper,
            1e-14 * r0 * f0 * expiry.sqrt(),
            (1e-6, 4.0, 1e-12, 50.0),
            |s| black_price_derivs(is_payer, f0, k0, r0, expiry, s),
            |s| {
                black_price_derivs(
                    is_payer,
                    forward_spread,
                    strike_spread,
                    forward_rpv01,
                    expiry,
                    s,
                )
            },
            option_price,
        )
    })
}

/// Invert Bachelier (normal) spread implied volatility, lifting exact `<T: Real>` derivatives
/// via [`ql_ad::try_ift_lift_1d`].
pub fn invert_bachelier_spread_implied_vol<T: Real>(
    side: MarkovOptionSide,
    forward_spread: T,
    strike_spread: T,
    forward_rpv01: T,
    expiry: f64,
    option_price: T,
) -> MResult<T> {
    TapeScope::rollback_on_err(|| {
        if !expiry.is_finite()
            || expiry <= 0.0
            || ![forward_spread, strike_spread, forward_rpv01, option_price]
                .iter()
                .all(|x| x.all_lanes_finite())
            || forward_rpv01.val() <= 0.0
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "Bachelier implied vol requires expiry > 0 and RPV01 > 0".into(),
            ));
        }
        let is_payer = side == MarkovOptionSide::Payer;
        let (f0, k0, r0, p0) = (
            forward_spread.val(),
            strike_spread.val(),
            forward_rpv01.val(),
            option_price.val(),
        );
        let intr = if is_payer {
            (f0 - k0).max(0.0) * r0
        } else {
            (k0 - f0).max(0.0) * r0
        };
        let sc = (r0 * f0.abs().max(k0.abs()).max(1e-4)).max(1e-14);
        if p0 <= intr + 1e-14 * sc {
            return Err(MarkovLossSmileError::ArbitrageViolation(format!(
                "Bachelier option price {p0:.6e} <= intrinsic {intr:.6e}"
            )));
        }
        let hi_init = (p0 / (r0 * expiry.sqrt() * INV_SQRT_2PI)).max(1e-4) * 2.0;
        solve_and_lift_iv(
            p0,
            sc,
            1e-14 * r0 * expiry.sqrt(),
            (1e-9, hi_init, 1e-14, 100.0),
            |s| bachelier_price_derivs(is_payer, f0, k0, r0, expiry, s),
            |s| {
                bachelier_price_derivs(
                    is_payer,
                    forward_spread,
                    strike_spread,
                    forward_rpv01,
                    expiry,
                    s,
                )
            },
            option_price,
        )
    })
}
