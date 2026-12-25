//! Endogenous CDX/iTraxx option smiles, European & Bermudan CDO tranche swaptions,
//! multi-maturity slice-by-slice local contagion calibration (piecewise-linear log-intensity
//! knots), and $(\sigma_X, \gamma_J)$ smile calibration with [`IftSystemSensitivity`] & 1-/2-pass
//! IFT.

use super::{
    DiscountOps, DownturnLgdSpec, ForwardTrancheConvention, Jet1, LgdOps, LocalIntensitySlice,
    MAX_MARKOV_MATURITY_SLICES, MResult, MarkovDiscountCurve, MarkovLossSmileError,
    MarkovLossSmileModel, MarkovLossSolverConfig, MarkovOptionSide, MarkovProtectionTiming,
    MarkovScalar, ModelOps, SpatialDiscretization, SpreadFactorOps, SpreadFactorParams,
    StepOperator, SweepScratch, build_model_time_grid, build_spatial_discretization,
    build_time_grid, compute_q_max_by_slice, dot_slice, find_nearest_grid_knot, forward_macro_step,
    forward_slice_sweep, invert_bachelier_spread_implied_vol, invert_black_spread_implied_vol,
    resolve_coupon_periods, step_payment_time, tranche_layer_loss, validate_base_model_params,
};
use crate::ArbitrageFreeEtlSurface;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};

// ============================================================================
// 1. Endogenous Multi-Strike CDX / iTraxx Index Option Smile
// ============================================================================

/// Multi-strike European CDX / iTraxx credit index option smile specification.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovCdxOptionSmileSpec<T = f64> {
    pub expiry: f64,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub strikes: Vec<T>,
    pub notional: T,
    pub include_fep: bool,
    pub settles_accrual: bool,
}

/// Per-strike pricing, put-call parity, discrete tower-law, and implied-vol smile point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkovCdxOptionStrikePoint<T = f64> {
    pub strike_spread: T,
    pub payer_price: T,
    pub receiver_price: T,
    pub backward_payer_price: T,
    pub backward_receiver_price: T,
    pub forward_swap_price: T,
    pub put_call_parity_error: T,
    pub tower_law_error: T,
    pub black_implied_vol: Option<T>,
    pub bachelier_implied_vol: Option<T>,
}

/// Multi-strike endogenous CDX option smile report returned by [`price_markov_cdx_option_smile`].
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovCdxOptionSmileReport<T = f64> {
    pub expiry: f64,
    pub discount_to_expiry: T,
    pub forward_protection_pv: T,
    pub forward_rpv01: T,
    pub fep_pv: T,
    pub forward_spread: T,
    pub fep_adjusted_forward_spread: T,
    pub points: Vec<MarkovCdxOptionStrikePoint<T>>,
}

struct CdxExpiryState<S: MarkovScalar> {
    spatial: SpatialDiscretization<S>,
    grid_0_te: Vec<f64>,
    p0: Vec<S>,
    p_te: Vec<S>,
    v_prot_te: Vec<S>,
    v_ann_te: Vec<S>,
    cum_losses: Vec<S>,
    df_te: S,
    unit_fwd_prot: S,
    unit_fwd_ann: S,
    unit_fep: S,
}

fn resolve_period_grid_indices(
    grid: &[f64],
    periods: &[(f64, f64, f64)],
    err_msg: &str,
) -> MResult<Vec<usize>> {
    let mut indices = Vec::with_capacity(periods.len());
    for &(_, pe, _) in periods {
        indices.push(find_nearest_grid_knot(grid, pe, err_msg)?);
    }
    Ok(indices)
}

#[allow(clippy::too_many_arguments)]
fn add_scheduled_coupons<S: MarkovScalar>(
    periods: &[(f64, f64, f64)],
    cpn_indices: &[usize],
    cpn_rev: &mut usize,
    grid_idx: usize,
    n_min: usize,
    n_pool: usize,
    m: usize,
    notional_by_n: &[S],
    v_ann: &mut [S],
) {
    while *cpn_rev > 0 && cpn_indices[*cpn_rev - 1] == grid_idx {
        let alpha = periods[*cpn_rev - 1].2;
        for (n, &not_n) in notional_by_n
            .iter()
            .enumerate()
            .take(n_pool + 1)
            .skip(n_min)
        {
            let cpn_n = not_n * alpha;
            for x in &mut v_ann[n * m..(n + 1) * m] {
                *x += cpn_n;
            }
        }
        *cpn_rev -= 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn step_backward_legs<S: MarkovScalar>(
    op: &StepOperator<S>,
    model: &MarkovLossSmileModel<S>,
    spatial: &SpatialDiscretization<S>,
    n_min: usize,
    active_period: Option<(f64, f64, f64)>,
    ps_floor: f64,
    settles_accrual: bool,
    protection_timing: MarkovProtectionTiming,
    prot_marg: &[S],
    aod_marg: &[S],
    phi_p: &mut [S],
    phi_a: &mut [S],
    v_prot: &mut [S],
    v_ann: &mut [S],
    scratch: &mut SweepScratch<S>,
) {
    let n_pool = model.pool_size;
    for n in n_min..n_pool {
        phi_p[n] = prot_marg[n] * op.pay_ratio;
    }
    op.apply_backward(model, spatial, n_min, Some(phi_p), v_prot, scratch);
    if settles_accrual && let Some((ps, pe, alpha)) = active_period {
        let ps_eff = ps.max(ps_floor);
        let t_pay = step_payment_time(op.t_l, op.t_r, protection_timing);
        let sc = op.pay_ratio * (alpha * ((t_pay - ps_eff) / (pe - ps_eff).max(1e-15)));
        for n in n_min..n_pool {
            phi_a[n] = aod_marg[n] * sc;
        }
        op.apply_backward(model, spatial, n_min, Some(phi_a), v_ann, scratch);
    } else {
        op.apply_backward(model, spatial, n_min, None, v_ann, scratch);
    }
}

fn cdx_option_expected_payoff<S: MarkovScalar>(
    st: &CdxExpiryState<S>,
    n_pool: usize,
    include_fep: bool,
    strike: S,
    mut surfaces: Option<(&mut [S], &mut [S])>,
) -> (S, S) {
    let m = st.spatial.x_grid.len();
    let (mut tower_pay, mut tower_rec) = (S::zero(), S::zero());
    for n in 0..=n_pool {
        let fep_n = if include_fep {
            st.cum_losses[n]
        } else {
            S::zero()
        };
        for j in 0..m {
            let idx = n * m + j;
            let swap_nj = st.v_prot_te[idx] + fep_n - strike * st.v_ann_te[idx];
            let p_nj = swap_nj.max_val(S::zero());
            let r_nj = (-swap_nj).max_val(S::zero());
            if let Some((ref mut v_pay, ref mut v_rec)) = surfaces {
                v_pay[idx] = p_nj;
                v_rec[idx] = r_nj;
            }
            tower_pay += st.p_te[idx] * p_nj;
            tower_rec += st.p_te[idx] * r_nj;
        }
    }
    (tower_pay, tower_rec)
}

fn refine_cfl_fixed_point<State, G, GridFn, ResolveFn>(
    mut state: State,
    mut current_grid: G,
    mut build_grid: GridFn,
    mut resolve: ResolveFn,
) -> MResult<(State, G, bool)>
where
    G: PartialEq,
    GridFn: FnMut(&State) -> MResult<G>,
    ResolveFn: FnMut(State, &G) -> MResult<State>,
{
    let mut refined_any = false;
    for _ in 0..3 {
        let next_grid = build_grid(&state)?;
        if next_grid == current_grid {
            break;
        }
        current_grid = next_grid;
        state = resolve(state, &current_grid)?;
        refined_any = true;
    }
    Ok((state, current_grid, refined_any))
}

fn centered_ift_newton_step<S: MarkovScalar>(
    base: &[S],
    residual: &[S],
    h_inv: &DMatrix<f64>,
) -> Vec<S> {
    let p = base.len();
    (0..p)
        .map(|i| {
            let delta = (0..p).fold(S::zero(), |acc, j| {
                acc + (residual[j] - S::from_f64(residual[j].val())) * h_inv[(i, j)]
            });
            base[i] - delta
        })
        .collect()
}

fn residual_max_and_rmse<S: MarkovScalar>(residuals: &[S]) -> (S, S) {
    let max_abs = residuals
        .iter()
        .copied()
        .fold(S::zero(), |a, r| a.max_val(r.abs()));
    let mse = residuals.iter().copied().fold(S::zero(), |a, r| a + r * r) / residuals.len() as f64;
    let rmse = if mse.val() > 1e-28 {
        mse.sqrt()
    } else {
        S::from_f64(mse.val().max(0.0).sqrt())
    };
    (max_abs, rmse)
}

#[allow(clippy::too_many_arguments)]
fn compute_cdx_expiry_state<S: MarkovScalar>(
    model: &MarkovLossSmileModel<S>,
    expiry: f64,
    payment_times: &[f64],
    accrual_fractions: &[f64],
    include_fep: bool,
    settles_accrual: bool,
    discount: &MarkovDiscountCurve<S>,
    cfg: &MarkovLossSolverConfig,
    disable_cfl: bool,
    frozen_grid: Option<&[f64]>,
) -> MResult<CdxExpiryState<S>> {
    model.validate_inner()?;
    discount.validate_inner()?;
    cfg.validate_for_model(&model.spread_factor)?;
    if !expiry.is_finite() || expiry <= 0.0 {
        return Err(MarkovLossSmileError::InvalidInput(
            "CDX option expiry must be > 0".into(),
        ));
    }
    let periods = resolve_coupon_periods(expiry, payment_times, accrual_fractions)?;
    let maturity = *payment_times.last().unwrap();
    let n_pool = model.pool_size;
    let spatial = build_spatial_discretization(
        &model.spread_factor,
        n_pool,
        model.reference_horizon(maturity),
        cfg,
    )?;
    let (marg_losses, cum_losses) = model.downturn_lgd.loss_schedule_inner(n_pool);
    let m = spatial.x_grid.len();
    let inv_n = 1.0 / n_pool as f64;
    let state_len = (n_pool + 1) * m;

    let owned_grid;
    let grid: &[f64] = if let Some(g) = frozen_grid {
        g
    } else {
        let mut extra = vec![expiry];
        extra.extend_from_slice(payment_times);
        owned_grid = build_model_time_grid(model, &spatial, maturity, &extra, cfg, disable_cfl)?;
        &owned_grid
    };
    let te_idx = find_nearest_grid_knot(grid, expiry, "expiry knot missing")?;
    let cpn_indices = resolve_period_grid_indices(grid, &periods, "CDX payment knot missing")?;

    let surv_not: Vec<S> = (0..=n_pool)
        .map(|n| S::from_f64((n_pool - n) as f64 * inv_n))
        .collect();
    let aod_marg = vec![S::from_f64(inv_n); n_pool];
    let mut v_prot = vec![S::zero(); state_len];
    let mut v_ann = vec![S::zero(); state_len];
    let mut scratch = SweepScratch::new(state_len);
    let mut phi_prot = vec![S::zero(); n_pool];
    let mut phi_aod = vec![S::zero(); n_pool];
    let mut cpn_rev = periods.len();

    for k in (te_idx..(grid.len() - 1)).rev() {
        let (t_l, t_r) = (grid[k], grid[k + 1]);
        add_scheduled_coupons(
            &periods,
            &cpn_indices,
            &mut cpn_rev,
            k + 1,
            0,
            n_pool,
            m,
            &surv_not,
            &mut v_ann,
        );
        let op = StepOperator::build_backward(model, &spatial, discount, t_l, t_r, cfg)?;
        let active_period = (cpn_rev < periods.len()).then(|| periods[cpn_rev]);
        step_backward_legs(
            &op,
            model,
            &spatial,
            0,
            active_period,
            0.0,
            settles_accrual,
            cfg.protection_timing,
            &marg_losses,
            &aod_marg,
            &mut phi_prot,
            &mut phi_aod,
            &mut v_prot,
            &mut v_ann,
            &mut scratch,
        );
    }

    let p0 = spatial.init_state_vector(n_pool);
    let mut p_te = p0.clone();
    for k in 0..te_idx {
        let sl_idx = model.slice_index_for_step(grid[k + 1]);
        forward_macro_step(
            &spatial,
            &model.slices[sl_idx].rates_by_default_count,
            n_pool,
            0,
            n_pool,
            grid[k + 1] - grid[k],
            cfg.integrator,
            &mut p_te,
            &mut scratch,
        )?;
    }

    let df_te = discount.discount_factor_inner(expiry);
    let (mut exp_p, mut exp_a, mut exp_fep) = (S::zero(), S::zero(), S::zero());
    for (n, &ln) in cum_losses.iter().enumerate() {
        for j in 0..m {
            let idx = n * m + j;
            let pnj = p_te[idx];
            exp_p += pnj * v_prot[idx];
            exp_a += pnj * v_ann[idx];
            if include_fep {
                exp_fep += pnj * ln;
            }
        }
    }
    let (unit_fwd_prot, unit_fwd_ann, unit_fep) = (df_te * exp_p, df_te * exp_a, df_te * exp_fep);
    if !unit_fwd_ann.all_lanes_finite() || unit_fwd_ann.val() <= 0.0 {
        return Err(MarkovLossSmileError::NonFiniteResult(
            "CDX option forward RPV01 <= 0".into(),
        ));
    }
    Ok(CdxExpiryState {
        spatial,
        grid_0_te: grid[..=te_idx].to_vec(),
        p0,
        p_te,
        v_prot_te: v_prot,
        v_ann_te: v_ann,
        cum_losses,
        df_te,
        unit_fwd_prot,
        unit_fwd_ann,
        unit_fep,
    })
}

/// Price a multi-strike endogenous CDX / iTraxx credit index option smile (with optional FEP,
/// exact discrete-adjoint backward verification, put-call parity check, and 1D-IFT Black &
/// Bachelier implied spread volatility skew).
pub fn price_markov_cdx_option_smile<T: Real>(
    model: &MarkovLossSmileModel<T>,
    spec: &MarkovCdxOptionSmileSpec<T>,
    discount: &MarkovDiscountCurve<T>,
    cfg: &MarkovLossSolverConfig,
) -> MResult<MarkovCdxOptionSmileReport<T>> {
    TapeScope::rollback_on_err(|| {
        if !spec.notional.all_lanes_finite()
            || spec.notional.val() <= 0.0
            || spec.strikes.is_empty()
            || spec
                .strikes
                .iter()
                .any(|s| !s.all_lanes_finite() || s.val() <= 0.0)
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid CDX option smile spec".into(),
            ));
        }
        let st = compute_cdx_expiry_state(
            model,
            spec.expiry,
            &spec.payment_times,
            &spec.accrual_fractions,
            spec.include_fep,
            spec.settles_accrual,
            discount,
            cfg,
            false,
            None,
        )?;
        let (n_pool, m) = (model.pool_size, st.spatial.x_grid.len());
        let state_len = (n_pool + 1) * m;

        let mut ops_0_te = Vec::with_capacity(st.grid_0_te.len().saturating_sub(1));
        for w in st.grid_0_te.windows(2) {
            ops_0_te.push(StepOperator::build_backward(
                model,
                &st.spatial,
                discount,
                w[0],
                w[1],
                cfg,
            )?);
        }
        let fwd_prot_pv = spec.notional * st.unit_fwd_prot;
        let fwd_rpv01 = spec.notional * st.unit_fwd_ann;
        let fep_pv = spec.notional * st.unit_fep;
        let fwd_spread = st.unit_fwd_prot / st.unit_fwd_ann;
        let fep_adj_fwd = (st.unit_fwd_prot + st.unit_fep) / st.unit_fwd_ann;

        let mut scratch = SweepScratch::new(state_len);
        let mut v_pay = vec![T::zero(); state_len];
        let mut v_rec = vec![T::zero(); state_len];
        let mut points = Vec::with_capacity(spec.strikes.len());

        for &strike in &spec.strikes {
            let (tower_pay, tower_rec) = cdx_option_expected_payoff(
                &st,
                n_pool,
                spec.include_fep,
                strike,
                Some((&mut v_pay, &mut v_rec)),
            );
            let payer_price = spec.notional * st.df_te * tower_pay;
            let receiver_price = spec.notional * st.df_te * tower_rec;
            for op in ops_0_te.iter().rev() {
                op.apply_backward(model, &st.spatial, 0, None, &mut v_pay, &mut scratch);
                op.apply_backward(model, &st.spatial, 0, None, &mut v_rec, &mut scratch);
            }
            let bwd_pay = spec.notional * dot_slice(&st.p0, &v_pay);
            let bwd_rec = spec.notional * dot_slice(&st.p0, &v_rec);
            let fwd_swap = fwd_prot_pv + fep_pv - strike * fwd_rpv01;
            let pcp_err = (payer_price - receiver_price) - fwd_swap;
            let tower_err = (bwd_pay - payer_price)
                .abs()
                .max_val((bwd_rec - receiver_price).abs());

            let (iv_side, iv_price) = if strike.val() >= fep_adj_fwd.val() {
                (MarkovOptionSide::Payer, payer_price)
            } else {
                (MarkovOptionSide::Receiver, receiver_price)
            };
            let black_iv = invert_black_spread_implied_vol(
                iv_side,
                fep_adj_fwd,
                strike,
                fwd_rpv01,
                spec.expiry,
                iv_price,
            )
            .ok();
            let bachelier_iv = invert_bachelier_spread_implied_vol(
                iv_side,
                fep_adj_fwd,
                strike,
                fwd_rpv01,
                spec.expiry,
                iv_price,
            )
            .ok();

            if ![
                payer_price,
                receiver_price,
                bwd_pay,
                bwd_rec,
                fwd_swap,
                pcp_err,
                tower_err,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            {
                return Err(MarkovLossSmileError::NonFiniteResult(
                    "non-finite CDX smile".into(),
                ));
            }
            points.push(MarkovCdxOptionStrikePoint {
                strike_spread: strike,
                payer_price,
                receiver_price,
                backward_payer_price: bwd_pay,
                backward_receiver_price: bwd_rec,
                forward_swap_price: fwd_swap,
                put_call_parity_error: pcp_err,
                tower_law_error: tower_err,
                black_implied_vol: black_iv,
                bachelier_implied_vol: bachelier_iv,
            });
        }
        Ok(MarkovCdxOptionSmileReport {
            expiry: spec.expiry,
            discount_to_expiry: st.df_te,
            forward_protection_pv: fwd_prot_pv,
            forward_rpv01: fwd_rpv01,
            fep_pv,
            forward_spread: fwd_spread,
            fep_adjusted_forward_spread: fep_adj_fwd,
            points,
        })
    })
}

// ============================================================================
// 2. European & Bermudan CDO Tranche Swaptions
// ============================================================================

/// Specification for a European (`exercise_times.len() == 1`) or Bermudan
/// (`exercise_times.len() > 1`) swaption on a synthetic CDO tranche $[A, D]$.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovTrancheSwaptionSpec<T = f64> {
    pub side: MarkovOptionSide,
    /// Reference pool notional (tranche face is `notional * (detachment - attachment)`).
    pub notional: T,
    pub attachment: T,
    pub detachment: T,
    pub forward_convention: ForwardTrancheConvention,
    pub exercise_times: Vec<f64>,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub strike_spread: T,
    pub strike_upfront_fraction: T,
    pub settles_accrual: bool,
}

/// Valuation report returned by [`price_markov_tranche_swaption`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkovTrancheSwaptionReport<T = f64> {
    pub npv: T,
    pub european_tower_npv: Option<T>,
    pub forward_tranche_swap_npv: Option<T>,
    pub forward_tranche_fair_spread: Option<T>,
    pub tower_law_error: Option<T>,
    pub exercise_dates_count: usize,
}

/// Price a European or Bermudan CDO tranche swaption on $[A, D]$ under either
/// `SpotAttachmentForwardWindow` or `IncrementalLossReset`.
pub fn price_markov_tranche_swaption<T: Real>(
    model: &MarkovLossSmileModel<T>,
    spec: &MarkovTrancheSwaptionSpec<T>,
    discount: &MarkovDiscountCurve<T>,
    cfg: &MarkovLossSolverConfig,
) -> MResult<MarkovTrancheSwaptionReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate_inner()?;
        discount.validate_inner()?;
        cfg.validate_for_model(&model.spread_factor)?;
        if ![
            spec.notional,
            spec.attachment,
            spec.detachment,
            spec.strike_spread,
            spec.strike_upfront_fraction,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            || spec.notional.val() <= 0.0
            || spec.attachment.val() < 0.0
            || spec.detachment.val() <= spec.attachment.val()
            || spec.detachment.val() > 1.0
            || spec.exercise_times.is_empty()
            || spec
                .exercise_times
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.0)
            || spec.exercise_times.windows(2).any(|w| w[1] <= w[0])
            || spec.payment_times.is_empty()
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid CDO tranche swaption spec".into(),
            ));
        }
        let (first_ex, last_ex, maturity) = (
            spec.exercise_times[0],
            *spec.exercise_times.last().unwrap(),
            *spec.payment_times.last().unwrap(),
        );
        if !maturity.is_finite()
            || maturity <= last_ex + 1e-9
            || spec.exercise_times.windows(2).any(|w| w[1] <= w[0] + 1e-9)
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "final payment must exceed last exercise and exercise dates must be well separated"
                    .into(),
            ));
        }
        let origin = if spec.payment_times[0] > first_ex + 1e-9 {
            first_ex
        } else {
            0.0
        };
        let periods = resolve_coupon_periods(origin, &spec.payment_times, &spec.accrual_fractions)?;
        // Enforce clean period-boundary exercise dates (`origin` or `payment_times`) within 1e-12.
        for &te in &spec.exercise_times {
            let aligned = (te - origin).abs() <= 1e-12
                || spec
                    .payment_times
                    .iter()
                    .any(|&tp| (tp - te).abs() <= 1e-12);
            if !aligned {
                return Err(MarkovLossSmileError::InvalidInput(
                    "exercise_times must align with resolved period boundaries within 1e-12".into(),
                ));
            }
        }
        let n_pool = model.pool_size;
        let width = spec.detachment - spec.attachment;
        let upf_fee = spec.strike_upfront_fraction * width;
        let sgn = if spec.side == MarkovOptionSide::Payer {
            T::one()
        } else {
            -T::one()
        };

        let spatial = build_spatial_discretization(
            &model.spread_factor,
            n_pool,
            model.reference_horizon(maturity),
            cfg,
        )?;
        let (_, cum_losses) = model.downturn_lgd.loss_schedule_inner(n_pool);
        let m = spatial.x_grid.len();
        let state_len = (n_pool + 1) * m;

        let mut extra = spec.exercise_times.clone();
        extra.extend_from_slice(&spec.payment_times);
        let grid = build_model_time_grid(model, &spatial, maturity, &extra, cfg, false)?;
        let origin_idx = find_nearest_grid_knot(&grid, origin, "swaption origin knot missing")?;
        let cpn_indices =
            resolve_period_grid_indices(&grid, &periods, "swaption payment knot missing")?;
        let mut ex_indices = Vec::with_capacity(spec.exercise_times.len());
        for &te in &spec.exercise_times {
            ex_indices.push(find_nearest_grid_knot(&grid, te, "exercise knot missing")?);
        }
        let mut ops = Vec::with_capacity(grid.len().saturating_sub(1));
        for w in grid.windows(2) {
            ops.push(StepOperator::build_backward(
                model, &spatial, discount, w[0], w[1], cfg,
            )?);
        }

        let mut scratch = SweepScratch::new(state_len);
        let is_euro = spec.exercise_times.len() == 1;
        let (mut euro_pay, mut euro_prot, mut euro_ann) = (
            vec![T::zero(); state_len],
            vec![T::zero(); state_len],
            vec![T::zero(); state_len],
        );
        let mut v_opt = vec![T::zero(); state_len];

        match spec.forward_convention {
            ForwardTrancheConvention::SpotAttachmentForwardWindow => {
                let tr_loss: Vec<T> = cum_losses
                    .iter()
                    .map(|&l| tranche_layer_loss(l, spec.attachment, spec.detachment))
                    .collect();
                let tr_out: Vec<T> = tr_loss.iter().map(|&tl| width - tl).collect();
                let tr_marg: Vec<T> = (0..n_pool).map(|n| tr_loss[n + 1] - tr_loss[n]).collect();
                let (mut v_prot, mut v_ann) =
                    (vec![T::zero(); state_len], vec![T::zero(); state_len]);
                let (mut phi_p, mut phi_a) = (vec![T::zero(); n_pool], vec![T::zero(); n_pool]);
                let (mut cpn_rev, mut ex_ptr, mut started) =
                    (periods.len(), ex_indices.len(), false);

                for k in (0..ops.len()).rev() {
                    let grid_idx = k + 1;
                    add_scheduled_coupons(
                        &periods,
                        &cpn_indices,
                        &mut cpn_rev,
                        grid_idx,
                        0,
                        n_pool,
                        m,
                        &tr_out,
                        &mut v_ann,
                    );
                    let op = &ops[k];
                    if ex_ptr > 0 {
                        let active_period = (grid_idx > origin_idx && cpn_rev < periods.len())
                            .then(|| periods[cpn_rev]);
                        step_backward_legs(
                            op,
                            model,
                            &spatial,
                            0,
                            active_period,
                            0.0,
                            spec.settles_accrual,
                            cfg.protection_timing,
                            &tr_marg,
                            &tr_marg,
                            &mut phi_p,
                            &mut phi_a,
                            &mut v_prot,
                            &mut v_ann,
                            &mut scratch,
                        );
                    }
                    if started {
                        op.apply_backward(model, &spatial, 0, None, &mut v_opt, &mut scratch);
                    }
                    if ex_ptr > 0 && k == ex_indices[ex_ptr - 1] {
                        for i in 0..state_len {
                            let ex_v = (sgn
                                * (v_prot[i] - spec.strike_spread * v_ann[i] - upf_fee))
                                .max_val(T::zero());
                            v_opt[i] = if started {
                                v_opt[i].max_val(ex_v)
                            } else {
                                ex_v
                            };
                        }
                        if is_euro {
                            euro_pay.copy_from_slice(&v_opt);
                            euro_prot.copy_from_slice(&v_prot);
                            euro_ann.copy_from_slice(&v_ann);
                        }
                        started = true;
                        ex_ptr -= 1;
                    }
                }
            }
            ForwardTrancheConvention::IncrementalLossReset => {
                let mut ex_surfaces = Vec::with_capacity(ex_indices.len());
                let (mut v_prot, mut v_ann) =
                    (vec![T::zero(); state_len], vec![T::zero(); state_len]);
                let (mut tr_loss, mut tr_out) =
                    (vec![T::zero(); n_pool + 1], vec![T::zero(); n_pool + 1]);
                let (mut tr_marg, mut phi_p, mut phi_a) = (
                    vec![T::zero(); n_pool],
                    vec![T::zero(); n_pool],
                    vec![T::zero(); n_pool],
                );

                for &ex_idx in &ex_indices {
                    let te = grid[ex_idx];
                    let mut ex_surf = vec![T::zero(); state_len];
                    for n0 in 0..=n_pool {
                        let l0 = cum_losses[n0];
                        for n in n0..=n_pool {
                            let tl = tranche_layer_loss(
                                cum_losses[n] - l0,
                                spec.attachment,
                                spec.detachment,
                            );
                            tr_loss[n] = tl;
                            tr_out[n] = width - tl;
                        }
                        for n in n0..n_pool {
                            tr_marg[n] = tr_loss[n + 1] - tr_loss[n];
                        }
                        v_prot[n0 * m..].fill(T::zero());
                        v_ann[n0 * m..].fill(T::zero());
                        let mut cpn_rev = periods.len();
                        for k in (ex_idx..ops.len()).rev() {
                            let grid_idx = k + 1;
                            add_scheduled_coupons(
                                &periods,
                                &cpn_indices,
                                &mut cpn_rev,
                                grid_idx,
                                n0,
                                n_pool,
                                m,
                                &tr_out,
                                &mut v_ann,
                            );
                            let active_period = (grid_idx > origin_idx && cpn_rev < periods.len())
                                .then(|| periods[cpn_rev]);
                            step_backward_legs(
                                &ops[k],
                                model,
                                &spatial,
                                n0,
                                active_period,
                                te,
                                spec.settles_accrual,
                                cfg.protection_timing,
                                &tr_marg,
                                &tr_marg,
                                &mut phi_p,
                                &mut phi_a,
                                &mut v_prot,
                                &mut v_ann,
                                &mut scratch,
                            );
                        }
                        for j in 0..m {
                            let idx = n0 * m + j;
                            ex_surf[idx] = (sgn
                                * (v_prot[idx] - spec.strike_spread * v_ann[idx] - upf_fee))
                                .max_val(T::zero());
                            if is_euro {
                                euro_prot[idx] = v_prot[idx];
                                euro_ann[idx] = v_ann[idx];
                            }
                        }
                    }
                    if is_euro {
                        euro_pay.copy_from_slice(&ex_surf);
                    }
                    ex_surfaces.push(ex_surf);
                }

                let last_ex_idx = *ex_indices.last().unwrap();
                v_opt.copy_from_slice(ex_surfaces.last().unwrap());
                let mut ex_ptr = ex_indices.len() - 1;
                for k in (0..last_ex_idx).rev() {
                    ops[k].apply_backward(model, &spatial, 0, None, &mut v_opt, &mut scratch);
                    if ex_ptr > 0 && k == ex_indices[ex_ptr - 1] {
                        for (v, &e) in v_opt.iter_mut().zip(ex_surfaces[ex_ptr - 1].iter()) {
                            *v = v.max_val(e);
                        }
                        ex_ptr -= 1;
                    }
                }
            }
        }

        let p0 = spatial.init_state_vector(n_pool);
        let npv = spec.notional * dot_slice(&p0, &v_opt);

        let (euro_tower, fwd_swap_npv, fwd_fair, tower_err) = if is_euro {
            let (te_idx, te) = (ex_indices[0], spec.exercise_times[0]);
            let mut p_te = p0;
            for k in 0..te_idx {
                let sl_idx = model.slice_index_for_step(grid[k + 1]);
                forward_macro_step(
                    &spatial,
                    &model.slices[sl_idx].rates_by_default_count,
                    n_pool,
                    0,
                    n_pool,
                    grid[k + 1] - grid[k],
                    cfg.integrator,
                    &mut p_te,
                    &mut scratch,
                )?;
            }
            let df_te = discount.discount_factor_inner(te);
            let tower = spec.notional * df_te * dot_slice(&p_te, &euro_pay);
            let u_prot = df_te * dot_slice(&p_te, &euro_prot);
            let u_ann = df_te * dot_slice(&p_te, &euro_ann);
            let swap_npv = spec.notional * (u_prot - spec.strike_spread * u_ann - upf_fee * df_te);
            let fair_s = if u_ann.val() > 0.0 {
                (u_prot - upf_fee * df_te) / u_ann
            } else {
                T::zero()
            };
            (
                Some(tower),
                Some(swap_npv),
                Some(fair_s),
                Some((npv - tower).abs()),
            )
        } else {
            (None, None, None, None)
        };

        if !npv.all_lanes_finite()
            || euro_tower.is_some_and(|v| !v.all_lanes_finite())
            || fwd_swap_npv.is_some_and(|v| !v.all_lanes_finite())
        {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "non-finite tranche swaption".into(),
            ));
        }
        Ok(MarkovTrancheSwaptionReport {
            npv,
            european_tower_npv: euro_tower,
            forward_tranche_swap_npv: fwd_swap_npv,
            forward_tranche_fair_spread: fwd_fair,
            tower_law_error: tower_err,
            exercise_dates_count: spec.exercise_times.len(),
        })
    })
}

// ============================================================================
// 3. Multi-Maturity Local Contagion Slice Calibration (Piecewise-Linear Knots + IFT)
// ============================================================================

/// Base model specification (pool size, spread-factor dynamics, downturn LGD) whose
/// piecewise-constant-in-time, piecewise-linear-in-$n$ local contagion slices $a_k(n)$
/// are calibrated to multi-maturity ETL surfaces.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovLossBaseSpec<T = f64> {
    pub pool_size: usize,
    pub spread_factor: SpreadFactorParams<T>,
    pub downturn_lgd: DownturnLgdSpec<T>,
}

trait BaseSpecOps<S: MarkovScalar> {
    fn validate_inner(&self) -> MResult<()>;
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovLossBaseSpec<U>;
}

impl<S: MarkovScalar> BaseSpecOps<S> for MarkovLossBaseSpec<S> {
    fn validate_inner(&self) -> MResult<()> {
        validate_base_model_params(self.pool_size, &self.spread_factor, &self.downturn_lgd)
    }

    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovLossBaseSpec<U> {
        MarkovLossBaseSpec {
            pool_size: self.pool_size,
            spread_factor: self.spread_factor.map_scalar(&f),
            downturn_lgd: self.downturn_lgd.map_scalar(&f),
        }
    }
}

/// Target expected tranche loss (`ETL`) slice at maturity $T_k$.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovEtlSliceTarget<T = f64> {
    pub maturity: f64,
    pub detachments: Vec<f64>,
    pub base_expected_tranche_losses: Vec<T>,
    pub index_expected_loss: Option<T>,
}

impl<T: Real> MarkovEtlSliceTarget<T> {
    /// Construct a slice target from contiguous mezzanine tranches `[A_b, D_b]` starting at `0`.
    pub fn from_mezzanine_tranches(
        maturity: f64,
        tranches: &[(f64, f64, T)],
        index_expected_loss: Option<T>,
    ) -> MResult<Self> {
        TapeScope::rollback_on_err(|| {
            if !maturity.is_finite() || maturity <= 0.0 || tranches.is_empty() {
                return Err(MarkovLossSmileError::InvalidInput(
                    "maturity must be finite > 0 and tranches must be non-empty".into(),
                ));
            }
            let (mut dets, mut bases, mut prev_d, mut acc) = (
                Vec::with_capacity(tranches.len()),
                Vec::with_capacity(tranches.len()),
                0.0,
                T::zero(),
            );
            for &(a, d, etl) in tranches {
                if !a.is_finite()
                    || !d.is_finite()
                    || (a - prev_d).abs() > 1e-12
                    || d <= a
                    || !etl.all_lanes_finite()
                    || etl.val() <= 0.0
                {
                    return Err(MarkovLossSmileError::InvalidInput(
                        "contiguous positive mezzanine tranches required".into(),
                    ));
                }
                acc += etl;
                dets.push(d);
                bases.push(acc);
                prev_d = d;
            }
            if let Some(el) = index_expected_loss
                && (!el.all_lanes_finite() || el.val() <= acc.val())
            {
                return Err(MarkovLossSmileError::InvalidInput(
                    "index_expected_loss must be finite and > top base expected tranche loss"
                        .into(),
                ));
            }
            Ok(Self {
                maturity,
                detachments: dets,
                base_expected_tranche_losses: bases,
                index_expected_loss,
            })
        })
    }

    /// Construct a slice target directly from a calibrated [`ArbitrageFreeEtlSurface`].
    pub fn from_arbitrage_free_etl_surface(
        surface: &ArbitrageFreeEtlSurface<T>,
        detachments: &[f64],
        include_index: bool,
    ) -> MResult<Self> {
        TapeScope::rollback_on_err(|| {
            if !surface.maturity.is_finite()
                || surface.maturity <= 0.0
                || detachments.is_empty()
                || detachments.iter().any(|k| !k.is_finite() || *k <= 0.0)
                || detachments.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(MarkovLossSmileError::InvalidInput(
                    "invalid maturity or detachments".into(),
                ));
            }
            let bases: Vec<T> = detachments
                .iter()
                .map(|&k| surface.expected_base_tranche_loss(T::from_f64(k)))
                .collect();
            if bases
                .iter()
                .any(|e| !e.all_lanes_finite() || e.val() <= 0.0)
            {
                return Err(MarkovLossSmileError::InvalidInput(
                    "surface produced non-finite or non-positive base expected tranche loss".into(),
                ));
            }
            let index_expected_loss = if include_index {
                let el = surface.index_expected_loss;
                let top_base = bases.last().unwrap().val();
                if !el.all_lanes_finite() || el.val() <= top_base {
                    return Err(MarkovLossSmileError::InvalidInput(
                        "surface index_expected_loss must be finite and > top base expected tranche loss"
                            .into(),
                    ));
                }
                Some(el)
            } else {
                None
            };
            Ok(Self {
                maturity: surface.maturity,
                detachments: detachments.to_vec(),
                base_expected_tranche_losses: bases,
                index_expected_loss,
            })
        })
    }
}

trait EtlSliceOps<S: MarkovScalar> {
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovEtlSliceTarget<U>;
    fn has_active_lanes(&self) -> bool;
    fn num_targets(&self) -> usize;
}

impl<S: MarkovScalar> EtlSliceOps<S> for MarkovEtlSliceTarget<S> {
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovEtlSliceTarget<U> {
        MarkovEtlSliceTarget {
            maturity: self.maturity,
            detachments: self.detachments.clone(),
            base_expected_tranche_losses: self
                .base_expected_tranche_losses
                .iter()
                .copied()
                .map(&f)
                .collect(),
            index_expected_loss: self.index_expected_loss.map(&f),
        }
    }
    fn has_active_lanes(&self) -> bool {
        self.base_expected_tranche_losses
            .iter()
            .any(|x| x.has_nonzero_derivative_lanes())
            || self
                .index_expected_loss
                .is_some_and(|x| x.has_nonzero_derivative_lanes())
    }
    fn num_targets(&self) -> usize {
        self.detachments.len() + usize::from(self.index_expected_loss.is_some())
    }
}

/// Configuration for multi-maturity local contagion slice calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovSliceCalibrationConfig {
    pub solver: MarkovLossSolverConfig,
    pub max_iterations: usize,
    pub residual_tol: f64,
    pub svd_rcond: f64,
    pub log_rate_bounds: (f64, f64),
}

impl Default for MarkovSliceCalibrationConfig {
    fn default() -> Self {
        Self {
            solver: MarkovLossSolverConfig::default(),
            max_iterations: 60,
            residual_tol: 1e-11,
            svd_rcond: 1e-12,
            log_rate_bounds: (-16.0, 6.0),
        }
    }
}

/// Result of [`calibrate_markov_local_contagion_slices`], including exact [`IftSystemSensitivity`].
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovSliceCalibrationReport<T = f64> {
    pub calibrated_model: MarkovLossSmileModel<T>,
    pub knot_log_intensities: Vec<Vec<T>>,
    pub slice_default_knots: Vec<Vec<usize>>,
    pub model_targets: Vec<T>,
    pub residuals: Vec<T>,
    pub max_abs_error: T,
    pub rmse: T,
    pub jacobian_condition_number: f64,
    pub ift_sensitivity: IftSystemSensitivity,
}

fn svd_invert_guarded(h: &DMatrix<f64>, rcond: f64) -> MResult<(DMatrix<f64>, f64)> {
    let p = h.nrows();
    if p == 0 || p != h.ncols() || h.iter().any(|x| !x.is_finite()) {
        return Err(MarkovLossSmileError::SingularCalibrationJacobian(
            "non-finite or non-square Jacobian".into(),
        ));
    }
    let svd = h.clone().svd(true, true);
    let smax = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let smin = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !smax.is_finite() || smax <= 1e-15 || !smin.is_finite() || smin <= rcond * smax {
        return Err(MarkovLossSmileError::SingularCalibrationJacobian(format!(
            "singular Jacobian (sigma_min={smin:.3e}, sigma_max={smax:.3e})"
        )));
    }
    let u = svd
        .u
        .ok_or_else(|| MarkovLossSmileError::SingularCalibrationJacobian("missing U".into()))?;
    let vt = svd
        .v_t
        .ok_or_else(|| MarkovLossSmileError::SingularCalibrationJacobian("missing V^T".into()))?;
    let mut inv = DMatrix::zeros(p, p);
    for k in 0..p {
        let inv_s = 1.0 / svd.singular_values[k];
        for i in 0..p {
            for j in 0..p {
                inv[(i, j)] += vt[(k, i)] * inv_s * u[(j, k)];
            }
        }
    }
    Ok((inv, smax / smin))
}

/// Loss-aligned default-count knots `0 = nu_0 < nu_1 < ... < nu_{P-1} < N` for smooth
/// piecewise-linear log-intensity contagion $\ln a_k(n)$ (Lopatin & Misirpashaev 2008;
/// Cont & Minca 2013).
fn build_slice_default_knots(
    cum_losses: &[f64],
    detachments: &[f64],
    has_index: bool,
) -> MResult<Vec<usize>> {
    let n_pool = cum_losses.len() - 1;
    let knot_dets = if has_index {
        detachments
    } else {
        &detachments[..detachments.len() - 1]
    };
    let mut knots = Vec::with_capacity(knot_dets.len() + 1);
    knots.push(0usize);
    for &k in knot_dets {
        let edge = cum_losses
            .iter()
            .position(|&ln| ln >= k - 1e-14)
            .unwrap_or(n_pool)
            .min(n_pool - 1);
        if edge <= *knots.last().unwrap() {
            return Err(MarkovLossSmileError::InvalidInput(format!(
                "degenerate default-count knot at detachment {k:.4} (pool_size={n_pool})"
            )));
        }
        knots.push(edge);
    }
    Ok(knots)
}

/// Expand knot log-intensities via piecewise-linear interpolation in default count $n$,
/// flat beyond the highest knot $\nu_{P-1}$, exponentiated to $a_k(n) > 0$.
fn expand_pwlin_rates<S: MarkovScalar>(theta: &[S], knots: &[usize], pool_size: usize) -> Vec<S> {
    let mut rates = Vec::with_capacity(pool_size);
    let last_k = knots.len() - 1;
    for n in 0..pool_size {
        let log_a = if last_k == 0 || n >= knots[last_k] {
            theta[last_k]
        } else {
            let mut k = 0;
            while k + 1 < last_k && knots[k + 1] <= n {
                k += 1;
            }
            let w = (n - knots[k]) as f64 / (knots[k + 1] - knots[k]) as f64;
            theta[k] * (1.0 - w) + theta[k + 1] * w
        };
        rates.push(log_a.exp());
    }
    rates
}

fn evaluate_slice_targets_from_p<S: MarkovScalar>(
    p: &[S],
    cum_losses: &[S],
    sl: &MarkovEtlSliceTarget<S>,
    pool_size: usize,
    m: usize,
) -> (Vec<S>, Vec<S>) {
    let mut pmf = vec![S::zero(); pool_size + 1];
    for n in 0..=pool_size {
        pmf[n] = p[n * m..(n + 1) * m]
            .iter()
            .copied()
            .fold(S::zero(), |a, b| a + b);
    }
    let mut mvs = Vec::with_capacity(sl.num_targets());
    let mut res = Vec::with_capacity(sl.num_targets());
    for (&det, &tgt) in sl
        .detachments
        .iter()
        .zip(sl.base_expected_tranche_losses.iter())
    {
        let det_s = S::from_f64(det);
        let mv = pmf
            .iter()
            .zip(cum_losses.iter())
            .fold(S::zero(), |a, (&pn, &ln)| {
                a + pn * (if ln.val() <= det { ln } else { det_s })
            });
        mvs.push(mv);
        res.push(mv - tgt);
    }
    if let Some(tgt_el) = sl.index_expected_loss {
        let mv = pmf
            .iter()
            .zip(cum_losses.iter())
            .fold(S::zero(), |a, (&pn, &ln)| a + pn * ln);
        mvs.push(mv);
        res.push(mv - tgt_el);
    }
    (mvs, res)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_all_slice_targets<S: MarkovScalar>(
    base: &MarkovLossBaseSpec<S>,
    slices: &[MarkovEtlSliceTarget<S>],
    slice_knots: &[Vec<usize>],
    slice_grids: &[Vec<f64>],
    theta_flat: &[S],
    cfg: &MarkovLossSolverConfig,
) -> MResult<(Vec<S>, Vec<S>)> {
    let max_t = slices.last().unwrap().maturity.max(1.0);
    let spatial = build_spatial_discretization(&base.spread_factor, base.pool_size, max_t, cfg)?;
    let (_, cum_losses) = base.downturn_lgd.loss_schedule_inner(base.pool_size);
    let (n_pool, m) = (base.pool_size, spatial.x_grid.len());
    let mut p = spatial.init_state_vector(n_pool);
    let mut scratch = SweepScratch::new(p.len());
    let p_tot: usize = slices.iter().map(|s| s.num_targets()).sum();
    let (mut mvs, mut res, mut offset) =
        (Vec::with_capacity(p_tot), Vec::with_capacity(p_tot), 0usize);

    for (k, sl) in slices.iter().enumerate() {
        let p_k = sl.num_targets();
        let rates = expand_pwlin_rates(&theta_flat[offset..offset + p_k], &slice_knots[k], n_pool);
        offset += p_k;
        forward_slice_sweep(
            &spatial,
            &rates,
            n_pool,
            0,
            n_pool,
            &slice_grids[k],
            cfg.integrator,
            &mut p,
            &mut scratch,
        )?;
        let (mv_k, r_k) = evaluate_slice_targets_from_p(&p, &cum_losses, sl, n_pool, m);
        mvs.extend(mv_k);
        res.extend(r_k);
    }
    Ok((mvs, res))
}

struct SliceCalibrationCore<S: MarkovScalar> {
    calibrated_model: MarkovLossSmileModel<S>,
    knot_log_intensities: Vec<Vec<S>>,
    slice_default_knots: Vec<Vec<usize>>,
    model_targets: Vec<S>,
    residuals: Vec<S>,
    max_abs_error: S,
    rmse: S,
    diagnostics: Option<(f64, IftSystemSensitivity)>,
}

fn calibrate_slices_inner<S: MarkovScalar>(
    base: &MarkovLossBaseSpec<S>,
    slices: &[MarkovEtlSliceTarget<S>],
    cfg: &MarkovSliceCalibrationConfig,
    need_diagnostics: bool,
) -> MResult<SliceCalibrationCore<S>> {
    base.validate_inner()?;
    cfg.solver.validate_for_model(&base.spread_factor)?;
    if slices.is_empty()
        || cfg.max_iterations == 0
        || !cfg.residual_tol.is_finite()
        || cfg.residual_tol <= 0.0
        || !cfg.svd_rcond.is_finite()
        || cfg.svd_rcond <= 0.0
        || !cfg.log_rate_bounds.0.is_finite()
        || !cfg.log_rate_bounds.1.is_finite()
        || cfg.log_rate_bounds.1 <= cfg.log_rate_bounds.0
    {
        return Err(MarkovLossSmileError::InvalidInput(
            "invalid slice calibration inputs".into(),
        ));
    }
    if slices.len() > MAX_MARKOV_MATURITY_SLICES {
        return Err(MarkovLossSmileError::GridCapExceeded(format!(
            "slice count {} exceeds MAX_MARKOV_MATURITY_SLICES {}",
            slices.len(),
            MAX_MARKOV_MATURITY_SLICES
        )));
    }

    let base_f64 = base.map_scalar(|x| x.val());
    let (_, cum_losses_f64) = base_f64.downturn_lgd.loss_schedule_inner(base.pool_size);
    let l_max_f64 = cum_losses_f64[base.pool_size];
    let n_pool = base.pool_size;

    let (mut prev_t, mut p_tot) = (0.0_f64, 0usize);
    let mut slice_knots = Vec::with_capacity(slices.len());
    for sl in slices {
        if !sl.maturity.is_finite()
            || sl.maturity <= prev_t
            || sl.detachments.is_empty()
            || sl.detachments.len() != sl.base_expected_tranche_losses.len()
            || sl.detachments.iter().any(|k| !k.is_finite() || *k <= 0.0)
            || sl.detachments.windows(2).any(|w| w[1] <= w[0])
            || sl
                .base_expected_tranche_losses
                .iter()
                .any(|e| !e.all_lanes_finite() || e.val() <= 0.0)
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid slice target".into(),
            ));
        }
        let mut prev_e = 0.0_f64;
        for (&k, &e) in sl
            .detachments
            .iter()
            .zip(sl.base_expected_tranche_losses.iter())
        {
            if e.val() <= prev_e || e.val() >= k.min(l_max_f64) {
                return Err(MarkovLossSmileError::ArbitrageViolation(format!(
                    "base ETL {:.6e} violates strict bounds ({prev_e:.6e}, {:.6e}) at K={k}",
                    e.val(),
                    k.min(l_max_f64)
                )));
            }
            prev_e = e.val();
        }
        if let Some(el) = sl.index_expected_loss
            && (!el.all_lanes_finite() || el.val() <= prev_e || el.val() >= l_max_f64)
        {
            return Err(MarkovLossSmileError::ArbitrageViolation(format!(
                "index EL {:.6e} violates strict bounds ({prev_e:.6e}, {l_max_f64:.6e})",
                el.val()
            )));
        }
        slice_knots.push(build_slice_default_knots(
            &cum_losses_f64,
            &sl.detachments,
            sl.index_expected_loss.is_some(),
        )?);
        p_tot += sl.num_targets();
        prev_t = sl.maturity;
    }

    let max_t = slices.last().unwrap().maturity.max(1.0);
    let spatial_f64 =
        build_spatial_discretization(&base_f64.spread_factor, n_pool, max_t, &cfg.solver)?;
    let base_d8 = base.map_scalar(|x| Dual::<8>::from_value(x.val()));
    let spatial_d8 =
        build_spatial_discretization(&base_d8.spread_factor, n_pool, max_t, &cfg.solver)?;
    let (_, cum_losses_d8) = base_d8.downturn_lgd.loss_schedule_inner(n_pool);
    let slices_f64: Vec<_> = slices.iter().map(|s| s.map_scalar(|x| x.val())).collect();
    let slices_d8: Vec<_> = slices
        .iter()
        .map(|s| s.map_scalar(|x| Dual::<8>::from_value(x.val())))
        .collect();
    let m = spatial_f64.x_grid.len();

    let mut slice_grids = Vec::with_capacity(slices.len());
    let mut t_l = 0.0_f64;
    for sl in slices {
        slice_grids.push(build_time_grid(
            t_l,
            sl.maturity,
            &cfg.solver.extra_time_knots,
            cfg.solver.time_steps_per_year,
            None,
            &[],
        )?);
        t_l = sl.maturity;
    }

    // Slice-by-slice damped Levenberg–Marquardt + exact Newton solve on each square P_k x P_k slice.
    type PrimalSliceSolve = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<f64>>);
    let solve_primal_slices = |grids: &[Vec<f64>],
                               warm_start: Option<&[f64]>|
     -> MResult<PrimalSliceSolve> {
        let mut p_cur = spatial_f64.init_state_vector(n_pool);
        let mut scratch_f = SweepScratch::new(p_cur.len());
        let mut scratch_d8 = SweepScratch::new(p_cur.len());
        let mut theta_all = Vec::with_capacity(p_tot);
        let mut mvs_all = Vec::with_capacity(p_tot);
        let mut res_all = Vec::with_capacity(p_tot);
        let mut p_starts = Vec::with_capacity(slices.len());
        let (lo_b, hi_b) = cfg.log_rate_bounds;
        let mut prev_theta_last: Option<Vec<f64>> = None;
        let mut warm_offset = 0usize;

        for (k, sl_f) in slices_f64.iter().enumerate() {
            p_starts.push(p_cur.clone());
            let p_k = sl_f.num_targets();
            let knots = &slice_knots[k];
            // Check calendar no-arbitrage against start-of-slice ETLs.
            let (start_mvs, _) =
                evaluate_slice_targets_from_p(&p_cur, &cum_losses_f64, sl_f, n_pool, m);
            for (b, &mv0) in start_mvs.iter().enumerate() {
                let tgt = if b < sl_f.detachments.len() {
                    sl_f.base_expected_tranche_losses[b]
                } else {
                    sl_f.index_expected_loss.unwrap()
                };
                if tgt <= mv0 + 1e-14 {
                    return Err(MarkovLossSmileError::ArbitrageViolation(format!(
                        "calendar arbitrage at slice {k} target {b}: target {tgt:.6e} <= prior slice {mv0:.6e}"
                    )));
                }
            }

            let dt_slice = sl_f.maturity
                - if k == 0 {
                    0.0
                } else {
                    slices_f64[k - 1].maturity
                };
            let init_avg_hazard = ((sl_f.base_expected_tranche_losses[0] - start_mvs[0])
                / (dt_slice * (1.0 - base_f64.downturn_lgd.r_max).max(0.1)))
            .clamp(1e-5, 0.25);
            let pad = 0.5_f64.min(0.25 * (hi_b - lo_b));
            let mut theta_k: Vec<f64> = if let Some(ws) = warm_start {
                ws[warm_offset..warm_offset + p_k]
                    .iter()
                    .map(|&v| v.clamp(lo_b, hi_b))
                    .collect()
            } else if let Some(prev) = &prev_theta_last
                && prev.len() == p_k
            {
                prev.iter().map(|&v| v.clamp(lo_b, hi_b)).collect()
            } else {
                (0..p_k)
                    .map(|b| (init_avg_hazard.ln() + 0.6 * b as f64).clamp(lo_b + pad, hi_b - pad))
                    .collect()
            };
            warm_offset += p_k;

            let p_cur_d8: Vec<Dual<8>> = p_cur.iter().copied().map(Dual::from_value).collect();
            let eval_r_f = |th: &[f64],
                            scr: &mut SweepScratch<f64>|
             -> MResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
                let rates = expand_pwlin_rates(th, knots, n_pool);
                let mut p_tr = p_cur.clone();
                forward_slice_sweep(
                    &spatial_f64,
                    &rates,
                    n_pool,
                    0,
                    n_pool,
                    &grids[k],
                    cfg.solver.integrator,
                    &mut p_tr,
                    scr,
                )?;
                let (mv, r) =
                    evaluate_slice_targets_from_p(&p_tr, &cum_losses_f64, sl_f, n_pool, m);
                Ok((p_tr, mv, r))
            };

            let (_, _, mut r_cur) = eval_r_f(&theta_k, &mut scratch_f)?;
            let mut cost = 0.5 * r_cur.iter().map(|x| x * x).sum::<f64>();
            let mut damp = if warm_start.is_some() { 1e-8 } else { 1e-4 };

            for _ in 0..cfg.max_iterations {
                let r_inf = r_cur.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                if r_inf <= 1e-13 {
                    break;
                }
                let mut j_mat = DMatrix::zeros(p_k, p_k);
                for chunk_start in (0..p_k).step_by(8) {
                    let chunk_len = (p_k - chunk_start).min(8);
                    let th_d8: Vec<Dual<8>> = theta_k
                        .iter()
                        .enumerate()
                        .map(|(j, &v)| {
                            if j >= chunk_start && j < chunk_start + chunk_len {
                                Dual::variable(v, j - chunk_start)
                            } else {
                                Dual::from_value(v)
                            }
                        })
                        .collect();
                    let rates_d8 = expand_pwlin_rates(&th_d8, knots, n_pool);
                    let mut p_d = p_cur_d8.clone();
                    forward_slice_sweep(
                        &spatial_d8,
                        &rates_d8,
                        n_pool,
                        0,
                        n_pool,
                        &grids[k],
                        cfg.solver.integrator,
                        &mut p_d,
                        &mut scratch_d8,
                    )?;
                    let (_, r_chunk) = evaluate_slice_targets_from_p(
                        &p_d,
                        &cum_losses_d8,
                        &slices_d8[k],
                        n_pool,
                        m,
                    );
                    for (row, rv) in r_chunk.iter().enumerate() {
                        for (lane, &deriv) in rv.d.iter().take(chunk_len).enumerate() {
                            j_mat[(row, chunk_start + lane)] = deriv;
                        }
                    }
                }
                let r_vec = DVector::from_column_slice(&r_cur);
                let jtj = j_mat.transpose() * &j_mat;
                let grad = j_mat.transpose() * &r_vec;

                let mut accepted = false;
                for _ in 0..16 {
                    let step = if damp <= 1e-11 {
                        j_mat.clone().svd(true, true).solve(&(-&r_vec), 1e-14)
                    } else {
                        let mut lhs = jtj.clone();
                        for i in 0..p_k {
                            lhs[(i, i)] += damp * lhs[(i, i)].abs().max(1e-10);
                        }
                        lhs.svd(true, true).solve(&(-&grad), 1e-14)
                    };
                    let Ok(step) = step else {
                        damp = (damp * 10.0).min(1e10);
                        continue;
                    };
                    let max_s = step.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                    let scale = if max_s > 2.5 { 2.5 / max_s } else { 1.0 };
                    let th_try: Vec<f64> = theta_k
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (v + scale * step[i]).clamp(lo_b, hi_b))
                        .collect();
                    if let Ok((_, _, r_try)) = eval_r_f(&th_try, &mut scratch_f) {
                        let c_try = 0.5 * r_try.iter().map(|x| x * x).sum::<f64>();
                        if c_try < cost {
                            theta_k = th_try;
                            r_cur = r_try;
                            cost = c_try;
                            damp = (damp * 0.25).max(1e-13);
                            accepted = true;
                            break;
                        }
                    }
                    damp = (damp * 5.0).min(1e10);
                }
                if !accepted {
                    break;
                }
            }

            let (p_next, mv_fin, r_fin) = eval_r_f(&theta_k, &mut scratch_f)?;
            let max_rk = r_fin.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if !max_rk.is_finite() || max_rk > cfg.residual_tol {
                return Err(MarkovLossSmileError::ConvergenceFailure(format!(
                    "slice {k} calibration residual {max_rk:.3e} > tol {:.3e}",
                    cfg.residual_tol
                )));
            }
            p_cur = p_next;
            prev_theta_last = Some(theta_k.clone());
            theta_all.extend_from_slice(&theta_k);
            mvs_all.extend_from_slice(&mv_fin);
            res_all.extend_from_slice(&r_fin);
        }
        Ok((theta_all, mvs_all, res_all, p_starts))
    };

    let (mut theta_star, mut mvs_f64, mut res_f64, mut p_starts) =
        solve_primal_slices(&slice_grids, None)?;

    // Freeze CFL-refined grids at converged solution via shared 0..3 fixed-point loop.
    if let Some(cfl_cap) = cfg.solver.positivity_cfl_cap {
        let ((th_ref, mv_ref, rs_ref, ps_ref), grids_ref, _) = refine_cfl_fixed_point(
            (theta_star, mvs_f64, res_f64, p_starts),
            slice_grids,
            |(th_cur, _, _, _)| {
                let mut offset = 0usize;
                let cal_slices_f64: Vec<LocalIntensitySlice<f64>> = slices
                    .iter()
                    .enumerate()
                    .map(|(k, sl)| {
                        let p_k = sl.num_targets();
                        let rates = expand_pwlin_rates(
                            &th_cur[offset..offset + p_k],
                            &slice_knots[k],
                            n_pool,
                        );
                        offset += p_k;
                        LocalIntensitySlice {
                            maturity: sl.maturity,
                            rates_by_default_count: rates,
                        }
                    })
                    .collect();
                let cal_model_f64 = MarkovLossSmileModel {
                    pool_size: n_pool,
                    spread_factor: base_f64.spread_factor,
                    downturn_lgd: base_f64.downturn_lgd,
                    slices: cal_slices_f64,
                };
                let q_max = compute_q_max_by_slice(&cal_model_f64, &spatial_f64);
                let mut refined = Vec::with_capacity(slices.len());
                let mut tl = 0.0_f64;
                for sl in slices {
                    refined.push(build_time_grid(
                        tl,
                        sl.maturity,
                        &cfg.solver.extra_time_knots,
                        cfg.solver.time_steps_per_year,
                        Some(cfl_cap),
                        &q_max,
                    )?);
                    tl = sl.maturity;
                }
                Ok(refined)
            },
            |(prev_th, _, _, _), grids| solve_primal_slices(grids, Some(&prev_th)),
        )?;
        theta_star = th_ref;
        mvs_f64 = mv_ref;
        res_f64 = rs_ref;
        p_starts = ps_ref;
        slice_grids = grids_ref;
    }

    let any_active = base.spread_factor.has_active_lanes()
        || base.downturn_lgd.has_active_lanes()
        || slices.iter().any(|sl| sl.has_active_lanes());
    let th0: Vec<S> = theta_star.iter().copied().map(S::from_f64).collect();

    let (th_lifted, diagnostics) = if any_active || need_diagnostics {
        // Exact block-lower-triangular global Jacobian J_theta batched 8 columns at a time via Dual<8>.
        // Parameters in slice `src_k` affect only slices `dst_k >= src_k`, so each chunk starts
        // from the already-converged primal distribution `p_starts[src_k]`.
        let mut slice_offsets = Vec::with_capacity(slices.len() + 1);
        slice_offsets.push(0usize);
        for sl in slices {
            slice_offsets.push(slice_offsets.last().unwrap() + sl.num_targets());
        }
        let const_rates_d8: Vec<Vec<Dual<8>>> = slices
            .iter()
            .enumerate()
            .map(|(k, _)| {
                let th_k: Vec<Dual<8>> = theta_star[slice_offsets[k]..slice_offsets[k + 1]]
                    .iter()
                    .copied()
                    .map(Dual::from_value)
                    .collect();
                expand_pwlin_rates(&th_k, &slice_knots[k], n_pool)
            })
            .collect();
        let mut j_theta = DMatrix::zeros(p_tot, p_tot);
        let mut scratch_d8 = SweepScratch::new((n_pool + 1) * m);
        for src_k in 0..slices.len() {
            let col_base = slice_offsets[src_k];
            let p_k = slices[src_k].num_targets();
            let p_start_d8: Vec<Dual<8>> = p_starts[src_k]
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect();
            for chunk_start in (0..p_k).step_by(8) {
                let chunk_len = (p_k - chunk_start).min(8);
                let th_src: Vec<Dual<8>> = (0..p_k)
                    .map(|j| {
                        let v = theta_star[col_base + j];
                        if j >= chunk_start && j < chunk_start + chunk_len {
                            Dual::variable(v, j - chunk_start)
                        } else {
                            Dual::from_value(v)
                        }
                    })
                    .collect();
                let src_rates = expand_pwlin_rates(&th_src, &slice_knots[src_k], n_pool);
                let mut p_d = p_start_d8.clone();
                for dst_k in src_k..slices.len() {
                    let rates_ref = if dst_k == src_k {
                        &src_rates
                    } else {
                        &const_rates_d8[dst_k]
                    };
                    forward_slice_sweep(
                        &spatial_d8,
                        rates_ref,
                        n_pool,
                        0,
                        n_pool,
                        &slice_grids[dst_k],
                        cfg.solver.integrator,
                        &mut p_d,
                        &mut scratch_d8,
                    )?;
                    let (_, r_dst) = evaluate_slice_targets_from_p(
                        &p_d,
                        &cum_losses_d8,
                        &slices_d8[dst_k],
                        n_pool,
                        m,
                    );
                    let row_base = slice_offsets[dst_k];
                    for (row, rv) in r_dst.iter().enumerate() {
                        for (lane, &deriv) in rv.d.iter().take(chunk_len).enumerate() {
                            j_theta[(row_base + row, col_base + chunk_start + lane)] = deriv;
                        }
                    }
                }
            }
        }
        let (h_inv, cond_num) = svd_invert_guarded(&j_theta, cfg.svd_rcond)?;
        let diag = need_diagnostics.then(|| {
            (
                cond_num,
                IftSystemSensitivity::new(j_theta, -DMatrix::identity(p_tot, p_tot)),
            )
        });

        // 1-/2-/3-pass SVD-guarded centered Newton-IFT lift into <S: MarkovScalar>.
        let lifted = if any_active {
            let (_, r0) = evaluate_all_slice_targets(
                base,
                slices,
                &slice_knots,
                &slice_grids,
                &th0,
                &cfg.solver,
            )?;
            let th1 = centered_ift_newton_step(&th0, &r0, &h_inv);
            let th2 = if S::needs_second_order() {
                let (_, r1) = evaluate_all_slice_targets(
                    base,
                    slices,
                    &slice_knots,
                    &slice_grids,
                    &th1,
                    &cfg.solver,
                )?;
                centered_ift_newton_step(&th1, &r1, &h_inv)
            } else {
                th1
            };
            if S::needs_third_order() {
                let (_, r2) = evaluate_all_slice_targets(
                    base,
                    slices,
                    &slice_knots,
                    &slice_grids,
                    &th2,
                    &cfg.solver,
                )?;
                centered_ift_newton_step(&th2, &r2, &h_inv)
            } else {
                th2
            }
        } else {
            th0
        };
        (lifted, diag)
    } else {
        (th0, None)
    };
    if th_lifted.iter().any(|x| !x.all_lanes_finite()) {
        return Err(MarkovLossSmileError::NonFiniteResult(
            "non-finite lifted contagion knots".into(),
        ));
    }

    let (model_targets, residuals) = if any_active {
        evaluate_all_slice_targets(
            base,
            slices,
            &slice_knots,
            &slice_grids,
            &th_lifted,
            &cfg.solver,
        )?
    } else {
        (
            mvs_f64.into_iter().map(S::from_f64).collect(),
            res_f64.into_iter().map(S::from_f64).collect(),
        )
    };
    let (mut knot_log_intensities, mut cal_slices, mut offset) = (
        Vec::with_capacity(slices.len()),
        Vec::with_capacity(slices.len()),
        0usize,
    );
    for (k, sl) in slices.iter().enumerate() {
        let p_k = sl.num_targets();
        let slice_th = th_lifted[offset..offset + p_k].to_vec();
        cal_slices.push(LocalIntensitySlice {
            maturity: sl.maturity,
            rates_by_default_count: expand_pwlin_rates(&slice_th, &slice_knots[k], n_pool),
        });
        knot_log_intensities.push(slice_th);
        offset += p_k;
    }
    let (max_abs_error, rmse) = residual_max_and_rmse(&residuals);

    Ok(SliceCalibrationCore {
        calibrated_model: MarkovLossSmileModel {
            pool_size: base.pool_size,
            spread_factor: base.spread_factor,
            downturn_lgd: base.downturn_lgd,
            slices: cal_slices,
        },
        knot_log_intensities,
        slice_default_knots: slice_knots,
        model_targets,
        residuals,
        max_abs_error,
        rmse,
        diagnostics,
    })
}

/// Calibrate multi-maturity local contagion slices $a_k(n)$ on $[T_{k-1}, T_k]$ to index CDS
/// and CDO tranche ETL surfaces (including [`ArbitrageFreeEtlSurface`]), lifting exact 1st- and
/// 2nd-order `<T: Real>` sensitivities via SVD-guarded 1-/2-pass IFT and returning
/// [`IftSystemSensitivity`].
pub fn calibrate_markov_local_contagion_slices<T: Real>(
    base: &MarkovLossBaseSpec<T>,
    slices: &[MarkovEtlSliceTarget<T>],
    cfg: &MarkovSliceCalibrationConfig,
) -> MResult<MarkovSliceCalibrationReport<T>> {
    TapeScope::rollback_on_err(|| {
        let core = calibrate_slices_inner(base, slices, cfg, true)?;
        let (jacobian_condition_number, ift_sensitivity) = core.diagnostics.ok_or_else(|| {
            MarkovLossSmileError::NonFiniteResult("missing IFT calibration diagnostics".into())
        })?;
        Ok(MarkovSliceCalibrationReport {
            calibrated_model: core.calibrated_model,
            knot_log_intensities: core.knot_log_intensities,
            slice_default_knots: core.slice_default_knots,
            model_targets: core.model_targets,
            residuals: core.residuals,
            max_abs_error: core.max_abs_error,
            rmse: core.rmse,
            jacobian_condition_number,
            ift_sensitivity,
        })
    })
}

// ============================================================================
// 4. CDX Option Smile Calibration of (sigma_X, gamma_J) + Joint ETL Recalibration
// ============================================================================

/// Market CDX option quote used in [`calibrate_markov_cdx_option_smile`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkovCdxOptionQuote<T = f64> {
    pub side: MarkovOptionSide,
    pub strike_spread: T,
    pub target_price: T,
    pub weight: T,
}

trait QuoteOps<S: MarkovScalar> {
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovCdxOptionQuote<U>;
}

impl<S: MarkovScalar> QuoteOps<S> for MarkovCdxOptionQuote<S> {
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovCdxOptionQuote<U> {
        MarkovCdxOptionQuote {
            side: self.side,
            strike_spread: f(self.strike_spread),
            target_price: f(self.target_price),
            weight: f(self.weight),
        }
    }
}

/// Configuration for calibrating $(\sigma_X, \gamma_J)$ to multi-strike CDX option smiles
/// (optionally coupled with inner multi-maturity ETL slice recalibration).
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovSmileCalibrationConfig {
    pub slice_cfg: MarkovSliceCalibrationConfig,
    pub max_iterations: usize,
    pub residual_tol: f64,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub initial_lm_damping: f64,
    pub svd_rcond: f64,
    pub sigma_bounds: (f64, f64),
    pub jump_bounds: (f64, f64),
    pub calibrate_jump: bool,
}

impl Default for MarkovSmileCalibrationConfig {
    fn default() -> Self {
        Self {
            slice_cfg: MarkovSliceCalibrationConfig::default(),
            max_iterations: 40,
            residual_tol: 1e-10,
            grad_tol: 1e-10,
            step_tol: 1e-11,
            initial_lm_damping: 1e-3,
            svd_rcond: 1e-11,
            sigma_bounds: (1e-3, 3.0),
            jump_bounds: (0.0, 2.0),
            calibrate_jump: true,
        }
    }
}

/// Result of [`calibrate_markov_cdx_option_smile`].
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovSmileCalibrationReport<T = f64> {
    pub calibrated_model: MarkovLossSmileModel<T>,
    pub calibrated_volatility: T,
    pub calibrated_default_jump: T,
    pub model_option_prices: Vec<T>,
    pub option_residuals: Vec<T>,
    pub slice_max_abs_error: Option<T>,
    pub option_rmse: T,
    pub option_max_abs_error: T,
    pub iterations: usize,
    pub jacobian_condition_number: f64,
    pub ift_sensitivity: IftSystemSensitivity,
}

type SmileEvalResult<S> = (MarkovLossSmileModel<S>, Vec<S>, Vec<S>, Option<S>);

struct SmileProblemCtx<'a, S: MarkovScalar> {
    template: &'a MarkovLossSmileModel<S>,
    expiry: f64,
    payment_times: &'a [f64],
    accrual_fractions: &'a [f64],
    notional: S,
    include_fep: bool,
    settles_accrual: bool,
    quotes: &'a [MarkovCdxOptionQuote<S>],
    discount: &'a MarkovDiscountCurve<S>,
    etl_slices: Option<&'a [MarkovEtlSliceTarget<S>]>,
    cfg: &'a MarkovSmileCalibrationConfig,
}

impl<'a, S: MarkovScalar> SmileProblemCtx<'a, S> {
    fn eval_residuals(
        &self,
        phi: &[S],
        frozen_grid: Option<&[f64]>,
    ) -> MResult<SmileEvalResult<S>> {
        let mut model = self.template.clone();
        model.spread_factor.volatility = phi[0];
        if self.cfg.calibrate_jump {
            model.spread_factor.default_jump = phi[1];
        }
        let slice_err = if let Some(slices) = self.etl_slices {
            let base = MarkovLossBaseSpec {
                pool_size: model.pool_size,
                spread_factor: model.spread_factor,
                downturn_lgd: model.downturn_lgd,
            };
            let core = calibrate_slices_inner(&base, slices, &self.cfg.slice_cfg, false)?;
            model = core.calibrated_model;
            Some(core.max_abs_error)
        } else {
            None
        };

        let st = compute_cdx_expiry_state(
            &model,
            self.expiry,
            self.payment_times,
            self.accrual_fractions,
            self.include_fep,
            self.settles_accrual,
            self.discount,
            &self.cfg.slice_cfg.solver,
            true,
            frozen_grid,
        )?;
        let (mut prices, mut residuals) = (
            Vec::with_capacity(self.quotes.len()),
            Vec::with_capacity(self.quotes.len()),
        );
        for q in self.quotes {
            let (pay_exp, rec_exp) = cdx_option_expected_payoff(
                &st,
                model.pool_size,
                self.include_fep,
                q.strike_spread,
                None,
            );
            let exp_pay = if q.side == MarkovOptionSide::Payer {
                pay_exp
            } else {
                rec_exp
            };
            let price = self.notional * st.df_te * exp_pay;
            prices.push(price);
            residuals.push((price - q.target_price) * q.weight);
        }
        Ok((model, prices, residuals, slice_err))
    }
}

fn is_smile_phi_feasible(phi: &[f64], cfg: &MarkovSmileCalibrationConfig) -> bool {
    phi.iter().all(|x| x.is_finite())
        && phi[0] >= cfg.sigma_bounds.0
        && phi[0] <= cfg.sigma_bounds.1
        && (!cfg.calibrate_jump || (phi[1] >= cfg.jump_bounds.0 && phi[1] <= cfg.jump_bounds.1))
}

fn validate_smile_calibration_inputs<T: Real>(
    ctx: &SmileProblemCtx<'_, T>,
    p_dim: usize,
) -> MResult<()> {
    ctx.template.validate_inner()?;
    ctx.discount.validate_inner()?;
    if !ctx.expiry.is_finite() || ctx.expiry <= 0.0 {
        return Err(MarkovLossSmileError::InvalidInput(
            "CDX option expiry must be > 0".into(),
        ));
    }
    resolve_coupon_periods(ctx.expiry, ctx.payment_times, ctx.accrual_fractions)?;
    let cfg = ctx.cfg;
    if ctx.quotes.len() < p_dim
        || cfg.max_iterations == 0
        || !cfg.residual_tol.is_finite()
        || cfg.residual_tol <= 0.0
        || !cfg.grad_tol.is_finite()
        || cfg.grad_tol <= 0.0
        || !cfg.step_tol.is_finite()
        || cfg.step_tol < 0.0
        || !cfg.initial_lm_damping.is_finite()
        || cfg.initial_lm_damping <= 0.0
        || !cfg.svd_rcond.is_finite()
        || cfg.svd_rcond <= 0.0
        || !cfg.sigma_bounds.0.is_finite()
        || !cfg.sigma_bounds.1.is_finite()
        || cfg.sigma_bounds.0 <= 0.0
        || cfg.sigma_bounds.1 <= cfg.sigma_bounds.0
        || !cfg.jump_bounds.0.is_finite()
        || !cfg.jump_bounds.1.is_finite()
        || cfg.jump_bounds.0 < 0.0
        || cfg.jump_bounds.1 < cfg.jump_bounds.0
        || (cfg.calibrate_jump && cfg.jump_bounds.1 <= cfg.jump_bounds.0)
        || !ctx.notional.all_lanes_finite()
        || ctx.notional.val() <= 0.0
        || ctx.quotes.iter().any(|q| {
            !q.strike_spread.all_lanes_finite()
                || q.strike_spread.val() <= 0.0
                || !q.target_price.all_lanes_finite()
                || q.target_price.val() < 0.0
                || !q.weight.all_lanes_finite()
                || q.weight.val() <= 0.0
        })
    {
        return Err(MarkovLossSmileError::InvalidInput(
            "invalid CDX smile calibration inputs".into(),
        ));
    }
    Ok(())
}

struct SmilePrimalSolution {
    phi: Vec<f64>,
    model: MarkovLossSmileModel<f64>,
    h_opt: DMatrix<f64>,
    j_q: DMatrix<f64>,
    f_inf: f64,
    converged: bool,
    iterations: usize,
}

type SmileOptimalitySystem = (
    MarkovLossSmileModel<f64>,
    DVector<f64>,
    DMatrix<f64>,
    DMatrix<f64>,
);

fn vec_inf_norm(v: &DVector<f64>) -> f64 {
    if v.iter().any(|x| !x.is_finite()) {
        f64::NAN
    } else {
        v.iter().map(|x| x.abs()).fold(0.0, f64::max)
    }
}

fn eval_smile_optimality_system(
    ctx_d2: &SmileProblemCtx<'_, Dual2<2>>,
    quotes_f64: &[MarkovCdxOptionQuote<f64>],
    phi_v: &[f64],
    frozen_grid: Option<&[f64]>,
) -> MResult<SmileOptimalitySystem> {
    let p_dim = phi_v.len();
    let m = quotes_f64.len();
    let is_square = m == p_dim;
    let phi_d2: Vec<Dual2<2>> = phi_v
        .iter()
        .enumerate()
        .map(|(k, &v)| Dual2::variable(v, k))
        .collect();
    let (cal_m_d2, _, r_d2, _) = ctx_d2.eval_residuals(&phi_d2, frozen_grid)?;
    let (mut f_vec, mut h_mat, mut j_q) = (
        DVector::zeros(p_dim),
        DMatrix::zeros(p_dim, p_dim),
        DMatrix::zeros(p_dim, m),
    );
    if is_square {
        for i in 0..p_dim {
            f_vec[i] = Real::val(r_d2[i]);
            j_q[(i, i)] = -quotes_f64[i].weight;
            for k in 0..p_dim {
                h_mat[(i, k)] = r_d2[i].d1[k];
            }
        }
    } else {
        for k in 0..p_dim {
            f_vec[k] = (0..m).map(|i| r_d2[i].d1[k] * Real::val(r_d2[i])).sum();
            for i in 0..m {
                j_q[(k, i)] = -r_d2[i].d1[k] * quotes_f64[i].weight;
            }
            for l in 0..p_dim {
                h_mat[(k, l)] = (0..m)
                    .map(|i| r_d2[i].d1[k] * r_d2[i].d1[l] + Real::val(r_d2[i]) * r_d2[i].d2[k][l])
                    .sum();
            }
        }
    }
    Ok((cal_m_d2.map_scalar(Real::val), f_vec, h_mat, j_q))
}

fn solve_smile_primal_lm_and_newton(
    ctx_f: &SmileProblemCtx<'_, f64>,
    ctx_d1: &SmileProblemCtx<'_, Dual<2>>,
    ctx_d2: &SmileProblemCtx<'_, Dual2<2>>,
    mut phi: Vec<f64>,
    tol_check: f64,
    frozen_grid: Option<&[f64]>,
) -> MResult<SmilePrimalSolution> {
    let cfg = ctx_f.cfg;
    let p_dim = phi.len();
    let m = ctx_f.quotes.len();
    let (_, _, mut r_cur, _) = ctx_f.eval_residuals(&phi, frozen_grid)?;
    let mut cost = 0.5 * r_cur.iter().map(|x| x * x).sum::<f64>();
    let (mut damp, mut converged, mut iterations) =
        (cfg.initial_lm_damping.max(1e-8), false, 0usize);

    for iter in 0..cfg.max_iterations {
        iterations = iter + 1;
        let phi_d1: Vec<Dual<2>> = phi
            .iter()
            .enumerate()
            .map(|(k, &v)| Dual::variable(v, k))
            .collect();
        let (_, _, r_d1, _) = ctx_d1.eval_residuals(&phi_d1, frozen_grid)?;
        let mut j_mat = DMatrix::zeros(m, p_dim);
        let mut r_vec = DVector::zeros(m);
        for i in 0..m {
            r_vec[i] = Real::val(r_d1[i]);
            for k in 0..p_dim {
                j_mat[(i, k)] = r_d1[i].d[k];
            }
        }
        let grad = j_mat.transpose() * &r_vec;
        let r_inf = r_vec.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let g_inf = grad.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if r_inf <= cfg.residual_tol || g_inf <= cfg.grad_tol {
            converged = true;
            break;
        }
        let jtj = j_mat.transpose() * &j_mat;
        let (mut accepted, mut step_norm) = (false, 0.0_f64);
        for _ in 0..16 {
            let mut lhs = jtj.clone();
            for k in 0..p_dim {
                lhs[(k, k)] += damp * lhs[(k, k)].abs().max(1e-8);
            }
            let Ok(step) = lhs.svd(true, true).solve(&(-&grad), 1e-14) else {
                damp *= 10.0;
                continue;
            };
            let phi_try: Vec<f64> = phi.iter().enumerate().map(|(k, &v)| v + step[k]).collect();
            step_norm = step.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if !is_smile_phi_feasible(&phi_try, cfg) {
                damp *= 5.0;
                continue;
            }
            if let Ok((_, _, r_try, _)) = ctx_f.eval_residuals(&phi_try, frozen_grid) {
                let c_try = 0.5 * r_try.iter().map(|x| x * x).sum::<f64>();
                if c_try < cost {
                    phi = phi_try;
                    r_cur = r_try;
                    cost = c_try;
                    damp = (damp * 0.3).max(1e-12);
                    accepted = true;
                    break;
                }
            }
            damp = (damp * 5.0).min(1e12);
        }
        if !accepted {
            if g_inf <= cfg.grad_tol.max(1e-8) || r_inf <= cfg.residual_tol.max(1e-7) {
                converged = true;
            }
            break;
        }
        if step_norm <= cfg.step_tol
            && (r_cur.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) <= cfg.residual_tol.max(1e-6)
                || g_inf <= cfg.grad_tol.max(1e-8))
        {
            converged = true;
            break;
        }
    }

    let (mut cal_m_f, mut f_vec, mut h_opt, mut j_q) =
        eval_smile_optimality_system(ctx_d2, ctx_f.quotes, &phi, frozen_grid)?;
    let mut f_inf = vec_inf_norm(&f_vec);
    if f_inf.is_finite() && f_inf <= tol_check {
        converged = true;
    }
    for _ in 0..6 {
        if f_inf.is_finite() && f_inf <= 1e-13 {
            converged = true;
            break;
        }
        let Ok((h_inv, _)) = svd_invert_guarded(&h_opt, cfg.svd_rcond) else {
            break;
        };
        let delta = -h_inv * &f_vec;
        let mut improved = false;
        for &a in &[1.0_f64, 0.5, 0.25, 0.125] {
            let phi_try: Vec<f64> = phi
                .iter()
                .enumerate()
                .map(|(k, &v)| v + a * delta[k])
                .collect();
            if !is_smile_phi_feasible(&phi_try, cfg) {
                continue;
            }
            if let Ok((mt, ft, ht, jqt)) =
                eval_smile_optimality_system(ctx_d2, ctx_f.quotes, &phi_try, frozen_grid)
            {
                let ft_inf = vec_inf_norm(&ft);
                if ft_inf.is_finite() && ft_inf < f_inf {
                    (phi, cal_m_f, f_vec, h_opt, j_q, f_inf) = (phi_try, mt, ft, ht, jqt, ft_inf);
                    if f_inf <= tol_check {
                        converged = true;
                    }
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            break;
        }
    }

    Ok(SmilePrimalSolution {
        phi,
        model: cal_m_f,
        h_opt,
        j_q,
        f_inf,
        converged,
        iterations,
    })
}

fn lift_smile_params_ift<T: Real>(
    ctx: &SmileProblemCtx<'_, T>,
    phi: &[f64],
    h_inv: &DMatrix<f64>,
    frozen_grid: Option<&[f64]>,
) -> MResult<Vec<T>> {
    let p_dim = phi.len();
    let is_square = ctx.quotes.len() == p_dim;
    let phi0: Vec<T> = phi.iter().copied().map(T::from_f64).collect();
    let any_active = ctx.template.spread_factor.has_active_lanes()
        || ctx.template.downturn_lgd.has_active_lanes()
        || (ctx.etl_slices.is_none()
            && ctx.template.slices.iter().any(|sl| {
                sl.rates_by_default_count
                    .iter()
                    .any(|x| x.has_nonzero_derivative_lanes())
            }))
        || ctx.notional.has_nonzero_derivative_lanes()
        || ctx.quotes.iter().any(|q| {
            q.strike_spread.has_nonzero_derivative_lanes()
                || q.target_price.has_nonzero_derivative_lanes()
                || q.weight.has_nonzero_derivative_lanes()
        })
        || ctx.discount.has_active_lanes()
        || ctx
            .etl_slices
            .is_some_and(|sls| sls.iter().any(|sl| sl.has_active_lanes()));

    if !any_active {
        return Ok(phi0);
    }

    let tpl_j1 = ctx.template.map_scalar(Jet1::constant);
    let q_j1: Vec<_> = ctx
        .quotes
        .iter()
        .map(|q| q.map_scalar(Jet1::constant))
        .collect();
    let d_j1 = ctx.discount.map_scalar(Jet1::constant);
    let sl_j1: Option<Vec<_>> = ctx
        .etl_slices
        .map(|v| v.iter().map(|s| s.map_scalar(Jet1::constant)).collect());
    let ctx_j1 = SmileProblemCtx {
        template: &tpl_j1,
        expiry: ctx.expiry,
        payment_times: ctx.payment_times,
        accrual_fractions: ctx.accrual_fractions,
        notional: Jet1::constant(ctx.notional),
        include_fep: ctx.include_fep,
        settles_accrual: ctx.settles_accrual,
        quotes: &q_j1,
        discount: &d_j1,
        etl_slices: sl_j1.as_deref(),
        cfg: ctx.cfg,
    };

    let eval_opt_f = |phi_t: &[T]| -> MResult<Vec<T>> {
        if is_square {
            Ok(ctx.eval_residuals(phi_t, frozen_grid)?.2)
        } else {
            let mut out = Vec::with_capacity(p_dim);
            for k in 0..p_dim {
                let phi_j1: Vec<Jet1<T>> = phi_t
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        if j == k {
                            Jet1::variable(v)
                        } else {
                            Jet1::constant(v)
                        }
                    })
                    .collect();
                let (_, _, rj, _) = ctx_j1.eval_residuals(&phi_j1, frozen_grid)?;
                out.push(rj.iter().fold(T::zero(), |acc, r| acc + r.dv * r.v));
            }
            Ok(out)
        }
    };
    let phi1 = centered_ift_newton_step(&phi0, &eval_opt_f(&phi0)?, h_inv);
    let lifted = if T::needs_second_order() {
        centered_ift_newton_step(&phi1, &eval_opt_f(&phi1)?, h_inv)
    } else {
        phi1
    };
    if lifted.iter().any(|x| !x.all_lanes_finite()) {
        return Err(MarkovLossSmileError::NonFiniteResult(
            "non-finite lifted smile params".into(),
        ));
    }
    Ok(lifted)
}

/// Calibrate spread-factor volatility $\sigma_X$ and self-exciting default jump $\gamma_J$
/// to multi-strike CDX option prices via damped Levenberg–Marquardt + exact Newton optimality
/// polish, optionally recalibrating multi-maturity local contagion slices $a_k(n)$ at every step,
/// and lifting exact 1st- and 2nd-order `<T: Real>` sensitivities via SVD-guarded 1-/2-pass IFT.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_markov_cdx_option_smile<T: Real>(
    initial_model: &MarkovLossSmileModel<T>,
    expiry: f64,
    payment_times: &[f64],
    accrual_fractions: &[f64],
    notional: T,
    include_fep: bool,
    settles_accrual: bool,
    quotes: &[MarkovCdxOptionQuote<T>],
    discount: &MarkovDiscountCurve<T>,
    etl_slices: Option<&[MarkovEtlSliceTarget<T>]>,
    cfg: &MarkovSmileCalibrationConfig,
) -> MResult<MarkovSmileCalibrationReport<T>> {
    TapeScope::rollback_on_err(|| {
        let p_dim = if cfg.calibrate_jump { 2 } else { 1 };
        let ctx = SmileProblemCtx {
            template: initial_model,
            expiry,
            payment_times,
            accrual_fractions,
            notional,
            include_fep,
            settles_accrual,
            quotes,
            discount,
            etl_slices,
            cfg,
        };
        validate_smile_calibration_inputs(&ctx, p_dim)?;

        let tpl_f = initial_model.map_scalar(|x| x.val());
        let q_f: Vec<_> = quotes.iter().map(|q| q.map_scalar(|x| x.val())).collect();
        let d_f = discount.map_scalar(|x| x.val());
        let sl_f: Option<Vec<_>> =
            etl_slices.map(|v| v.iter().map(|s| s.map_scalar(|x| x.val())).collect());
        let not_f = notional.val();

        let tpl_d1 = initial_model.map_scalar(|x| Dual::<2>::from_value(x.val()));
        let q_d1: Vec<_> = quotes
            .iter()
            .map(|q| q.map_scalar(|x| Dual::<2>::from_value(x.val())))
            .collect();
        let d_d1 = discount.map_scalar(|x| Dual::<2>::from_value(x.val()));
        let sl_d1: Option<Vec<_>> = etl_slices.map(|v| {
            v.iter()
                .map(|s| s.map_scalar(|x| Dual::<2>::from_value(x.val())))
                .collect()
        });

        let tpl_d2 = initial_model.map_scalar(|x| Dual2::<2>::from_value(x.val()));
        let q_d2: Vec<_> = quotes
            .iter()
            .map(|q| q.map_scalar(|x| Dual2::<2>::from_value(x.val())))
            .collect();
        let d_d2 = discount.map_scalar(|x| Dual2::<2>::from_value(x.val()));
        let sl_d2: Option<Vec<_>> = etl_slices.map(|v| {
            v.iter()
                .map(|s| s.map_scalar(|x| Dual2::<2>::from_value(x.val())))
                .collect()
        });

        let ctx_f = SmileProblemCtx {
            template: &tpl_f,
            expiry,
            payment_times,
            accrual_fractions,
            notional: not_f,
            include_fep,
            settles_accrual,
            quotes: &q_f,
            discount: &d_f,
            etl_slices: sl_f.as_deref(),
            cfg,
        };
        let ctx_d1 = SmileProblemCtx {
            template: &tpl_d1,
            expiry,
            payment_times,
            accrual_fractions,
            notional: Dual::from_value(not_f),
            include_fep,
            settles_accrual,
            quotes: &q_d1,
            discount: &d_d1,
            etl_slices: sl_d1.as_deref(),
            cfg,
        };
        let ctx_d2 = SmileProblemCtx {
            template: &tpl_d2,
            expiry,
            payment_times,
            accrual_fractions,
            notional: Dual2::from_value(not_f),
            include_fep,
            settles_accrual,
            quotes: &q_d2,
            discount: &d_d2,
            etl_slices: sl_d2.as_deref(),
            cfg,
        };

        let phi_init = if cfg.calibrate_jump {
            vec![
                tpl_f.spread_factor.volatility,
                tpl_f.spread_factor.default_jump,
            ]
        } else {
            vec![tpl_f.spread_factor.volatility]
        };
        if !is_smile_phi_feasible(&phi_init, cfg) {
            return Err(MarkovLossSmileError::InvalidInput(
                "initial (sigma_X, gamma_J) out of bounds".into(),
            ));
        }

        let tol_check = if quotes.len() == p_dim {
            cfg.residual_tol.max(1e-12)
        } else {
            cfg.grad_tol.max(1e-12)
        };

        let mut sol =
            solve_smile_primal_lm_and_newton(&ctx_f, &ctx_d1, &ctx_d2, phi_init, tol_check, None)?;

        // Freeze the CFL-refined time grid at convergence via the shared 0..3 fixed-point loop
        // so primal calibration, IFT lifting, and `price_markov_cdx_option_smile` share the exact
        // positivity-preserving grid.
        let mut frozen_grid: Option<Vec<f64>> = None;
        if cfg.slice_cfg.solver.positivity_cfl_cap.is_some() {
            let maturity = *payment_times.last().unwrap();
            let mut extra = vec![expiry];
            extra.extend_from_slice(payment_times);
            let build_for_model =
                |m: &MarkovLossSmileModel<f64>, disable_cfl: bool| -> MResult<Vec<f64>> {
                    let spatial_f = build_spatial_discretization(
                        &m.spread_factor,
                        m.pool_size,
                        m.reference_horizon(maturity),
                        &cfg.slice_cfg.solver,
                    )?;
                    build_model_time_grid(
                        m,
                        &spatial_f,
                        maturity,
                        &extra,
                        &cfg.slice_cfg.solver,
                        disable_cfl,
                    )
                };
            let init_grid = build_for_model(&sol.model, true)?;
            let (sol_ref, grid_ref, refined_any) = refine_cfl_fixed_point(
                sol,
                init_grid,
                |s| build_for_model(&s.model, false),
                |prev, grid| {
                    let mut next = solve_smile_primal_lm_and_newton(
                        &ctx_f,
                        &ctx_d1,
                        &ctx_d2,
                        prev.phi,
                        tol_check,
                        Some(grid),
                    )?;
                    next.iterations += prev.iterations;
                    Ok(next)
                },
            )?;
            sol = sol_ref;
            if refined_any {
                frozen_grid = Some(grid_ref);
            }
        }

        if !sol.converged || !sol.f_inf.is_finite() || sol.f_inf > tol_check {
            return Err(MarkovLossSmileError::ConvergenceFailure(format!(
                "CDX smile calibration failed to converge (||F||_inf={:.3e})",
                sol.f_inf
            )));
        }

        let (h_inv, cond_num) = svd_invert_guarded(&sol.h_opt, cfg.svd_rcond)?;
        let ift_sensitivity = IftSystemSensitivity::new(sol.h_opt, sol.j_q);
        let phi_lifted = lift_smile_params_ift(&ctx, &sol.phi, &h_inv, frozen_grid.as_deref())?;

        let (cal_model, model_option_prices, option_residuals, slice_max_abs_error) =
            ctx.eval_residuals(&phi_lifted, frozen_grid.as_deref())?;
        let (option_max_abs_error, option_rmse) = residual_max_and_rmse(&option_residuals);

        Ok(MarkovSmileCalibrationReport {
            calibrated_model: cal_model,
            calibrated_volatility: phi_lifted[0],
            calibrated_default_jump: if cfg.calibrate_jump {
                phi_lifted[1]
            } else {
                initial_model.spread_factor.default_jump
            },
            model_option_prices,
            option_residuals,
            slice_max_abs_error,
            option_rmse,
            option_max_abs_error,
            iterations: sol.iterations,
            jacobian_condition_number: cond_num,
            ift_sensitivity,
        })
    })
}
