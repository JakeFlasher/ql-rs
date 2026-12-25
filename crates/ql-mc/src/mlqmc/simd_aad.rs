//! 8-Lane Portable-SIMD Reverse-Mode AAD (`ArenaTape<F64x8>`, `TapeVar8`,
//! `SimdTapeScope`, `SimdAdjointAccumulator`) for Multi-Asset Correlated GBM /
//! Local-Vol and Smooth-$C^2$ Andersen-QE Heston MLQMC.
//!
//! Records all market parameters (including differentiable lower-triangular
//! Cholesky correlations) ONCE in a prefix `0..mark`, then streams 8 QMC points
//! per chunk through the coupled level-$\ell$ stepper, propagating masked
//! adjoints back to `mark` and rewinding the tape after every chunk for
//! strictly constant $O(N_{\text{prefix}} + N_{\text{chunk}})$ peak tape memory.

use super::bridge::{
    HierarchicalSobolStream, HierarchicalSobolTree, derive_mlqmc_scramble_seed,
    shared_sobol_directions,
};
use super::gbm_local_vol::{
    GbmLocalVolMlqmcSpec, GbmWorkspace, MlqmcPayoff, TwoAssetBarrierPayoff,
    eval_gbm_coupled_sample, prepare_gbm_market_generic, prepare_payoff_generic,
};
use super::heston_qe::{
    HestonMlqmcPayoff, HestonMlqmcSpec, eval_heston_coupled_sample, prepare_heston_generic,
    validate_heston_payoff_generic,
};
use super::{MlqmcConfig, MlqmcError, MlqmcFixedAllocation, MlqmcScalar};
use ql_ad::{F64x8, SimdAdjointAccumulator, SimdTapeScope, TapeVar8};
use std::sync::Arc;

const SIMD_LANES: usize = 8;

/// Valuation, sampling standard error, first-order AAD Greeks, and constant-memory
/// tape diagnostics for 8-lane SIMD AAD multi-asset GBM / local-vol MLQMC.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcGbmSimdAadReport {
    pub price: f64,
    /// RQMC standard error across replicates (`0.0` when `replicates < 2`).
    pub standard_error: f64,
    /// Per-asset Deltas $\partial V / \partial S_{0,i}$.
    pub deltas: Vec<f64>,
    /// Per-asset Vegas $\partial V / \partial \sigma_i$.
    pub vegas: Vec<f64>,
    /// Per-asset dividend sensitivities $\partial V / \partial q_i$.
    pub div_sensitivities: Vec<f64>,
    /// Interest rate Rho $\partial V / \partial r$.
    pub rate_sensitivity: f64,
    /// Maturity sensitivity $\partial V / \partial T$.
    pub maturity_sensitivity: f64,
    /// Sensitivities $\partial V / \partial \rho_{ij}$ for the $d(d-1)/2$
    /// lower-triangular correlation pairs $(i > j)$ in row-major order,
    /// propagated through the differentiable Cholesky factor $L L^\top = \Sigma$.
    pub corr_lower_sensitivities: Vec<f64>,
    /// Tape operations recorded once in the shared market prefix (`0..mark`).
    pub prefix_ops: usize,
    /// Maximum tape length reached during streaming (constant in total path count).
    pub peak_tape_ops: usize,
    /// Total number of 8-lane QMC chunks swept.
    pub chunks_processed: usize,
}

/// Valuation, sampling standard error, first-order AAD Greeks, and tape
/// diagnostics for 8-lane SIMD AAD Smooth-$C^2$ Andersen-QE Heston MLQMC.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcHestonSimdAadReport {
    pub price: f64,
    pub standard_error: f64,
    pub delta: f64,
    pub dv0: f64,
    /// Initial-volatility sensitivity $\partial V / \partial \sqrt{v_0} = 2\sqrt{v_0}\,\partial V/\partial v_0$.
    pub vega: f64,
    pub dkappa: f64,
    pub dtheta: f64,
    pub dsigma_v: f64,
    pub drho: f64,
    pub drate: f64,
    pub ddiv: f64,
    pub dmaturity: f64,
    pub prefix_ops: usize,
    pub peak_tape_ops: usize,
    pub chunks_processed: usize,
}

fn map_payoff_to_tape8(payoff: &MlqmcPayoff<f64>) -> MlqmcPayoff<TapeVar8> {
    let c = TapeVar8::from_f64;
    match payoff {
        MlqmcPayoff::EuropeanCall { strike } => MlqmcPayoff::EuropeanCall { strike: c(*strike) },
        MlqmcPayoff::EuropeanPut { strike } => MlqmcPayoff::EuropeanPut { strike: c(*strike) },
        MlqmcPayoff::BasketCall { strike } => MlqmcPayoff::BasketCall { strike: c(*strike) },
        MlqmcPayoff::BasketPut { strike } => MlqmcPayoff::BasketPut { strike: c(*strike) },
        MlqmcPayoff::MargrabeExchange => MlqmcPayoff::MargrabeExchange,
        MlqmcPayoff::ArithmeticAsianCall { strike } => {
            MlqmcPayoff::ArithmeticAsianCall { strike: c(*strike) }
        }
        MlqmcPayoff::ArithmeticAsianPut { strike } => {
            MlqmcPayoff::ArithmeticAsianPut { strike: c(*strike) }
        }
        MlqmcPayoff::BasketDigitalCall { strike, payout } => MlqmcPayoff::BasketDigitalCall {
            strike: c(*strike),
            payout: c(*payout),
        },
        MlqmcPayoff::BasketDigitalPut { strike, payout } => MlqmcPayoff::BasketDigitalPut {
            strike: c(*strike),
            payout: c(*payout),
        },
        MlqmcPayoff::WorstOfDigitalCall { strikes, payout } => MlqmcPayoff::WorstOfDigitalCall {
            strikes: strikes.iter().map(|&k| c(k)).collect(),
            payout: c(*payout),
        },
        MlqmcPayoff::WorstOfDigitalPut { strikes, payout } => MlqmcPayoff::WorstOfDigitalPut {
            strikes: strikes.iter().map(|&k| c(k)).collect(),
            payout: c(*payout),
        },
        MlqmcPayoff::DownAndOutCall { strike, barrier } => MlqmcPayoff::DownAndOutCall {
            strike: c(*strike),
            barrier: c(*barrier),
        },
        MlqmcPayoff::UpAndOutCall { strike, barrier } => MlqmcPayoff::UpAndOutCall {
            strike: c(*strike),
            barrier: c(*barrier),
        },
        MlqmcPayoff::DownAndOutPut { strike, barrier } => MlqmcPayoff::DownAndOutPut {
            strike: c(*strike),
            barrier: c(*barrier),
        },
        MlqmcPayoff::UpAndOutPut { strike, barrier } => MlqmcPayoff::UpAndOutPut {
            strike: c(*strike),
            barrier: c(*barrier),
        },
        MlqmcPayoff::OutsideBarrierCall {
            strike,
            barrier,
            is_down,
        } => MlqmcPayoff::OutsideBarrierCall {
            strike: c(*strike),
            barrier: c(*barrier),
            is_down: *is_down,
        },
        MlqmcPayoff::TwoAssetContinuousBarrier {
            barriers,
            is_down,
            payoff: sub,
        } => MlqmcPayoff::TwoAssetContinuousBarrier {
            barriers: [c(barriers[0]), c(barriers[1])],
            is_down: *is_down,
            payoff: match sub {
                TwoAssetBarrierPayoff::NoTouchDigital { payout } => {
                    TwoAssetBarrierPayoff::NoTouchDigital { payout: c(*payout) }
                }
                TwoAssetBarrierPayoff::Asset0Call { strike } => {
                    TwoAssetBarrierPayoff::Asset0Call { strike: c(*strike) }
                }
                TwoAssetBarrierPayoff::BasketCall { strike } => {
                    TwoAssetBarrierPayoff::BasketCall { strike: c(*strike) }
                }
                TwoAssetBarrierPayoff::WorstOfCall { strike } => {
                    TwoAssetBarrierPayoff::WorstOfCall { strike: c(*strike) }
                }
            },
        },
    }
}

fn map_heston_payoff_to_tape8(payoff: &HestonMlqmcPayoff<f64>) -> HestonMlqmcPayoff<TapeVar8> {
    let c = TapeVar8::from_f64;
    match payoff {
        HestonMlqmcPayoff::EuropeanCall { strike } => {
            HestonMlqmcPayoff::EuropeanCall { strike: c(*strike) }
        }
        HestonMlqmcPayoff::EuropeanPut { strike } => {
            HestonMlqmcPayoff::EuropeanPut { strike: c(*strike) }
        }
        HestonMlqmcPayoff::DigitalCall { strike, payout } => HestonMlqmcPayoff::DigitalCall {
            strike: c(*strike),
            payout: c(*payout),
        },
        HestonMlqmcPayoff::DigitalPut { strike, payout } => HestonMlqmcPayoff::DigitalPut {
            strike: c(*strike),
            payout: c(*payout),
        },
        HestonMlqmcPayoff::ArithmeticAsianCall { strike } => {
            HestonMlqmcPayoff::ArithmeticAsianCall { strike: c(*strike) }
        }
        HestonMlqmcPayoff::DownAndOutCall { strike, barrier } => {
            HestonMlqmcPayoff::DownAndOutCall {
                strike: c(*strike),
                barrier: c(*barrier),
            }
        }
        HestonMlqmcPayoff::UpAndOutCall { strike, barrier } => HestonMlqmcPayoff::UpAndOutCall {
            strike: c(*strike),
            barrier: c(*barrier),
        },
    }
}

fn replicate_rqmc_variance(rep_means: &[f64]) -> (f64, f64) {
    let r = rep_means.len();
    let rf = r as f64;
    let mean = rep_means.iter().sum::<f64>() / rf;
    let var = if r >= 2 {
        rep_means
            .iter()
            .map(|&m| (m - mean) * (m - mean))
            .sum::<f64>()
            / (rf * (rf - 1.0))
    } else {
        0.0
    };
    (mean, var)
}

/// Prefix-checkpointed 8-lane SIMD reverse-mode AAD pricer for multi-asset
/// correlated GBM / local-volatility MLQMC.
///
/// Uses an isolated [`SimdTapeScope::guard`] so any caller-owned outer SIMD
/// tape is completely preserved on both `Ok` and `Err` (zero tape leaks).
pub fn try_price_and_greeks_gbm_mlqmc_simd_aad(
    spec: &GbmLocalVolMlqmcSpec<f64>,
    payoff: &MlqmcPayoff<f64>,
    alloc: &MlqmcFixedAllocation,
) -> Result<MlqmcGbmSimdAadReport, MlqmcError> {
    alloc.validate()?;
    let d = spec.spots.len();
    if d == 0 {
        return Err(MlqmcError::InvalidInput("spots must be non-empty"));
    }
    if spec.corr.len() != d * d {
        return Err(MlqmcError::DimensionMismatch {
            expected: d * d,
            actual: spec.corr.len(),
            context: "correlation matrix",
        });
    }
    // Pre-check all level dimensions before opening the SIMD tape.
    for level in 0..alloc.log2_points_per_level.len() {
        let _ = MlqmcConfig::check_dimension(d, spec.base_steps, level)?;
    }

    let _guard = SimdTapeScope::guard();

    // Record market prefix ONCE (0..mark).
    let spots_v: Vec<TapeVar8> = spec
        .spots
        .iter()
        .map(|&s| SimdTapeScope::input_splat(s))
        .collect();
    let vols_v: Vec<TapeVar8> = spec
        .vols
        .iter()
        .map(|&v| SimdTapeScope::input_splat(v))
        .collect();
    let divs_v: Vec<TapeVar8> = spec
        .dividends
        .iter()
        .map(|&q| SimdTapeScope::input_splat(q))
        .collect();
    let weights_v: Vec<TapeVar8> = spec
        .weights
        .iter()
        .map(|&w| TapeVar8::from_f64(w))
        .collect();
    let rate_v = SimdTapeScope::input_splat(spec.rate);
    let maturity_v = SimdTapeScope::input_splat(spec.maturity);

    let mut corr_lower_v = Vec::with_capacity(d * d.saturating_sub(1) / 2);
    let mut corr_v = vec![TapeVar8::zero(); d * d];
    for i in 0..d {
        corr_v[i * d + i] = TapeVar8::from_f64(spec.corr[i * d + i]);
        for j in 0..i {
            let v_ij = spec.corr[i * d + j];
            let v_ji = spec.corr[j * d + i];
            if !v_ij.is_finite() || !v_ji.is_finite() || (v_ij - v_ji).abs() > 1e-12 {
                return Err(MlqmcError::InvalidCorrelation(
                    "correlation matrix must be finite and symmetric",
                ));
            }
            let rho_var = SimdTapeScope::input_splat(0.5 * (v_ij + v_ji));
            corr_lower_v.push(rho_var);
            corr_v[i * d + j] = rho_var;
            corr_v[j * d + i] = rho_var;
        }
    }

    let market = prepare_gbm_market_generic(
        spots_v.clone(),
        vols_v.clone(),
        divs_v.clone(),
        weights_v,
        corr_v,
        rate_v,
        maturity_v,
        spec.base_steps,
        spec.scheme,
        spec.local_vol,
        spec.pre_integrate,
        SIMD_LANES,
    )?;
    let payoff_v = map_payoff_to_tape8(payoff);
    let prepared_payoff = prepare_payoff_generic(&market, &payoff_v, SIMD_LANES)?;

    SimdTapeScope::set_mark();
    let mut acc = SimdAdjointAccumulator::new();
    let prefix_ops = SimdTapeScope::with_active(|tape| {
        acc.reset_for_mark(tape);
        tape.mark()
    });
    let mut peak_tape_ops = prefix_ops;
    let mut chunks_processed = 0_usize;

    let mut ws = GbmWorkspace::<TapeVar8>::new(d);
    let mut level0_buf = vec![F64x8::splat(0.0); spec.base_steps * d];
    let mut total_price = 0.0;
    let mut total_var = 0.0;

    for (level, &m_l) in alloc.log2_points_per_level.iter().enumerate() {
        let dim = MlqmcConfig::check_dimension(d, spec.base_steps, level)?;
        let dirs = shared_sobol_directions(
            dim,
            alloc.sobol_family,
            alloc.direction_seed,
            alloc.scramble_mode,
        )?;
        let n_points = 1_u32 << m_l;
        let point_weight = 1.0 / ((alloc.replicates as f64) * (n_points as f64));
        let fine_steps = spec.base_steps << level;
        let coarse_steps = (level > 0).then(|| spec.base_steps << (level - 1));
        let mut fine_buf = vec![F64x8::splat(0.0); fine_steps * d];
        let mut coarse_buf = coarse_steps.map(|cs| vec![F64x8::splat(0.0); cs * d]);

        let mut rep_means = Vec::with_capacity(alloc.replicates);
        for r in 0..alloc.replicates {
            let scramble_seed = derive_mlqmc_scramble_seed(alloc.seed, level, r);
            let stream = HierarchicalSobolStream::from_shared_directions(
                Arc::clone(&dirs),
                alloc.sobol_family,
                alloc.direction_seed,
                scramble_seed,
                alloc.scramble_mode,
            )?;
            let mut tree =
                HierarchicalSobolTree::from_stream(spec.base_steps, level, d, 1.0, stream)?;

            let mut rep_sum = 0.0;
            let mut start = 0_u32;
            while start < n_points {
                let valid = ((n_points - start) as usize).min(SIMD_LANES);
                tree.sample_increments_batch8(
                    start,
                    valid,
                    &mut fine_buf,
                    coarse_buf.as_deref_mut(),
                    &mut level0_buf,
                )?;

                let out = eval_gbm_coupled_sample(
                    &market,
                    &prepared_payoff,
                    level,
                    &fine_buf,
                    coarse_buf.as_deref(),
                    &level0_buf,
                    valid,
                    &mut ws,
                );
                if !MlqmcScalar::all_lanes_finite(out, valid) {
                    return Err(MlqmcError::Numerical(
                        "non-finite SIMD lane in GBM MLQMC AAD evaluation",
                    ));
                }

                let vals = out.to_array();
                for &v in &vals[..valid] {
                    rep_sum += v;
                }

                let mut seed_arr = [0.0_f64; SIMD_LANES];
                seed_arr[..valid].fill(point_weight);
                SimdTapeScope::with_active(|tape| {
                    peak_tape_ops = peak_tape_ops.max(tape.len());
                    acc.try_propagate_to_mark_with_seed(tape, out, F64x8::from_array(seed_arr))
                        .map_err(MlqmcError::TapeError)
                })?;
                SimdTapeScope::rewind_to_mark();

                chunks_processed += 1;
                start += valid as u32;
            }
            rep_means.push(rep_sum / (n_points as f64));
        }
        let (lvl_mean, lvl_var) = replicate_rqmc_variance(&rep_means);
        total_price += lvl_mean;
        total_var += lvl_var;
    }

    // Finalize prefix sweep ONCE.
    SimdTapeScope::with_active(|tape| acc.propagate_mark_to_start(tape));
    let adj = acc.into_result();
    let g = |v: TapeVar8| adj.reduce_lanes_to_f64(v.idx);

    let deltas: Vec<f64> = spots_v.iter().map(|&v| g(v)).collect();
    let vegas: Vec<f64> = vols_v.iter().map(|&v| g(v)).collect();
    let div_sensitivities: Vec<f64> = divs_v.iter().map(|&v| g(v)).collect();
    let rate_sensitivity = g(rate_v);
    let maturity_sensitivity = g(maturity_v);
    let corr_lower_sensitivities: Vec<f64> = corr_lower_v.iter().map(|&v| g(v)).collect();

    if !total_price.is_finite()
        || !total_var.is_finite()
        || !rate_sensitivity.is_finite()
        || !maturity_sensitivity.is_finite()
        || deltas.iter().any(|v| !v.is_finite())
        || vegas.iter().any(|v| !v.is_finite())
        || div_sensitivities.iter().any(|v| !v.is_finite())
        || corr_lower_sensitivities.iter().any(|v| !v.is_finite())
    {
        return Err(MlqmcError::Numerical(
            "non-finite output in GBM MLQMC SIMD AAD report",
        ));
    }

    Ok(MlqmcGbmSimdAadReport {
        price: total_price,
        standard_error: total_var.sqrt(),
        deltas,
        vegas,
        div_sensitivities,
        rate_sensitivity,
        maturity_sensitivity,
        corr_lower_sensitivities,
        prefix_ops,
        peak_tape_ops,
        chunks_processed,
    })
}

/// Prefix-checkpointed 8-lane SIMD reverse-mode AAD pricer for Smooth-$C^2$
/// Andersen-QE Heston MLQMC.
///
/// Uses an isolated [`SimdTapeScope::guard`] so any outer SIMD tape is
/// preserved intact on both `Ok` and `Err` (zero tape leaks).
pub fn try_price_and_greeks_heston_mlqmc_simd_aad(
    spec: &HestonMlqmcSpec<f64>,
    payoff: &HestonMlqmcPayoff<f64>,
    alloc: &MlqmcFixedAllocation,
) -> Result<MlqmcHestonSimdAadReport, MlqmcError> {
    alloc.validate()?;
    let factors = if spec.use_conditional_pre_integration
        && matches!(
            payoff,
            HestonMlqmcPayoff::EuropeanCall { .. }
                | HestonMlqmcPayoff::EuropeanPut { .. }
                | HestonMlqmcPayoff::DigitalCall { .. }
                | HestonMlqmcPayoff::DigitalPut { .. }
        ) {
        1
    } else {
        2
    };
    for level in 0..alloc.log2_points_per_level.len() {
        let _ = MlqmcConfig::check_dimension(factors, spec.base_steps, level)?;
    }

    let _guard = SimdTapeScope::guard();

    let spot_v = SimdTapeScope::input_splat(spec.spot);
    let rate_v = SimdTapeScope::input_splat(spec.rate);
    let div_v = SimdTapeScope::input_splat(spec.dividend);
    let maturity_v = SimdTapeScope::input_splat(spec.maturity);
    let v0_v = SimdTapeScope::input_splat(spec.v0);
    let kappa_v = SimdTapeScope::input_splat(spec.kappa);
    let theta_v = SimdTapeScope::input_splat(spec.theta);
    let sigma_v_v = SimdTapeScope::input_splat(spec.sigma_v);
    let rho_v = SimdTapeScope::input_splat(spec.rho);

    let heston = prepare_heston_generic(
        spot_v,
        rate_v,
        div_v,
        maturity_v,
        v0_v,
        kappa_v,
        theta_v,
        sigma_v_v,
        rho_v,
        spec.base_steps,
        spec.integrated_var_rule,
        spec.use_conditional_pre_integration,
        spec.antithetic_fine_pair,
        SIMD_LANES,
    )?;
    let payoff_v = map_heston_payoff_to_tape8(payoff);
    validate_heston_payoff_generic(&payoff_v, SIMD_LANES)?;

    SimdTapeScope::set_mark();
    let mut acc = SimdAdjointAccumulator::new();
    let prefix_ops = SimdTapeScope::with_active(|tape| {
        acc.reset_for_mark(tape);
        tape.mark()
    });
    let mut peak_tape_ops = prefix_ops;
    let mut chunks_processed = 0_usize;

    let mut level0_buf = vec![F64x8::splat(0.0); spec.base_steps * factors];
    let mut total_price = 0.0;
    let mut total_var = 0.0;

    for (level, &m_l) in alloc.log2_points_per_level.iter().enumerate() {
        let dim = MlqmcConfig::check_dimension(factors, spec.base_steps, level)?;
        let dirs = shared_sobol_directions(
            dim,
            alloc.sobol_family,
            alloc.direction_seed,
            alloc.scramble_mode,
        )?;
        let n_points = 1_u32 << m_l;
        let point_weight = 1.0 / ((alloc.replicates as f64) * (n_points as f64));
        let fine_steps = spec.base_steps << level;
        let coarse_steps = (level > 0).then(|| spec.base_steps << (level - 1));
        let mut fine_buf = vec![F64x8::splat(0.0); fine_steps * factors];
        let mut coarse_buf = coarse_steps.map(|cs| vec![F64x8::splat(0.0); cs * factors]);

        let mut rep_means = Vec::with_capacity(alloc.replicates);
        for r in 0..alloc.replicates {
            let scramble_seed = derive_mlqmc_scramble_seed(alloc.seed, level, r);
            let stream = HierarchicalSobolStream::from_shared_directions(
                Arc::clone(&dirs),
                alloc.sobol_family,
                alloc.direction_seed,
                scramble_seed,
                alloc.scramble_mode,
            )?;
            let mut tree =
                HierarchicalSobolTree::from_stream(spec.base_steps, level, factors, 1.0, stream)?;

            let mut rep_sum = 0.0;
            let mut start = 0_u32;
            while start < n_points {
                let valid = ((n_points - start) as usize).min(SIMD_LANES);
                tree.sample_increments_batch8(
                    start,
                    valid,
                    &mut fine_buf,
                    coarse_buf.as_deref_mut(),
                    &mut level0_buf,
                )?;
                let out = eval_heston_coupled_sample(
                    &heston,
                    &payoff_v,
                    level,
                    factors,
                    &fine_buf,
                    coarse_buf.as_deref(),
                    valid,
                )?;
                if !MlqmcScalar::all_lanes_finite(out, valid) {
                    return Err(MlqmcError::Numerical(
                        "non-finite SIMD lane in Heston MLQMC AAD evaluation",
                    ));
                }

                let vals = out.to_array();
                for &v in &vals[..valid] {
                    rep_sum += v;
                }

                let mut seed_arr = [0.0_f64; SIMD_LANES];
                seed_arr[..valid].fill(point_weight);
                SimdTapeScope::with_active(|tape| {
                    peak_tape_ops = peak_tape_ops.max(tape.len());
                    acc.try_propagate_to_mark_with_seed(tape, out, F64x8::from_array(seed_arr))
                        .map_err(MlqmcError::TapeError)
                })?;
                SimdTapeScope::rewind_to_mark();

                chunks_processed += 1;
                start += valid as u32;
            }
            rep_means.push(rep_sum / (n_points as f64));
        }
        let (lvl_mean, lvl_var) = replicate_rqmc_variance(&rep_means);
        total_price += lvl_mean;
        total_var += lvl_var;
    }

    SimdTapeScope::with_active(|tape| acc.propagate_mark_to_start(tape));
    let adj = acc.into_result();
    let g = |v: TapeVar8| adj.reduce_lanes_to_f64(v.idx);

    let delta = g(spot_v);
    let dv0 = g(v0_v);
    let vega = if spec.v0 > 0.0 {
        2.0 * spec.v0.sqrt() * dv0
    } else {
        0.0
    };
    let dkappa = g(kappa_v);
    let dtheta = g(theta_v);
    let dsigma_v = g(sigma_v_v);
    let drho = g(rho_v);
    let drate = g(rate_v);
    let ddiv = g(div_v);
    let dmaturity = g(maturity_v);

    if ![
        total_price,
        total_var,
        delta,
        dv0,
        vega,
        dkappa,
        dtheta,
        dsigma_v,
        drho,
        drate,
        ddiv,
        dmaturity,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(MlqmcError::Numerical(
            "non-finite output in Heston MLQMC SIMD AAD report",
        ));
    }

    Ok(MlqmcHestonSimdAadReport {
        price: total_price,
        standard_error: total_var.sqrt(),
        delta,
        dv0,
        vega,
        dkappa,
        dtheta,
        dsigma_v,
        drho,
        drate,
        ddiv,
        dmaturity,
        prefix_ops,
        peak_tape_ops,
        chunks_processed,
    })
}
