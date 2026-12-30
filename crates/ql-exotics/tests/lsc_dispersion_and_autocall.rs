//! Comprehensive integration verification suite for Multi-Asset Local-Stochastic
//! Correlation (`LSC`) Joint Index–Constituent Smile Calibration, Nonlinear Dispersion /
//! Realized-Correlation Options, and Worst-Of Autocallable / Barrier 8-Lane
//! `ArenaTape<F64x8>` SIMD-AAD Engine.

use ql_ad::{Dual, Dual2, Real, SimdTapeScope, TapeScope, TapeVar};
use ql_exotics::{
    C2PchipSlice, ChoiConfig, DispersionIndexInput, DispersionPayoffKind, DispersionSwapSpec,
    GuyonParticleConfig, GuyonParticleLscCalibrator, LangnauCalibrationConfig,
    LangnauQuantileLcCalibrator, LscAutocallStyle, LscBasketEuropeanSpec, LscCalibratedModel,
    LscDispersionMetric, LscDispersionOptionSpec, LscExoticError, LscExoticPayoff, LscJacobiParams,
    LscLocalCorrelationGrid, LscMarketSpec, LscMcConfig, LscPathGenerator, LscPayoffPosition,
    LscRateSchedule, LscRealizedCorrConvention, LscRealizedCorrelationSpec, LscSmileSurface,
    LscWorstOfAutocallSpec, LscWorstOfBarrierKind, LscWorstOfBarrierSpec, MAX_LSC_PARTICLES,
    MAX_LSC_PATHS, PairwisePosition, RainbowKind, StulzRainbowEngine, WorstOfAutocallableSpec,
    price_dispersion_swap, price_worst_of_autocallable_aad, try_price_choi_basket,
    try_price_lsc_exotic_generic, try_price_lsc_exotic_primal_simd,
    try_price_lsc_exotic_scalar_aad, try_price_lsc_exotic_simd_aad,
};
use ql_instruments::OptionType;
use ql_vol::implied_black_vol;

fn equicorr_matrix(d: usize, rho: f64) -> Vec<Vec<f64>> {
    (0..d)
        .map(|i| (0..d).map(|j| if i == j { 1.0 } else { rho }).collect())
        .collect()
}

fn realistic_skewed_4asset_market(jacobi: LscJacobiParams<f64>) -> LscMarketSpec<f64> {
    let spots = vec![100.0, 100.0, 100.0, 100.0];
    let index_weights = vec![0.25, 0.25, 0.25, 0.25];
    let div_yields = vec![0.01, 0.015, 0.005, 0.02];
    let constituent_surfaces = vec![
        LscSmileSurface::ParametricSmile {
            atm_vol: 0.26,
            skew: -0.045,
            convexity: 0.025,
            wing_scale: 0.55,
        },
        LscSmileSurface::ParametricSmile {
            atm_vol: 0.28,
            skew: -0.050,
            convexity: 0.030,
            wing_scale: 0.55,
        },
        LscSmileSurface::ParametricSmile {
            atm_vol: 0.24,
            skew: -0.040,
            convexity: 0.020,
            wing_scale: 0.55,
        },
        LscSmileSurface::ParametricSmile {
            atm_vol: 0.30,
            skew: -0.055,
            convexity: 0.030,
            wing_scale: 0.55,
        },
    ];
    let base_correlation = vec![
        vec![1.0, 0.20, 0.15, 0.18],
        vec![0.20, 1.0, 0.22, 0.16],
        vec![0.15, 0.22, 1.0, 0.25],
        vec![0.18, 0.16, 0.25, 1.0],
    ];
    LscMarketSpec {
        spots,
        index_weights,
        rate: LscRateSchedule::Flat(0.03),
        div_yields,
        constituent_surfaces,
        base_correlation,
        lambda_max: 0.92,
        jacobi,
    }
}

fn realistic_index_smile() -> LscSmileSurface<f64> {
    // At base corr ~0.19, index vol ~16.5%; at lambda=0.92, index vol ~26.2%.
    // This index smile sits cleanly inside the attainable correlation band with steeper skew.
    LscSmileSurface::ParametricSmile {
        atm_vol: 0.205,
        skew: -0.052,
        convexity: 0.024,
        wing_scale: 0.55,
    }
}

// =============================================================================
// Flat-Vol Constant-Rho Degeneracy vs Independent Engines
// =============================================================================

#[test]
fn test_degeneracy_worst_of_autocallable_matches_legacy_spec() {
    let spots = vec![100.0, 105.0, 95.0];
    let vols = vec![0.24, 0.28, 0.22];
    let divs = vec![0.01, 0.015, 0.005];
    let rate = 0.035;
    let corr = vec![
        vec![1.0, 0.45, 0.30],
        vec![0.45, 1.0, 0.50],
        vec![0.30, 0.50, 1.0],
    ];
    let obs_times = vec![0.5, 1.0, 1.5, 2.0];
    let autocall_barriers = vec![1.05, 1.00, 0.95, 0.90];
    let redemption_bonuses = vec![0.02, 0.02, 0.02, 0.02];
    let coupon_barriers = vec![0.75, 0.75, 0.75, 0.75];
    let coupon_rates = vec![0.04, 0.04, 0.04, 0.04];

    let legacy_spec = WorstOfAutocallableSpec {
        notional: 100.0,
        spots: spots.clone(),
        vols: vols.clone(),
        divs: divs.clone(),
        rate,
        correlation: corr.clone(),
        observation_times: obs_times.clone(),
        autocall_barriers: autocall_barriers.clone(),
        redemption_bonuses: redemption_bonuses.clone(),
        coupon_barriers: coupon_barriers.clone(),
        coupon_rates: coupon_rates.clone(),
        memory_coupon: true,
        knock_in_barrier: 0.65,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        smoothing_half_width: 0.025,
        smooth_min_temp: 0.01,
    };
    let legacy = price_worst_of_autocallable_aad(&legacy_spec, 80_000, 8, 777)
        .expect("legacy autocallable pricing succeeds");

    let market = LscMarketSpec {
        spots: spots.clone(),
        index_weights: vec![1.0 / 3.0; 3],
        rate: LscRateSchedule::Flat(rate),
        div_yields: divs,
        constituent_surfaces: vols.into_iter().map(LscSmileSurface::Flat).collect(),
        base_correlation: corr,
        lambda_max: 0.95,
        jacobi: LscJacobiParams::deterministic(),
    };
    let model = LscCalibratedModel::constant_correlation(market).expect("constant corr model");
    let payoff = LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
        notional: 100.0,
        initial_fixings: spots,
        observation_times: obs_times,
        style: LscAutocallStyle::PhoenixMemory {
            autocall_barriers,
            redemption_bonuses,
            coupon_barriers,
            coupon_rates,
            memory_coupon: true,
        },
        knock_in_barrier: 0.65,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        barrier_smoothing_eps: 0.025,
        smooth_min_temp: 0.01,
    });
    let mc = LscMcConfig {
        n_paths: 80_000,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 901 },
    };
    let simd = try_price_lsc_exotic_simd_aad(&model, &payoff, &mc).expect("SIMD autocall pricing");

    let combined_se = (legacy.stderr.powi(2) + simd.std_error.powi(2)).sqrt();
    let price_diff = (simd.price - legacy.price).abs();
    assert!(
        price_diff < 4.0 * combined_se + 0.15,
        "LSC degenerate PhoenixMemory {} vs legacy {} (diff={price_diff}, se={combined_se})",
        simd.price,
        legacy.price
    );

    for i in 0..3 {
        assert!(
            (simd.greeks.spot_deltas[i] - legacy.spot_deltas[i]).abs() < 0.04,
            "spot delta[{i}] mismatch: simd={} legacy={}",
            simd.greeks.spot_deltas[i],
            legacy.spot_deltas[i]
        );
        assert!(
            (simd.greeks.constituent_parallel_vegas[i] - legacy.vegas[i]).abs() < 2.5,
            "vega[{i}] mismatch: simd={} legacy={}",
            simd.greeks.constituent_parallel_vegas[i],
            legacy.vegas[i]
        );
    }
    assert!(
        (simd.greeks.rate_rho - legacy.rate_rho).abs() < 3.0,
        "rate rho mismatch: simd={} legacy={}",
        simd.greeks.rate_rho,
        legacy.rate_rho
    );
    for i in 0..3 {
        for j in 0..i {
            assert!(
                (simd.greeks.corr_cega[i][j] - legacy.corr_cega[i][j]).abs() < 1.5,
                "corr cega[{i}][{j}] mismatch: simd={} legacy={}",
                simd.greeks.corr_cega[i][j],
                legacy.corr_cega[i][j]
            );
        }
    }
}

#[test]
fn test_degeneracy_two_asset_worst_of_matches_stulz_rainbow_and_inout_parity() {
    let (s1, s2, k, r, q1, q2, v1, v2, rho, t) =
        (100.0, 105.0, 95.0, 0.04, 0.01, 0.02, 0.25, 0.30, 0.55, 1.25);
    let market = LscMarketSpec {
        spots: vec![s1, s2],
        index_weights: vec![0.5, 0.5],
        rate: LscRateSchedule::Flat(r),
        div_yields: vec![q1, q2],
        constituent_surfaces: vec![LscSmileSurface::Flat(v1), LscSmileSurface::Flat(v2)],
        base_correlation: equicorr_matrix(2, rho),
        lambda_max: 0.95,
        jacobi: LscJacobiParams::deterministic(),
    };
    let model = LscCalibratedModel::constant_correlation(market).unwrap();
    let mc = LscMcConfig {
        n_paths: 48_000,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 2026 },
    };

    for (opt_type, rainbow_kind) in [
        (OptionType::Call, RainbowKind::CallOnMin),
        (OptionType::Put, RainbowKind::PutOnMin),
    ] {
        let exact_stulz =
            StulzRainbowEngine::price(s1, s2, k, r, q1, q2, v1, v2, rho, t, rainbow_kind);
        let vanilla = LscExoticPayoff::WorstOfBarrier(LscWorstOfBarrierSpec {
            notional: 1.0,
            initial_fixings: vec![1.0, 1.0],
            option_type: opt_type,
            barrier_kind: LscWorstOfBarrierKind::Vanilla,
            strike: k,
            barrier: 75.0,
            rebate: 0.0,
            monitoring_times: vec![t],
            barrier_smoothing_eps: 0.0,
            smooth_min_temp: 0.0,
        });
        let (mc_price, mc_se, _) = try_price_lsc_exotic_primal_simd(&model, &vanilla, &mc).unwrap();
        assert!(
            (mc_price - exact_stulz).abs() < 3.5 * mc_se + 0.05,
            "Stulz {opt_type:?} mismatch: mc={mc_price} exact={exact_stulz} se={mc_se}"
        );
    }

    // Exact pathwise In-Out parity (DownAndIn + DownAndOut == Vanilla, UpAndIn + UpAndOut == Vanilla).
    let monitoring = vec![0.25, 0.5, 0.75, 1.0, t];
    let make_barrier = |kind| {
        LscExoticPayoff::WorstOfBarrier(LscWorstOfBarrierSpec {
            notional: 1.0,
            initial_fixings: vec![1.0, 1.0],
            option_type: OptionType::Call,
            barrier_kind: kind,
            strike: 95.0,
            barrier: 80.0,
            rebate: 0.0,
            monitoring_times: monitoring.clone(),
            barrier_smoothing_eps: 0.5,
            smooth_min_temp: 0.05,
        })
    };
    let mc_parity = LscMcConfig {
        n_paths: 1_024,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 33 },
    };
    let (p_van, _, _) = try_price_lsc_exotic_primal_simd(
        &model,
        &make_barrier(LscWorstOfBarrierKind::Vanilla),
        &mc_parity,
    )
    .unwrap();
    let (p_di, _, _) = try_price_lsc_exotic_primal_simd(
        &model,
        &make_barrier(LscWorstOfBarrierKind::DownAndIn),
        &mc_parity,
    )
    .unwrap();
    let (p_do, _, _) = try_price_lsc_exotic_primal_simd(
        &model,
        &make_barrier(LscWorstOfBarrierKind::DownAndOut),
        &mc_parity,
    )
    .unwrap();
    assert!(
        (p_di + p_do - p_van).abs() < 1e-12,
        "Down In-Out parity failed: {p_di} + {p_do} vs {p_van}"
    );
    let (p_ui, _, _) = try_price_lsc_exotic_primal_simd(
        &model,
        &make_barrier(LscWorstOfBarrierKind::UpAndIn),
        &mc_parity,
    )
    .unwrap();
    let (p_uo, _, _) = try_price_lsc_exotic_primal_simd(
        &model,
        &make_barrier(LscWorstOfBarrierKind::UpAndOut),
        &mc_parity,
    )
    .unwrap();
    assert!(
        (p_ui + p_uo - p_van).abs() < 1e-12,
        "Up In-Out parity failed: {p_ui} + {p_uo} vs {p_van}"
    );
}

#[test]
fn test_degeneracy_basket_matches_choi_basket() {
    let spots = vec![100.0, 80.0, 120.0, 90.0];
    let weights = vec![0.30, 0.25, 0.20, 0.25];
    let vols = vec![0.22, 0.28, 0.20, 0.32];
    let divs = vec![0.01, 0.02, 0.005, 0.015];
    let rate = 0.03;
    let maturity = 1.5;
    let corr = vec![
        vec![1.0, 0.50, 0.35, 0.40],
        vec![0.50, 1.0, 0.45, 0.30],
        vec![0.35, 0.45, 1.0, 0.55],
        vec![0.40, 0.30, 0.55, 1.0],
    ];
    let fwds: Vec<f64> = (0..4)
        .map(|i| spots[i] * ((rate - divs[i]) * maturity).exp())
        .collect();
    let cov: Vec<Vec<f64>> = (0..4)
        .map(|i| {
            (0..4)
                .map(|j| vols[i] * vols[j] * corr[i][j] * maturity)
                .collect()
        })
        .collect();
    let df = (-rate * maturity).exp();

    let market = LscMarketSpec {
        spots,
        index_weights: weights.clone(),
        rate: LscRateSchedule::Flat(rate),
        div_yields: divs,
        constituent_surfaces: vols.into_iter().map(LscSmileSurface::Flat).collect(),
        base_correlation: corr,
        lambda_max: 0.95,
        jacobi: LscJacobiParams::deterministic(),
    };
    let model = LscCalibratedModel::constant_correlation(market).unwrap();
    let mc = LscMcConfig {
        n_paths: 48_000,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 101 },
    };

    for (strike, kind) in [
        (90.0, OptionType::Put),
        (100.0, OptionType::Call),
        (110.0, OptionType::Call),
    ] {
        let choi = try_price_choi_basket(
            &fwds,
            &weights,
            &cov,
            strike,
            df,
            kind,
            ChoiConfig::default(),
        )
        .expect("Choi basket succeeds");
        let payoff = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
            notional: 1.0,
            option_type: kind,
            strike,
            maturity,
            simulation_times: None,
            single_asset_index: None,
        });
        let (mc_price, mc_se, _) = try_price_lsc_exotic_primal_simd(&model, &payoff, &mc).unwrap();
        assert!(
            (mc_price - choi.price).abs() < 3.5 * mc_se + 0.03,
            "Choi basket K={strike} {kind:?} mismatch: mc={mc_price} choi={} se={mc_se}",
            choi.price
        );
    }
}

// =============================================================================
// Constituent Marginal Invariance & Index Smile Calibration
// =============================================================================

#[test]
fn test_constituent_marginal_invariance_across_lambda_xi_eta() {
    let maturity = 1.0;
    let base_market = realistic_skewed_4asset_market(LscJacobiParams::deterministic());
    let mc = LscMcConfig {
        n_paths: 65_536,
        substeps_per_obs: 40,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 4242 },
    };

    // Build 4 distinct correlation regimes (constant low corr, high constant lambda,
    // stochastic Jacobi with negative leverage, and positive leverage).
    let m_base = LscCalibratedModel::constant_correlation(base_market.clone()).unwrap();
    let m_high_lam = LscCalibratedModel::try_new(
        base_market.clone(),
        LscLocalCorrelationGrid::flat(0.65, base_market.lambda_max).unwrap(),
    )
    .unwrap();
    let mut mkt_neg_lev = base_market.clone();
    mkt_neg_lev.jacobi = LscJacobiParams::stochastic(0.10, 1.5, 0.0, 0.55, -0.70, 0.25);
    let m_neg_lev = LscCalibratedModel::try_new(
        mkt_neg_lev,
        LscLocalCorrelationGrid::flat(0.40, base_market.lambda_max).unwrap(),
    )
    .unwrap();
    let mut mkt_pos_lev = base_market.clone();
    mkt_pos_lev.jacobi = LscJacobiParams::stochastic(-0.15, 2.0, 0.15, 0.50, 0.65, 0.25);
    let m_pos_lev = LscCalibratedModel::try_new(
        mkt_pos_lev,
        LscLocalCorrelationGrid::flat(0.35, base_market.lambda_max).unwrap(),
    )
    .unwrap();

    let models = [
        ("base_lam0", &m_base),
        ("high_lam0.65", &m_high_lam),
        ("stoch_neg_eta", &m_neg_lev),
        ("stoch_pos_eta", &m_pos_lev),
    ];

    // Check constituent 0 and constituent 3 across OTM put, ATM, and OTM call strikes.
    for asset_idx in [0usize, 3usize] {
        let fwd_i = base_market.constituent_forward(asset_idx, maturity);
        let df = base_market.discount_factor(maturity);
        for (moneyness, opt_type) in [
            (0.90, OptionType::Put),
            (1.00, OptionType::Call),
            (1.10, OptionType::Call),
        ] {
            let strike = fwd_i * moneyness;
            let target_iv = base_market.constituent_surfaces[asset_idx]
                .implied_vol(maturity, strike, fwd_i)
                .unwrap();
            let st = target_iv * maturity.sqrt();
            let d1 = ((fwd_i / strike).ln() + 0.5 * st * st) / st;
            let bs_vega = df * fwd_i * d1.norm_pdf() * maturity.sqrt();
            let payoff = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
                notional: 1.0,
                option_type: opt_type,
                strike,
                maturity,
                simulation_times: None,
                single_asset_index: Some(asset_idx),
            });
            let mut results = Vec::new();
            for (label, mdl) in &models {
                let (price, se, _) = try_price_lsc_exotic_primal_simd(mdl, &payoff, &mc).unwrap();
                let iv = implied_black_vol(
                    fwd_i,
                    strike,
                    maturity,
                    price / df,
                    opt_type == OptionType::Call,
                )
                .unwrap();
                let se_iv_bps = (se / bs_vega) * 10_000.0;
                let err_bps = (iv - target_iv).abs() * 10_000.0;
                assert!(
                    err_bps < 3.5 * se_iv_bps + 5.0,
                    "constituent {asset_idx} ({label}) K/F={moneyness} vol err {err_bps:.2} bps exceeds 3.5*se ({:.2} bps) + 5 bps",
                    3.5 * se_iv_bps
                );
                results.push((label, price, se, iv));
            }
            // Pairwise cross-regime invariance: every pair of correlation regimes must agree within 3.5 combined SE.
            for a in 0..results.len() {
                for b in (a + 1)..results.len() {
                    let comb_se = (results[a].2.powi(2) + results[b].2.powi(2)).sqrt();
                    let diff = (results[a].1 - results[b].1).abs();
                    assert!(
                        diff < 3.5 * comb_se,
                        "constituent {asset_idx} K/F={moneyness} marginal invariance failed between {} ({:.5}) and {} ({:.5}): diff={diff:.5} > 3.5*se={:.5}",
                        results[a].0,
                        results[a].1,
                        results[b].0,
                        results[b].1,
                        3.5 * comb_se
                    );
                }
            }
        }
    }
}

#[test]
fn test_guyon_particle_lsc_index_smile_recovery_under_15bps() {
    let maturity = 1.0;
    let index_smile = realistic_index_smile();

    // Test BOTH deterministic LC (xi_rho = 0) and full stochastic Jacobi LSC (xi_rho > 0, eta < 0).
    let regimes = [
        ("pure_LC", LscJacobiParams::deterministic()),
        (
            "stoch_Jacobi_LSC",
            LscJacobiParams::stochastic(0.0, 1.5, 0.0, 0.45, -0.55, 0.18),
        ),
    ];

    for (name, jacobi) in regimes {
        let market = realistic_skewed_4asset_market(jacobi);
        let cfg = GuyonParticleConfig {
            maturity,
            n_time_steps: 40,
            n_particles: 16_384,
            n_strikes: 25,
            strike_std_devs: 3.5,
            bandwidth_multiplier: 1.6,
            min_kernel_neighbors: 48,
            seed: 12345,
            mandatory_times: Vec::new(),
        };
        let cal = GuyonParticleLscCalibrator::calibrate(&market, &index_smile, &cfg)
            .expect("Guyon particle calibration succeeds");

        assert!(
            cal.max_index_vol_error_bps < 15.0,
            "{name}: in-sample max index vol error {:.2} bps >= 15 bps (target={:?}, cal={:?})",
            cal.max_index_vol_error_bps,
            cal.target_index_vols,
            cal.calibrated_index_vols
        );

        // Out-of-sample independent-seed verification via 8-lane SIMD pricer across 7 strikes.
        let fwd_i = market.index_forward(maturity);
        let df = market.discount_factor(maturity);
        let mc_oos = LscMcConfig {
            n_paths: 65_536,
            substeps_per_obs: 40,
            generator: LscPathGenerator::PhiloxAntithetic { seed: 98765 },
        };
        let mut max_oos_bps = 0.0_f64;
        for m_ratio in [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15] {
            let k = fwd_i * m_ratio;
            let opt_type = if m_ratio >= 1.0 {
                OptionType::Call
            } else {
                OptionType::Put
            };
            let payoff = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
                notional: 1.0,
                option_type: opt_type,
                strike: k,
                maturity,
                simulation_times: None,
                single_asset_index: None,
            });
            let (price, _, _) =
                try_price_lsc_exotic_primal_simd(&cal.model, &payoff, &mc_oos).unwrap();
            let oos_iv =
                implied_black_vol(fwd_i, k, maturity, price / df, opt_type == OptionType::Call)
                    .unwrap();
            let target_iv = index_smile.implied_vol(maturity, k, fwd_i).unwrap();
            let err_bps = (oos_iv - target_iv).abs() * 10_000.0;
            max_oos_bps = max_oos_bps.max(err_bps);
        }
        assert!(
            max_oos_bps < 15.0,
            "{name}: out-of-sample max index smile vol error {max_oos_bps:.2} bps >= 15 bps (in-sample max {:.2} bps)",
            cal.max_index_vol_error_bps
        );
    }
}

#[test]
fn test_langnau_quantile_calibrator_exact_comonotonic_matching_and_skew() {
    let market = realistic_skewed_4asset_market(LscJacobiParams::deterministic());
    let index_smile = realistic_index_smile();
    let cfg = LangnauCalibrationConfig::from_log_moneyness_grid(
        &market,
        vec![0.25, 0.5, 1.0],
        &[-0.20, -0.10, 0.0, 0.10, 0.20],
    )
    .unwrap();
    let res = LangnauQuantileLcCalibrator::calibrate(&market, &index_smile, &cfg)
        .expect("Langnau calibration succeeds");

    // Verify comonotonic quantile matching sum_i w_i S_i*(p_K) == K to < 1e-12.
    for (m, ks) in cfg.strike_grid.iter().enumerate() {
        for (g, &k) in ks.iter().enumerate() {
            let sum_ws: f64 = res.matched_constituent_spots[m][g]
                .iter()
                .zip(&market.index_weights)
                .map(|(&s, &w)| w * s)
                .sum();
            assert!(
                (sum_ws - k).abs() < 1e-11 * k,
                "comonotonic sum mismatch at ({m},{g}): {sum_ws} vs {k}"
            );
            let lam = res.model.local_correlation.lambdas[m][g];
            assert!(
                (0.0..=market.lambda_max).contains(&lam),
                "lambda out of [0, lambda_max]: {lam}"
            );
        }
        // Negative index correlation skew: downside strike lambda > upside strike lambda.
        let l_down = res.model.local_correlation.lambdas[m][0];
        let l_up = *res.model.local_correlation.lambdas[m].last().unwrap();
        assert!(
            l_down > l_up,
            "expected negative correlation skew at expiry {m}: l_down={l_down} <= l_up={l_up}"
        );
    }
}

// =============================================================================
// Dispersion Put-Call Parity, Static Swap Convergence & Correlation Skew Shift
// =============================================================================

#[test]
fn test_dispersion_and_correlation_put_call_parity_exact() {
    let market = realistic_skewed_4asset_market(LscJacobiParams::stochastic(
        0.05, 1.5, 0.0, 0.45, -0.60, 0.20,
    ));
    let lc = LscLocalCorrelationGrid::try_new(
        vec![0.0],
        vec![vec![75.0, 90.0, 100.0, 110.0, 130.0]],
        vec![vec![0.60, 0.48, 0.35, 0.24, 0.15]],
        market.lambda_max,
    )
    .unwrap();
    let model = LscCalibratedModel::try_new(market, lc).unwrap();
    let obs_times: Vec<f64> = (1..=24).map(|k| k as f64 / 24.0).collect();
    let weights = vec![0.25, 0.25, 0.25, 0.25];
    let mc = LscMcConfig {
        n_paths: 517, // intentionally non-multiple of 8
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 555 },
    };

    // 1. Realized Variance, Realized Volatility, Corridor Variance, Corridor Volatility Dispersion.
    let disp_cases = [
        (LscDispersionMetric::Variance, 0.025),
        (LscDispersionMetric::Volatility, 0.055),
        (
            LscDispersionMetric::CorridorVariance {
                lower_index: 82.0,
                upper_index: 118.0,
                corridor_smoothing_eps: 0.5,
            },
            0.018,
        ),
        (
            LscDispersionMetric::CorridorVolatility {
                lower_index: 82.0,
                upper_index: 118.0,
                corridor_smoothing_eps: 0.5,
            },
            0.045,
        ),
    ];

    for (metric, strike) in disp_cases {
        let mk = |pos| {
            LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
                metric,
                position: pos,
                constituent_weights: weights.clone(),
                strike,
                notional: 1_000.0,
                observation_times: obs_times.clone(),
                annualization_factor: None,
            })
        };
        let (call_p, _, _) =
            try_price_lsc_exotic_primal_simd(&model, &mk(LscPayoffPosition::Call), &mc).unwrap();
        let (put_p, _, _) =
            try_price_lsc_exotic_primal_simd(&model, &mk(LscPayoffPosition::Put), &mc).unwrap();
        let (swap_p, _, _) =
            try_price_lsc_exotic_primal_simd(&model, &mk(LscPayoffPosition::Swap), &mc).unwrap();
        assert!(
            (call_p - put_p - swap_p).abs() < 1e-12,
            "Dispersion Put-Call Parity violated for {metric:?}: C={call_p}, P={put_p}, Swap={swap_p}"
        );
    }

    // Verify unbounded corridor [0, +inf) equals standard Variance Dispersion to < 1e-14.
    let std_var = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::Variance,
        position: LscPayoffPosition::Call,
        constituent_weights: weights.clone(),
        strike: 0.025,
        notional: 1_000.0,
        observation_times: obs_times.clone(),
        annualization_factor: None,
    });
    let wide_corr = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::CorridorVariance {
            lower_index: 0.0,
            upper_index: f64::INFINITY,
            corridor_smoothing_eps: 0.5,
        },
        position: LscPayoffPosition::Call,
        constituent_weights: weights.clone(),
        strike: 0.025,
        notional: 1_000.0,
        observation_times: obs_times.clone(),
        annualization_factor: None,
    });
    let (p_std, _, _) = try_price_lsc_exotic_primal_simd(&model, &std_var, &mc).unwrap();
    let (p_wide, _, _) = try_price_lsc_exotic_primal_simd(&model, &wide_corr, &mc).unwrap();
    assert!((p_std - p_wide).abs() < 1e-14);

    // 2. Realized Correlation Put-Call Parity for both conventions.
    for conv in [
        LscRealizedCorrConvention::WeightedPairwise,
        LscRealizedCorrConvention::IndexVarianceProxy,
    ] {
        let mk = |pos| {
            LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
                convention: conv,
                position: pos,
                constituent_weights: weights.clone(),
                strike: 0.45,
                notional: 100.0,
                observation_times: obs_times.clone(),
            })
        };
        let (c, _, _) =
            try_price_lsc_exotic_primal_simd(&model, &mk(LscPayoffPosition::Call), &mc).unwrap();
        let (p, _, _) =
            try_price_lsc_exotic_primal_simd(&model, &mk(LscPayoffPosition::Put), &mc).unwrap();
        let (s, _, _) =
            try_price_lsc_exotic_primal_simd(&model, &mk(LscPayoffPosition::Swap), &mc).unwrap();
        assert!(
            (c - p - s).abs() < 1e-12,
            "Realized Correlation Put-Call Parity violated for {conv:?}: C={c}, P={p}, S={s}"
        );
    }
}

#[test]
fn test_realized_correlation_swap_converges_to_static_dispersion_swap() {
    let spots = vec![100.0, 100.0, 100.0];
    let weights = vec![0.40, 0.35, 0.25];
    let vols = vec![0.20, 0.25, 0.30];
    let rate = 0.02;
    let maturity = 0.5;
    let corr = vec![
        vec![1.0, 0.55, 0.35],
        vec![0.55, 1.0, 0.45],
        vec![0.35, 0.45, 1.0],
    ];
    let corr_flat: Vec<f64> = corr.iter().flatten().copied().collect();
    let df = (-rate * maturity).exp();

    let static_corr_val = price_dispersion_swap(&DispersionSwapSpec {
        position: PairwisePosition::Long,
        payoff_kind: DispersionPayoffKind::CorrelationSwap,
        weights: weights.clone(),
        constituent_vols: vols.clone(),
        index_input: DispersionIndexInput::CorrelationMatrix(corr_flat.clone()),
        strike: 0.40,
        notional: 100.0,
        discount_factor: df,
    })
    .expect("static correlation swap succeeds");

    let static_disp_val = price_dispersion_swap(&DispersionSwapSpec {
        position: PairwisePosition::Long,
        payoff_kind: DispersionPayoffKind::VarianceDispersion,
        weights: weights.clone(),
        constituent_vols: vols.clone(),
        index_input: DispersionIndexInput::CorrelationMatrix(corr_flat),
        strike: 0.0,
        notional: 1.0,
        discount_factor: df,
    })
    .expect("static variance dispersion swap succeeds");

    let market = LscMarketSpec {
        spots,
        index_weights: weights.clone(),
        rate: LscRateSchedule::Flat(rate),
        div_yields: vec![0.02, 0.02, 0.02], // zero drift so weight drift is negligible
        constituent_surfaces: vols.into_iter().map(LscSmileSurface::Flat).collect(),
        base_correlation: corr,
        lambda_max: 0.95,
        jacobi: LscJacobiParams::deterministic(),
    };
    let model = LscCalibratedModel::constant_correlation(market).unwrap();
    let obs_times: Vec<f64> = (1..=126).map(|k| maturity * k as f64 / 126.0).collect();
    let mc = LscMcConfig {
        n_paths: 8_192,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 808 },
    };

    // WeightedPairwise realized correlation swap converges to weighted_average_correlation.
    let rc_pair = LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
        convention: LscRealizedCorrConvention::WeightedPairwise,
        position: LscPayoffPosition::Swap,
        constituent_weights: weights.clone(),
        strike: 0.40,
        notional: 100.0,
        observation_times: obs_times.clone(),
    });
    let (_, _, diag_pair) = try_price_lsc_exotic_primal_simd(&model, &rc_pair, &mc).unwrap();
    let mc_rho_pair = diag_pair.fair_metric_expectation.unwrap();
    let static_w_rho = static_corr_val.weighted_average_correlation.unwrap();
    assert!(
        (mc_rho_pair - static_w_rho).abs() < 0.008,
        "WeightedPairwise realized corr {mc_rho_pair:.5} vs static {static_w_rho:.5}"
    );

    // IndexVarianceProxy realized correlation swap converges to static implied_correlation.
    let rc_proxy = LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
        convention: LscRealizedCorrConvention::IndexVarianceProxy,
        position: LscPayoffPosition::Swap,
        constituent_weights: weights.clone(),
        strike: 0.40,
        notional: 100.0,
        observation_times: obs_times.clone(),
    });
    let (mc_proxy_npv, mc_proxy_se, diag_proxy) =
        try_price_lsc_exotic_primal_simd(&model, &rc_proxy, &mc).unwrap();
    let mc_rho_proxy = diag_proxy.fair_metric_expectation.unwrap();
    assert!(
        (mc_rho_proxy - static_corr_val.implied_correlation).abs() < 0.010,
        "IndexVarianceProxy realized corr {mc_rho_proxy:.5} vs static {:.5}",
        static_corr_val.implied_correlation
    );
    assert!(
        (mc_proxy_npv - static_corr_val.npv).abs() < 4.0 * mc_proxy_se + 1.0,
        "Realized corr swap NPV {mc_proxy_npv:.4} vs static {:.4}",
        static_corr_val.npv
    );

    // Variance dispersion swap expectation matches -(index_variance - weighted_constituent_variance).
    let var_disp = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::Variance,
        position: LscPayoffPosition::Swap,
        constituent_weights: weights,
        strike: 0.0,
        notional: 1.0,
        observation_times: obs_times,
        annualization_factor: None,
    });
    let (_, _, diag_disp) = try_price_lsc_exotic_primal_simd(&model, &var_disp, &mc).unwrap();
    let mc_disp = diag_disp.fair_metric_expectation.unwrap();
    let static_disp_long = -static_disp_val.variance_dispersion;
    assert!(
        (mc_disp - static_disp_long).abs() < 0.0015,
        "Variance dispersion {mc_disp:.6} vs static {static_disp_long:.6}"
    );
}

#[test]
fn test_negative_correlation_skew_convexity_shift() {
    let obs_times: Vec<f64> = (1..=60).map(|k| k as f64 / 60.0).collect();
    let weights = vec![0.25, 0.25, 0.25, 0.25];
    let mc = LscMcConfig {
        n_paths: 8_192,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 606 },
    };

    // Compare flat correlation (lambda = 0.35, xi = 0) vs:
    // (a) stochastic Jacobi correlation with negative spot-corr leverage (xi = 0.70, eta = -0.75)
    // (b) steep negative local correlation skew centered at lambda(100) = 0.35.
    let mkt_flat = realistic_skewed_4asset_market(LscJacobiParams::deterministic());
    let model_flat = LscCalibratedModel::try_new(
        mkt_flat.clone(),
        LscLocalCorrelationGrid::flat(0.35, mkt_flat.lambda_max).unwrap(),
    )
    .unwrap();

    let mut mkt_stoch = realistic_skewed_4asset_market(LscJacobiParams::stochastic(
        0.0, 1.0, 0.0, 0.70, -0.75, 0.30,
    ));
    mkt_stoch.lambda_max = 0.92;
    let model_stoch = LscCalibratedModel::try_new(
        mkt_stoch,
        LscLocalCorrelationGrid::flat(0.35, 0.92).unwrap(),
    )
    .unwrap();

    let lc_neg_skew = LscLocalCorrelationGrid::try_new(
        vec![0.0],
        vec![vec![70.0, 85.0, 100.0, 115.0, 130.0]],
        vec![vec![0.80, 0.58, 0.35, 0.16, 0.05]],
        0.92,
    )
    .unwrap();
    let model_neg_skew = LscCalibratedModel::try_new(mkt_flat, lc_neg_skew).unwrap();

    // 1. Stochastic correlation volatility strictly lifts ATM realized correlation option value (Jensen convexity).
    let corr_swap_flat = LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
        convention: LscRealizedCorrConvention::WeightedPairwise,
        position: LscPayoffPosition::Swap,
        constituent_weights: weights.clone(),
        strike: 0.0,
        notional: 1.0,
        observation_times: obs_times.clone(),
    });
    let (_, _, diag_f) =
        try_price_lsc_exotic_primal_simd(&model_flat, &corr_swap_flat, &mc).unwrap();
    let atm_k_rho = diag_f.fair_metric_expectation.unwrap();

    let corr_call = LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
        convention: LscRealizedCorrConvention::WeightedPairwise,
        position: LscPayoffPosition::Call,
        constituent_weights: weights.clone(),
        strike: atm_k_rho,
        notional: 100.0,
        observation_times: obs_times.clone(),
    });
    let (call_flat, _, _) = try_price_lsc_exotic_primal_simd(&model_flat, &corr_call, &mc).unwrap();
    let (call_stoch, _, _) =
        try_price_lsc_exotic_primal_simd(&model_stoch, &corr_call, &mc).unwrap();
    let (call_neg_skew, _, _) =
        try_price_lsc_exotic_primal_simd(&model_neg_skew, &corr_call, &mc).unwrap();

    assert!(
        call_stoch > call_flat * 1.15,
        "Stochastic Jacobi correlation should significantly lift correlation call option: stoch={call_stoch:.4} vs flat={call_flat:.4}"
    );
    assert!(
        call_neg_skew > call_flat * 1.10,
        "Local correlation skew should increase correlation option convexity: neg_skew={call_neg_skew:.4} vs flat={call_flat:.4}"
    );

    // 2. Under negative equity skew + negative correlation skew, high-vol downside states coincide
    //    with high correlation -> Cov(sigma_i sigma_j, rho_ij) > 0 -> lower fair variance dispersion!
    let disp_swap = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::Variance,
        position: LscPayoffPosition::Swap,
        constituent_weights: weights,
        strike: 0.0,
        notional: 1.0,
        observation_times: obs_times,
        annualization_factor: None,
    });
    let (_, _, d_flat) = try_price_lsc_exotic_primal_simd(&model_flat, &disp_swap, &mc).unwrap();
    let (_, _, d_neg) = try_price_lsc_exotic_primal_simd(&model_neg_skew, &disp_swap, &mc).unwrap();
    assert!(
        d_neg.fair_metric_expectation.unwrap() < d_flat.fair_metric_expectation.unwrap(),
        "Negative correlation skew must compress fair variance dispersion via positive vol-corr covariance: neg={:.6} vs flat={:.6}",
        d_neg.fair_metric_expectation.unwrap(),
        d_flat.fair_metric_expectation.unwrap()
    );
}

// =============================================================================
// AD Parity (TapeVar8, Scalar TapeVar, Dual, Central FD),
// IFT VJP vs Bumped-Quote Recalibration & Zero Tape Leaks
// =============================================================================

#[test]
fn test_simd_aad_exact_parity_tapevar8_scalar_dual_and_fd() {
    // 3-asset market with skewed ParametricSmile constituents, non-flat C^2 PCHIP local correlation,
    // SPD base correlation, and active stochastic Jacobi LSC (xi_rho > 0, eta < 0).
    let market = LscMarketSpec {
        spots: vec![100.0, 96.0, 104.0],
        index_weights: vec![0.4, 0.35, 0.25],
        rate: LscRateSchedule::Flat(0.03),
        div_yields: vec![0.01, 0.015, 0.005],
        constituent_surfaces: vec![
            LscSmileSurface::ParametricSmile {
                atm_vol: 0.24,
                skew: -0.04,
                convexity: 0.02,
                wing_scale: 0.55,
            },
            LscSmileSurface::ParametricSmile {
                atm_vol: 0.27,
                skew: -0.045,
                convexity: 0.025,
                wing_scale: 0.55,
            },
            LscSmileSurface::ParametricSmile {
                atm_vol: 0.22,
                skew: -0.035,
                convexity: 0.018,
                wing_scale: 0.55,
            },
        ],
        base_correlation: vec![
            vec![1.0, 0.25, 0.20],
            vec![0.25, 1.0, 0.30],
            vec![0.20, 0.30, 1.0],
        ],
        lambda_max: 0.90,
        jacobi: LscJacobiParams::stochastic(0.10, 1.2, 0.05, 0.35, -0.50, 0.20),
    };
    let lc = LscLocalCorrelationGrid::try_new(
        vec![0.0, 0.5],
        vec![
            vec![80.0, 95.0, 105.0, 120.0],
            vec![80.0, 95.0, 105.0, 120.0],
        ],
        vec![vec![0.55, 0.42, 0.32, 0.22], vec![0.52, 0.40, 0.30, 0.20]],
        0.90,
    )
    .unwrap();
    let model = LscCalibratedModel::try_new(market, lc).unwrap();

    // Non-multiple-of-8 path count (19 = 2 full chunks + 3 tail lanes) exercises tail masking!
    let mc = LscMcConfig {
        n_paths: 19,
        substeps_per_obs: 2,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 31415 },
    };

    let payoffs = vec![
        (
            "PhoenixMemory",
            LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
                notional: 100.0,
                initial_fixings: vec![100.0, 96.0, 104.0],
                observation_times: vec![0.25, 0.5, 0.75, 1.0],
                style: LscAutocallStyle::PhoenixMemory {
                    autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
                    redemption_bonuses: vec![0.01, 0.01, 0.01, 0.01],
                    coupon_barriers: vec![0.80, 0.80, 0.80, 0.80],
                    coupon_rates: vec![0.025, 0.025, 0.025, 0.025],
                    memory_coupon: true,
                },
                knock_in_barrier: 0.70,
                put_strike: 1.0,
                observe_ki_all_dates: true,
                barrier_smoothing_eps: 0.03,
                smooth_min_temp: 0.02,
            }),
        ),
        (
            "StepDown",
            LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
                notional: 100.0,
                initial_fixings: vec![100.0, 96.0, 104.0],
                observation_times: vec![0.25, 0.5, 0.75, 1.0],
                style: LscAutocallStyle::StepDown {
                    autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
                    redemption_bonuses: vec![0.04, 0.08, 0.12, 0.16],
                    maturity_coupon: 0.16,
                },
                knock_in_barrier: 0.70,
                put_strike: 1.0,
                observe_ki_all_dates: false,
                barrier_smoothing_eps: 0.03,
                smooth_min_temp: 0.02,
            }),
        ),
        (
            "CorridorVolDispersion",
            LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
                metric: LscDispersionMetric::CorridorVolatility {
                    lower_index: 82.0,
                    upper_index: 120.0,
                    corridor_smoothing_eps: 2.0,
                },
                position: LscPayoffPosition::Call,
                constituent_weights: vec![0.4, 0.35, 0.25],
                strike: 0.03,
                notional: 100.0,
                observation_times: vec![0.25, 0.5, 0.75, 1.0],
                annualization_factor: None,
            }),
        ),
        (
            "RealizedCorrCall",
            LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
                convention: LscRealizedCorrConvention::WeightedPairwise,
                position: LscPayoffPosition::Call,
                constituent_weights: vec![0.4, 0.35, 0.25],
                strike: 0.35,
                notional: 100.0,
                observation_times: vec![0.25, 0.5, 0.75, 1.0],
            }),
        ),
        (
            "WorstOfDownAndOut",
            LscExoticPayoff::WorstOfBarrier(LscWorstOfBarrierSpec {
                notional: 100.0,
                initial_fixings: vec![100.0, 96.0, 104.0],
                option_type: OptionType::Call,
                barrier_kind: LscWorstOfBarrierKind::DownAndOut,
                strike: 0.90,
                barrier: 0.75,
                rebate: 0.02,
                monitoring_times: vec![0.25, 0.5, 0.75, 1.0],
                barrier_smoothing_eps: 0.03,
                smooth_min_temp: 0.02,
            }),
        ),
    ];

    for (name, payoff) in &payoffs {
        let simd = try_price_lsc_exotic_simd_aad(&model, payoff, &mc).unwrap();
        let scalar = try_price_lsc_exotic_scalar_aad(&model, payoff, &mc).unwrap();
        let (primal_p, _, _) = try_price_lsc_exotic_primal_simd(&model, payoff, &mc).unwrap();

        // 1. Exact TapeVar8 == Scalar TapeVar == Primal F64x8 parity (< 1e-11).
        assert!(
            (simd.price - scalar.price).abs() < 1e-12,
            "{name}: simd vs scalar price diff"
        );
        assert!(
            (simd.price - primal_p).abs() < 1e-12,
            "{name}: simd vs primal price diff"
        );
        assert_eq!(simd.diagnostics.simd_lanes, 8);
        assert_eq!(simd.diagnostics.n_chunks, 3); // ceil(19 / 8) = 3

        let assert_close = |label: &str, a: f64, b: f64, tol: f64| {
            assert!(
                (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
                "{name} {label} mismatch: a={a:.12e} b={b:.12e} diff={:.3e}",
                (a - b).abs()
            );
        };
        for i in 0..3 {
            assert_close(
                "delta",
                simd.greeks.spot_deltas[i],
                scalar.greeks.spot_deltas[i],
                1e-11,
            );
            assert_close(
                "div",
                simd.greeks.div_sensitivities[i],
                scalar.greeks.div_sensitivities[i],
                1e-11,
            );
            for q in 0..4 {
                assert_close(
                    "const_vol_q",
                    simd.greeks.constituent_vol_vegas[i][q],
                    scalar.greeks.constituent_vol_vegas[i][q],
                    1e-11,
                );
            }
            for j in 0..i {
                assert_close(
                    "cega",
                    simd.greeks.corr_cega[i][j],
                    scalar.greeks.corr_cega[i][j],
                    1e-11,
                );
            }
        }
        assert_close("rho", simd.greeks.rate_rho, scalar.greeks.rate_rho, 1e-11);
        assert_close(
            "lam_shift",
            simd.greeks.lambda_parallel_sensitivity,
            scalar.greeks.lambda_parallel_sensitivity,
            1e-11,
        );
        for m in 0..2 {
            for g in 0..4 {
                assert_close(
                    "lam_grid",
                    simd.greeks.lambda_grid_sensitivities[m][g],
                    scalar.greeks.lambda_grid_sensitivities[m][g],
                    1e-11,
                );
            }
        }
        assert_close(
            "alpha0",
            simd.greeks.jacobi_alpha0_sens,
            scalar.greeks.jacobi_alpha0_sens,
            1e-11,
        );
        assert_close(
            "kappa",
            simd.greeks.jacobi_kappa_sens,
            scalar.greeks.jacobi_kappa_sens,
            1e-11,
        );
        assert_close(
            "alpha_bar",
            simd.greeks.jacobi_alpha_bar_sens,
            scalar.greeks.jacobi_alpha_bar_sens,
            1e-11,
        );
        assert_close(
            "xi_rho",
            simd.greeks.jacobi_xi_rho_sens,
            scalar.greeks.jacobi_xi_rho_sens,
            1e-11,
        );
        assert_close(
            "eta",
            simd.greeks.jacobi_eta_sens,
            scalar.greeks.jacobi_eta_sens,
            1e-11,
        );
        assert_close(
            "coupling",
            simd.greeks.jacobi_coupling_sens,
            scalar.greeks.jacobi_coupling_sens,
            1e-11,
        );

        // 2. Forward-mode Dual<12> exact parity against TapeVar8 across key parameters.
        type D = Dual<12>;
        let seed_d = |v: f64, idx: Option<usize>| match idx {
            Some(k) => D::new(v, k),
            None => D::from_f64(v),
        };
        let dual_model = LscCalibratedModel {
            market: LscMarketSpec {
                spots: vec![
                    seed_d(model.market.spots[0], Some(0)),
                    seed_d(model.market.spots[1], Some(1)),
                    seed_d(model.market.spots[2], Some(2)),
                ],
                index_weights: model
                    .market
                    .index_weights
                    .iter()
                    .map(|&v| D::from_f64(v))
                    .collect(),
                rate: LscRateSchedule::Flat(seed_d(0.03, Some(3))),
                div_yields: vec![seed_d(0.01, None), seed_d(0.015, None), seed_d(0.005, None)],
                constituent_surfaces: vec![
                    LscSmileSurface::ParametricSmile {
                        atm_vol: seed_d(0.24, Some(4)),
                        skew: seed_d(-0.04, Some(5)),
                        convexity: seed_d(0.02, None),
                        wing_scale: seed_d(0.55, None),
                    },
                    LscSmileSurface::ParametricSmile {
                        atm_vol: seed_d(0.27, None),
                        skew: seed_d(-0.045, None),
                        convexity: seed_d(0.025, None),
                        wing_scale: seed_d(0.55, None),
                    },
                    LscSmileSurface::ParametricSmile {
                        atm_vol: seed_d(0.22, None),
                        skew: seed_d(-0.035, None),
                        convexity: seed_d(0.018, None),
                        wing_scale: seed_d(0.55, None),
                    },
                ],
                base_correlation: vec![
                    vec![D::one(), seed_d(0.25, Some(6)), seed_d(0.20, None)],
                    vec![seed_d(0.25, Some(6)), D::one(), seed_d(0.30, None)],
                    vec![seed_d(0.20, None), seed_d(0.30, None), D::one()],
                ],
                lambda_max: 0.90,
                jacobi: LscJacobiParams::stochastic(
                    seed_d(0.10, None),
                    seed_d(1.2, None),
                    seed_d(0.05, None),
                    seed_d(0.35, Some(8)),
                    seed_d(-0.50, Some(9)),
                    seed_d(0.20, Some(10)),
                ),
            },
            local_correlation: LscLocalCorrelationGrid {
                times: model.local_correlation.times.clone(),
                strikes: model.local_correlation.strikes.clone(),
                lambdas: vec![
                    vec![
                        seed_d(0.55, None),
                        seed_d(0.42, Some(11)),
                        seed_d(0.32, None),
                        seed_d(0.22, None),
                    ],
                    vec![
                        seed_d(0.52, None),
                        seed_d(0.40, None),
                        seed_d(0.30, None),
                        seed_d(0.20, None),
                    ],
                ],
                lambda_max: 0.90,
                lambda_shift: seed_d(0.0, Some(7)),
            },
            calibration_ift: None,
            quote_layout: None,
        };
        let dual_res = try_price_lsc_exotic_generic(&dual_model, payoff, &mc).unwrap();
        assert_close("dual_price", simd.price, dual_res.val, 1e-12);
        assert_close(
            "dual_delta0",
            simd.greeks.spot_deltas[0],
            dual_res.d[0],
            1e-11,
        );
        assert_close(
            "dual_delta1",
            simd.greeks.spot_deltas[1],
            dual_res.d[1],
            1e-11,
        );
        assert_close(
            "dual_delta2",
            simd.greeks.spot_deltas[2],
            dual_res.d[2],
            1e-11,
        );
        assert_close("dual_rho", simd.greeks.rate_rho, dual_res.d[3], 1e-11);
        assert_close(
            "dual_atm0",
            simd.greeks.constituent_vol_vegas[0][0],
            dual_res.d[4],
            1e-11,
        );
        assert_close(
            "dual_skew0",
            simd.greeks.constituent_vol_vegas[0][1],
            dual_res.d[5],
            1e-11,
        );
        assert_close(
            "dual_cega10",
            simd.greeks.corr_cega[1][0],
            dual_res.d[6],
            1e-11,
        );
        assert_close(
            "dual_lam_shift",
            simd.greeks.lambda_parallel_sensitivity,
            dual_res.d[7],
            1e-11,
        );
        assert_close(
            "dual_xi",
            simd.greeks.jacobi_xi_rho_sens,
            dual_res.d[8],
            1e-11,
        );
        assert_close(
            "dual_eta",
            simd.greeks.jacobi_eta_sens,
            dual_res.d[9],
            1e-11,
        );
        assert_close(
            "dual_coupling",
            simd.greeks.jacobi_coupling_sens,
            dual_res.d[10],
            1e-11,
        );
        assert_close(
            "dual_lam_0_1",
            simd.greeks.lambda_grid_sensitivities[0][1],
            dual_res.d[11],
            1e-11,
        );

        // 3. Central finite-difference verification against primal F64x8 engine.
        let fd = |bump: f64, mutator: &dyn Fn(&mut LscCalibratedModel<f64>, f64)| -> f64 {
            let mut m_up = model.clone();
            let mut m_dn = model.clone();
            mutator(&mut m_up, bump);
            mutator(&mut m_dn, -bump);
            let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&m_up, payoff, &mc).unwrap();
            let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&m_dn, payoff, &mc).unwrap();
            (p_up - p_dn) / (2.0 * bump)
        };
        assert_close(
            "fd_delta0",
            simd.greeks.spot_deltas[0],
            fd(1e-4, &|m, h| m.market.spots[0] += h),
            1e-5,
        );
        assert_close(
            "fd_cega10",
            simd.greeks.corr_cega[1][0],
            fd(1e-5, &|m, h| {
                m.market.base_correlation[1][0] += h;
                m.market.base_correlation[0][1] += h;
            }),
            1e-5,
        );
        assert_close(
            "fd_lam_shift",
            simd.greeks.lambda_parallel_sensitivity,
            fd(1e-5, &|m, h| m.local_correlation.lambda_shift += h),
            1e-5,
        );
        assert_close(
            "fd_xi",
            simd.greeks.jacobi_xi_rho_sens,
            fd(1e-5, &|m, h| m.market.jacobi.xi_rho += h),
            1e-5,
        );
        assert_close(
            "fd_eta",
            simd.greeks.jacobi_eta_sens,
            fd(1e-5, &|m, h| m.market.jacobi.eta_rho_index += h),
            1e-5,
        );
        assert_close(
            "fd_lam_0_1",
            simd.greeks.lambda_grid_sensitivities[0][1],
            fd(1e-5, &|m, h| m.local_correlation.lambdas[0][1] += h),
            1e-5,
        );
    }

    // 4. Constant O(prefix + single_chunk) peak tape memory independent of n_paths!
    let mc_16 = LscMcConfig {
        n_paths: 16,
        substeps_per_obs: 2,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 7 },
    };
    let mc_64 = LscMcConfig {
        n_paths: 64,
        ..mc_16
    };
    let r16 = try_price_lsc_exotic_simd_aad(&model, &payoffs[0].1, &mc_16).unwrap();
    let r64 = try_price_lsc_exotic_simd_aad(&model, &payoffs[0].1, &mc_64).unwrap();
    assert_eq!(
        r16.diagnostics.prefix_tape_len,
        r64.diagnostics.prefix_tape_len
    );
    assert!(
        (r64.diagnostics.peak_tape_len as isize - r16.diagnostics.peak_tape_len as isize).abs()
            <= 256,
        "peak tape must stay O(prefix + chunk) independent of n_paths: 16->{} vs 64->{}",
        r16.diagnostics.peak_tape_len,
        r64.diagnostics.peak_tape_len
    );
}

#[test]
fn test_langnau_ift_vjp_matches_bumped_quote_recalibration() {
    let market = realistic_skewed_4asset_market(LscJacobiParams::deterministic());
    let index_smile = realistic_index_smile();
    let cal_cfg = LangnauCalibrationConfig::from_log_moneyness_grid(
        &market,
        vec![0.25, 0.5, 1.0],
        &[-0.15, -0.05, 0.05, 0.15],
    )
    .unwrap();
    let cal = LangnauQuantileLcCalibrator::calibrate(&market, &index_smile, &cal_cfg)
        .expect("Langnau IFT calibration succeeds");
    assert_eq!(
        cal.clamped_nodes, 0,
        "all interior nodes should be unclamped"
    );

    let payoff = LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
        notional: 100.0,
        initial_fixings: market.spots.clone(),
        observation_times: vec![0.25, 0.5, 0.75, 1.0],
        style: LscAutocallStyle::StepDown {
            autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
            redemption_bonuses: vec![0.04, 0.08, 0.12, 0.16],
            maturity_coupon: 0.16,
        },
        knock_in_barrier: 0.75,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        barrier_smoothing_eps: 0.03,
        smooth_min_temp: 0.02,
    });
    let mc = LscMcConfig {
        n_paths: 24,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 2027 },
    };

    let res = try_price_lsc_exotic_simd_aad(&cal.model, &payoff, &mc).unwrap();
    let idx_vegas = res
        .greeks
        .index_quote_vegas
        .as_ref()
        .expect("index_quote_vegas populated via IftSystemSensitivity::vjp");
    let recal_const_vegas = res
        .greeks
        .recalibrated_constituent_quote_vegas
        .as_ref()
        .expect("recalibrated_constituent_quote_vegas populated");

    // Bump every index quote +/- h, recalibrate Langnau LC, reprice, and compare against IFT VJP!
    let idx_quotes = index_smile.quote_values();
    let h = 1e-5;
    for q in 0..idx_quotes.len() {
        let mut q_up = idx_quotes.clone();
        let mut q_dn = idx_quotes.clone();
        q_up[q] += h;
        q_dn[q] -= h;
        let s_up = index_smile.with_updated_quotes(&q_up).unwrap();
        let s_dn = index_smile.with_updated_quotes(&q_dn).unwrap();
        let mut cfg_no_ift = cal_cfg.clone();
        cfg_no_ift.compute_ift_sensitivity = false;
        let cal_up = LangnauQuantileLcCalibrator::calibrate(&market, &s_up, &cfg_no_ift).unwrap();
        let cal_dn = LangnauQuantileLcCalibrator::calibrate(&market, &s_dn, &cfg_no_ift).unwrap();
        let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&cal_up.model, &payoff, &mc).unwrap();
        let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&cal_dn.model, &payoff, &mc).unwrap();
        let fd_v = (p_up - p_dn) / (2.0 * h);
        assert!(
            (idx_vegas[q] - fd_v).abs() <= 2e-5 * (1.0 + fd_v.abs()),
            "Index quote {q} IFT VJP mismatch: vjp={:.10e} fd={fd_v:.10e}",
            idx_vegas[q]
        );
    }

    // Bump constituent 0 ATM vol & skew quotes +/- h, recalibrate Langnau LC, reprice!
    let c0_quotes = market.constituent_surfaces[0].quote_values();
    for q in 0..2 {
        let mut q_up = c0_quotes.clone();
        let mut q_dn = c0_quotes.clone();
        q_up[q] += h;
        q_dn[q] -= h;
        let mut m_up = market.clone();
        let mut m_dn = market.clone();
        m_up.constituent_surfaces[0] = market.constituent_surfaces[0]
            .with_updated_quotes(&q_up)
            .unwrap();
        m_dn.constituent_surfaces[0] = market.constituent_surfaces[0]
            .with_updated_quotes(&q_dn)
            .unwrap();
        let mut cfg_no_ift = cal_cfg.clone();
        cfg_no_ift.compute_ift_sensitivity = false;
        let cal_up =
            LangnauQuantileLcCalibrator::calibrate(&m_up, &index_smile, &cfg_no_ift).unwrap();
        let cal_dn =
            LangnauQuantileLcCalibrator::calibrate(&m_dn, &index_smile, &cfg_no_ift).unwrap();
        let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&cal_up.model, &payoff, &mc).unwrap();
        let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&cal_dn.model, &payoff, &mc).unwrap();
        let fd_v = (p_up - p_dn) / (2.0 * h);
        assert!(
            (recal_const_vegas[0][q] - fd_v).abs() <= 2e-5 * (1.0 + fd_v.abs()),
            "Constituent 0 quote {q} total recalibrated IFT VJP mismatch: vjp={:.10e} fd={fd_v:.10e}",
            recal_const_vegas[0][q]
        );
    }

    // Verify QuotedGrid surface also works end-to-end with Langnau IFT VJP!
    let grid_index = LscSmileSurface::QuotedGrid {
        expiries: vec![0.5, 1.0],
        log_moneyness: vec![-0.20, -0.10, 0.0, 0.10, 0.20],
        implied_vols: vec![
            vec![0.235, 0.218, 0.205, 0.195, 0.190],
            vec![0.238, 0.220, 0.206, 0.196, 0.191],
        ],
    };
    let cal_grid = LangnauQuantileLcCalibrator::calibrate(&market, &grid_index, &cal_cfg).unwrap();
    let res_grid = try_price_lsc_exotic_simd_aad(&cal_grid.model, &payoff, &mc).unwrap();
    let grid_idx_vegas = res_grid.greeks.index_quote_vegas.as_ref().unwrap();
    assert_eq!(grid_idx_vegas.len(), 10);
    // Spot-check QuotedGrid quote #2 (t=0.5, ATM) against bumped-quote recalibration.
    let gq = grid_index.quote_values();
    let mut gq_up = gq.clone();
    let mut gq_dn = gq.clone();
    gq_up[2] += h;
    gq_dn[2] -= h;
    let mut cfg_no_ift = cal_cfg.clone();
    cfg_no_ift.compute_ift_sensitivity = false;
    let c_up = LangnauQuantileLcCalibrator::calibrate(
        &market,
        &grid_index.with_updated_quotes(&gq_up).unwrap(),
        &cfg_no_ift,
    )
    .unwrap();
    let c_dn = LangnauQuantileLcCalibrator::calibrate(
        &market,
        &grid_index.with_updated_quotes(&gq_dn).unwrap(),
        &cfg_no_ift,
    )
    .unwrap();
    let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&c_up.model, &payoff, &mc).unwrap();
    let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&c_dn.model, &payoff, &mc).unwrap();
    let fd_g2 = (p_up - p_dn) / (2.0 * h);
    assert!(
        (grid_idx_vegas[2] - fd_g2).abs() <= 5e-5 * (1.0 + fd_g2.abs()),
        "QuotedGrid IFT VJP mismatch: vjp={:.10e} fd={fd_g2:.10e}",
        grid_idx_vegas[2]
    );
}

#[test]
fn test_error_contracts_and_zero_tape_leaks() {
    let base_market = realistic_skewed_4asset_market(LscJacobiParams::deterministic());
    let index_smile = realistic_index_smile();

    // 1. Non-SPD base correlation matrix rejected.
    let mut bad_corr = base_market.clone();
    bad_corr.base_correlation = vec![
        vec![1.0, 0.9, 0.9, 0.9],
        vec![0.9, 1.0, -0.9, 0.9],
        vec![0.9, -0.9, 1.0, 0.9],
        vec![0.9, 0.9, 0.9, 1.0],
    ];
    assert!(matches!(
        bad_corr.validate(),
        Err(LscExoticError::InvalidCorrelation(_))
    ));

    // 2. lambda_max >= 1.0 rejected.
    let mut bad_lmax = base_market.clone();
    bad_lmax.lambda_max = 1.0;
    assert!(matches!(
        bad_lmax.validate(),
        Err(LscExoticError::InvalidInput(_))
    ));

    // 3. |eta_rho_index| >= 1.0 rejected.
    let mut bad_eta = base_market.clone();
    bad_eta.jacobi.eta_rho_index = -1.0;
    assert!(matches!(
        bad_eta.validate(),
        Err(LscExoticError::InvalidInput(_))
    ));

    // 4. Calendar variance arbitrage in QuotedGrid rejected.
    let bad_grid = LscSmileSurface::QuotedGrid {
        expiries: vec![0.5, 1.0],
        log_moneyness: vec![-0.1, 0.1],
        implied_vols: vec![vec![0.30, 0.30], vec![0.15, 0.15]], // 0.5*0.09 = 0.045 > 1.0*0.0225
    };
    assert!(matches!(
        bad_grid.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));

    // 5. Work caps enforced.
    let good_model = LscCalibratedModel::constant_correlation(base_market.clone()).unwrap();
    let payoff = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
        notional: 1.0,
        option_type: OptionType::Call,
        strike: 100.0,
        maturity: 1.0,
        simulation_times: None,
        single_asset_index: None,
    });
    let too_many_paths = LscMcConfig {
        n_paths: MAX_LSC_PATHS + 1,
        ..LscMcConfig::default()
    };
    assert!(matches!(
        try_price_lsc_exotic_simd_aad(&good_model, &payoff, &too_many_paths),
        Err(LscExoticError::WorkLimitExceeded(_))
    ));
    let too_many_particles = GuyonParticleConfig {
        n_particles: MAX_LSC_PARTICLES + 1,
        ..GuyonParticleConfig::default()
    };
    assert!(matches!(
        GuyonParticleLscCalibrator::calibrate(&base_market, &index_smile, &too_many_particles),
        Err(LscExoticError::WorkLimitExceeded(_))
    ));

    // 6. Zero leaked ops on enclosing outer SimdTapeScope and outer scalar TapeScope
    //    across BOTH successful calls AND failing calls!
    let simd_guard = SimdTapeScope::guard();
    let sx = SimdTapeScope::input_splat(2.5);
    let sy = sx * sx + sx;
    let simd_len_before = SimdTapeScope::with_active(|t| t.len());

    let mc_small = LscMcConfig {
        n_paths: 13,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 9 },
    };
    let _ok = try_price_lsc_exotic_simd_aad(&good_model, &payoff, &mc_small).unwrap();
    assert_eq!(
        SimdTapeScope::with_active(|t| t.len()),
        simd_len_before,
        "successful SIMD-AAD call must leave outer SimdTapeScope untouched"
    );
    let _err = try_price_lsc_exotic_simd_aad(&good_model, &payoff, &too_many_paths);
    assert!(_err.is_err());
    assert_eq!(
        SimdTapeScope::with_active(|t| t.len()),
        simd_len_before,
        "failing SIMD-AAD call must leave outer SimdTapeScope untouched"
    );
    let simd_adj = SimdTapeScope::gradient_from(sy);
    assert!((simd_adj.gradient_sum(sx) - 48.0).abs() < 1e-12);
    drop(simd_guard);

    let scalar_guard = TapeScope::guard();
    let tx = TapeScope::with_active(|t| t.input(3.0));
    let ty = tx * tx * tx;
    let scalar_len_before = TapeScope::with_active(|t| t.len());

    let _ok_s = try_price_lsc_exotic_scalar_aad(&good_model, &payoff, &mc_small).unwrap();
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        scalar_len_before,
        "successful scalar AAD call must leave outer TapeScope untouched"
    );
    let _err_s = try_price_lsc_exotic_scalar_aad(&good_model, &payoff, &too_many_paths);
    assert!(_err_s.is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        scalar_len_before,
        "failing scalar AAD call must leave outer TapeScope untouched"
    );

    // Also test generic <TapeVar<f64>> rollback on error!
    let mut bad_tv_market = LscMarketSpec {
        spots: vec![TapeVar::from_f64(100.0), TapeVar::from_f64(100.0)],
        index_weights: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)],
        rate: LscRateSchedule::Flat(TapeVar::from_f64(0.03)),
        div_yields: vec![TapeVar::from_f64(0.01), TapeVar::from_f64(0.01)],
        constituent_surfaces: vec![
            LscSmileSurface::Flat(TapeVar::from_f64(0.25)),
            LscSmileSurface::Flat(TapeVar::from_f64(0.25)),
        ],
        base_correlation: vec![
            vec![TapeVar::from_f64(1.0), TapeVar::from_f64(0.3)],
            vec![TapeVar::from_f64(0.3), TapeVar::from_f64(1.0)],
        ],
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    let good_tv_model = LscCalibratedModel::constant_correlation(bad_tv_market.clone()).unwrap();
    let _err_g = try_price_lsc_exotic_generic(&good_tv_model, &payoff, &too_many_paths);
    assert!(_err_g.is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        scalar_len_before,
        "failing generic <TapeVar> call must roll back outer TapeScope"
    );

    // And Langnau calibration rollback on error!
    bad_tv_market.lambda_max = 1.5;
    let bad_cfg = LangnauCalibrationConfig {
        expiries: vec![0.5],
        strike_grid: vec![vec![100.0]],
        root_tol: 1e-13,
        max_iter: 128,
        compute_ift_sensitivity: true,
    };
    let _err_cal = LangnauQuantileLcCalibrator::calibrate(
        &bad_tv_market,
        &LscSmileSurface::Flat(TapeVar::from_f64(0.20)),
        &bad_cfg,
    );
    assert!(_err_cal.is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        scalar_len_before,
        "failing Langnau calibration must roll back outer TapeScope"
    );

    let scalar_adj = TapeScope::gradient_from(ty);
    assert!((scalar_adj.gradient(tx) - 27.0).abs() < 1e-12);
    drop(scalar_guard);
}

#[test]
fn test_quoted_grid_constituents_and_piecewise_rates_simd_aad_parity() {
    let grid_surf = |base: f64| LscSmileSurface::QuotedGrid {
        expiries: vec![0.5, 1.0],
        log_moneyness: vec![-0.25, -0.10, 0.0, 0.10, 0.25],
        implied_vols: vec![
            vec![base + 0.03, base + 0.012, base, base - 0.008, base - 0.012],
            vec![
                base + 0.032,
                base + 0.014,
                base + 0.002,
                base - 0.006,
                base - 0.010,
            ],
        ],
    };
    let market = LscMarketSpec {
        spots: vec![100.0, 98.0],
        index_weights: vec![0.55, 0.45],
        rate: LscRateSchedule::PiecewiseConstant {
            times: vec![0.5, 1.0],
            rates: vec![0.025, 0.040],
        },
        div_yields: vec![0.01, 0.015],
        constituent_surfaces: vec![grid_surf(0.24), grid_surf(0.28)],
        base_correlation: equicorr_matrix(2, 0.30),
        lambda_max: 0.90,
        jacobi: LscJacobiParams::stochastic(0.05, 1.0, 0.0, 0.30, -0.45, 0.20),
    };
    let lc = LscLocalCorrelationGrid::try_new(
        vec![0.0],
        vec![vec![80.0, 98.0, 120.0]],
        vec![vec![0.50, 0.35, 0.20]],
        0.90,
    )
    .unwrap();
    let model = LscCalibratedModel::try_new(market, lc).unwrap();
    let payoff = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::Volatility,
        position: LscPayoffPosition::Call,
        constituent_weights: vec![0.55, 0.45],
        strike: 0.02,
        notional: 100.0,
        observation_times: vec![0.25, 0.5, 0.75, 1.0],
        annualization_factor: None,
    });
    let mc = LscMcConfig {
        n_paths: 13, // tail-masked non-multiple of 8
        substeps_per_obs: 2,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 73 },
    };

    let simd = try_price_lsc_exotic_simd_aad(&model, &payoff, &mc).unwrap();
    let scalar = try_price_lsc_exotic_scalar_aad(&model, &payoff, &mc).unwrap();
    assert!((simd.price - scalar.price).abs() < 1e-12);
    assert_eq!(simd.greeks.rate_bucket_rhos.len(), 2);
    for b in 0..2 {
        assert!(
            (simd.greeks.rate_bucket_rhos[b] - scalar.greeks.rate_bucket_rhos[b]).abs() < 1e-11
        );
    }
    // Check central FD on rate bucket 0, rate bucket 1, and QuotedGrid constituent 0 quote #2 (ATM, t=0.5).
    let h = 1e-5;
    for b in 0..2 {
        let mut m_up = model.clone();
        let mut m_dn = model.clone();
        if let LscRateSchedule::PiecewiseConstant { rates, .. } = &mut m_up.market.rate {
            rates[b] += h;
        }
        if let LscRateSchedule::PiecewiseConstant { rates, .. } = &mut m_dn.market.rate {
            rates[b] -= h;
        }
        let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&m_up, &payoff, &mc).unwrap();
        let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&m_dn, &payoff, &mc).unwrap();
        let fd = (p_up - p_dn) / (2.0 * h);
        assert!(
            (simd.greeks.rate_bucket_rhos[b] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "rate bucket {b} AAD {} vs FD {fd}",
            simd.greeks.rate_bucket_rhos[b]
        );
    }
    let mut m_up = model.clone();
    let mut m_dn = model.clone();
    let mut q_up = model.market.constituent_surfaces[0].quote_values();
    let mut q_dn = q_up.clone();
    q_up[2] += h;
    q_dn[2] -= h;
    m_up.market.constituent_surfaces[0] = model.market.constituent_surfaces[0]
        .with_updated_quotes(&q_up)
        .unwrap();
    m_dn.market.constituent_surfaces[0] = model.market.constituent_surfaces[0]
        .with_updated_quotes(&q_dn)
        .unwrap();
    let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&m_up, &payoff, &mc).unwrap();
    let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&m_dn, &payoff, &mc).unwrap();
    let fd_q2 = (p_up - p_dn) / (2.0 * h);
    assert!(
        (simd.greeks.constituent_vol_vegas[0][2] - fd_q2).abs() < 1e-5 * (1.0 + fd_q2.abs()),
        "QuotedGrid constituent vega AAD {} vs FD {fd_q2}",
        simd.greeks.constituent_vol_vegas[0][2]
    );
}

#[test]
fn test_convex_factor_spd_and_unit_diagonal_exact() {
    let r0 = vec![
        vec![1.0, 0.25, -0.10, 0.15],
        vec![0.25, 1.0, 0.30, 0.05],
        vec![-0.10, 0.30, 1.0, 0.20],
        vec![0.15, 0.05, 0.20, 1.0],
    ];
    let l0 = ql_exotics::cholesky_spd(&r0).expect("SPD Cholesky");
    let d = 4;
    for lam in [0.0, 0.25, 0.60, 0.95] {
        // Check exact analytical covariance of sqrt(1-lam)*(L0*eps) + sqrt(lam)*eps_sys*1:
        // Cov = (1-lam) * L0 * L0^T + lam * 1 * 1^T = (1-lam)*R0 + lam*1*1^T.
        let mut cov = vec![vec![0.0; d]; d];
        for i in 0..d {
            for j in 0..d {
                let mut dot = 0.0;
                for k in 0..=i.min(j) {
                    dot += l0[i * d + k] * l0[j * d + k];
                }
                cov[i][j] = (1.0 - lam) * dot + lam;
                let expected = (1.0 - lam) * r0[i][j] + lam;
                assert!((cov[i][j] - expected).abs() < 1e-14);
            }
            assert!((cov[i][i] - 1.0).abs() < 1e-14);
        }
        // Strictly SPD preserved for every lambda in [0, 1).
        assert!(ql_exotics::cholesky_spd(&cov).is_ok());
    }
}

// =============================================================================
// Numerical Edge-Case, Monotonicity & Tape-Isolation Regression Tests
// =============================================================================

#[test]
fn test_iid_philox_std_error_matches_exact_sample_se_and_antithetic_odd_even() {
    let market = LscMarketSpec {
        spots: vec![100.0, 98.0],
        index_weights: vec![0.5, 0.5],
        rate: LscRateSchedule::Flat(0.03),
        div_yields: vec![0.01, 0.015],
        constituent_surfaces: vec![LscSmileSurface::Flat(0.24), LscSmileSurface::Flat(0.28)],
        base_correlation: equicorr_matrix(2, 0.35),
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    let model = LscCalibratedModel::constant_correlation(market).unwrap();
    let payoff = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
        notional: 100.0,
        option_type: OptionType::Call,
        strike: 90.0,
        maturity: 1.0,
        simulation_times: None,
        single_asset_index: None,
    });

    // Extract individual i.i.d. Philox path PVs for paths 0..20 via prefix sums.
    let n_even = 20usize;
    let seed = 424242u64;
    let mut path_pvs = Vec::with_capacity(n_even);
    let mut prev_sum = 0.0;
    for k in 1..=n_even {
        let mc_k = LscMcConfig {
            n_paths: k,
            substeps_per_obs: 1,
            generator: LscPathGenerator::Philox { seed },
        };
        let (mean_k, _, _) = try_price_lsc_exotic_primal_simd(&model, &payoff, &mc_k).unwrap();
        let sum_k = mean_k * k as f64;
        path_pvs.push(sum_k - prev_sum);
        prev_sum = sum_k;
    }

    // 1. i.i.d. n_paths = 2 must report exact 2-sample SE |v0 - v1| / 2 > 0 (not 0.0).
    let mc_iid_2 = LscMcConfig {
        n_paths: 2,
        substeps_per_obs: 1,
        generator: LscPathGenerator::Philox { seed },
    };
    let expected_se_2 = (path_pvs[0] - path_pvs[1]).abs() * 0.5;
    assert!(expected_se_2 > 1e-6, "test paths should be distinct");
    let (_, se_iid_2, _) = try_price_lsc_exotic_primal_simd(&model, &payoff, &mc_iid_2).unwrap();
    let simd_iid_2 = try_price_lsc_exotic_simd_aad(&model, &payoff, &mc_iid_2).unwrap();
    assert!((se_iid_2 - expected_se_2).abs() < 1e-12);
    assert!((simd_iid_2.std_error - expected_se_2).abs() < 1e-12);

    // 2. i.i.d. n_paths = 20 must match exact i.i.d. sample SE (n-1 = 19 DOF), not paired SE.
    let mean_20 = path_pvs.iter().sum::<f64>() / n_even as f64;
    let var_20 = path_pvs.iter().map(|&v| (v - mean_20).powi(2)).sum::<f64>() / (n_even - 1) as f64;
    let expected_se_20 = (var_20 / n_even as f64).sqrt();
    let mc_iid_20 = LscMcConfig {
        n_paths: n_even,
        substeps_per_obs: 1,
        generator: LscPathGenerator::Philox { seed },
    };
    let (p_primal, se_primal, _) =
        try_price_lsc_exotic_primal_simd(&model, &payoff, &mc_iid_20).unwrap();
    let r_simd = try_price_lsc_exotic_simd_aad(&model, &payoff, &mc_iid_20).unwrap();
    let r_scalar = try_price_lsc_exotic_scalar_aad(&model, &payoff, &mc_iid_20).unwrap();
    assert!((p_primal - mean_20).abs() < 1e-12);
    assert!(
        (se_primal - expected_se_20).abs() < 1e-12,
        "i.i.d. SE mismatch: got {se_primal} expected {expected_se_20}"
    );
    assert!((r_simd.std_error - expected_se_20).abs() < 1e-12);
    assert!((r_scalar.std_error - expected_se_20).abs() < 1e-12);

    // 3. Antithetic PhiloxAntithetic: n=2 -> SE=0.0, n=20 -> exact 10-pair SE, n=19 -> finite SE > 0.
    let mc_anti_2 = LscMcConfig {
        n_paths: 2,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed },
    };
    let (_, se_anti_2, _) = try_price_lsc_exotic_primal_simd(&model, &payoff, &mc_anti_2).unwrap();
    assert_eq!(se_anti_2, 0.0);

    let mut anti_pvs = Vec::with_capacity(n_even);
    let mut prev_anti = 0.0;
    for k in 1..=n_even {
        let mc_k = LscMcConfig {
            n_paths: k,
            substeps_per_obs: 1,
            generator: LscPathGenerator::PhiloxAntithetic { seed },
        };
        let (mk, _, _) = try_price_lsc_exotic_primal_simd(&model, &payoff, &mc_k).unwrap();
        let sk = mk * k as f64;
        anti_pvs.push(sk - prev_anti);
        prev_anti = sk;
    }
    let pair_means: Vec<f64> = anti_pvs
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| 0.5 * (a + b))
        .collect();
    let pm_avg = pair_means.iter().sum::<f64>() / pair_means.len() as f64;
    let pm_var = pair_means
        .iter()
        .map(|&v| (v - pm_avg).powi(2))
        .sum::<f64>()
        / (pair_means.len() - 1) as f64;
    let expected_anti_se_20 = (pm_var / pair_means.len() as f64).sqrt();
    let mc_anti_20 = LscMcConfig {
        n_paths: n_even,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed },
    };
    let (_, se_anti_20, _) =
        try_price_lsc_exotic_primal_simd(&model, &payoff, &mc_anti_20).unwrap();
    assert!((se_anti_20 - expected_anti_se_20).abs() < 1e-12);

    let mc_anti_19 = LscMcConfig {
        n_paths: 19,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed },
    };
    let (_, se_anti_19, _) =
        try_price_lsc_exotic_primal_simd(&model, &payoff, &mc_anti_19).unwrap();
    assert!(se_anti_19.is_finite() && se_anti_19 > 0.0);
}

#[test]
fn test_c2_pchip_and_ad_pchip_preserve_strict_monotonicity_under_steep_spacing() {
    // Steep spacing counterexample: strictly increasing with extreme spacing ratio 100:1.
    let x = vec![0.0, 0.01, 1.01, 1.02];
    let y_inc = vec![0.0, 1.0, 2.0, 3.0];
    let slice_inc = C2PchipSlice::try_new(x.clone(), y_inc.clone()).unwrap();

    // Interval sum constraint alpha_0 + alpha_1 <= 2.4 must hold on every interval.
    for i in 0..x.len() - 1 {
        let sec = (y_inc[i + 1] - y_inc[i]) / (x[i + 1] - x[i]);
        let sum_alpha = (slice_inc.slopes[i] + slice_inc.slopes[i + 1]) / sec;
        assert!(
            sum_alpha <= 2.4 + 1e-12,
            "interval {i} violated alpha_0 + alpha_1 <= 2.4: {sum_alpha}"
        );
    }

    // Midpoint derivative at 0.51 was previously -0.25; must now be strictly positive everywhere.
    let (_, d1_mid, _) = slice_inc.eval_value_derivs(0.51);
    assert!(
        d1_mid > 0.0,
        "midpoint derivative must be strictly positive, got {d1_mid}"
    );
    let mut prev_v = f64::NEG_INFINITY;
    for k in 0..=1000 {
        let z = x[0] + (x[x.len() - 1] - x[0]) * (k as f64 / 1000.0);
        let (v, d1, _) = slice_inc.eval_value_derivs(z);
        assert!(
            d1 >= -1e-15,
            "increasing slice negative derivative {d1} at z={z}"
        );
        if k > 0 {
            assert!(
                v > prev_v,
                "increasing slice non-monotone at z={z}: {v} <= {prev_v}"
            );
        }
        prev_v = v;
    }

    // Mirrored strictly decreasing counterexample.
    let y_dec = vec![3.0, 2.0, 1.0, 0.0];
    let slice_dec = C2PchipSlice::try_new(x.clone(), y_dec).unwrap();
    let mut prev_dec = f64::INFINITY;
    for k in 0..=1000 {
        let z = x[0] + (x[x.len() - 1] - x[0]) * (k as f64 / 1000.0);
        let (v, d1, _) = slice_dec.eval_value_derivs(z);
        assert!(
            d1 <= 1e-15,
            "decreasing slice positive derivative {d1} at z={z}"
        );
        if k > 0 {
            assert!(
                v < prev_dec,
                "decreasing slice non-monotone at z={z}: {v} >= {prev_dec}"
            );
        }
        prev_dec = v;
    }

    // Exercise AdPchipSlice in the active sum_alpha > 2.4 regime and verify TapeVar8 == Scalar == FD.
    let market = LscMarketSpec {
        spots: vec![100.0, 100.0],
        index_weights: vec![0.5, 0.5],
        rate: LscRateSchedule::Flat(0.02),
        div_yields: vec![0.01, 0.01],
        constituent_surfaces: vec![LscSmileSurface::Flat(0.25), LscSmileSurface::Flat(0.25)],
        base_correlation: equicorr_matrix(2, 0.20),
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    let lc = LscLocalCorrelationGrid::try_new(
        vec![0.0],
        vec![vec![90.0, 90.05, 110.05, 110.10]],
        vec![vec![0.10, 0.25, 0.40, 0.55]],
        0.90,
    )
    .unwrap();
    let model = LscCalibratedModel::try_new(market, lc).unwrap();
    let payoff = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::Variance,
        position: LscPayoffPosition::Swap,
        constituent_weights: vec![0.5, 0.5],
        strike: 0.0,
        notional: 100.0,
        observation_times: vec![0.25, 0.5, 0.75, 1.0],
        annualization_factor: None,
    });
    let mc = LscMcConfig {
        n_paths: 16,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 77 },
    };
    let simd = try_price_lsc_exotic_simd_aad(&model, &payoff, &mc).unwrap();
    let scalar = try_price_lsc_exotic_scalar_aad(&model, &payoff, &mc).unwrap();
    assert!((simd.price - scalar.price).abs() < 1e-12);
    let h = 1e-5;
    for g in 0..4 {
        let mut m_up = model.clone();
        let mut m_dn = model.clone();
        m_up.local_correlation.lambdas[0][g] += h;
        m_dn.local_correlation.lambdas[0][g] -= h;
        let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&m_up, &payoff, &mc).unwrap();
        let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&m_dn, &payoff, &mc).unwrap();
        let fd = (p_up - p_dn) / (2.0 * h);
        let a_simd = simd.greeks.lambda_grid_sensitivities[0][g];
        let a_scal = scalar.greeks.lambda_grid_sensitivities[0][g];
        assert!((a_simd - a_scal).abs() < 1e-11 * (1.0 + a_simd.abs()));
        assert!(
            (a_simd - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "steep AdPchipSlice lambda[{g}] AAD {a_simd} vs FD {fd}"
        );
    }
}

#[test]
fn test_quoted_grid_unified_var_slice_continuity_across_t0_and_simd_parity() {
    // Arbitrage-free skewed QuotedGrid where PCHIP(sigma_0)^2 != PCHIP(sigma_0^2) between knots.
    let t0 = 0.5;
    let multi_grid = LscSmileSurface::QuotedGrid {
        expiries: vec![t0, 1.0],
        log_moneyness: vec![-0.30, -0.15, 0.0, 0.15, 0.30],
        implied_vols: vec![
            vec![0.28, 0.245, 0.22, 0.205, 0.198],
            vec![0.285, 0.250, 0.225, 0.210, 0.203],
        ],
    };
    let single_grid = LscSmileSurface::QuotedGrid {
        expiries: vec![t0],
        log_moneyness: vec![-0.30, -0.15, 0.0, 0.15, 0.30],
        implied_vols: vec![vec![0.28, 0.245, 0.22, 0.205, 0.198]],
    };

    let eps = 1e-7;
    for y in [-0.225, -0.075, 0.075, 0.225] {
        // Implied vol is constant on [0, T_0] and continuous across T_0^-.
        let iv_0 = multi_grid.implied_vol_at_log_moneyness(0.0, y).unwrap();
        let iv_minus = multi_grid
            .implied_vol_at_log_moneyness(t0 - eps, y)
            .unwrap();
        let iv_t0 = multi_grid.implied_vol_at_log_moneyness(t0, y).unwrap();
        let iv_plus = multi_grid
            .implied_vol_at_log_moneyness(t0 + eps, y)
            .unwrap();
        assert!((iv_0 - iv_t0).abs() < 1e-14);
        assert!((iv_minus - iv_t0).abs() < 1e-14);
        assert!(
            (iv_plus - iv_t0).abs() < 1e-6,
            "implied vol jump at T_0^+ for y={y}: {iv_t0} vs {iv_plus}"
        );

        // Dupire local vol is smooth down to t = 0 and continuous across T_0 on single-expiry grid.
        let lv_0 = single_grid
            .dupire_local_vol_at_log_moneyness(0.0, y)
            .unwrap();
        let lv_tiny = single_grid
            .dupire_local_vol_at_log_moneyness(1e-9, y)
            .unwrap();
        let lv_minus = single_grid
            .dupire_local_vol_at_log_moneyness(t0 - eps, y)
            .unwrap();
        let lv_t0 = single_grid
            .dupire_local_vol_at_log_moneyness(t0, y)
            .unwrap();
        let lv_plus = single_grid
            .dupire_local_vol_at_log_moneyness(t0 + eps, y)
            .unwrap();
        assert!(lv_0.is_finite() && lv_0 > 0.0);
        assert!((lv_0 - lv_tiny).abs() < 1e-7);
        assert!(
            (lv_minus - lv_t0).abs() < 1e-6 && (lv_plus - lv_t0).abs() < 1e-6,
            "single-expiry Dupire local vol jump at T_0 for y={y}: {lv_minus}, {lv_t0}, {lv_plus}"
        );

        // At t = T_0, Dupire local vol matches Gatheral's formula on total_variance_jet(T_0, y).
        let (w, w_t, w_y, w_yy) = single_grid.total_variance_jet(t0, y).unwrap();
        let term1 = 1.0 - (y * w_y) / (2.0 * w);
        let g = term1 * term1 - (w_y * w_y) * (0.25 / w + 0.0625) + 0.5 * w_yy;
        let expected_lv = (w_t / g).sqrt();
        assert!(
            (lv_t0 - expected_lv).abs() < 1e-13,
            "Dupire t<=T_0 variance-jet mismatch at y={y}: {lv_t0} vs {expected_lv}"
        );
    }

    // Verify AdSmileSurface::QuotedGrid (t <= T_0 and t > T_0) matches scalar AAD and central FD.
    let market = LscMarketSpec {
        spots: vec![100.0, 102.0],
        index_weights: vec![0.5, 0.5],
        rate: LscRateSchedule::Flat(0.03),
        div_yields: vec![0.01, 0.01],
        constituent_surfaces: vec![multi_grid.clone(), multi_grid],
        base_correlation: equicorr_matrix(2, 0.30),
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    let model = LscCalibratedModel::constant_correlation(market).unwrap();
    let payoff = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::Variance,
        position: LscPayoffPosition::Call,
        constituent_weights: vec![0.5, 0.5],
        strike: 0.01,
        notional: 100.0,
        observation_times: vec![0.1, 0.25, 0.5, 0.75, 1.0],
        annualization_factor: None,
    });
    let mc = LscMcConfig {
        n_paths: 15,
        substeps_per_obs: 2,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 91 },
    };
    let simd = try_price_lsc_exotic_simd_aad(&model, &payoff, &mc).unwrap();
    let scalar = try_price_lsc_exotic_scalar_aad(&model, &payoff, &mc).unwrap();
    assert!((simd.price - scalar.price).abs() < 1e-12);
    let h = 1e-5;
    for q in [1usize, 2, 3, 7] {
        assert!(
            (simd.greeks.constituent_vol_vegas[0][q] - scalar.greeks.constituent_vol_vegas[0][q])
                .abs()
                < 1e-11
        );
        let mut qs_up = model.market.constituent_surfaces[0].quote_values();
        let mut qs_dn = qs_up.clone();
        qs_up[q] += h;
        qs_dn[q] -= h;
        let mut m_up = model.clone();
        let mut m_dn = model.clone();
        m_up.market.constituent_surfaces[0] = model.market.constituent_surfaces[0]
            .with_updated_quotes(&qs_up)
            .unwrap();
        m_dn.market.constituent_surfaces[0] = model.market.constituent_surfaces[0]
            .with_updated_quotes(&qs_dn)
            .unwrap();
        let (p_up, _, _) = try_price_lsc_exotic_primal_simd(&m_up, &payoff, &mc).unwrap();
        let (p_dn, _, _) = try_price_lsc_exotic_primal_simd(&m_dn, &payoff, &mc).unwrap();
        let fd = (p_up - p_dn) / (2.0 * h);
        assert!(
            (simd.greeks.constituent_vol_vegas[0][q] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "QuotedGrid t<=T_0 vega[{q}] AAD {} vs FD {fd}",
            simd.greeks.constituent_vol_vegas[0][q]
        );
    }
}

#[test]
fn test_jacobi_coupling_sens_at_zero_xi_and_dual2_mixed_partials() {
    let base_market = LscMarketSpec {
        spots: vec![100.0, 98.0, 102.0],
        index_weights: vec![1.0 / 3.0; 3],
        rate: LscRateSchedule::Flat(0.03),
        div_yields: vec![0.01, 0.01, 0.01],
        constituent_surfaces: vec![
            LscSmileSurface::Flat(0.24),
            LscSmileSurface::Flat(0.26),
            LscSmileSurface::Flat(0.22),
        ],
        base_correlation: equicorr_matrix(3, 0.25),
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    let lc = LscLocalCorrelationGrid::flat(0.35, 0.90).unwrap();
    let payoff = LscExoticPayoff::Dispersion(LscDispersionOptionSpec {
        metric: LscDispersionMetric::Variance,
        position: LscPayoffPosition::Swap,
        constituent_weights: vec![1.0 / 3.0; 3],
        strike: 0.0,
        notional: 1_000.0,
        observation_times: vec![0.25, 0.5, 0.75, 1.0],
        annualization_factor: None,
    });
    let mc = LscMcConfig {
        n_paths: 16,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 303 },
    };

    // Case A & B: xi_rho = 0, coupling_scale = 0, with non-zero alpha_0 and/or alpha_bar.
    for (label, jacobi) in [
        (
            "alpha0_and_alpha_bar",
            LscJacobiParams::stochastic(0.35, 1.5, -0.20, 0.0, -0.4, 0.0),
        ),
        (
            "only_alpha_bar",
            LscJacobiParams::stochastic(0.0, 1.5, 0.40, 0.0, 0.0, 0.0),
        ),
    ] {
        let mut mkt = base_market.clone();
        mkt.jacobi = jacobi;
        let model = LscCalibratedModel::try_new(mkt, lc.clone()).unwrap();
        let simd = try_price_lsc_exotic_simd_aad(&model, &payoff, &mc).unwrap();
        let scalar = try_price_lsc_exotic_scalar_aad(&model, &payoff, &mc).unwrap();

        // Second-order forward FD in coupling_scale >= 0: (-3f(0) + 4f(h) - f(2h)) / (2h).
        let h = 1e-5;
        let mut m1 = model.clone();
        let mut m2 = model.clone();
        m1.market.jacobi.coupling_scale = h;
        m2.market.jacobi.coupling_scale = 2.0 * h;
        let (p0, _, _) = try_price_lsc_exotic_primal_simd(&model, &payoff, &mc).unwrap();
        let (p1, _, _) = try_price_lsc_exotic_primal_simd(&m1, &payoff, &mc).unwrap();
        let (p2, _, _) = try_price_lsc_exotic_primal_simd(&m2, &payoff, &mc).unwrap();
        let fd = (-3.0 * p0 + 4.0 * p1 - p2) / (2.0 * h);

        assert!(
            fd.abs() > 1e-2,
            "{label}: expected significant non-zero dV/dc_alpha, got {fd}"
        );
        assert!(
            (simd.greeks.jacobi_coupling_sens - scalar.greeks.jacobi_coupling_sens).abs() < 1e-11
        );
        assert!(
            (simd.greeks.jacobi_coupling_sens - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "{label}: coupling_sens AAD {} vs FD {fd}",
            simd.greeks.jacobi_coupling_sens
        );

        // Also check generic Dual<1> seeded on coupling_scale.
        let dual_model = LscCalibratedModel {
            market: LscMarketSpec {
                spots: model
                    .market
                    .spots
                    .iter()
                    .copied()
                    .map(Dual::<1>::from_f64)
                    .collect(),
                index_weights: model
                    .market
                    .index_weights
                    .iter()
                    .copied()
                    .map(Dual::from_f64)
                    .collect(),
                rate: LscRateSchedule::Flat(Dual::from_f64(0.03)),
                div_yields: model
                    .market
                    .div_yields
                    .iter()
                    .copied()
                    .map(Dual::from_f64)
                    .collect(),
                constituent_surfaces: vec![
                    LscSmileSurface::Flat(Dual::from_f64(0.24)),
                    LscSmileSurface::Flat(Dual::from_f64(0.26)),
                    LscSmileSurface::Flat(Dual::from_f64(0.22)),
                ],
                base_correlation: model
                    .market
                    .base_correlation
                    .iter()
                    .map(|r| r.iter().copied().map(Dual::from_f64).collect())
                    .collect(),
                lambda_max: 0.90,
                jacobi: LscJacobiParams::stochastic(
                    Dual::from_f64(jacobi.alpha_0),
                    Dual::from_f64(jacobi.kappa_rho),
                    Dual::from_f64(jacobi.alpha_bar),
                    Dual::from_f64(jacobi.xi_rho),
                    Dual::from_f64(jacobi.eta_rho_index),
                    Dual::new(0.0, 0),
                ),
            },
            local_correlation: LscLocalCorrelationGrid::flat(Dual::from_f64(0.35), 0.90).unwrap(),
            calibration_ift: None,
            quote_layout: None,
        };
        let dual_v = try_price_lsc_exotic_generic(&dual_model, &payoff, &mc).unwrap();
        assert!((dual_v.d[0] - simd.greeks.jacobi_coupling_sens).abs() < 1e-11);
    }

    // Case C: Dual2<4> mixed second partials at all-zero primal Jacobi state
    // (alpha_0 = alpha_bar = xi_rho = coupling_scale = 0, kappa_rho = 1.5).
    type D2 = Dual2<4>;
    let dual2_model = LscCalibratedModel {
        market: LscMarketSpec {
            spots: base_market
                .spots
                .iter()
                .copied()
                .map(D2::from_f64)
                .collect(),
            index_weights: base_market
                .index_weights
                .iter()
                .copied()
                .map(D2::from_f64)
                .collect(),
            rate: LscRateSchedule::Flat(D2::from_f64(0.03)),
            div_yields: base_market
                .div_yields
                .iter()
                .copied()
                .map(D2::from_f64)
                .collect(),
            constituent_surfaces: vec![
                LscSmileSurface::Flat(D2::from_f64(0.24)),
                LscSmileSurface::Flat(D2::from_f64(0.26)),
                LscSmileSurface::Flat(D2::from_f64(0.22)),
            ],
            base_correlation: base_market
                .base_correlation
                .iter()
                .map(|r| r.iter().copied().map(D2::from_f64).collect())
                .collect(),
            lambda_max: 0.90,
            jacobi: LscJacobiParams::stochastic(
                D2::variable(0.0, 1), // lane 1: alpha_0
                D2::from_f64(1.5),
                D2::variable(0.0, 2), // lane 2: alpha_bar
                D2::variable(0.0, 3), // lane 3: xi_rho
                D2::from_f64(0.0),
                D2::variable(0.0, 0), // lane 0: coupling_scale
            ),
        },
        local_correlation: LscLocalCorrelationGrid::flat(D2::from_f64(0.35), 0.90).unwrap(),
        calibration_ift: None,
        quote_layout: None,
    };
    let d2_res = try_price_lsc_exotic_generic(&dual2_model, &payoff, &mc).unwrap();

    // Cross-check d^2 V / (d c_alpha d theta) via first-order AAD dV/dc_alpha bumped along theta!
    let h = 1e-4;
    let check_mixed =
        |label: &str, lane: usize, mutator: &dyn Fn(&mut LscJacobiParams<f64>, f64)| {
            let mut m_up = base_market.clone();
            m_up.jacobi.kappa_rho = 1.5;
            mutator(&mut m_up.jacobi, h);
            let mdl_up = LscCalibratedModel::try_new(m_up, lc.clone()).unwrap();
            let g_up = try_price_lsc_exotic_simd_aad(&mdl_up, &payoff, &mc)
                .unwrap()
                .greeks
                .jacobi_coupling_sens;
            let fd_mixed = g_up / h; // since dV/dc_alpha == 0 at theta = 0
            assert!(
                fd_mixed.abs() > 1e-3,
                "{label}: expected non-zero mixed partial, got {fd_mixed}"
            );
            assert!(
                (d2_res.d2[0][lane] - fd_mixed).abs() < 1e-4 * (1.0 + fd_mixed.abs()),
                "{label}: Dual2 mixed partial {} vs FD {fd_mixed}",
                d2_res.d2[0][lane]
            );
        };
    check_mixed("d2/(dc_alpha dalpha_0)", 1, &|j, dh| j.alpha_0 += dh);
    check_mixed("d2/(dc_alpha dalpha_bar)", 2, &|j, dh| j.alpha_bar += dh);
    check_mixed("d2/(dc_alpha dxi_rho)", 3, &|j, dh| j.xi_rho += dh);
}

#[test]
fn test_tape_rollback_on_err_helpers_and_from_log_moneyness_zero_orphans() {
    let _guard = TapeScope::guard();
    let tx = TapeScope::with_active(|t| t.input(2.5));
    let ty = tx * tx;
    let len_before = TapeScope::with_active(|t| t.len());

    // 1. cholesky_spd failing at pivot i = 2 rolls back partial row-0/1 TapeVar ops.
    let c01 = TapeScope::with_active(|t| t.input(0.9));
    let c02 = TapeScope::with_active(|t| t.input(0.9));
    let c12 = TapeScope::with_active(|t| t.input(-0.9));
    let len_inputs = TapeScope::with_active(|t| t.len());
    let non_spd_3x3 = vec![
        vec![TapeVar::from_f64(1.0), c01, c02],
        vec![c01, TapeVar::from_f64(1.0), c12],
        vec![c02, c12, TapeVar::from_f64(1.0)],
    ];
    assert!(matches!(
        ql_exotics::cholesky_spd(&non_spd_3x3),
        Err(LscExoticError::InvalidCorrelation(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_inputs,
        "failing cholesky_spd must roll back partial Cholesky nodes"
    );

    // 2. LscMarketSpec::validate with the same non-SPD matrix rolls back cleanly.
    let bad_market_tv = LscMarketSpec {
        spots: vec![tx, tx, tx],
        index_weights: vec![
            TapeVar::from_f64(1.0 / 3.0),
            TapeVar::from_f64(1.0 / 3.0),
            TapeVar::from_f64(1.0 / 3.0),
        ],
        rate: LscRateSchedule::Flat(TapeVar::from_f64(0.03)),
        div_yields: vec![
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.01),
        ],
        constituent_surfaces: vec![
            LscSmileSurface::Flat(TapeVar::from_f64(0.25)),
            LscSmileSurface::Flat(TapeVar::from_f64(0.25)),
            LscSmileSurface::Flat(TapeVar::from_f64(0.25)),
        ],
        base_correlation: non_spd_3x3,
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    assert!(matches!(
        bad_market_tv.validate(),
        Err(LscExoticError::InvalidCorrelation(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_inputs,
        "failing LscMarketSpec::validate must roll back partial Cholesky nodes"
    );

    // 3. Fallible LscSmileSurface<TapeVar> evaluators roll back ops from slice 0 & ln(K/F) on Err.
    let v_act = TapeScope::with_active(|t| t.input(0.25));
    let k_act = TapeScope::with_active(|t| t.input(105.0));
    let f_act = TapeScope::with_active(|t| t.input(100.0));
    let y_act = TapeScope::with_active(|t| t.input(0.05));
    let len_surf = TapeScope::with_active(|t| t.len());
    let broken_grid = LscSmileSurface::QuotedGrid {
        expiries: vec![0.5, 1.0],
        log_moneyness: vec![-0.1, 0.0, 0.1],
        implied_vols: vec![vec![v_act, v_act, v_act], vec![v_act, v_act]], // slice 1 wrong len!
    };
    assert!(broken_grid.implied_vol(0.75, k_act, f_act).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);
    assert!(
        broken_grid
            .implied_vol_at_log_moneyness(0.75, y_act)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);
    assert!(broken_grid.total_variance_jet(0.75, y_act).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);
    assert!(broken_grid.dupire_local_vol(0.75, k_act, f_act).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);
    assert!(
        broken_grid
            .dupire_local_vol_at_log_moneyness(0.75, y_act)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);
    assert!(broken_grid.marginal_cdf_and_density_y(0.75, y_act).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);

    // 4. LscLocalCorrelationGrid::eval_leverage guards empty times (no underflow panic) & rolls back.
    let empty_lc = LscLocalCorrelationGrid::<TapeVar<f64>> {
        times: Vec::new(),
        strikes: Vec::new(),
        lambdas: Vec::new(),
        lambda_max: 0.90,
        lambda_shift: TapeVar::from_f64(0.0),
    };
    assert!(matches!(
        empty_lc.eval_leverage(0.5, f_act),
        Err(LscExoticError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);

    let broken_lc = LscLocalCorrelationGrid::<TapeVar<f64>> {
        times: vec![0.0],
        strikes: vec![vec![100.0, 90.0]], // non-increasing strikes
        lambdas: vec![vec![v_act, v_act]],
        lambda_max: 0.90,
        lambda_shift: TapeVar::from_f64(0.0),
    };
    assert!(broken_lc.eval_leverage(0.5, f_act).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_surf);

    // 5. LangnauCalibrationConfig::from_log_moneyness_grid records ZERO orphan ops on Ok and Err.
    let ok_market_tv = LscMarketSpec {
        spots: vec![f_act, k_act],
        index_weights: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)],
        rate: LscRateSchedule::Flat(v_act),
        div_yields: vec![TapeVar::from_f64(0.01), TapeVar::from_f64(0.01)],
        constituent_surfaces: vec![LscSmileSurface::Flat(v_act), LscSmileSurface::Flat(v_act)],
        base_correlation: vec![
            vec![TapeVar::from_f64(1.0), TapeVar::from_f64(0.3)],
            vec![TapeVar::from_f64(0.3), TapeVar::from_f64(1.0)],
        ],
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    let cfg_ok = LangnauCalibrationConfig::from_log_moneyness_grid(
        &ok_market_tv,
        vec![0.25, 0.5, 1.0],
        &[-0.1, 0.0, 0.1],
    )
    .unwrap();
    assert_eq!(cfg_ok.strike_grid.len(), 3);
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_surf,
        "from_log_moneyness_grid must record zero orphan ops on Ok"
    );
    assert!(matches!(
        LangnauCalibrationConfig::from_log_moneyness_grid(
            &ok_market_tv,
            vec![0.5, 0.25], // non-increasing expiries rejected up front
            &[-0.1, 0.0, 0.1],
        ),
        Err(LscExoticError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_surf,
        "from_log_moneyness_grid must record zero orphan ops on Err"
    );

    assert!(len_surf >= len_before);
    let adj = TapeScope::gradient_from(ty);
    assert!((adj.gradient(tx) - 5.0).abs() < 1e-12);
}

#[test]
fn test_parametric_smile_interior_extremum_and_lambda_max_mismatch_rejected() {
    // 1. Interior parabola minimum dips below zero at u* = -skew / convexity = 4/7 in (-1, 1),
    //    even though u in {-1, 0, +1} are all strictly positive.
    let bad_min_smile = LscSmileSurface::ParametricSmile {
        atm_vol: 0.05,
        skew: -0.20,
        convexity: 0.35,
        wing_scale: 0.50,
    };
    assert!(matches!(
        bad_min_smile.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));

    // Interior parabola maximum exceeds MAX_VOL_CAP = 5.0 at u* = 4/7 in (-1, 1).
    let bad_max_smile = LscSmileSurface::ParametricSmile {
        atm_vol: 4.95,
        skew: 0.20,
        convexity: -0.35,
        wing_scale: 0.50,
    };
    assert!(matches!(
        bad_max_smile.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));

    // 2. Mismatched market.lambda_max != local_correlation.lambda_max rejected everywhere.
    let market = realistic_skewed_4asset_market(LscJacobiParams::deterministic());
    let lc_mismatched = LscLocalCorrelationGrid::flat(0.30, 0.80).unwrap(); // market.lambda_max = 0.92
    assert!(matches!(
        LscCalibratedModel::try_new(market.clone(), lc_mismatched.clone()),
        Err(LscExoticError::InvalidInput(_))
    ));

    // Manually constructed mismatched model must also be rejected by all 4 pricing entry points.
    let unvalidated_model = LscCalibratedModel {
        market,
        local_correlation: lc_mismatched,
        calibration_ift: None,
        quote_layout: None,
    };
    let payoff = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
        notional: 1.0,
        option_type: OptionType::Call,
        strike: 100.0,
        maturity: 1.0,
        simulation_times: None,
        single_asset_index: None,
    });
    let mc = LscMcConfig {
        n_paths: 16,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 11 },
    };
    assert!(matches!(
        try_price_lsc_exotic_simd_aad(&unvalidated_model, &payoff, &mc),
        Err(LscExoticError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_lsc_exotic_scalar_aad(&unvalidated_model, &payoff, &mc),
        Err(LscExoticError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_lsc_exotic_primal_simd(&unvalidated_model, &payoff, &mc),
        Err(LscExoticError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_lsc_exotic_generic(&unvalidated_model, &payoff, &mc),
        Err(LscExoticError::InvalidInput(_))
    ));
}

#[test]
fn test_langnau_dual2_hessian_vs_central_fd_under_constituent_smile_bumps() {
    type D2 = Dual2<4>;
    let base_mkt = realistic_skewed_4asset_market(LscJacobiParams::deterministic());
    let base_idx = realistic_index_smile();

    let cal_cfg = LangnauCalibrationConfig::from_log_moneyness_grid(
        &base_mkt,
        vec![0.5, 1.0],
        &[-0.18, 0.0, 0.16],
    )
    .unwrap();
    let cfg_no_ift = LangnauCalibrationConfig {
        compute_ift_sensitivity: false,
        ..cal_cfg.clone()
    };

    // Seed Dual2<4> on constituent 0 (atm_vol=lane 0, skew=lane 1, convexity=lane 2)
    // and constituent 1 (atm_vol=lane 3).
    let lift_mkt = |m: &LscMarketSpec<f64>| -> LscMarketSpec<D2> {
        let mut const_surfs = Vec::with_capacity(m.constituent_surfaces.len());
        for (i, s) in m.constituent_surfaces.iter().enumerate() {
            let LscSmileSurface::ParametricSmile {
                atm_vol,
                skew,
                convexity,
                wing_scale,
            } = *s
            else {
                unreachable!();
            };
            let surf_d2 = match i {
                0 => LscSmileSurface::ParametricSmile {
                    atm_vol: D2::variable(atm_vol, 0),
                    skew: D2::variable(skew, 1),
                    convexity: D2::variable(convexity, 2),
                    wing_scale: D2::from_f64(wing_scale),
                },
                1 => LscSmileSurface::ParametricSmile {
                    atm_vol: D2::variable(atm_vol, 3),
                    skew: D2::from_f64(skew),
                    convexity: D2::from_f64(convexity),
                    wing_scale: D2::from_f64(wing_scale),
                },
                _ => LscSmileSurface::ParametricSmile {
                    atm_vol: D2::from_f64(atm_vol),
                    skew: D2::from_f64(skew),
                    convexity: D2::from_f64(convexity),
                    wing_scale: D2::from_f64(wing_scale),
                },
            };
            const_surfs.push(surf_d2);
        }
        LscMarketSpec {
            spots: m.spots.iter().copied().map(D2::from_f64).collect(),
            index_weights: m.index_weights.iter().copied().map(D2::from_f64).collect(),
            rate: LscRateSchedule::Flat(D2::from_f64(0.03)),
            div_yields: m.div_yields.iter().copied().map(D2::from_f64).collect(),
            constituent_surfaces: const_surfs,
            base_correlation: m
                .base_correlation
                .iter()
                .map(|r| r.iter().copied().map(D2::from_f64).collect())
                .collect(),
            lambda_max: m.lambda_max,
            jacobi: LscJacobiParams::deterministic(),
        }
    };
    let LscSmileSurface::ParametricSmile {
        atm_vol: ia,
        skew: isk,
        convexity: icv,
        wing_scale: iws,
    } = base_idx
    else {
        unreachable!();
    };
    let idx_d2 = LscSmileSurface::ParametricSmile {
        atm_vol: D2::from_f64(ia),
        skew: D2::from_f64(isk),
        convexity: D2::from_f64(icv),
        wing_scale: D2::from_f64(iws),
    };

    let d2_res =
        LangnauQuantileLcCalibrator::calibrate(&lift_mkt(&base_mkt), &idx_d2, &cfg_no_ift).unwrap();
    assert_eq!(d2_res.clamped_nodes, 0, "all nodes should be interior");

    let bump_mkt = |lane: usize, delta: f64, m: &mut LscMarketSpec<f64>| match lane {
        0 => {
            if let LscSmileSurface::ParametricSmile { atm_vol, .. } = &mut m.constituent_surfaces[0]
            {
                *atm_vol += delta;
            }
        }
        1 => {
            if let LscSmileSurface::ParametricSmile { skew, .. } = &mut m.constituent_surfaces[0] {
                *skew += delta;
            }
        }
        2 => {
            if let LscSmileSurface::ParametricSmile { convexity, .. } =
                &mut m.constituent_surfaces[0]
            {
                *convexity += delta;
            }
        }
        3 => {
            if let LscSmileSurface::ParametricSmile { atm_vol, .. } = &mut m.constituent_surfaces[1]
            {
                *atm_vol += delta;
            }
        }
        _ => unreachable!(),
    };
    let eval_f64 = |bumps: &[(usize, f64)]| {
        let mut m = base_mkt.clone();
        for &(lane, dh) in bumps {
            bump_mkt(lane, dh, &mut m);
        }
        LangnauQuantileLcCalibrator::calibrate(&m, &base_idx, &cfg_no_ift).unwrap()
    };

    let base_f64 = eval_f64(&[]);
    let h = 2e-4;
    let mut max_d1_err = 0.0_f64;
    let mut max_d2_err = 0.0_f64;
    let mut max_z_d2_err = 0.0_f64;

    // 1. Diagonal first and second derivatives across all 4 smile lanes.
    for a in 0..4 {
        let up = eval_f64(&[(a, h)]);
        let dn = eval_f64(&[(a, -h)]);
        for m in 0..cal_cfg.expiries.len() {
            for g in 0..cal_cfg.strike_grid[m].len() {
                let lam_d2 = d2_res.model.local_correlation.lambdas[m][g];
                let l0 = base_f64.model.local_correlation.lambdas[m][g];
                let lp = up.model.local_correlation.lambdas[m][g];
                let lm = dn.model.local_correlation.lambdas[m][g];
                let fd1 = (lp - lm) / (2.0 * h);
                let fd2 = (lp - 2.0 * l0 + lm) / (h * h);
                max_d1_err = max_d1_err.max((lam_d2.d1[a] - fd1).abs());
                let rel_d2 = (lam_d2.d2[a][a] - fd2).abs() / (1.0 + fd2.abs());
                max_d2_err = max_d2_err.max(rel_d2);
                assert!(
                    rel_d2 < 1e-4,
                    "lambda[{m}][{g}] d2[{a}][{a}] Dual2={} vs FD={fd2} (rel={rel_d2})",
                    lam_d2.d2[a][a]
                );

                let z_d2 = d2_res.comonotonic_quantiles_z[m][g];
                let z0 = base_f64.comonotonic_quantiles_z[m][g];
                let zp = up.comonotonic_quantiles_z[m][g];
                let zm = dn.comonotonic_quantiles_z[m][g];
                let z_fd2 = (zp - 2.0 * z0 + zm) / (h * h);
                let rel_z = (z_d2.d2[a][a] - z_fd2).abs() / (1.0 + z_fd2.abs());
                max_z_d2_err = max_z_d2_err.max(rel_z);
                assert!(
                    rel_z < 1e-4,
                    "z_k[{m}][{g}] d2[{a}][{a}] Dual2={} vs FD={z_fd2} (rel={rel_z})",
                    z_d2.d2[a][a]
                );
            }
        }
    }

    // 2. Off-diagonal mixed second derivatives d2 / (dq_a dq_b).
    for a in 0..4 {
        for b in (a + 1)..4 {
            let pp = eval_f64(&[(a, h), (b, h)]);
            let pm = eval_f64(&[(a, h), (b, -h)]);
            let mp = eval_f64(&[(a, -h), (b, h)]);
            let mm = eval_f64(&[(a, -h), (b, -h)]);
            for m in 0..cal_cfg.expiries.len() {
                for g in 0..cal_cfg.strike_grid[m].len() {
                    let lam_d2 = d2_res.model.local_correlation.lambdas[m][g];
                    let fd_ab = (pp.model.local_correlation.lambdas[m][g]
                        - pm.model.local_correlation.lambdas[m][g]
                        - mp.model.local_correlation.lambdas[m][g]
                        + mm.model.local_correlation.lambdas[m][g])
                        / (4.0 * h * h);
                    let rel_ab = (lam_d2.d2[a][b] - fd_ab).abs() / (1.0 + fd_ab.abs());
                    max_d2_err = max_d2_err.max(rel_ab);
                    assert!(
                        rel_ab < 1e-4,
                        "lambda[{m}][{g}] d2[{a}][{b}] Dual2={} vs FD={fd_ab} (rel={rel_ab})",
                        lam_d2.d2[a][b]
                    );

                    let z_d2 = d2_res.comonotonic_quantiles_z[m][g];
                    let z_fd_ab = (pp.comonotonic_quantiles_z[m][g]
                        - pm.comonotonic_quantiles_z[m][g]
                        - mp.comonotonic_quantiles_z[m][g]
                        + mm.comonotonic_quantiles_z[m][g])
                        / (4.0 * h * h);
                    let rel_z_ab = (z_d2.d2[a][b] - z_fd_ab).abs() / (1.0 + z_fd_ab.abs());
                    max_z_d2_err = max_z_d2_err.max(rel_z_ab);
                    assert!(
                        rel_z_ab < 1e-4,
                        "z_k[{m}][{g}] d2[{a}][{b}] Dual2={} vs FD={z_fd_ab} (rel={rel_z_ab})",
                        z_d2.d2[a][b]
                    );
                }
            }
        }
    }
    assert!(max_d1_err < 1e-6, "max d1 err = {max_d1_err}");
    assert!(max_d2_err < 1e-4, "max lambda d2 rel err = {max_d2_err}");
    assert!(max_z_d2_err < 1e-4, "max z d2 rel err = {max_z_d2_err}");

    // 3. Tail probit branch (|z| > 6.2): verify Dual2<4> second derivatives on z_k and raw_lam.
    let tail_cfg = LangnauCalibrationConfig {
        compute_ift_sensitivity: false,
        ..LangnauCalibrationConfig::from_log_moneyness_grid(&base_mkt, vec![1.0], &[1.95]).unwrap()
    };
    let tail_d2 =
        LangnauQuantileLcCalibrator::calibrate(&lift_mkt(&base_mkt), &idx_d2, &tail_cfg).unwrap();
    let tail_z0 = tail_d2.comonotonic_quantiles_z[0][0];
    assert!(
        tail_z0.val().abs() > 6.2,
        "expected extreme tail branch |z| > 6.2, got {}",
        tail_z0.val()
    );
    let eval_tail = |lane: usize, dh: f64| {
        let mut m = base_mkt.clone();
        bump_mkt(lane, dh, &mut m);
        LangnauQuantileLcCalibrator::calibrate(&m, &base_idx, &tail_cfg).unwrap()
    };
    let tail_0 = LangnauQuantileLcCalibrator::calibrate(&base_mkt, &base_idx, &tail_cfg).unwrap();
    let mut max_tail_z_d2_err = 0.0_f64;
    let mut max_tail_r_d2_err = 0.0_f64;
    for a in 0..4 {
        let up = eval_tail(a, h);
        let dn = eval_tail(a, -h);
        let z_fd2 = (up.comonotonic_quantiles_z[0][0] - 2.0 * tail_0.comonotonic_quantiles_z[0][0]
            + dn.comonotonic_quantiles_z[0][0])
            / (h * h);
        let rel_z = (tail_z0.d2[a][a] - z_fd2).abs() / (1.0 + z_fd2.abs());
        max_tail_z_d2_err = max_tail_z_d2_err.max(rel_z);
        assert!(
            rel_z < 1e-4,
            "tail z_k d2[{a}][{a}] Dual2={} vs FD={z_fd2} (rel={rel_z})",
            tail_z0.d2[a][a]
        );
        let r_d2 = tail_d2.raw_unclamped_lambdas[0][0];
        let r_fd2 = (up.raw_unclamped_lambdas[0][0] - 2.0 * tail_0.raw_unclamped_lambdas[0][0]
            + dn.raw_unclamped_lambdas[0][0])
            / (h * h);
        let rel_r = (r_d2.d2[a][a] - r_fd2).abs() / (1.0 + r_fd2.abs());
        max_tail_r_d2_err = max_tail_r_d2_err.max(rel_r);
        assert!(
            rel_r < 1e-4,
            "tail raw_lam d2[{a}][{a}] Dual2={} vs FD={r_fd2} (rel={rel_r})",
            r_d2.d2[a][a]
        );
    }
    println!(
        "Langnau Dual2 Hessian vs FD: max_d1_err={max_d1_err:.3e}, max_lambda_d2_rel={max_d2_err:.3e}, max_z_d2_rel={max_z_d2_err:.3e}, tail_z_d2_rel={max_tail_z_d2_err:.3e}, tail_raw_lam_d2_rel={max_tail_r_d2_err:.3e}"
    );
}

#[test]
fn test_lsc_smile_surface_butterfly_no_arbitrage_validation_and_tape_rollback() {
    // 1. Concave ParametricSmile: sigma(u) in [0.05, 0.20] > 0 everywhere, yet g(1, 0) = -23 < 0.
    let concave_param = LscSmileSurface::ParametricSmile {
        atm_vol: 0.20,
        skew: 0.0,
        convexity: -0.30,
        wing_scale: 0.05,
    };
    assert!(matches!(
        concave_param.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));

    // 2. W-shaped QuotedGrid: positive vols, g(t, y_k) = 1 at all 3 knots, yet g(t, y) < 0 inside intervals.
    let w_shaped_grid = LscSmileSurface::QuotedGrid {
        expiries: vec![1.0],
        log_moneyness: vec![-0.20, 0.0, 0.20],
        implied_vols: vec![vec![0.10, 0.50, 0.10]],
    };
    assert!(matches!(
        w_shaped_grid.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));

    // 3. Multi-tenor QuotedGrid with valid first tenor and butterfly-violating second tenor.
    let multi_bad_grid = LscSmileSurface::QuotedGrid {
        expiries: vec![0.5, 1.0],
        log_moneyness: vec![-0.20, 0.0, 0.20],
        implied_vols: vec![vec![0.10, 0.10, 0.10], vec![0.10, 0.50, 0.10]],
    };
    assert!(matches!(
        multi_bad_grid.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));

    // 4. TapeScope rollback / zero orphan nodes on TapeVar validate() and calibrate().
    let _guard = TapeScope::guard();
    let v_atm = TapeScope::with_active(|t| t.input(0.20));
    let v_conv = TapeScope::with_active(|t| t.input(-0.30));
    let v_lo = TapeScope::with_active(|t| t.input(0.10));
    let v_hi = TapeScope::with_active(|t| t.input(0.50));
    let len_before = TapeScope::with_active(|t| t.len());

    let concave_tv = LscSmileSurface::ParametricSmile {
        atm_vol: v_atm,
        skew: TapeVar::from_f64(0.0),
        convexity: v_conv,
        wing_scale: TapeVar::from_f64(0.05),
    };
    assert!(matches!(
        concave_tv.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let w_grid_tv = LscSmileSurface::QuotedGrid {
        expiries: vec![1.0],
        log_moneyness: vec![-0.20, 0.0, 0.20],
        implied_vols: vec![vec![v_lo, v_hi, v_lo]],
    };
    assert!(matches!(
        w_grid_tv.validate(),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // Valid TapeVar surfaces pass validate() with zero orphan tape ops.
    let valid_tv = LscSmileSurface::ParametricSmile {
        atm_vol: v_atm,
        skew: TapeVar::from_f64(-0.04),
        convexity: TapeVar::from_f64(0.02),
        wing_scale: TapeVar::from_f64(0.55),
    };
    assert!(valid_tv.validate().is_ok());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // Reject inside LangnauQuantileLcCalibrator::calibrate with zero tape leaks.
    let bad_market_tv = LscMarketSpec {
        spots: vec![TapeVar::from_f64(100.0), TapeVar::from_f64(100.0)],
        index_weights: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)],
        rate: LscRateSchedule::Flat(TapeVar::from_f64(0.03)),
        div_yields: vec![TapeVar::from_f64(0.01), TapeVar::from_f64(0.01)],
        constituent_surfaces: vec![concave_tv, valid_tv.clone()],
        base_correlation: vec![
            vec![TapeVar::from_f64(1.0), TapeVar::from_f64(0.3)],
            vec![TapeVar::from_f64(0.3), TapeVar::from_f64(1.0)],
        ],
        lambda_max: 0.90,
        jacobi: LscJacobiParams::deterministic(),
    };
    let cfg = LangnauCalibrationConfig {
        expiries: vec![1.0],
        strike_grid: vec![vec![100.0]],
        root_tol: 1e-12,
        max_iter: 64,
        compute_ift_sensitivity: false,
    };
    assert!(matches!(
        LangnauQuantileLcCalibrator::calibrate(&bad_market_tv, &valid_tv, &cfg),
        Err(LscExoticError::NoArbitrageViolation(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
}

#[test]
fn same_observation_autocall_triggers_partition_one_performance() {
    let model = LscCalibratedModel::constant_correlation(LscMarketSpec {
        spots: vec![100.5; 2],
        index_weights: vec![0.5; 2],
        rate: LscRateSchedule::Flat(0.),
        div_yields: vec![0.; 2],
        constituent_surfaces: vec![LscSmileSurface::Flat(0.01); 2],
        base_correlation: equicorr_matrix(2, 0.3),
        lambda_max: 0.95,
        jacobi: LscJacobiParams::deterministic(),
    })
    .unwrap();
    let mc = LscMcConfig {
        n_paths: 43,
        substeps_per_obs: 1,
        generator: LscPathGenerator::PhiloxAntithetic { seed: 42 },
    };
    let inf = f64::INFINITY;
    let payoff = |style, knock_in_barrier, observe_ki_all_dates| {
        LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
            notional: 100.,
            initial_fixings: vec![100.; 2],
            observation_times: vec![0.25, 0.5],
            style,
            knock_in_barrier,
            put_strike: 0.,
            observe_ki_all_dates,
            barrier_smoothing_eps: 0.03,
            smooth_min_temp: 0.,
        })
    };
    let phoenix = payoff(
        LscAutocallStyle::PhoenixMemory {
            autocall_barriers: vec![1., inf],
            redemption_bonuses: vec![0.; 2],
            coupon_barriers: vec![1., -inf],
            coupon_rates: vec![0.04; 2],
            memory_coupon: true,
        },
        0.,
        false,
    );
    // The first observation either redeems at 104 or defers both coupons to maturity.
    let simple = payoff(
        LscAutocallStyle::StepDown {
            autocall_barriers: vec![1., inf],
            redemption_bonuses: vec![0.04, 0.],
            maturity_coupon: 0.08,
        },
        0.,
        false,
    );
    for price in [
        try_price_lsc_exotic_scalar_aad,
        try_price_lsc_exotic_simd_aad,
    ] {
        let p = price(&model, &phoenix, &mc).unwrap();
        let s = price(&model, &simple, &mc).unwrap();
        assert!(
            (p.price - s.price).abs() < 1e-12,
            "{} vs {}",
            p.price,
            s.price
        );
        for (a, b) in p.greeks.spot_deltas.iter().zip(&s.greeks.spot_deltas) {
            assert!((a - b).abs() < 1e-12);
        }
        for all_dates in [false, true] {
            let note = payoff(
                LscAutocallStyle::StepDown {
                    autocall_barriers: vec![inf, 1.],
                    redemption_bonuses: vec![0.; 2],
                    maturity_coupon: 0.1,
                },
                1.,
                all_dates,
            );
            let v = price(&model, &note, &mc).unwrap();
            let a = v.diagnostics.autocall_probability.unwrap();
            let k = v.diagnostics.knock_in_probability.unwrap();
            assert!((a + k - 1.).abs() < 1e-12);
            assert!((v.price - 100.).abs() < 1e-12);
            assert!(v.greeks.spot_deltas.iter().all(|d| d.abs() < 1e-12));
        }
    }
}

#[test]
fn legacy_autocall_uses_the_same_observation_for_memory_and_knock_in() {
    use ql_exotics::{
        try_price_worst_of_autocallable, try_price_worst_of_autocallable_aad_typed,
        try_price_worst_of_autocallable_reverse_aad_with_diagnostics,
    };
    let mut spec = WorstOfAutocallableSpec {
        notional: 100.,
        spots: vec![100.; 2],
        vols: vec![0.01; 2],
        divs: vec![0.; 2],
        rate: 0.,
        correlation: equicorr_matrix(2, 0.3),
        observation_times: vec![0.25, 0.5],
        autocall_barriers: vec![1., 2.],
        redemption_bonuses: vec![0.; 2],
        coupon_barriers: vec![1., 0.],
        coupon_rates: vec![0.04; 2],
        memory_coupon: true,
        knock_in_barrier: 0.,
        put_strike: 0.,
        observe_ki_all_dates: false,
        smoothing_half_width: 0.03,
        smooth_min_temp: 0.,
    };
    let eval = |s: &WorstOfAutocallableSpec<f64>| {
        let v = try_price_worst_of_autocallable(s, 43, 42).unwrap();
        let f = try_price_worst_of_autocallable_aad_typed(s, 43, 4, 42).unwrap();
        let r = try_price_worst_of_autocallable_reverse_aad_with_diagnostics(s, 43, 4, 42)
            .unwrap()
            .report;
        assert!((v - f.price).abs() < 1e-12 && (v - r.price).abs() < 1e-12);
        for (a, b) in f.spot_deltas.iter().zip(&r.spot_deltas) {
            assert!((a - b).abs() < 1e-12);
        }
        f
    };
    let p = eval(&spec);
    let expected = 100. + 4. * (2. - p.autocall_probabilities[0]);
    assert!(
        (p.price - expected).abs() < 1e-12,
        "{} vs {expected}",
        p.price
    );
    // If the last call level equals the knock-in, every uncalled path is knocked in.
    spec.autocall_barriers = vec![2., 1.];
    spec.knock_in_barrier = 1.;
    spec.put_strike = 1.2;
    let at_call = eval(&spec);
    spec.knock_in_barrier = 2.;
    let certain = eval(&spec);
    assert!((at_call.price - certain.price).abs() < 1e-12);
    for (a, b) in at_call.spot_deltas.iter().zip(&certain.spot_deltas) {
        assert!((a - b).abs() < 1e-12);
    }

    // At zero carry and volatility, every relative fixing is one even in small units.
    spec.vols.fill(0.);
    spec.autocall_barriers.fill(1.1);
    spec.coupon_rates.fill(0.);
    spec.knock_in_barrier = 0.5;
    spec.put_strike = 1.;
    for spot in [100., 1e-13, 1e-120, 1e-310] {
        spec.spots.fill(spot);
        let flat = eval(&spec);
        assert_eq!(flat.price, 100.);
        assert_eq!(flat.spot_deltas, [0., 0.]);
    }
}

fn equal_weight_market(s: f64) -> LscMarketSpec {
    LscMarketSpec {
        spots: vec![s; 2],
        index_weights: vec![0.5; 2],
        div_yields: vec![0.; 2],
        rate: LscRateSchedule::Flat(0.),
        constituent_surfaces: vec![LscSmileSurface::Flat(0.2); 2],
        base_correlation: equicorr_matrix(2, 0.),
        lambda_max: 0.95,
        jacobi: LscJacobiParams::deterministic(),
    }
}

fn two_step_atm_call(single_asset_index: Option<usize>) -> LscExoticPayoff {
    LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
        notional: 1.,
        option_type: OptionType::Call,
        strike: 100.,
        maturity: 1.,
        simulation_times: Some(vec![0.5, 1.]),
        single_asset_index,
    })
}

#[test]
fn first_expiry_uses_variance_of_the_following_step() {
    let mut m = equal_weight_market(100.);
    let s = LscSmileSurface::QuotedGrid {
        expiries: vec![0.5, 1.],
        log_moneyness: vec![-0.5, 0.5],
        implied_vols: vec![vec![0.1; 2], vec![0.3; 2]],
    };
    let (_, wt, _, _) = s.total_variance_jet(0.5, 0.).unwrap();
    assert!((wt - 0.17).abs() < 1e-15, "{wt}");
    assert_eq!(
        s.dupire_local_vol_at_log_moneyness(0.5, 0.).unwrap(),
        s.dupire_local_vol_at_log_moneyness(0.5f64.next_up(), 0.)
            .unwrap()
    );
    m.constituent_surfaces[0] = s;
    let model = LscCalibratedModel::constant_correlation(m).unwrap();
    let mc = LscMcConfig {
        n_paths: 4096,
        ..Default::default()
    };
    let payoff = two_step_atm_call(Some(0));
    // Piecewise constant instantaneous vol is exact on this grid.
    let analytic = 100. * (2. * 0.15f64.norm_cdf() - 1.);
    let price = try_price_lsc_exotic_generic(&model, &payoff, &mc).unwrap();
    let simd = try_price_lsc_exotic_primal_simd(&model, &payoff, &mc).unwrap();
    assert!((price - analytic).abs() < 5. * simd.1);
    assert!((price - simd.0).abs() < 1e-12);
    for engine in [
        try_price_lsc_exotic_simd_aad,
        try_price_lsc_exotic_scalar_aad,
    ] {
        let p = engine(&model, &payoff, &mc).unwrap();
        assert!((p.price - price).abs() < 1e-12);
        let vega: f64 = p.greeks.constituent_vol_vegas[0][2..].iter().sum();
        assert!((vega - 100. * 0.15f64.norm_pdf()).abs() < 4., "{vega}");
    }
}

#[test]
fn checked_lsc_inputs_reject_misaligned_packets_and_nonfinite_outputs() {
    let mut m = equal_weight_market(100.);
    for n in [1, 3] {
        m.base_correlation = equicorr_matrix(n, 0.);
        assert!(matches!(
            m.validate(),
            Err(LscExoticError::DimensionMismatch { .. })
        ));
    }
    m.base_correlation = equicorr_matrix(2, 0.);
    let config =
        |m: &LscMarketSpec, y| LangnauCalibrationConfig::from_log_moneyness_grid(m, vec![1.], &[y]);
    assert!(config(&m, 800.).is_err());
    m.index_weights.clear();
    assert!(config(&m, 0.).is_err());
    let broken = LscSmileSurface::QuotedGrid {
        expiries: vec![1.],
        log_moneyness: vec![-0.5, 0.5],
        implied_vols: vec![vec![0.2]],
    };
    assert!(broken.with_updated_quotes(&[0.2]).is_err());
    let mut grid = LscLocalCorrelationGrid::zero(0.95).unwrap();
    grid.lambda_shift = f64::NAN;
    assert!(grid.eval_leverage(0., 1.).is_err());
    let bad = LscSmileSurface::Flat(f64::NAN);
    assert!(bad.implied_vol_at_log_moneyness(1., 0.).is_err());
    assert!(bad.dupire_local_vol_at_log_moneyness(1., 0.).is_err());
    assert!(bad.marginal_cdf_and_density_y(1., 0.).is_err());
    let (cdf, density) = LscSmileSurface::Flat(1e-8)
        .marginal_cdf_and_density_y(1., 1e-8)
        .unwrap();
    let z = 1. + 0.5e-8_f64;
    assert!((cdf - z.norm_cdf()).abs() < 1e-15);
    assert!((density * 1e-8 - z.norm_pdf()).abs() < 1e-15);
    let _guard = TapeScope::guard();
    let y = TapeScope::with_active(|t| t.input(0.2));
    let n = TapeScope::with_active(|t| t.len());
    let h = f64::from_bits(1);
    assert!(
        C2PchipSlice::try_new(
            vec![0., h, 2. * h],
            vec![TapeVar::zero(), y, TapeVar::one()]
        )
        .is_err()
    );
    assert_eq!(n, TapeScope::with_active(|t| t.len()));
}

#[test]
fn constant_correlation_deactivates_a_valid_jacobi_process() {
    let mut m = equal_weight_market(100.);
    let constant = LscCalibratedModel::constant_correlation(m.clone()).unwrap();
    m.jacobi = LscJacobiParams::stochastic(0.5, 0.2, 0., 0.1, 0., 0.8);
    let model = LscCalibratedModel::constant_correlation(m.clone()).unwrap();
    let mc = LscMcConfig {
        n_paths: 51,
        ..Default::default()
    };
    let payoff = two_step_atm_call(None);
    assert_eq!(
        try_price_lsc_exotic_simd_aad(&constant, &payoff, &mc).unwrap(),
        try_price_lsc_exotic_simd_aad(&model, &payoff, &mc).unwrap()
    );
    m.jacobi.alpha_0 = f64::NAN;
    assert!(LscCalibratedModel::constant_correlation(m).is_err());
}

#[test]
fn langnau_mixing_and_pullbacks_are_invariant_to_index_units() {
    let v = 0.03f64.sqrt();
    for s in [100., 1e-12, 1e-100, 1e200] {
        let market = equal_weight_market(s);
        let cfg =
            LangnauCalibrationConfig::from_log_moneyness_grid(&market, vec![1.], &[0.]).unwrap();
        let mut cal =
            LangnauQuantileLcCalibrator::calibrate(&market, &LscSmileSurface::Flat(v), &cfg)
                .unwrap();
        // sigma_I² = 0.02 (1 + lambda) for zero base correlation.
        assert!((cal.raw_unclamped_lambdas[0][0] - 0.5).abs() < 1e-13);
        let pb = cal.pullback_lambda_adjoints(&[1.]).unwrap();
        assert!((pb.index_quote_adjoints[0] - 100. * v).abs() < 1e-11);
        assert!((pb.base_corr_pair_adjoints[0] + 0.5).abs() < 1e-12);
        assert!(cal.pullback_lambda_adjoints(&[f64::NAN]).is_err());
        cal.quote_layout.index_quote_count = usize::MAX;
        assert!(cal.pullback_lambda_adjoints(&[1.]).is_err());
        cal.model
            .quote_layout
            .as_mut()
            .unwrap()
            .constituent_quote_counts
            .clear();
        assert!(cal.model.validate().is_err());
    }
}

#[test]
fn langnau_checks_dense_sensitivity_cost_before_solving() {
    let market = equal_weight_market(100.);
    let cfg = LangnauCalibrationConfig {
        expiries: (1..=4096).map(|i| i as f64).collect(),
        strike_grid: vec![vec![100.]; 4096],
        root_tol: 1e-13,
        max_iter: 128,
        compute_ift_sensitivity: true,
    };
    assert!(matches!(
        LangnauQuantileLcCalibrator::calibrate(&market, &LscSmileSurface::Flat(0.17), &cfg),
        Err(LscExoticError::WorkLimitExceeded(_))
    ));
}

#[test]
fn guyon_preserves_exact_mandatory_dates_and_smile_errors_in_small_units() {
    let v = LscSmileSurface::Flat(0.03f64.sqrt());
    let mut cfg = GuyonParticleConfig {
        n_particles: 128,
        n_time_steps: 1,
        n_strikes: 3,
        ..Default::default()
    };
    let calibrate = |s, cfg: &GuyonParticleConfig| {
        GuyonParticleLscCalibrator::calibrate(&equal_weight_market(s), &v, cfg)
    };
    let ordinary = calibrate(100., &cfg).unwrap();
    // The sample misses the target by more than 100 bp in either unit.
    assert!(ordinary.max_index_vol_error_bps > 100.);
    for s in [1e-14, 1e200] {
        let rescaled = calibrate(s, &cfg).unwrap();
        assert!((ordinary.max_index_vol_error_bps - rescaled.max_index_vol_error_bps).abs() < 1e-8);
    }

    cfg.mandatory_times = vec![1. - 1e-11];
    let adjacent = calibrate(100., &cfg).unwrap();
    assert_eq!(adjacent.time_grid, [0., 1. - 1e-11, 1.]);
    cfg.maturity = 1e-12;
    cfg.mandatory_times = vec![0.5e-12];
    let short = calibrate(100., &cfg).unwrap();
    assert_eq!(short.time_grid, [0., 0.5e-12, 1e-12]);
    assert_eq!(short.calibrated_index_vols[0], 0.);
    assert!((short.calibrated_index_vols[3] - 0.03f64.sqrt()).abs() < 0.05);
    cfg.mandatory_times.clear();
    cfg.n_time_steps = 8;
    cfg.maturity = f64::from_bits(1);
    assert!(calibrate(100., &cfg).is_err());
}

#[test]
fn realized_correlation_weights_are_homogeneous_in_both_conventions() {
    let mut market = equal_weight_market(100.);
    market.base_correlation[0][1] = 9e-11;
    let model = LscCalibratedModel::constant_correlation(market).unwrap();
    let mc = LscMcConfig {
        n_paths: 103,
        ..Default::default()
    };
    for convention in [
        LscRealizedCorrConvention::WeightedPairwise,
        LscRealizedCorrConvention::IndexVarianceProxy,
    ] {
        let value = |w| {
            let p = LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
                convention,
                position: LscPayoffPosition::Swap,
                constituent_weights: vec![w; 2],
                strike: 0.,
                notional: 1.,
                observation_times: vec![0.1, 0.2, 0.3, 1.],
            });
            let scalar = try_price_lsc_exotic_generic(&model, &p, &mc).unwrap();
            let simd = try_price_lsc_exotic_simd_aad(&model, &p, &mc).unwrap();
            assert!((scalar - simd.price).abs() < 2e-13);
            (simd.price, simd.greeks.corr_cega[1][0])
        };
        let (price, cega) = value(1.);
        for w in [1e-200, 1e308] {
            let (scaled, scaled_cega) = value(w);
            assert!((price - scaled).abs() < 2e-13 && (cega - scaled_cega).abs() < 2e-13);
        }
    }
}

const TINY_T: f64 = 1e-40;
const ODD_SAMPLE: LscMcConfig = LscMcConfig {
    n_paths: 9,
    substeps_per_obs: 1,
    generator: LscPathGenerator::PhiloxAntithetic { seed: 42 },
};

fn check_lsc_prices(
    model: &LscCalibratedModel,
    payoff: LscExoticPayoff,
    expected: f64,
    check: impl Fn(&ql_exotics::LscPricingResult),
) {
    let compare = |v: f64| {
        assert!(
            (v - expected).abs() <= 2e-13 * expected.abs(),
            "{v} vs {expected}"
        );
    };
    compare(try_price_lsc_exotic_generic(model, &payoff, &ODD_SAMPLE).unwrap());
    compare(
        try_price_lsc_exotic_primal_simd(model, &payoff, &ODD_SAMPLE)
            .unwrap()
            .0,
    );
    for price in [
        try_price_lsc_exotic_scalar_aad,
        try_price_lsc_exotic_simd_aad,
    ] {
        let p = price(model, &payoff, &ODD_SAMPLE).unwrap();
        compare(p.price);
        check(&p);
    }
}

#[test]
fn lsc_adjacent_rate_buckets_keep_their_own_risk() {
    let a = 1_f64;
    let b = a.next_up();
    assert_eq!(LscRateSchedule::Flat(0.03).interval_rate(a, b), 0.03);
    let curve = LscRateSchedule::PiecewiseConstant {
        times: vec![a, b],
        rates: vec![Dual::<2>::new(0.5, 0), Dual::new(0.02, 1)],
    };
    assert_eq!(curve.interval_rate(a, a).val(), 0.5);
    assert_eq!(curve.interval_rate(a, b).val(), 0.02);
    assert_eq!(curve.interval_rate(a, b).d, [0., 1.]);
    let v = curve.interval_rate(a.next_down().next_down(), b);
    assert_eq!((v.val(), v.d), (0.26, [0.5; 2]));
}

#[test]
fn lsc_endpoint_barrier_probabilities_and_deltas() {
    let mut m = equal_weight_market(1.);
    m.spots[1] = 1.3;
    let model = LscCalibratedModel::constant_correlation(m).unwrap();
    // The displayed performances round to 1 and 1.3. Integrate the beta(3,3)
    // density on the short side of the C2 transition.
    let t = 2f64.powi(-31);
    let p = t.powi(3) * (10. - 15. * t + 6. * t * t);
    let dp = 60. * (t * (1. - t)).powi(2);
    for (barrier, barrier_kind, slope) in [
        (0.75 + t / 2., LscWorstOfBarrierKind::UpAndOut, -dp),
        (1.25 - t / 2., LscWorstOfBarrierKind::UpAndIn, dp),
    ] {
        let option = LscExoticPayoff::WorstOfBarrier(LscWorstOfBarrierSpec {
            notional: 1.,
            initial_fixings: vec![1.; 2],
            option_type: OptionType::Call,
            barrier_kind,
            strike: 0.,
            barrier,
            rebate: 0.,
            monitoring_times: vec![TINY_T],
            barrier_smoothing_eps: 0.25,
            smooth_min_temp: 0.,
        });
        check_lsc_prices(&model, option, p, |v| {
            assert!((v.greeks.spot_deltas[0] - (p + slope)).abs() < 1e-30);
        });
        let note = LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
            notional: 1.,
            initial_fixings: vec![1.; 2],
            observation_times: vec![TINY_T],
            style: LscAutocallStyle::StepDown {
                autocall_barriers: vec![barrier],
                redemption_bonuses: vec![-1.],
                maturity_coupon: 0.,
            },
            knock_in_barrier: 0.,
            put_strike: 0.,
            observe_ki_all_dates: false,
            barrier_smoothing_eps: 0.25,
            smooth_min_temp: 0.,
        });
        check_lsc_prices(&model, note, if slope < 0. { p } else { 1. }, |v| {
            if slope > 0. {
                assert!((v.diagnostics.autocall_probability.unwrap() - p).abs() < 1e-40);
            }
            assert!((v.greeks.spot_deltas[0] + dp).abs() < 1e-30);
        });
    }
}

#[test]
fn lsc_tiny_survival_without_knock_in_still_pays_principal_and_coupon() {
    let mut m = equal_weight_market(1.);
    m.spots[1] = 1.3;
    let model = LscCalibratedModel::constant_correlation(m).unwrap();
    let t = 2f64.powi(-31);
    let note = LscExoticPayoff::WorstOfAutocall(LscWorstOfAutocallSpec {
        notional: 1.,
        initial_fixings: vec![1.; 2],
        observation_times: vec![TINY_T],
        style: LscAutocallStyle::StepDown {
            autocall_barriers: vec![f64::INFINITY],
            redemption_bonuses: vec![0.],
            maturity_coupon: 1.,
        },
        knock_in_barrier: 1.25 - t / 2.,
        put_strike: 2.,
        observe_ki_all_dates: false,
        barrier_smoothing_eps: 0.25,
        smooth_min_temp: 0.,
    });
    let p = t.powi(3) * (10. - 15. * t + 6. * t * t);
    check_lsc_prices(&model, note, 2. * p, |_| {});
}

#[test]
fn lsc_tiny_positive_min_temperature_shares_risk_at_a_tie() {
    let model = LscCalibratedModel::constant_correlation(equal_weight_market(1.)).unwrap();
    for temp in [0., 1e-200, 1e-20, 1e20, 1e200] {
        let option = LscExoticPayoff::WorstOfBarrier(LscWorstOfBarrierSpec {
            notional: 1.,
            initial_fixings: vec![1.; 2],
            option_type: OptionType::Call,
            barrier_kind: LscWorstOfBarrierKind::Vanilla,
            strike: 0.,
            barrier: 0.,
            rebate: 0.,
            monitoring_times: vec![TINY_T],
            barrier_smoothing_eps: 0.,
            smooth_min_temp: temp,
        });
        check_lsc_prices(&model, option, 1., |p| {
            let first = if temp == 0. { 1. } else { 0.5 };
            assert!((p.greeks.spot_deltas[0] - first).abs() < 1e-13);
            assert!((p.greeks.spot_deltas[1] - (1. - first)).abs() < 1e-13);
        });
    }
}

#[test]
fn lsc_preserves_raw_log_euler_returns_below_spot_resolution() {
    let model = LscCalibratedModel::constant_correlation(equal_weight_market(1.)).unwrap();
    let rng = ql_math::PhiloxRng::new(42);
    // Flat vol, zero correlation and a single observation give these exact
    // short-time limits, including the last unpaired normal.
    let average = |f: fn(f64, f64) -> f64| {
        (0..9)
            .map(|p| {
                let [x, y, ..] = rng.normal4(p / 2, 0);
                if p % 2 == 0 { f(x, y) } else { f(-x, -y) }
            })
            .sum::<f64>()
            / 9.
    };
    let mut disp = LscDispersionOptionSpec {
        metric: LscDispersionMetric::Variance,
        position: LscPayoffPosition::Swap,
        constituent_weights: vec![0.5; 2],
        strike: 0.,
        notional: 1.,
        observation_times: vec![TINY_T],
        annualization_factor: None,
    };
    let var = average(|x, y| 0.01 * (x - y).powi(2));
    check_lsc_prices(
        &model,
        LscExoticPayoff::Dispersion(disp.clone()),
        var,
        |v| {
            assert!(
                (v.greeks.constituent_parallel_vegas.iter().sum::<f64>() - 10. * var).abs() < 1e-13
            );
        },
    );
    disp.metric = LscDispersionMetric::Volatility;
    disp.annualization_factor = Some(1.);
    let vol = 0.1 * TINY_T.sqrt() * average(|x, y| x.abs() + y.abs() - (x + y).abs());
    check_lsc_prices(&model, LscExoticPayoff::Dispersion(disp), vol, |_| {});
    for convention in [
        LscRealizedCorrConvention::WeightedPairwise,
        LscRealizedCorrConvention::IndexVarianceProxy,
    ] {
        let corr = LscExoticPayoff::RealizedCorrelation(LscRealizedCorrelationSpec {
            convention,
            position: LscPayoffPosition::Swap,
            constituent_weights: vec![0.5; 2],
            strike: 0.,
            notional: 1.,
            observation_times: vec![TINY_T],
        });
        check_lsc_prices(&model, corr, average(|x, y| (x * y).signum()), |_| {});
    }
    for (single_asset_index, move_mean) in [
        (Some(0), average(|x, _| x.max(0.))),
        (None, average(|x, y| ((x + y) * 0.5).max(0.))),
    ] {
        let call = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
            notional: 1.,
            option_type: OptionType::Call,
            strike: 1.,
            maturity: TINY_T,
            simulation_times: None,
            single_asset_index,
        });
        let value = 0.2 * TINY_T.sqrt() * move_mean;
        check_lsc_prices(&model, call, value, |v| {
            let vega = v.greeks.constituent_parallel_vegas.iter().sum::<f64>();
            assert!((vega - 5. * value).abs() < 1e-13 * value);
        });
    }
}

#[test]
fn lsc_finite_mean_can_have_unrepresentable_path_total() {
    let model = LscCalibratedModel::constant_correlation(equal_weight_market(1.)).unwrap();
    let call = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
        notional: 1e308,
        option_type: OptionType::Call,
        strike: 0.,
        maturity: TINY_T,
        simulation_times: None,
        single_asset_index: Some(0),
    });
    check_lsc_prices(&model, call, 1e308, |_| {});
}

#[test]
fn lsc_positive_mixing_below_the_old_variance_floor_has_systematic_risk() {
    let lambda = 1e-40;
    let model = LscCalibratedModel::try_new(
        equal_weight_market(1.),
        LscLocalCorrelationGrid::flat(lambda, 0.95).unwrap(),
    )
    .unwrap();
    let mc = LscMcConfig {
        n_paths: 1,
        ..ODD_SAMPLE
    };
    let call = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
        notional: 1.,
        option_type: OptionType::Call,
        strike: 0.,
        maturity: 1.,
        simulation_times: None,
        single_asset_index: Some(0),
    });
    let [x, _, z, _] = ql_math::PhiloxRng::new(42).normal4(0, 0);
    let s = (-0.02 + 0.2 * ((1. - lambda).sqrt() * x + lambda.sqrt() * z)).exp();
    let expected = 0.1 * s * (z / lambda.sqrt() - x / (1. - lambda).sqrt());
    for price in [
        try_price_lsc_exotic_scalar_aad,
        try_price_lsc_exotic_simd_aad,
    ] {
        let v = price(&model, &call, &mc).unwrap();
        assert!((v.greeks.lambda_parallel_sensitivity / expected - 1.).abs() < 1e-13);
    }
}

#[test]
fn lsc_explicit_grid_must_reach_maturity_with_distinct_substeps() {
    let model = LscCalibratedModel::constant_correlation(equal_weight_market(1.)).unwrap();
    let price = |t, times| {
        let call = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
            notional: 1.,
            option_type: OptionType::Call,
            strike: 1.,
            maturity: t,
            simulation_times: Some(times),
            single_asset_index: None,
        });
        let mc = LscMcConfig {
            substeps_per_obs: 3,
            ..ODD_SAMPLE
        };
        try_price_lsc_exotic_generic(&model, &call, &mc)
    };
    assert!(matches!(
        price(TINY_T, vec![1e-20]),
        Err(LscExoticError::InvalidInput(_))
    ));
    let t = 1f64.next_up().next_up();
    assert!(matches!(
        price(t, vec![1., t]),
        Err(LscExoticError::Numerical(_))
    ));
}

#[test]
fn lsc_large_carry_on_a_short_step_and_subnormal_fixings_preserve_units() {
    let mut m = equal_weight_market(1.);
    m.div_yields.fill(40. / TINY_T);
    let model = LscCalibratedModel::constant_correlation(m).unwrap();
    for single_asset_index in [None, Some(0)] {
        let call = LscExoticPayoff::BasketEuropean(LscBasketEuropeanSpec {
            notional: 1.,
            option_type: OptionType::Call,
            strike: 0.,
            maturity: TINY_T,
            simulation_times: None,
            single_asset_index,
        });
        check_lsc_prices(&model, call, (-40f64).exp(), |_| {});
    }

    let s = 1e-310;
    let mut m = equal_weight_market(s);
    m.spots[1] *= 1.3;
    let model = LscCalibratedModel::constant_correlation(m).unwrap();
    let option = LscExoticPayoff::WorstOfBarrier(LscWorstOfBarrierSpec {
        notional: 1e-50,
        initial_fixings: vec![s; 2],
        option_type: OptionType::Call,
        barrier_kind: LscWorstOfBarrierKind::Vanilla,
        strike: 0.,
        barrier: 0.,
        rebate: 0.,
        monitoring_times: vec![TINY_T],
        barrier_smoothing_eps: 0.,
        smooth_min_temp: 0.,
    });
    check_lsc_prices(&model, option, 1e-50, |v| {
        assert!((v.greeks.spot_deltas[0] * s / 1e-50 - 1.).abs() < 1e-13);
    });
}
