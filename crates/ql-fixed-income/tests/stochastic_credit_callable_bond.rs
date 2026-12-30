use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, FlatForwardCurve};
use ql_fixed_income::{
    BondCreditCurve, CirMcScheme, EuropeanRiskyBondOptionSpec, LgmCallPutPriceQuote,
    LgmCallableBondCallPutEvent, LgmCallableBondCoupon, LgmCallableBondCreditMode,
    LgmCallableBondModel, LgmCallableBondRollbackMethod, LgmCallableBondSpec,
    NumericLgmCallableBondConfig, NumericLgmCallableBondEngine, SsrdRateCreditModel,
    StochasticCreditBondError, StochasticCreditBondOasReport, StochasticCreditBondValuation,
    StochasticCreditCallPutEvent, StochasticCreditCallableBondEngine,
    StochasticCreditCallableBondSpec, StochasticCreditMcConfig, StochasticCreditPdeConfig,
    StochasticCreditRecoveryMode, SurvivalCalibrationMode,
    price_stochastic_credit_bond_analytical_zero_corr, price_stochastic_credit_bond_mc,
    price_stochastic_credit_bond_option_mc, solve_stochastic_credit_bond_oas,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency, Thirty360Convention,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual:.12e}, expected {expected:.12e}, diff {:.3e} > tol {tol:.3e}",
        (actual - expected).abs()
    );
}

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, abs_floor: f64, label: &str) {
    let tol = abs_floor.max(rel_tol * expected.abs());
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual:.12e}, expected {expected:.12e}, diff {:.3e} > tol {tol:.3e}",
        (actual - expected).abs()
    );
}

fn make_ssrd_bond<T: Real>(
    effective: Date,
    maturity: Date,
    notional: T,
    coupon_rate: T,
    events: Vec<StochasticCreditCallPutEvent<T>>,
) -> StochasticCreditCallableBondSpec<T> {
    StochasticCreditCallableBondSpec::from_fixed_schedule(
        effective,
        maturity,
        notional,
        coupon_rate,
        Frequency::Semiannual,
        Arc::new(BitsetCalendar::null_calendar()),
        BusinessDayConvention::Unadjusted,
        DayCounter::Act365Fixed,
        events,
    )
    .expect("valid SSRD bond")
}

fn flat_rf<T: Real>(as_of: Date, rate: T) -> FlatForwardCurve<T> {
    FlatForwardCurve::with_day_counter(as_of, rate, DayCounter::Act365Fixed)
}

fn flat_credit<T: Real>(as_of: Date, hazard: T) -> BondCreditCurve<T> {
    BondCreditCurve::FlatHazardRate {
        reference_date: as_of,
        hazard_rate: hazard,
        day_counter: DayCounter::Act365Fixed,
    }
}

fn piecewise_credit<T: Real>(as_of: Date, times: Vec<f64>, rates: Vec<T>) -> BondCreditCurve<T> {
    BondCreditCurve::PiecewiseHazardRate {
        reference_date: as_of,
        times,
        hazard_rates: rates,
        day_counter: DayCounter::Act365Fixed,
    }
}

// =============================================================================
// 1. Limiting Cases:
//    (a) sigma_lambda -> 0 matches 1F NumericLgmCallableBondEngine (FRP & RMV)
//    (b) Non-callable at rho = 0 matches exact analytical LGM1F x CIR++ (FRP/FRT/RMV)
//    (c) Zero-recovery survival calibration & FRT R=1 invariance across rho
// =============================================================================

#[test]
fn limiting_case_zero_credit_vol_matches_1f_lgm_callable_and_putable_bonds() {
    let as_of = d(2025, 1, 2);
    let mat = d(2030, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(as_of, 0.035);
    let credit = piecewise_credit(as_of, vec![1.0, 3.0, 5.0], vec![0.015, 0.022, 0.030]);
    let recovery = 0.40;
    let spread = 0.0025;

    let lgm_events = vec![
        LgmCallableBondCallPutEvent::bermudan_call(
            d(2027, 1, 2),
            LgmCallPutPriceQuote::Clean(101.0),
        ),
        LgmCallableBondCallPutEvent::american_call(
            d(2028, 1, 2),
            d(2029, 7, 2),
            LgmCallPutPriceQuote::Clean(100.0),
        ),
        LgmCallableBondCallPutEvent::bermudan_put(d(2026, 7, 2), LgmCallPutPriceQuote::Dirty(97.5)),
    ];
    let lgm_bond = LgmCallableBondSpec::from_fixed_schedule(
        as_of,
        mat,
        100.0,
        0.065,
        Frequency::Semiannual,
        Arc::new(BitsetCalendar::null_calendar()),
        BusinessDayConvention::Unadjusted,
        dc.clone(),
        lgm_events,
    )
    .expect("valid LGM bond");
    let ssrd_bond = StochasticCreditCallableBondSpec::from_lgm_spec(&lgm_bond).expect("convert");

    let lgm_model = LgmCallableBondModel::hull_white_constant(0.05, 0.012).expect("LGM model");
    let ssrd_model =
        SsrdRateCreditModel::new_constant(0.05, 0.012, 0.35, 0.02, 0.0, 0.02, 0.0).expect("SSRD");

    for (lgm_mode, ssrd_mode, label) in [
        (
            LgmCallableBondCreditMode::StepSurvivalRecovery,
            StochasticCreditRecoveryMode::RecoveryOfPar,
            "FRP vs StepSurvivalRecovery",
        ),
        (
            LgmCallableBondCreditMode::EffectiveBondDiscount,
            StochasticCreditRecoveryMode::RecoveryOfMarketValue,
            "RMV vs EffectiveBondDiscount",
        ),
    ] {
        let lgm_cfg = NumericLgmCallableBondConfig {
            rollback_method: LgmCallableBondRollbackMethod::GaussHermiteConvolution,
            credit_mode: lgm_mode,
            sx: 6.5,
            nx: 16,
            hermite_order: 29,
            american_steps_per_year: 36,
            credit_steps_per_year: 36,
            ..NumericLgmCallableBondConfig::default()
        };
        let lgm_eng = NumericLgmCallableBondEngine::new(lgm_model.clone(), lgm_cfg).expect("eng");
        let lgm_val = lgm_eng
            .price(&lgm_bond, as_of, &rf, &dc, spread, Some(&credit), recovery)
            .expect("LGM price");

        let ssrd_cfg = StochasticCreditPdeConfig {
            nx: 55,
            ny: 15,
            steps_per_year: 36,
            recovery_mode: ssrd_mode,
            calibration_mode: SurvivalCalibrationMode::ForwardFokkerPlanck,
            ..StochasticCreditPdeConfig::default()
        };
        let ssrd_eng =
            StochasticCreditCallableBondEngine::new(ssrd_model.clone(), ssrd_cfg).expect("eng");
        let ssrd_val = ssrd_eng
            .price(&ssrd_bond, as_of, &rf, &dc, spread, Some(&credit), recovery)
            .expect("SSRD price");

        assert_close(
            ssrd_val.dirty_npv,
            lgm_val.dirty_npv,
            2.5e-2,
            &format!("{label} callable+putable dirty"),
        );
        assert_close(
            ssrd_val.straight_bond_dirty_npv,
            lgm_val.underlying_noncallable_dirty_npv,
            1.5e-2,
            &format!("{label} straight dirty"),
        );
        assert_close(
            ssrd_val.embedded_option_value,
            lgm_val.embedded_option_value,
            2.5e-2,
            &format!("{label} embedded option"),
        );
    }
}

#[test]
fn limiting_case_zero_corr_noncallable_matches_exact_analytical_frp_frt_rmv() {
    let as_of = d(2025, 3, 15);
    let eff = d(2025, 1, 2);
    let mat = d(2030, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = DiscountCurve::try_new(
        as_of,
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 7.0],
        vec![0.982, 0.963, 0.924, 0.885, 0.808, 0.735],
    )
    .expect("valid rf curve");
    let credit = piecewise_credit(as_of, vec![1.0, 2.5, 5.0], vec![0.018, 0.028, 0.042]);
    let bond = make_ssrd_bond(eff, mat, 100.0, 0.06, vec![]);
    let model =
        SsrdRateCreditModel::new_constant(0.06, 0.014, 0.30, 0.03, 0.18, 0.025, 0.0).expect("SSRD");
    let recovery = 0.40;
    let oas = 0.0035;

    for rec_mode in [
        StochasticCreditRecoveryMode::RecoveryOfPar,
        StochasticCreditRecoveryMode::RecoveryOfTreasury,
        StochasticCreditRecoveryMode::RecoveryOfMarketValue,
    ] {
        let exact = price_stochastic_credit_bond_analytical_zero_corr(
            &model,
            &bond,
            as_of,
            &rf,
            &dc,
            oas,
            Some(&credit),
            recovery,
            rec_mode,
        )
        .expect("analytical");

        for cal_mode in [
            SurvivalCalibrationMode::ForwardFokkerPlanck,
            SurvivalCalibrationMode::CirRiccati,
        ] {
            let cfg = StochasticCreditPdeConfig {
                nx: 51,
                ny: 45,
                steps_per_year: 24,
                recovery_mode: rec_mode,
                calibration_mode: cal_mode,
                ..StochasticCreditPdeConfig::default()
            };
            let eng = StochasticCreditCallableBondEngine::new(model.clone(), cfg).expect("eng");
            let pde = eng
                .price(&bond, as_of, &rf, &dc, oas, Some(&credit), recovery)
                .expect("pde");
            assert_close(
                pde.dirty_npv,
                exact.dirty_npv,
                2.5e-2,
                &format!("rho=0 analytical vs PDE ({rec_mode:?}, {cal_mode:?})"),
            );
            assert_close(pde.clean_npv, exact.clean_npv, 2.5e-2, "clean parity");
            assert_close(
                pde.accrued_interest,
                exact.accrued_interest,
                1e-12,
                "accrued",
            );
        }
    }

    // Verify genuine CIR++ concavity adjustment in RMV when sigma_lambda > 0 vs sigma_lambda == 0.
    let det_model =
        SsrdRateCreditModel::new_constant(0.06, 0.014, 0.30, 0.03, 0.0, 0.025, 0.0).expect("det");
    let rmv_stoch = price_stochastic_credit_bond_analytical_zero_corr(
        &model,
        &bond,
        as_of,
        &rf,
        &dc,
        oas,
        Some(&credit),
        recovery,
        StochasticCreditRecoveryMode::RecoveryOfMarketValue,
    )
    .expect("rmv stoch");
    let rmv_det = price_stochastic_credit_bond_analytical_zero_corr(
        &det_model,
        &bond,
        as_of,
        &rf,
        &dc,
        oas,
        Some(&credit),
        recovery,
        StochasticCreditRecoveryMode::RecoveryOfMarketValue,
    )
    .expect("rmv det");
    assert!(
        rmv_stoch.dirty_npv < rmv_det.dirty_npv - 1e-3,
        "RMV concavity: E[e^(-(1-R)I)] < (E[e^-I])^(1-R), got stoch={} vs det={}",
        rmv_stoch.dirty_npv,
        rmv_det.dirty_npv
    );
}

#[test]
fn survival_calibration_exact_zero_recovery_and_frt_full_recovery_invariants() {
    let as_of = d(2025, 1, 2);
    let mat = d(2029, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(as_of, 0.04);
    let credit = piecewise_credit(as_of, vec![1.0, 2.0, 4.0], vec![0.02, 0.035, 0.05]);
    let bond = make_ssrd_bond(as_of, mat, 100.0, 0.055, vec![]);

    // Exact market zero-recovery value = sum c_j P_rf(0, T_j) Q_mkt(0, T_j)
    let zero_rec_exact = price_stochastic_credit_bond_analytical_zero_corr(
        &SsrdRateCreditModel::new_constant(0.05, 0.012, 0.3, 0.03, 0.0, 0.03, 0.0).unwrap(),
        &bond,
        as_of,
        &rf,
        &dc,
        0.0,
        Some(&credit),
        0.0,
        StochasticCreditRecoveryMode::RecoveryOfPar,
    )
    .unwrap()
    .dirty_npv;
    // Exact risk-free value = sum c_j P_rf(0, T_j)
    let rf_exact = price_stochastic_credit_bond_analytical_zero_corr(
        &SsrdRateCreditModel::new_constant(0.05, 0.012, 0.3, 0.03, 0.0, 0.03, 0.0).unwrap(),
        &bond,
        as_of,
        &rf,
        &dc,
        0.0,
        None,
        0.0,
        StochasticCreditRecoveryMode::RecoveryOfPar,
    )
    .unwrap()
    .dirty_npv;

    for rho in [-0.6, 0.0, 0.6] {
        let model =
            SsrdRateCreditModel::new_constant(0.05, 0.013, 0.35, 0.03, 0.16, 0.025, rho).unwrap();
        let mut p_modes = [0.0; 3];
        for (idx, mode) in [
            StochasticCreditRecoveryMode::RecoveryOfPar,
            StochasticCreditRecoveryMode::RecoveryOfTreasury,
            StochasticCreditRecoveryMode::RecoveryOfMarketValue,
        ]
        .into_iter()
        .enumerate()
        {
            let cfg = StochasticCreditPdeConfig {
                nx: 41,
                ny: 35,
                steps_per_year: 24,
                recovery_mode: mode,
                ..StochasticCreditPdeConfig::default()
            };
            let eng = StochasticCreditCallableBondEngine::new(model.clone(), cfg).unwrap();
            let v0 = eng
                .price(&bond, as_of, &rf, &dc, 0.0, Some(&credit), 0.0)
                .unwrap();
            assert!(
                v0.max_survival_calibration_error < 1e-12,
                "rho={rho}: cal err {}",
                v0.max_survival_calibration_error
            );
            assert_close(
                v0.dirty_npv,
                zero_rec_exact,
                1e-9,
                &format!("R=0 exact market risky DF repricing (rho={rho}, {mode:?})"),
            );
            p_modes[idx] = v0.dirty_npv;
        }
        assert_close(p_modes[0], p_modes[1], 1e-11, "R=0 FRP==FRT");
        assert_close(p_modes[0], p_modes[2], 1e-11, "R=0 FRP==RMV");

        // FRT at R=1, OAS=0 must equal risk-free bond price regardless of rho or sigma_lambda.
        let cfg_frt = StochasticCreditPdeConfig {
            nx: 45,
            ny: 35,
            steps_per_year: 24,
            recovery_mode: StochasticCreditRecoveryMode::RecoveryOfTreasury,
            ..StochasticCreditPdeConfig::default()
        };
        let eng_frt = StochasticCreditCallableBondEngine::new(model, cfg_frt).unwrap();
        let v_frt_r1 = eng_frt
            .price(&bond, as_of, &rf, &dc, 0.0, Some(&credit), 1.0)
            .unwrap()
            .dirty_npv;
        assert_close(
            v_frt_r1,
            rf_exact,
            2.5e-2,
            &format!("FRT R=1 equals risk-free bond (rho={rho})"),
        );
    }
}

// =============================================================================
// 2. 2D HV-ADI PDE vs Correlated Alfonsi-CIR / Andersen-QE MC Parity
//    across rho in {-0.6, 0.0, +0.6} on non-callable bonds & European options
// =============================================================================

#[test]
fn hv_adi_pde_vs_correlated_mc_parity_noncallable_bonds_across_rho_and_recovery() {
    let as_of = d(2025, 1, 2);
    let mat = d(2029, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(as_of, 0.04);
    let credit = flat_credit(as_of, 0.035);
    let bond = make_ssrd_bond(as_of, mat, 100.0, 0.06, vec![]);
    let recovery = 0.40;
    let oas = 0.0020;

    for rho in [-0.6, 0.0, 0.6] {
        // Test with Feller-satisfying params (AlfonsiImplicit) and Feller-violated params (AndersenQe).
        for (sigma_l, scheme, tag) in [
            (0.12, CirMcScheme::AlfonsiImplicit, "Alfonsi-Feller"),
            (0.22, CirMcScheme::AndersenQe, "QE-SubFeller"),
        ] {
            let model =
                SsrdRateCreditModel::new_constant(0.05, 0.015, 0.35, 0.035, sigma_l, 0.035, rho)
                    .unwrap();
            for mode in [
                StochasticCreditRecoveryMode::RecoveryOfPar,
                StochasticCreditRecoveryMode::RecoveryOfTreasury,
                StochasticCreditRecoveryMode::RecoveryOfMarketValue,
            ] {
                let pde_cfg = StochasticCreditPdeConfig {
                    nx: 45,
                    ny: 39,
                    steps_per_year: 24,
                    recovery_mode: mode,
                    ..StochasticCreditPdeConfig::default()
                };
                let eng = StochasticCreditCallableBondEngine::new(model.clone(), pde_cfg).unwrap();
                let pde = eng
                    .price(&bond, as_of, &rf, &dc, oas, Some(&credit), recovery)
                    .unwrap()
                    .dirty_npv;

                let mc_cfg = StochasticCreditMcConfig {
                    num_paths: 40_000,
                    steps_per_year: 24,
                    seed: 1001,
                    recovery_mode: mode,
                    cir_scheme: scheme,
                    calibration_pde_config: pde_cfg,
                };
                let mc = price_stochastic_credit_bond_mc(
                    &model,
                    &bond,
                    as_of,
                    &rf,
                    &dc,
                    oas,
                    Some(&credit),
                    recovery,
                    &mc_cfg,
                )
                .unwrap();

                let diff = (pde - mc.dirty_npv).abs();
                let z = diff / mc.standard_error.max(1e-12);
                assert!(
                    diff <= 2.5 * mc.standard_error,
                    "Non-callable PDE vs MC ({tag}, rho={rho}, {mode:?}): pde={pde:.6}, mc={:.6}, SE={:.5}, diff={diff:.5}, z={z:.2}",
                    mc.dirty_npv,
                    mc.standard_error
                );
            }
        }
    }
}

#[test]
fn hv_adi_pde_vs_correlated_mc_parity_european_risky_bond_options_across_rho() {
    let as_of = d(2025, 1, 2);
    let exp = d(2027, 1, 2);
    let mat = d(2030, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(as_of, 0.038);
    let credit = flat_credit(as_of, 0.03);
    let bond = make_ssrd_bond(as_of, mat, 100.0, 0.062, vec![]);
    let recovery = 0.40;
    let oas = 0.0;

    for rho in [-0.6, 0.0, 0.6] {
        let model =
            SsrdRateCreditModel::new_constant(0.05, 0.015, 0.30, 0.03, 0.16, 0.03, rho).unwrap();
        for (mode, is_call, strike) in [
            (StochasticCreditRecoveryMode::RecoveryOfPar, true, 100.0),
            (
                StochasticCreditRecoveryMode::RecoveryOfTreasury,
                false,
                100.0,
            ),
            (
                StochasticCreditRecoveryMode::RecoveryOfMarketValue,
                true,
                99.5,
            ),
        ] {
            let opt = EuropeanRiskyBondOptionSpec::new(
                bond.clone(),
                exp,
                LgmCallPutPriceQuote::Clean(strike),
                is_call,
            )
            .unwrap();
            let pde_cfg = StochasticCreditPdeConfig {
                nx: 45,
                ny: 39,
                steps_per_year: 24,
                recovery_mode: mode,
                ..StochasticCreditPdeConfig::default()
            };
            let eng = StochasticCreditCallableBondEngine::new(model.clone(), pde_cfg).unwrap();
            let pde = eng
                .price_european_option(&opt, as_of, &rf, &dc, oas, Some(&credit), recovery)
                .unwrap();

            let mc_cfg = StochasticCreditMcConfig {
                num_paths: 50_000,
                steps_per_year: 24,
                seed: 2027,
                recovery_mode: mode,
                cir_scheme: CirMcScheme::AndersenQe,
                calibration_pde_config: pde_cfg,
            };
            let mc = price_stochastic_credit_bond_option_mc(
                &model,
                &opt,
                as_of,
                &rf,
                &dc,
                oas,
                Some(&credit),
                recovery,
                &mc_cfg,
            )
            .unwrap();

            let diff = (pde - mc.dirty_npv).abs();
            let z_score = diff / mc.standard_error.max(1e-12);
            assert!(
                diff <= 2.5 * mc.standard_error,
                "European option PDE vs MC (rho={rho}, {mode:?}, call={is_call}): pde={pde:.6}, mc={:.6}, SE={:.5}, z={z_score:.2}",
                mc.dirty_npv,
                mc.standard_error
            );
            assert!(
                pde > 0.05,
                "option should have meaningful time value: {pde}"
            );
        }
    }
}

// =============================================================================
// 3. Make-Whole Call Economics, Combined MW + Par-Call, and Monotonicity
// =============================================================================

#[test]
fn make_whole_call_economics_limits_combined_window_and_vol_corr_monotonicity() {
    let as_of = d(2025, 1, 2);
    let mat = d(2030, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(as_of, 0.035);
    let credit = flat_credit(as_of, 0.025);
    let recovery = 0.40;
    let model =
        SsrdRateCreditModel::new_constant(0.05, 0.014, 0.30, 0.025, 0.16, 0.025, 0.0).unwrap();
    let cfg = StochasticCreditPdeConfig {
        nx: 41,
        ny: 35,
        steps_per_year: 24,
        recovery_mode: StochasticCreditRecoveryMode::RecoveryOfMarketValue,
        ..StochasticCreditPdeConfig::default()
    };
    let eng = StochasticCreditCallableBondEngine::new(model.clone(), cfg).unwrap();

    // (a) s_MW -> 0 => V_MW -> V_straight
    let straight = make_ssrd_bond(as_of, mat, 100.0, 0.06, vec![]);
    let mw_zero = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![StochasticCreditCallPutEvent::american_make_whole_call(
            d(2026, 1, 2),
            d(2029, 7, 2),
            0.0,
            LgmCallPutPriceQuote::Dirty(100.0),
        )],
    );
    let v_str = eng
        .price(&straight, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
        .unwrap();
    let v_mw0 = eng
        .price(&mw_zero, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
        .unwrap();
    assert_close(
        v_mw0.dirty_npv,
        v_str.dirty_npv,
        1e-2,
        "s_MW = 0 converges to straight bond",
    );
    assert!(
        v_mw0.call_option_value.abs() < 1e-2,
        "s_MW = 0 call option value should vanish, got {}",
        v_mw0.call_option_value
    );

    // (b) Increasing s_MW lowers Make-Whole strike -> higher call option value -> lower bond price.
    let mw_25 = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![StochasticCreditCallPutEvent::american_make_whole_call(
            d(2026, 1, 2),
            d(2029, 7, 2),
            0.0025,
            LgmCallPutPriceQuote::Dirty(100.0),
        )],
    );
    let mw_150 = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![StochasticCreditCallPutEvent::american_make_whole_call(
            d(2026, 1, 2),
            d(2029, 7, 2),
            0.0150,
            LgmCallPutPriceQuote::Dirty(100.0),
        )],
    );
    let v_mw25 = eng
        .price(&mw_25, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
        .unwrap();
    let v_mw150 = eng
        .price(&mw_150, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
        .unwrap();
    assert!(
        v_mw150.call_option_value > v_mw25.call_option_value && v_mw25.call_option_value > 0.0,
        "Make-Whole call value must grow with s_MW: s=25bp {}, s=150bp {}",
        v_mw25.call_option_value,
        v_mw150.call_option_value
    );

    // (c) Combined Make-Whole + Par-Call window matches min(K_MW, K_par) economics.
    let par_only = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![StochasticCreditCallPutEvent::american_call(
            d(2028, 1, 2),
            d(2029, 7, 2),
            LgmCallPutPriceQuote::Clean(100.0),
        )],
    );
    let combined = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![
            StochasticCreditCallPutEvent::american_make_whole_call(
                d(2026, 1, 2),
                d(2029, 7, 2),
                0.0150,
                LgmCallPutPriceQuote::Dirty(100.0),
            ),
            StochasticCreditCallPutEvent::american_call(
                d(2028, 1, 2),
                d(2029, 7, 2),
                LgmCallPutPriceQuote::Clean(100.0),
            ),
        ],
    );
    let v_par = eng
        .price(&par_only, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
        .unwrap();
    let v_comb = eng
        .price(&combined, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
        .unwrap();
    assert!(
        v_comb.dirty_npv <= v_par.dirty_npv.min(v_mw150.dirty_npv) + 1e-9,
        "combined MW+Par must be <= min(V_MW, V_Par): comb={}, mw={}, par={}",
        v_comb.dirty_npv,
        v_mw150.dirty_npv,
        v_par.dirty_npv
    );
    assert!(
        v_comb.call_option_value > v_par.call_option_value
            && v_comb.call_option_value > v_mw150.call_option_value,
        "combined MW+Par call value strictly exceeds both standalone windows"
    );

    // Overlapping identical window: MW(s_MW=0) + Par(100) == Par(100), and MW + Par(200) == MW.
    let overlap_par_dom = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![
            StochasticCreditCallPutEvent::bermudan_make_whole_call(
                d(2028, 1, 2),
                0.0,
                LgmCallPutPriceQuote::Dirty(100.0),
            ),
            StochasticCreditCallPutEvent::bermudan_call(
                d(2028, 1, 2),
                LgmCallPutPriceQuote::Clean(100.0),
            ),
        ],
    );
    let berm_par = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![StochasticCreditCallPutEvent::bermudan_call(
            d(2028, 1, 2),
            LgmCallPutPriceQuote::Clean(100.0),
        )],
    );
    let v_ov_par = eng
        .price(
            &overlap_par_dom,
            as_of,
            &rf,
            &dc,
            0.0,
            Some(&credit),
            recovery,
        )
        .unwrap();
    let v_bpar = eng
        .price(&berm_par, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
        .unwrap();
    assert_close(
        v_ov_par.dirty_npv,
        v_bpar.dirty_npv,
        1e-10,
        "min(K_MW(s=0), K_par) == K_par",
    );

    // (d) Call option value increases monotonically with sigma_lambda.
    let call_bond = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.062,
        vec![StochasticCreditCallPutEvent::bermudan_call(
            d(2027, 1, 2),
            LgmCallPutPriceQuote::Clean(100.0),
        )],
    );
    let mut prev_call_sig = -1.0;
    for sig_l in [0.02, 0.10, 0.18, 0.26] {
        let m_s =
            SsrdRateCreditModel::new_constant(0.05, 0.012, 0.30, 0.025, sig_l, 0.025, 0.0).unwrap();
        let e_s = StochasticCreditCallableBondEngine::new(m_s, cfg).unwrap();
        let cv = e_s
            .price(&call_bond, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
            .unwrap()
            .call_option_value;
        assert!(
            cv > prev_call_sig,
            "call option value must increase with sigma_lambda={sig_l}: {cv} <= {prev_call_sig}"
        );
        prev_call_sig = cv;
    }

    // (e) Call option value increases monotonically with co-rallying rate-credit correlation
    //     (positive rho = Corr(dr, dlambda) > 0: rates and credit spreads rally together,
    //     increasing total yield variance Var(dx + dy) = Var(dx) + Var(dy) + 2 Cov(dx, dy)).
    let mut call_by_rho = Vec::new();
    for rho in [-0.6, -0.3, 0.0, 0.3, 0.6] {
        let m_r =
            SsrdRateCreditModel::new_constant(0.05, 0.014, 0.30, 0.025, 0.16, 0.025, rho).unwrap();
        let e_r = StochasticCreditCallableBondEngine::new(m_r, cfg).unwrap();
        let cv = e_r
            .price(&call_bond, as_of, &rf, &dc, 0.0, Some(&credit), recovery)
            .unwrap()
            .call_option_value;
        call_by_rho.push((rho, cv));
    }
    for w in call_by_rho.windows(2) {
        assert!(
            w[1].1 > w[0].1,
            "co-rallying call option value must increase with rho: ({:.1}, {:.6}) -> ({:.1}, {:.6})",
            w[0].0,
            w[0].1,
            w[1].0,
            w[1].1
        );
    }
}

// =============================================================================
// 4. OAS Round-Trip, Risk Metrics, <T: Real> Dual/Dual2/TapeVar AD vs Central FD,
//    and TapeScope::rollback_on_err Failure Contracts
// =============================================================================

#[test]
fn oas_round_trip_and_risk_metrics_across_recovery_and_optionality() {
    let as_of = d(2025, 3, 15);
    let eff = d(2025, 1, 2);
    let mat = d(2029, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(as_of, 0.036);
    let credit = flat_credit(as_of, 0.024);
    let recovery = 0.40;
    let model =
        SsrdRateCreditModel::new_constant(0.05, 0.013, 0.30, 0.025, 0.14, 0.024, 0.35).unwrap();

    let bond = make_ssrd_bond(
        eff,
        mat,
        100.0,
        0.062,
        vec![
            StochasticCreditCallPutEvent::american_make_whole_call(
                d(2026, 1, 2),
                d(2028, 7, 2),
                0.010,
                LgmCallPutPriceQuote::Dirty(100.0),
            ),
            StochasticCreditCallPutEvent::bermudan_call(
                d(2027, 7, 2),
                LgmCallPutPriceQuote::Clean(101.0),
            ),
            StochasticCreditCallPutEvent::bermudan_put(
                d(2026, 7, 2),
                LgmCallPutPriceQuote::Clean(96.0),
            ),
        ],
    );

    let true_oas = 0.0085;
    for mode in [
        StochasticCreditRecoveryMode::RecoveryOfPar,
        StochasticCreditRecoveryMode::RecoveryOfTreasury,
        StochasticCreditRecoveryMode::RecoveryOfMarketValue,
    ] {
        let cfg = StochasticCreditPdeConfig {
            nx: 31,
            ny: 25,
            steps_per_year: 16,
            recovery_mode: mode,
            ..StochasticCreditPdeConfig::default()
        };
        let eng = StochasticCreditCallableBondEngine::new(model.clone(), cfg).unwrap();
        let val = eng
            .price(&bond, as_of, &rf, &dc, true_oas, Some(&credit), recovery)
            .unwrap();

        let rep = solve_stochastic_credit_bond_oas(
            &eng,
            &bond,
            as_of,
            &rf,
            &dc,
            Some(&credit),
            recovery,
            LgmCallPutPriceQuote::Clean(val.clean_npv),
            (-0.05, 0.20),
        )
        .unwrap();

        assert_close(
            rep.oas,
            true_oas,
            1e-11,
            &format!("OAS round-trip ({mode:?})"),
        );
        assert!(
            rep.repricing_error < 1e-11,
            "repricing error {} >= 1e-11 ({mode:?})",
            rep.repricing_error
        );
        assert!(rep.oad > 1.0 && rep.oad < 4.5, "OAD sanity: {}", rep.oad);
        assert!(rep.cs01 > 0.0, "CS01 > 0: {}", rep.cs01);
        assert!(
            rep.credit_spread_duration > 0.0 && rep.credit_spread_duration < rep.oad,
            "credit spread duration {} vs OAD {}",
            rep.credit_spread_duration,
            rep.oad
        );
        assert!(rep.call_option_value > 0.0, "call option > 0");
        assert!(rep.put_option_value > 0.0, "put option > 0");
    }
}

#[test]
fn ad_dual_dual2_tapevar_price_and_oas_ift_sensitivities_vs_central_fd() {
    let as_of = d(2025, 1, 2);
    let mat = d(2028, 1, 2);
    let dc = DayCounter::Act365Fixed;

    // 7 live parameters: [r_rf, h1, h2, sigma_r, sigma_lambda, rho, target_clean_price]
    let base = [0.038_f64, 0.020, 0.032, 0.013, 0.14, 0.25, 100.5];
    let pde_cfg = StochasticCreditPdeConfig {
        nx: 23,
        ny: 19,
        steps_per_year: 12,
        recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
        smooth_exercise_eps: Some(5e-2),
        ..StochasticCreditPdeConfig::default()
    };

    let eval_price = |p: &[f64; 7]| -> f64 {
        let bond = make_ssrd_bond(
            as_of,
            mat,
            100.0,
            0.065,
            vec![
                StochasticCreditCallPutEvent::bermudan_make_whole_call(
                    d(2026, 1, 2),
                    0.012,
                    LgmCallPutPriceQuote::Dirty(100.0),
                ),
                StochasticCreditCallPutEvent::bermudan_call(
                    d(2027, 1, 2),
                    LgmCallPutPriceQuote::Clean(101.0),
                ),
            ],
        );
        let rf = flat_rf(as_of, p[0]);
        let cc = piecewise_credit(as_of, vec![1.5, 3.0], vec![p[1], p[2]]);
        let model =
            SsrdRateCreditModel::new_constant(0.05, p[3], 0.30, 0.025, p[4], 0.022, p[5]).unwrap();
        let eng = StochasticCreditCallableBondEngine::new(model, pde_cfg).unwrap();
        eng.price(&bond, as_of, &rf, &dc, 0.004, Some(&cc), 0.40)
            .unwrap()
            .dirty_npv
    };

    let eval_oas = |p: &[f64; 7]| -> f64 {
        let bond = make_ssrd_bond(
            as_of,
            mat,
            100.0,
            0.065,
            vec![
                StochasticCreditCallPutEvent::bermudan_make_whole_call(
                    d(2026, 1, 2),
                    0.012,
                    LgmCallPutPriceQuote::Dirty(100.0),
                ),
                StochasticCreditCallPutEvent::bermudan_call(
                    d(2027, 1, 2),
                    LgmCallPutPriceQuote::Clean(101.0),
                ),
            ],
        );
        let rf = flat_rf(as_of, p[0]);
        let cc = piecewise_credit(as_of, vec![1.5, 3.0], vec![p[1], p[2]]);
        let model =
            SsrdRateCreditModel::new_constant(0.05, p[3], 0.30, 0.025, p[4], 0.022, p[5]).unwrap();
        let eng = StochasticCreditCallableBondEngine::new(model, pde_cfg).unwrap();
        solve_stochastic_credit_bond_oas(
            &eng,
            &bond,
            as_of,
            &rf,
            &dc,
            Some(&cc),
            0.40,
            LgmCallPutPriceQuote::Clean(p[6]),
            (-0.05, 0.20),
        )
        .unwrap()
        .oas
    };

    // Generic evaluator for Dual<7>, Dual2<7>, TapeVar<f64>.
    fn run_price_t<T: Real>(
        as_of: Date,
        mat: Date,
        dc: &DayCounter,
        cfg: StochasticCreditPdeConfig,
        p: [T; 7],
    ) -> T {
        let bond = make_ssrd_bond(
            as_of,
            mat,
            T::from_f64(100.0),
            T::from_f64(0.065),
            vec![
                StochasticCreditCallPutEvent::bermudan_make_whole_call(
                    d(2026, 1, 2),
                    T::from_f64(0.012),
                    LgmCallPutPriceQuote::Dirty(T::from_f64(100.0)),
                ),
                StochasticCreditCallPutEvent::bermudan_call(
                    d(2027, 1, 2),
                    LgmCallPutPriceQuote::Clean(T::from_f64(101.0)),
                ),
            ],
        );
        let rf = flat_rf(as_of, p[0]);
        let cc = piecewise_credit(as_of, vec![1.5, 3.0], vec![p[1], p[2]]);
        let model = SsrdRateCreditModel::new_constant(
            T::from_f64(0.05),
            p[3],
            T::from_f64(0.30),
            T::from_f64(0.025),
            p[4],
            T::from_f64(0.022),
            p[5],
        )
        .unwrap();
        let eng = StochasticCreditCallableBondEngine::new(model, cfg).unwrap();
        eng.price(
            &bond,
            as_of,
            &rf,
            dc,
            T::from_f64(0.004),
            Some(&cc),
            T::from_f64(0.40),
        )
        .unwrap()
        .dirty_npv
    }

    fn run_oas_t<T: Real>(
        as_of: Date,
        mat: Date,
        dc: &DayCounter,
        cfg: StochasticCreditPdeConfig,
        p: [T; 7],
    ) -> T {
        let bond = make_ssrd_bond(
            as_of,
            mat,
            T::from_f64(100.0),
            T::from_f64(0.065),
            vec![
                StochasticCreditCallPutEvent::bermudan_make_whole_call(
                    d(2026, 1, 2),
                    T::from_f64(0.012),
                    LgmCallPutPriceQuote::Dirty(T::from_f64(100.0)),
                ),
                StochasticCreditCallPutEvent::bermudan_call(
                    d(2027, 1, 2),
                    LgmCallPutPriceQuote::Clean(T::from_f64(101.0)),
                ),
            ],
        );
        let rf = flat_rf(as_of, p[0]);
        let cc = piecewise_credit(as_of, vec![1.5, 3.0], vec![p[1], p[2]]);
        let model = SsrdRateCreditModel::new_constant(
            T::from_f64(0.05),
            p[3],
            T::from_f64(0.30),
            T::from_f64(0.025),
            p[4],
            T::from_f64(0.022),
            p[5],
        )
        .unwrap();
        let eng = StochasticCreditCallableBondEngine::new(model, cfg).unwrap();
        solve_stochastic_credit_bond_oas(
            &eng,
            &bond,
            as_of,
            &rf,
            dc,
            Some(&cc),
            T::from_f64(0.40),
            LgmCallPutPriceQuote::Clean(p[6]),
            (-0.05, 0.20),
        )
        .unwrap()
        .oas
    }

    // 1) Forward Dual<7>
    let d_in: [Dual<7>; 7] = std::array::from_fn(|i| Dual::variable(base[i], i));
    let p_dual = run_price_t(as_of, mat, &dc, pde_cfg, d_in);
    let s_dual = run_oas_t(as_of, mat, &dc, pde_cfg, d_in);

    // 2) Forward Dual2<7> (1st and 2nd derivatives!)
    let d2_in: [Dual2<7>; 7] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let p_d2 = run_price_t(as_of, mat, &dc, pde_cfg, d2_in);
    let s_d2 = run_oas_t(as_of, mat, &dc, pde_cfg, d2_in);

    // 3) Reverse TapeVar<f64>
    let (p_tape_val, p_tape_grad) = {
        let _g = TapeScope::guard();
        let tv: [TapeVar<f64>; 7] =
            std::array::from_fn(|i| TapeScope::with_active(|t| t.input(base[i])));
        let out = run_price_t(as_of, mat, &dc, pde_cfg, tv);
        let adj = TapeScope::gradient_from(out);
        let grads: [f64; 7] = std::array::from_fn(|i| adj.gradient(tv[i]));
        (out.val(), grads)
    };
    let (s_tape_val, s_tape_grad) = {
        let _g = TapeScope::guard();
        let tv: [TapeVar<f64>; 7] =
            std::array::from_fn(|i| TapeScope::with_active(|t| t.input(base[i])));
        let out = run_oas_t(as_of, mat, &dc, pde_cfg, tv);
        let adj = TapeScope::gradient_from(out);
        let grads: [f64; 7] = std::array::from_fn(|i| adj.gradient(tv[i]));
        (out.val(), grads)
    };

    let p0 = eval_price(&base);
    let s0 = eval_oas(&base);
    assert_close(p_dual.val, p0, 1e-12, "price Dual primal");
    assert_close(p_d2.val, p0, 1e-12, "price Dual2 primal");
    assert_close(p_tape_val, p0, 1e-12, "price TapeVar primal");
    assert_close(s_dual.val, s0, 1e-12, "OAS Dual primal");
    assert_close(s_d2.val, s0, 1e-12, "OAS Dual2 primal");
    assert_close(s_tape_val, s0, 1e-12, "OAS TapeVar primal");

    let names = [
        "r_rf",
        "h1",
        "h2",
        "sigma_r",
        "sigma_lambda",
        "rho",
        "target_price",
    ];
    let bumps = [1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 5e-5, 1e-3];
    for i in 0..7 {
        let h = bumps[i];
        let mut up = base;
        let mut dn = base;
        up[i] += h;
        dn[i] -= h;

        let p_fd1 = (eval_price(&up) - eval_price(&dn)) / (2.0 * h);
        let p_fd2 = (eval_price(&up) - 2.0 * p0 + eval_price(&dn)) / (h * h);
        let s_fd1 = (eval_oas(&up) - eval_oas(&dn)) / (2.0 * h);
        let s_fd2 = (eval_oas(&up) - 2.0 * s0 + eval_oas(&dn)) / (h * h);

        // Dual == Dual2.d1 == TapeVar to high precision
        assert_rel_close(
            p_dual.d[i],
            p_d2.d1[i],
            1e-9,
            1e-9,
            &format!("price Dual==Dual2[{}]", names[i]),
        );
        assert_rel_close(
            p_tape_grad[i],
            p_dual.d[i],
            1e-9,
            1e-9,
            &format!("price Tape==Dual[{}]", names[i]),
        );
        assert_rel_close(
            s_dual.d[i],
            s_d2.d1[i],
            1e-9,
            1e-9,
            &format!("OAS Dual==Dual2[{}]", names[i]),
        );
        assert_rel_close(
            s_tape_grad[i],
            s_dual.d[i],
            1e-9,
            1e-9,
            &format!("OAS Tape==Dual[{}]", names[i]),
        );

        // AD 1st derivatives vs central FD
        assert_rel_close(
            p_dual.d[i],
            p_fd1,
            1e-4,
            1e-5,
            &format!("price d/d{}", names[i]),
        );
        assert_rel_close(
            s_dual.d[i],
            s_fd1,
            1e-4,
            1e-5,
            &format!("OAS d/d{}", names[i]),
        );

        // Dual2 diagonal 2nd derivatives vs central FD
        assert_rel_close(
            p_d2.d2[i][i],
            p_fd2,
            2e-2,
            5e-3,
            &format!("price d2/d{}^2", names[i]),
        );
        assert_rel_close(
            s_d2.d2[i][i],
            s_fd2,
            2e-2,
            5e-3,
            &format!("OAS d2/d{}^2", names[i]),
        );
    }

    // Off-diagonal Dual2 mixed partials (d2/(dr dh1) and d2/(dr dP_target)) vs 4-point central FD:
    for &(ia, ib) in &[(0usize, 1usize), (0usize, 6usize)] {
        let (ha, hb) = (bumps[ia], bumps[ib]);
        let eval_pair = |sa: f64, sb: f64| -> (f64, f64) {
            let mut x = base;
            x[ia] += sa * ha;
            x[ib] += sb * hb;
            (eval_price(&x), eval_oas(&x))
        };
        let (pp, sp) = eval_pair(1.0, 1.0);
        let (pm, sm) = eval_pair(1.0, -1.0);
        let (mp, tp) = eval_pair(-1.0, 1.0);
        let (mm, tm) = eval_pair(-1.0, -1.0);
        let p_fd_xy = (pp - pm - mp + mm) / (4.0 * ha * hb);
        let s_fd_xy = (sp - sm - tp + tm) / (4.0 * ha * hb);
        assert_rel_close(
            p_d2.d2[ia][ib],
            p_fd_xy,
            2e-2,
            5e-3,
            &format!("price mixed d2/d{}d{}", names[ia], names[ib]),
        );
        assert_rel_close(
            s_d2.d2[ia][ib],
            s_fd_xy,
            2e-2,
            5e-3,
            &format!("OAS mixed d2/d{}d{}", names[ia], names[ib]),
        );
    }

    // Verify smooth Dual2 sensitivity right across rho = 0.0!
    let mut base_rho0 = base;
    base_rho0[5] = 0.0;
    let d2_rho0: [Dual2<7>; 7] = std::array::from_fn(|i| Dual2::variable(base_rho0[i], i));
    let p_rho0_d2 = run_price_t(as_of, mat, &dc, pde_cfg, d2_rho0);
    let h_rho = 5e-4;
    let mut r_up = base_rho0;
    let mut r_dn = base_rho0;
    r_up[5] += h_rho;
    r_dn[5] -= h_rho;
    let p_r0 = eval_price(&base_rho0);
    let fd1_r0 = (eval_price(&r_up) - eval_price(&r_dn)) / (2.0 * h_rho);
    let fd2_r0 = (eval_price(&r_up) - 2.0 * p_r0 + eval_price(&r_dn)) / (h_rho * h_rho);
    assert_rel_close(
        p_rho0_d2.d1[5],
        fd1_r0,
        1e-4,
        1e-5,
        "smooth dP/drho at rho=0",
    );
    assert_rel_close(
        p_rho0_d2.d2[5][5],
        fd2_r0,
        2e-2,
        5e-3,
        "smooth d2P/drho^2 at rho=0",
    );
}

#[test]
fn failure_contracts_and_tape_scope_rollback_on_err() {
    let as_of = d(2025, 1, 2);
    let mat = d(2028, 1, 2);
    let dc = DayCounter::Act365Fixed;

    // 1) Invalid rho >= 1 or <= -1, negative vols, bad grid, non-monotone survival
    assert!(matches!(
        SsrdRateCreditModel::new_constant(0.05, 0.01, 0.3, 0.02, 0.1, 0.02, 1.0),
        Err(StochasticCreditBondError::InvalidInput(_))
    ));
    assert!(matches!(
        SsrdRateCreditModel::new_constant(0.05, 0.01, 0.3, 0.02, 0.1, 0.02, -1.0),
        Err(StochasticCreditBondError::InvalidInput(_))
    ));
    let bad_cfg = StochasticCreditPdeConfig {
        hv_theta: 0.4,
        ..StochasticCreditPdeConfig::default()
    };
    let good_model =
        SsrdRateCreditModel::new_constant(0.05, 0.01, 0.3, 0.02, 0.1, 0.02, 0.0).unwrap();
    assert!(matches!(
        StochasticCreditCallableBondEngine::new(good_model.clone(), bad_cfg),
        Err(StochasticCreditBondError::InvalidInput(_))
    ));

    // Non-monotone survival curve rejected
    let bad_surv = BondCreditCurve::SurvivalProbabilities {
        reference_date: as_of,
        times: vec![1.0, 2.0, 3.0],
        survival_probs: vec![0.97, 0.98, 0.94],
        day_counter: dc.clone(),
    };
    let bond = make_ssrd_bond(as_of, mat, 100.0, 0.05, vec![]);
    let eng =
        StochasticCreditCallableBondEngine::new(good_model, StochasticCreditPdeConfig::default())
            .unwrap();
    let rf = flat_rf(as_of, 0.03);
    assert!(matches!(
        eng.price(&bond, as_of, &rf, &dc, 0.0, Some(&bad_surv), 0.4),
        Err(StochasticCreditBondError::InvalidInput(_))
    ));

    // 2) Verify TapeScope::rollback_on_err preserves exact tape length across failed TapeVar calls
    let _guard = TapeScope::guard();
    let x_live = TapeScope::with_active(|t| t.input(0.03));
    let before = TapeScope::with_active(|t| t.len());

    // Failed model construction
    let res_m = SsrdRateCreditModel::new_constant(
        x_live,
        TapeVar::from_f64(-0.01),
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(0.02),
        TapeVar::from_f64(0.1),
        TapeVar::from_f64(0.02),
        TapeVar::from_f64(0.2),
    );
    assert!(res_m.is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        before,
        "model err must roll back tape"
    );

    // Failed OAS solve (unbracketed target price)
    let m_tv = SsrdRateCreditModel::new_constant(
        TapeVar::from_f64(0.05),
        TapeVar::from_f64(0.012),
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(0.025),
        TapeVar::from_f64(0.12),
        TapeVar::from_f64(0.025),
        TapeVar::from_f64(0.2),
    )
    .unwrap();
    let cfg_small = StochasticCreditPdeConfig {
        nx: 15,
        ny: 13,
        steps_per_year: 8,
        ..StochasticCreditPdeConfig::default()
    };
    let eng_tv = StochasticCreditCallableBondEngine::new(m_tv, cfg_small).unwrap();
    let bond_tv = make_ssrd_bond(
        as_of,
        mat,
        TapeVar::from_f64(100.0),
        TapeVar::from_f64(0.05),
        vec![],
    );
    let rf_tv = flat_rf(as_of, x_live);
    let cc_tv = flat_credit(as_of, TapeVar::from_f64(0.02));
    let before_oas = TapeScope::with_active(|t| t.len());
    let oas_err = solve_stochastic_credit_bond_oas(
        &eng_tv,
        &bond_tv,
        as_of,
        &rf_tv,
        &dc,
        Some(&cc_tv),
        TapeVar::from_f64(0.4),
        LgmCallPutPriceQuote::Clean(TapeVar::from_f64(250.0)),
        (-0.02, 0.10),
    );
    assert!(matches!(
        oas_err,
        Err(StochasticCreditBondError::OasSolveFailed(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        before_oas,
        "failed OAS solve must roll back tape completely"
    );

    // Failed CirRiccati with nonzero rho
    let cfg_ric = StochasticCreditPdeConfig {
        calibration_mode: SurvivalCalibrationMode::CirRiccati,
        ..cfg_small
    };
    let eng_ric = StochasticCreditCallableBondEngine::new(eng_tv.model.clone(), cfg_ric).unwrap();
    let before_ric = TapeScope::with_active(|t| t.len());
    let ric_err = eng_ric.price(
        &bond_tv,
        as_of,
        &rf_tv,
        &dc,
        TapeVar::from_f64(0.0),
        Some(&cc_tv),
        TapeVar::from_f64(0.4),
    );
    assert!(matches!(
        ric_err,
        Err(StochasticCreditBondError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        before_ric,
        "failed CirRiccati with rho!=0 must roll back tape completely"
    );

    // Zero-correlation analytical pricer rejects nonzero AD derivative lane on rho = 0
    let rho_dual = Dual::<1>::variable(0.0, 0);
    let m_d = SsrdRateCreditModel::new_constant(
        Dual::from_value(0.05),
        Dual::from_value(0.012),
        Dual::from_value(0.3),
        Dual::from_value(0.025),
        Dual::from_value(0.12),
        Dual::from_value(0.025),
        rho_dual,
    )
    .unwrap();
    let bond_d = make_ssrd_bond(
        as_of,
        mat,
        Dual::from_value(100.0),
        Dual::from_value(0.05),
        vec![],
    );
    let rf_d = flat_rf(as_of, Dual::from_value(0.03));
    assert!(matches!(
        price_stochastic_credit_bond_analytical_zero_corr(
            &m_d,
            &bond_d,
            as_of,
            &rf_d,
            &dc,
            Dual::from_value(0.0),
            None,
            Dual::from_value(0.4),
            StochasticCreditRecoveryMode::RecoveryOfPar,
        ),
        Err(StochasticCreditBondError::InvalidInput(_))
    ));
}

#[test]
fn edge_cases_risk_free_piecewise_rate_vol_survival_curve_and_maturity_exercise() {
    let as_of = d(2025, 1, 2);
    let mat = d(2029, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(as_of, 0.04);

    // 1) Risk-free bond (credit_curve = None) with sigma_lambda > 0, rho != 0 must match exact risk-free price.
    let straight = make_ssrd_bond(as_of, mat, 100.0, 0.055, vec![]);
    let exact_rf = price_stochastic_credit_bond_analytical_zero_corr(
        &SsrdRateCreditModel::new_constant(0.05, 0.014, 0.30, 0.03, 0.20, 0.03, 0.0).unwrap(),
        &straight,
        as_of,
        &rf,
        &dc,
        0.0,
        None,
        0.40,
        StochasticCreditRecoveryMode::RecoveryOfMarketValue,
    )
    .unwrap()
    .dirty_npv;
    let stoch_model = SsrdRateCreditModel::new_piecewise_rate_vol(
        0.05,
        vec![1.5, 3.0],
        vec![0.011, 0.015, 0.018],
        0.30,
        0.03,
        0.20,
        0.03,
        0.40,
    )
    .unwrap();
    for mode in [
        StochasticCreditRecoveryMode::RecoveryOfPar,
        StochasticCreditRecoveryMode::RecoveryOfTreasury,
        StochasticCreditRecoveryMode::RecoveryOfMarketValue,
    ] {
        let cfg = StochasticCreditPdeConfig {
            nx: 35,
            ny: 21,
            steps_per_year: 16,
            recovery_mode: mode,
            ..StochasticCreditPdeConfig::default()
        };
        let eng = StochasticCreditCallableBondEngine::new(stoch_model.clone(), cfg).unwrap();
        let v = eng
            .price(&straight, as_of, &rf, &dc, 0.0, None, 0.40)
            .unwrap();
        assert_close(
            v.dirty_npv,
            exact_rf,
            1e-9,
            &format!("credit_curve=None risk-free exact ({mode:?})"),
        );
    }
    let mc_rf = price_stochastic_credit_bond_mc(
        &stoch_model,
        &straight,
        as_of,
        &rf,
        &dc,
        0.0,
        None,
        0.40,
        &StochasticCreditMcConfig {
            num_paths: 20_000,
            steps_per_year: 16,
            seed: 77,
            ..StochasticCreditMcConfig::default()
        },
    )
    .unwrap();
    assert!(
        (mc_rf.dirty_npv - exact_rf).abs() <= 2.5 * mc_rf.standard_error,
        "MC risk-free parity: mc={}, exact={}, SE={}",
        mc_rf.dirty_npv,
        exact_rf,
        mc_rf.standard_error
    );

    // 2) SurvivalProbabilities curve + maturity-date call/put exercise decomposition
    let surv = BondCreditCurve::SurvivalProbabilities {
        reference_date: as_of,
        times: vec![1.0, 2.0, 4.0],
        survival_probs: vec![0.975, 0.945, 0.870],
        day_counter: dc.clone(),
    };
    let mat_opt_bond = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.06,
        vec![
            StochasticCreditCallPutEvent::bermudan_call(mat, LgmCallPutPriceQuote::Clean(98.0)),
            StochasticCreditCallPutEvent::bermudan_put(
                d(2027, 1, 2),
                LgmCallPutPriceQuote::Clean(97.0),
            ),
        ],
    );
    let eng = StochasticCreditCallableBondEngine::new(
        stoch_model,
        StochasticCreditPdeConfig {
            nx: 35,
            ny: 29,
            steps_per_year: 16,
            recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
            ..StochasticCreditPdeConfig::default()
        },
    )
    .unwrap();
    let v_mat = eng
        .price(&mat_opt_bond, as_of, &rf, &dc, 0.0, Some(&surv), 0.40)
        .unwrap();
    assert!(
        v_mat.call_option_value > 0.5 && v_mat.put_option_value > 0.0,
        "maturity call (98 < 100) and interim put must both have positive standalone option value: call={}, put={}",
        v_mat.call_option_value,
        v_mat.put_option_value
    );

    // 3) Make-Whole call value increases monotonically with sigma_lambda
    let mw_bond = make_ssrd_bond(
        as_of,
        mat,
        100.0,
        0.062,
        vec![StochasticCreditCallPutEvent::bermudan_make_whole_call(
            d(2027, 1, 2),
            0.015,
            LgmCallPutPriceQuote::Dirty(100.0),
        )],
    );
    let mut prev_mw = -1.0;
    for sig_l in [0.02, 0.14, 0.24] {
        let m =
            SsrdRateCreditModel::new_constant(0.05, 0.012, 0.30, 0.03, sig_l, 0.03, 0.0).unwrap();
        let e = StochasticCreditCallableBondEngine::new(
            m,
            StochasticCreditPdeConfig {
                nx: 35,
                ny: 29,
                steps_per_year: 16,
                recovery_mode: StochasticCreditRecoveryMode::RecoveryOfMarketValue,
                ..StochasticCreditPdeConfig::default()
            },
        )
        .unwrap();
        let cv = e
            .price(&mw_bond, as_of, &rf, &dc, 0.0, Some(&surv), 0.40)
            .unwrap()
            .call_option_value;
        assert!(
            cv > prev_mw,
            "Make-Whole call value must grow with sigma_lambda={sig_l}: {cv} <= {prev_mw}"
        );
        prev_mw = cv;
    }
}

#[test]
fn adversarial_regressions_entitlement_days_caps_mmatrix_validation_rmv_d2_shift_and_oas() {
    let model =
        SsrdRateCreditModel::new_constant(0.05, 0.012, 0.35, 0.02, 0.12, 0.02, -0.25).unwrap();
    let model_z =
        SsrdRateCreditModel::new_constant(0.05, 0.012, 0.35, 0.02, 0.12, 0.02, 0.0).unwrap();

    // 1. Date-gated maturity, coupon entitlement, and exercise expiry under Thirty360 / Act365NoLeap / OneDayCounter:
    {
        // 1a. Thirty360: 2025-03-30 -> 2025-03-31 has year_fraction == 0.0 despite d > as_of!
        let dc30 = DayCounter::Thirty360(Thirty360Convention::Us);
        let as_of_30 = d(2025, 3, 30);
        let pay_31 = d(2025, 3, 31);
        assert_eq!(dc30.year_fraction(as_of_30, pay_31, None, None), 0.0);

        // Bond maturing tomorrow (2025-03-31) MUST retain full redemption + final coupon (103.0), NOT 0.0!
        let c1 = LgmCallableBondCoupon {
            accrual_start: d(2024, 9, 30),
            accrual_end: pay_31,
            payment_date: pay_31,
            amount: 3.0,
            notional: 100.0,
        };
        let bond_mat_tom = StochasticCreditCallableBondSpec::new(
            vec![c1],
            pay_31,
            100.0,
            100.0,
            dc30.clone(),
            vec![],
        )
        .unwrap();
        let rf30 = FlatForwardCurve::with_day_counter(as_of_30, 0.04, dc30.clone());
        let cc30 = BondCreditCurve::FlatHazardRate {
            reference_date: as_of_30,
            hazard_rate: 0.015,
            day_counter: dc30.clone(),
        };
        let eng = StochasticCreditCallableBondEngine::new(
            model.clone(),
            StochasticCreditPdeConfig::default(),
        )
        .unwrap();
        let v_pde = eng
            .price(
                &bond_mat_tom,
                as_of_30,
                &rf30,
                &dc30,
                0.0,
                Some(&cc30),
                0.40,
            )
            .unwrap();
        let v_an = price_stochastic_credit_bond_analytical_zero_corr(
            &model_z,
            &bond_mat_tom,
            as_of_30,
            &rf30,
            &dc30,
            0.0,
            Some(&cc30),
            0.40,
            StochasticCreditRecoveryMode::RecoveryOfPar,
        )
        .unwrap();
        let v_mc = price_stochastic_credit_bond_mc(
            &model,
            &bond_mat_tom,
            as_of_30,
            &rf30,
            &dc30,
            0.0,
            Some(&cc30),
            0.40,
            &StochasticCreditMcConfig {
                num_paths: 512,
                ..StochasticCreditMcConfig::default()
            },
        )
        .unwrap();
        assert_close(v_pde.dirty_npv, 103.0, 1e-12, "30/360 1d-to-mat PDE dirty");
        assert_close(
            v_an.dirty_npv,
            103.0,
            1e-12,
            "30/360 1d-to-mat analytic dirty",
        );
        assert_close(v_mc.dirty_npv, 103.0, 1e-12, "30/360 1d-to-mat MC dirty");

        // Interim coupon paid tomorrow (2025-03-31) on a longer bond MUST NOT be dropped!
        let c2 = LgmCallableBondCoupon {
            accrual_start: pay_31,
            accrual_end: d(2025, 9, 30),
            payment_date: d(2025, 9, 30),
            amount: 3.0,
            notional: 100.0,
        };
        let bond_2cpn = StochasticCreditCallableBondSpec::new(
            vec![c1, c2],
            d(2025, 9, 30),
            100.0,
            100.0,
            dc30.clone(),
            vec![],
        )
        .unwrap();
        let eng_z = StochasticCreditCallableBondEngine::new(
            model_z.clone(),
            StochasticCreditPdeConfig::default(),
        )
        .unwrap();
        let vp2 = eng_z
            .price(&bond_2cpn, as_of_30, &rf30, &dc30, 0.0, Some(&cc30), 0.40)
            .unwrap();
        let va2 = price_stochastic_credit_bond_analytical_zero_corr(
            &model_z,
            &bond_2cpn,
            as_of_30,
            &rf30,
            &dc30,
            0.0,
            Some(&cc30),
            0.40,
            StochasticCreditRecoveryMode::RecoveryOfPar,
        )
        .unwrap();
        assert_close(
            vp2.dirty_npv,
            va2.dirty_npv,
            5e-3,
            "30/360 tomorrow-coupon PDE vs analytic",
        );
        assert!(
            vp2.clean_npv > 98.0,
            "30/360 tomorrow-coupon clean_npv dropped coupon: {}",
            vp2.clean_npv
        );

        // Resurrected past call (e_d = 2025-03-30 < as_of = 2025-03-31 under Thirty360) MUST be ignored!
        let bond_past_call = StochasticCreditCallableBondSpec::new(
            vec![c1, c2],
            d(2025, 9, 30),
            100.0,
            100.0,
            dc30.clone(),
            vec![StochasticCreditCallPutEvent::bermudan_call(
                as_of_30,
                LgmCallPutPriceQuote::Clean(50.0),
            )],
        )
        .unwrap();
        let rf31 = FlatForwardCurve::with_day_counter(pay_31, 0.04, dc30.clone());
        let v_past = eng
            .price(&bond_past_call, pay_31, &rf31, &dc30, 0.0, None, 0.40)
            .unwrap();
        assert_close(
            v_past.call_option_value,
            0.0,
            1e-12,
            "expired 30/360 call must not resurrect",
        );

        // OneDayCounter: year_fraction(d, d) > 0, yet as_of == redemption_date MUST mature cleanly to 0.0!
        let dc_one = DayCounter::OneDayCounter;
        let rf_one = FlatForwardCurve::with_day_counter(pay_31, 0.04, dc_one.clone());
        let v_mat = eng
            .price(&bond_mat_tom, pay_31, &rf_one, &dc_one, 0.0, None, 0.40)
            .unwrap();
        assert_close(
            v_mat.dirty_npv,
            0.0,
            1e-12,
            "OneDayCounter at redemption_date",
        );
    }

    // 2. Monotone days[k] near coupon dates under Thirty360 with non-date rate/credit knots:
    {
        let dc30 = DayCounter::Thirty360(Thirty360Convention::Us);
        let as_of = d(2025, 1, 31);
        let c1_end = d(2025, 7, 31);
        let mat = d(2026, 1, 31);
        let bond_am = StochasticCreditCallableBondSpec::new(
            vec![
                LgmCallableBondCoupon {
                    accrual_start: as_of,
                    accrual_end: c1_end,
                    payment_date: c1_end,
                    amount: 5.0,
                    notional: 100.0,
                },
                LgmCallableBondCoupon {
                    accrual_start: c1_end,
                    accrual_end: mat,
                    payment_date: mat,
                    amount: 5.0,
                    notional: 100.0,
                },
            ],
            mat,
            100.0,
            100.0,
            dc30.clone(),
            vec![StochasticCreditCallPutEvent::american_call(
                d(2025, 2, 1),
                mat,
                LgmCallPutPriceQuote::Clean(100.0),
            )],
        )
        .unwrap();
        let rf = FlatForwardCurve::with_day_counter(as_of, 0.04, dc30.clone());
        let m_base =
            SsrdRateCreditModel::new_constant(0.05, 0.012, 0.35, 0.02, 0.12, 0.02, 0.0).unwrap();
        let m_knot = SsrdRateCreditModel::new_piecewise_rate_vol(
            0.05,
            vec![0.499],
            vec![0.012, 0.012],
            0.35,
            0.02,
            0.12,
            0.02,
            0.0,
        )
        .unwrap();
        let cfg = StochasticCreditPdeConfig {
            nx: 31,
            ny: 25,
            steps_per_year: 24,
            ..StochasticCreditPdeConfig::default()
        };
        let p_base = StochasticCreditCallableBondEngine::new(m_base, cfg)
            .unwrap()
            .price(&bond_am, as_of, &rf, &dc30, 0.0, None, 0.40)
            .unwrap()
            .dirty_npv;
        let p_knot = StochasticCreditCallableBondEngine::new(m_knot, cfg)
            .unwrap()
            .price(&bond_am, as_of, &rf, &dc30, 0.0, None, 0.40)
            .unwrap()
            .dirty_npv;
        // Adding a constant-vol knot at t=0.499 must not corrupt clean-strike AI by a full coupon (~$5)!
        assert!(
            (p_knot - p_base).abs() < 0.05,
            "Non-monotone days[k] corrupted American clean-strike AI: base={p_base:.6}, knot={p_knot:.6}"
        );
    }

    // 3. PDE & MC work/memory caps reject adversarial sizes with Err (zero panics / OOM):
    {
        let bad_pde = StochasticCreditPdeConfig {
            nx: 500_000_000,
            ny: 500_000_000,
            ..StochasticCreditPdeConfig::default()
        };
        assert!(matches!(
            StochasticCreditCallableBondEngine::new(model.clone(), bad_pde),
            Err(StochasticCreditBondError::InvalidInput(_))
        ));
        let bad_pde_steps = StochasticCreditPdeConfig {
            steps_per_year: 100_000_000,
            ..StochasticCreditPdeConfig::default()
        };
        assert!(matches!(
            StochasticCreditCallableBondEngine::new(model.clone(), bad_pde_steps),
            Err(StochasticCreditBondError::InvalidInput(_))
        ));

        let as_of = d(2025, 1, 2);
        let bond = make_ssrd_bond(as_of, d(2027, 1, 2), 100.0, 0.05, vec![]);
        let opt = EuropeanRiskyBondOptionSpec::new(
            bond.clone(),
            d(2026, 1, 2),
            LgmCallPutPriceQuote::Clean(100.0),
            true,
        )
        .unwrap();
        let bad_mc = StochasticCreditMcConfig {
            num_paths: usize::MAX / 2,
            ..StochasticCreditMcConfig::default()
        };
        assert!(matches!(
            price_stochastic_credit_bond_option_mc(
                &model,
                &opt,
                as_of,
                &flat_rf(as_of, 0.04),
                &DayCounter::Act365Fixed,
                0.0,
                None,
                0.40,
                &bad_mc,
            ),
            Err(StochasticCreditBondError::InvalidInput(_))
        ));
    }

    // 4. M-matrix sub-stepping survives long-maturity kappa_r = 0, sigma_r = 0.10, steps_per_year = 2:
    {
        let as_of = d(2025, 1, 2);
        let mat30 = d(2055, 1, 2);
        let bond30 = make_ssrd_bond(as_of, mat30, 100.0, 0.05, vec![]);
        let m_long =
            SsrdRateCreditModel::new_constant(0.0, 0.10, 0.30, 0.02, 0.10, 0.02, -0.20).unwrap();
        let cfg_coarse = StochasticCreditPdeConfig {
            nx: 25,
            ny: 21,
            steps_per_year: 2,
            rannacher_steps: 1,
            ..StochasticCreditPdeConfig::default()
        };
        let eng_long = StochasticCreditCallableBondEngine::new(m_long, cfg_coarse).unwrap();
        let v_long = eng_long
            .price(
                &bond30,
                as_of,
                &flat_rf(as_of, 0.04),
                &DayCounter::Act365Fixed,
                0.0,
                Some(&flat_credit(as_of, 0.015)),
                0.40,
            )
            .unwrap();
        assert!(
            v_long.dirty_npv.is_finite()
                && v_long.dirty_npv > 20.0
                && v_long.dirty_npv < 150.0
                && v_long.max_survival_calibration_error < 1e-10,
            "Long-maturity coarse M-matrix calibration failed: {v_long:?}"
        );
    }

    // 5. Public-field re-validation catches mutated NaN strikes and payment_date < accrual_end:
    {
        let as_of = d(2025, 1, 2);
        let bad_cpn = LgmCallableBondCoupon {
            accrual_start: d(2025, 1, 2),
            accrual_end: d(2025, 7, 2),
            payment_date: d(2025, 5, 2), // payment_date < accrual_end!
            amount: 2.5,
            notional: 100.0,
        };
        assert!(matches!(
            StochasticCreditCallableBondSpec::new(
                vec![bad_cpn],
                d(2025, 7, 2),
                100.0,
                100.0,
                DayCounter::Act365Fixed,
                vec![],
            ),
            Err(StochasticCreditBondError::InvalidDates(_))
        ));

        let mut bond_nan = make_ssrd_bond(
            as_of,
            d(2027, 1, 2),
            100.0,
            0.05,
            vec![StochasticCreditCallPutEvent::bermudan_call(
                d(2026, 1, 2),
                LgmCallPutPriceQuote::Clean(100.0),
            )],
        );
        bond_nan.events[0] = StochasticCreditCallPutEvent::bermudan_call(
            d(2026, 1, 2),
            LgmCallPutPriceQuote::Clean(f64::NAN),
        );
        let eng = StochasticCreditCallableBondEngine::new(
            model.clone(),
            StochasticCreditPdeConfig::default(),
        )
        .unwrap();
        assert!(
            eng.price(
                &bond_nan,
                as_of,
                &flat_rf(as_of, 0.04),
                &DayCounter::Act365Fixed,
                0.0,
                None,
                0.40,
            )
            .is_err()
        );

        let base_bond = make_ssrd_bond(as_of, d(2027, 1, 2), 100.0, 0.05, vec![]);
        let mut opt_nan = EuropeanRiskyBondOptionSpec::new(
            base_bond,
            d(2026, 1, 2),
            LgmCallPutPriceQuote::Clean(100.0),
            true,
        )
        .unwrap();
        opt_nan.strike = LgmCallPutPriceQuote::Clean(f64::NAN);
        assert!(
            price_stochastic_credit_bond_option_mc(
                &model,
                &opt_nan,
                as_of,
                &flat_rf(as_of, 0.04),
                &DayCounter::Act365Fixed,
                0.0,
                None,
                0.40,
                &StochasticCreditMcConfig {
                    num_paths: 64,
                    ..StochasticCreditMcConfig::default()
                },
            )
            .is_err()
        );
        assert!(
            eng.price_european_option(
                &opt_nan,
                as_of,
                &flat_rf(as_of, 0.04),
                &DayCounter::Act365Fixed,
                0.0,
                None,
                0.40,
            )
            .is_err()
        );
    }

    // 6. Dual2 second derivative d^2 P / dR^2 at recovery_rate == 1.0 (RMV) vs one-sided 2nd-order FD:
    {
        let as_of = d(2025, 1, 2);
        let mat = d(2030, 1, 2);
        let dc = DayCounter::Act365Fixed;
        let eval_rmv = |rec: f64| -> f64 {
            let b = make_ssrd_bond(as_of, mat, 100.0, 0.055, vec![]);
            let m =
                SsrdRateCreditModel::new_constant(0.05, 0.01, 0.25, 0.03, 0.22, 0.03, 0.0).unwrap();
            price_stochastic_credit_bond_analytical_zero_corr(
                &m,
                &b,
                as_of,
                &flat_rf(as_of, 0.04),
                &dc,
                0.0,
                Some(&flat_credit(as_of, 0.03)),
                rec,
                StochasticCreditRecoveryMode::RecoveryOfMarketValue,
            )
            .unwrap()
            .dirty_npv
        };
        let b_d2 = make_ssrd_bond(
            as_of,
            mat,
            Dual2::<1>::from_value(100.0),
            Dual2::from_value(0.055),
            vec![],
        );
        let m_d2 = SsrdRateCreditModel::new_constant(
            Dual2::<1>::from_value(0.05),
            Dual2::from_value(0.01),
            Dual2::from_value(0.25),
            Dual2::from_value(0.03),
            Dual2::from_value(0.22),
            Dual2::from_value(0.03),
            Dual2::from_value(0.0),
        )
        .unwrap();
        let v_r1 = price_stochastic_credit_bond_analytical_zero_corr(
            &m_d2,
            &b_d2,
            as_of,
            &flat_rf(as_of, Dual2::<1>::from_value(0.04)),
            &dc,
            Dual2::from_value(0.0),
            Some(&flat_credit(as_of, Dual2::from_value(0.03))),
            Dual2::<1>::variable(1.0, 0),
            StochasticCreditRecoveryMode::RecoveryOfMarketValue,
        )
        .unwrap()
        .dirty_npv;
        // Left-sided 3-point 2nd derivative at R = 1.0: (f(1) - 2 f(1-h) + f(1-2h)) / h^2
        let h = 1e-4;
        let f0 = eval_rmv(1.0);
        let f1 = eval_rmv(1.0 - h);
        let f2 = eval_rmv(1.0 - 2.0 * h);
        let fd_d1 = (3.0 * f0 - 4.0 * f1 + f2) / (2.0 * h);
        let fd_d2 = (f0 - 2.0 * f1 + f2) / (h * h);
        assert_rel_close(v_r1.d1[0], fd_d1, 1e-4, 1e-5, "RMV dP/dR at R=1");
        assert_rel_close(v_r1.d2[0][0], fd_d2, 5e-3, 1e-4, "RMV d^2P/dR^2 at R=1");
    }

    // 7. min_intensity_shift visibility and opt-in enforce_nonnegative_intensity guard:
    {
        let as_of = d(2025, 1, 2);
        let mat = d(2028, 1, 2);
        let bond = make_ssrd_bond(as_of, mat, 100.0, 0.05, vec![]);
        let m_neg_shift =
            SsrdRateCreditModel::new_constant(0.05, 0.01, 0.30, 0.06, 0.12, 0.06, 0.0).unwrap();
        let cc_low = flat_credit(as_of, 0.01); // y0 = theta = 0.06 >> h = 0.01 => psi_bar ~ -0.05!
        let eng_warn = StochasticCreditCallableBondEngine::new(
            m_neg_shift.clone(),
            StochasticCreditPdeConfig {
                nx: 25,
                ny: 21,
                steps_per_year: 12,
                ..StochasticCreditPdeConfig::default()
            },
        )
        .unwrap();
        let val = eng_warn
            .price(
                &bond,
                as_of,
                &flat_rf(as_of, 0.04),
                &DayCounter::Act365Fixed,
                0.0,
                Some(&cc_low),
                0.40,
            )
            .unwrap();
        assert!(
            val.min_intensity_shift < -0.03,
            "Expected negative min_intensity_shift, got {}",
            val.min_intensity_shift
        );

        let eng_strict = StochasticCreditCallableBondEngine::new(
            m_neg_shift,
            StochasticCreditPdeConfig {
                nx: 25,
                ny: 21,
                steps_per_year: 12,
                enforce_nonnegative_intensity: true,
                ..StochasticCreditPdeConfig::default()
            },
        )
        .unwrap();
        assert!(matches!(
            eng_strict.price(
                &bond,
                as_of,
                &flat_rf(as_of, 0.04),
                &DayCounter::Act365Fixed,
                0.0,
                Some(&cc_low),
                0.40,
            ),
            Err(StochasticCreditBondError::CalibrationFailed(_))
        ));
    }

    // 8. At-expiry European bond option (k_exp == 0) direct payoff, cr_dc != curve_dc clock,
    //    and sharp-kink OAS Newton polish retaining minimum residual:
    {
        let as_of = d(2025, 1, 2);
        let mat = d(2028, 1, 2);
        let dc_rf = DayCounter::Act365Fixed;
        let dc_cr = DayCounter::Act360;
        let rf = FlatForwardCurve::with_day_counter(as_of, 0.04, dc_rf.clone());
        let cc_360 = BondCreditCurve::FlatHazardRate {
            reference_date: as_of,
            hazard_rate: 0.025,
            day_counter: dc_cr,
        };
        let straight = make_ssrd_bond(as_of, mat, 100.0, 0.055, vec![]);
        let eng_z = StochasticCreditCallableBondEngine::new(
            model_z.clone(),
            StochasticCreditPdeConfig {
                nx: 35,
                ny: 29,
                steps_per_year: 16,
                ..StochasticCreditPdeConfig::default()
            },
        )
        .unwrap();
        // PDE and analytical zero-corr MUST agree when cr_dc (Act360) != curve_dc (Act365Fixed)!
        let v_pde_dc = eng_z
            .price(&straight, as_of, &rf, &dc_rf, 0.0, Some(&cc_360), 0.40)
            .unwrap();
        let v_an_dc = price_stochastic_credit_bond_analytical_zero_corr(
            &model_z,
            &straight,
            as_of,
            &rf,
            &dc_rf,
            0.0,
            Some(&cc_360),
            0.40,
            StochasticCreditRecoveryMode::RecoveryOfPar,
        )
        .unwrap();
        assert_close(
            v_pde_dc.dirty_npv,
            v_an_dc.dirty_npv,
            1e-2,
            "Act360 credit vs Act365Fixed rate clock PDE vs analytic",
        );

        // At-expiry European bond option (expiry == as_of, k_exp == 0) must equal exact max(V - K, 0)
        // with zero cubic-Lagrange overshoot across the kink!
        let opt_at_exp = EuropeanRiskyBondOptionSpec::new(
            straight.clone(),
            as_of,
            LgmCallPutPriceQuote::Dirty(v_pde_dc.dirty_npv),
            true,
        )
        .unwrap();
        let p_atm_exp = eng_z
            .price_european_option(&opt_at_exp, as_of, &rf, &dc_rf, 0.0, Some(&cc_360), 0.40)
            .unwrap();
        assert_close(
            p_atm_exp,
            0.0,
            1e-12,
            "at-expiry ATM option has zero kink overshoot",
        );

        // Sharp-kink call+put bond OAS solver (smooth_exercise_eps: None) converges cleanly:
        let kink_bond = make_ssrd_bond(
            as_of,
            mat,
            100.0,
            0.055,
            vec![
                StochasticCreditCallPutEvent::bermudan_call(
                    d(2026, 7, 2),
                    LgmCallPutPriceQuote::Clean(100.5),
                ),
                StochasticCreditCallPutEvent::bermudan_put(
                    d(2026, 7, 2),
                    LgmCallPutPriceQuote::Clean(99.5),
                ),
            ],
        );
        let v_kink = eng_z
            .price(&kink_bond, as_of, &rf, &dc_rf, 0.0085, Some(&cc_360), 0.40)
            .unwrap();
        let oas_rep = solve_stochastic_credit_bond_oas(
            &eng_z,
            &kink_bond,
            as_of,
            &rf,
            &dc_rf,
            Some(&cc_360),
            0.40,
            LgmCallPutPriceQuote::Clean(v_kink.clean_npv),
            (-0.05, 0.15),
        )
        .unwrap();
        assert_close(oas_rep.oas, 0.0085, 1e-10, "kinked call+put OAS round-trip");
        assert!(oas_rep.repricing_error < 1e-10);
    }
}

#[test]
fn immediate_cash_k0_exercise_kexp0_option_and_cross_dc_survival() {
    let dc30 = DayCounter::Thirty360(Thirty360Convention::Us);
    let dc365 = DayCounter::Act365Fixed;
    let as_of = d(2025, 3, 30);
    let pay_31 = d(2025, 3, 31);
    let mat_2y = d(2026, 9, 30);
    let model_z =
        SsrdRateCreditModel::new_constant(0.05, 0.01, 0.30, 0.02, 0.12, 0.02, 0.0).unwrap();
    let rf30 = FlatForwardCurve::with_day_counter(as_of, 0.02, dc30.clone());

    let c1 = LgmCallableBondCoupon {
        accrual_start: d(2024, 9, 30),
        accrual_end: pay_31,
        payment_date: pay_31,
        amount: 4.0, // high 8% coupon so continuation >> 100
        notional: 100.0,
    };
    let c2 = LgmCallableBondCoupon {
        accrual_start: pay_31,
        accrual_end: d(2025, 9, 30),
        payment_date: d(2025, 9, 30),
        amount: 4.0,
        notional: 100.0,
    };
    let c3 = LgmCallableBondCoupon {
        accrual_start: d(2025, 9, 30),
        accrual_end: d(2026, 3, 31),
        payment_date: d(2026, 3, 31),
        amount: 4.0,
        notional: 100.0,
    };
    let c4 = LgmCallableBondCoupon {
        accrual_start: d(2026, 3, 31),
        accrual_end: mat_2y,
        payment_date: mat_2y,
        amount: 4.0,
        notional: 100.0,
    };

    // 1. Thirty360 30th -> 31st k = 0 ITM call exercise: immediate_cash MUST be added BEFORE
    //    apply_exercise_at(0) so Clean(100) call caps clean_npv at 100.0 (not 104.0).
    let bond_k0_call = StochasticCreditCallableBondSpec::new(
        vec![c1, c2, c3, c4],
        mat_2y,
        100.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::bermudan_call(
            as_of,
            LgmCallPutPriceQuote::Clean(100.0),
        )],
    )
    .unwrap();
    let eng_z = StochasticCreditCallableBondEngine::new(
        model_z.clone(),
        StochasticCreditPdeConfig {
            nx: 31,
            ny: 25,
            steps_per_year: 16,
            ..StochasticCreditPdeConfig::default()
        },
    )
    .unwrap();
    let v_call = eng_z
        .price(&bond_k0_call, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        v_call.clean_npv,
        100.0,
        1e-10,
        "k=0 Thirty360 ITM Clean(100) call caps clean_npv at 100",
    );
    assert!(
        v_call.straight_bond_dirty_npv > v_call.dirty_npv + 5.0,
        "straight bond should exceed called dirty price by >5: {v_call:?}"
    );

    // Also test the m == 1 (t_red <= 1e-11) case with an ITM Clean(98) call on as_of:
    let bond_m1_call = StochasticCreditCallableBondSpec::new(
        vec![c1],
        pay_31,
        100.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::bermudan_call(
            as_of,
            LgmCallPutPriceQuote::Clean(98.0),
        )],
    )
    .unwrap();
    let v_m1_call = eng_z
        .price(&bond_m1_call, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        v_m1_call.clean_npv,
        98.0,
        1e-12,
        "m=1 Thirty360 ITM Clean(98) call caps clean_npv at 98",
    );

    // 2. k_exp == 0 European option with coupon paid ON expiry_date (2025-03-31) under Thirty360:
    //    delivered bond on 2025-03-31 is ex-coupon (excludes c1), matching ex-coupon strike_d.
    let straight_bond = StochasticCreditCallableBondSpec::new(
        vec![c1, c2, c3, c4],
        mat_2y,
        100.0,
        100.0,
        dc30.clone(),
        vec![],
    )
    .unwrap();
    let v_straight = eng_z
        .price(&straight_bond, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    let ex_coupon_bond_val = v_straight.dirty_npv - c1.amount;
    let opt_exp_on_cpn = EuropeanRiskyBondOptionSpec::new(
        straight_bond.clone(),
        pay_31, // c1.payment_date == option.expiry_date, t_exp == 0.0 => k_exp == 0
        LgmCallPutPriceQuote::Clean(ex_coupon_bond_val),
        true,
    )
    .unwrap();
    let p_pde_ex = eng_z
        .price_european_option(&opt_exp_on_cpn, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    let p_mc_ex = price_stochastic_credit_bond_option_mc(
        &model_z,
        &opt_exp_on_cpn,
        as_of,
        &rf30,
        &dc30,
        0.0,
        None,
        0.40,
        &StochasticCreditMcConfig {
            num_paths: 4096,
            steps_per_year: 16,
            ..StochasticCreditMcConfig::default()
        },
    )
    .unwrap();
    assert_close(
        p_pde_ex,
        0.0,
        1e-10,
        "k_exp==0 ATM call expiring on collapsed coupon date must exclude coupon",
    );
    assert_close(
        p_mc_ex.dirty_npv,
        0.0,
        5e-2,
        "MC k_exp==0 ATM call expiring on collapsed coupon date must exclude coupon",
    );
    // Conversely, expiring ON as_of (2025-03-30 < c1.payment_date) MUST include c1 (cum-coupon):
    let opt_exp_before_cpn = EuropeanRiskyBondOptionSpec::new(
        straight_bond.clone(),
        as_of,
        LgmCallPutPriceQuote::Clean(v_straight.clean_npv - 2.0),
        true,
    )
    .unwrap();
    let p_pde_cum = eng_z
        .price_european_option(&opt_exp_before_cpn, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        p_pde_cum,
        2.0,
        1e-10,
        "k_exp==0 call expiring strictly before collapsed coupon date retains coupon",
    );

    // 3. Cross-day-counter (Thirty360 curve vs Act365Fixed credit curve) survival + recovery
    //    weighting on collapsed cashflows matches analytical zero-corr across FRP, FRT, and RMV.
    let cc_high_365 = BondCreditCurve::FlatHazardRate {
        reference_date: as_of,
        hazard_rate: 1.50, // large hazard so 1-day Act365Fixed survival drop ~0.41% is clearly visible
        day_counter: dc365,
    };
    let bond_m1 =
        StochasticCreditCallableBondSpec::new(vec![c1], pay_31, 100.0, 100.0, dc30.clone(), vec![])
            .unwrap();
    let bond_multi = StochasticCreditCallableBondSpec::new(
        vec![c1, c2],
        d(2025, 9, 30),
        100.0,
        100.0,
        dc30.clone(),
        vec![],
    )
    .unwrap();
    for mode in [
        StochasticCreditRecoveryMode::RecoveryOfPar,
        StochasticCreditRecoveryMode::RecoveryOfTreasury,
        StochasticCreditRecoveryMode::RecoveryOfMarketValue,
    ] {
        let cfg_m = StochasticCreditPdeConfig {
            nx: 35,
            ny: 29,
            steps_per_year: 24,
            recovery_mode: mode,
            ..StochasticCreditPdeConfig::default()
        };
        let eng_m = StochasticCreditCallableBondEngine::new(model_z.clone(), cfg_m).unwrap();

        // 3a. t_red <= 1e-11 (m == 1) cross-DC bond: PDE, MC, and analytical match to 1e-12.
        let v_m1_pde = eng_m
            .price(&bond_m1, as_of, &rf30, &dc30, 0.0, Some(&cc_high_365), 0.40)
            .unwrap();
        let v_m1_an = price_stochastic_credit_bond_analytical_zero_corr(
            &model_z,
            &bond_m1,
            as_of,
            &rf30,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
            mode,
        )
        .unwrap();
        let v_m1_mc = price_stochastic_credit_bond_mc(
            &model_z,
            &bond_m1,
            as_of,
            &rf30,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
            &StochasticCreditMcConfig {
                num_paths: 256,
                recovery_mode: mode,
                ..StochasticCreditMcConfig::default()
            },
        )
        .unwrap();
        assert!(
            v_m1_pde.dirty_npv < 103.85,
            "cross-DC m=1 bond ({mode:?}) must apply Act365Fixed credit survival drop, got {}",
            v_m1_pde.dirty_npv
        );
        assert_close(
            v_m1_pde.dirty_npv,
            v_m1_an.dirty_npv,
            1e-12,
            "cross-DC m=1 PDE vs analytical",
        );
        assert_close(
            v_m1_mc.dirty_npv,
            v_m1_an.dirty_npv,
            1e-12,
            "cross-DC m=1 MC vs analytical",
        );

        // 3b. t_red > 1e-11 (m > 1) with collapsed tomorrow coupon: PDE matches analytical.
        let v_mul_pde = eng_m
            .price(
                &bond_multi,
                as_of,
                &rf30,
                &dc30,
                0.0,
                Some(&cc_high_365),
                0.40,
            )
            .unwrap();
        let v_mul_an = price_stochastic_credit_bond_analytical_zero_corr(
            &model_z,
            &bond_multi,
            as_of,
            &rf30,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
            mode,
        )
        .unwrap();
        assert_close(
            v_mul_pde.dirty_npv,
            v_mul_an.dirty_npv,
            2e-2,
            "cross-DC multi-step collapsed coupon PDE vs analytical",
        );
    }

    // 4. m==1 MakeWholeCall includes remaining RF cashflows (redemption + rf_after),
    //    collapsed future exercise dates (ex_d = pay_31 > as_of = 2025-03-30) shift by paid_before,
    //    and disjoint collapsed call/put dates solve cleanly in both m==1 and m>1.
    let bond_m1_mw = StochasticCreditCallableBondSpec::new(
        vec![c1],
        pay_31,
        105.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::MakeWholeCall {
            start_date: as_of,
            end_date: as_of,
            make_whole_spread: 0.0,
            par_floor: LgmCallPutPriceQuote::Clean(100.0),
        }],
    )
    .unwrap();
    let v_mw = eng_z
        .price(&bond_m1_mw, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        v_mw.dirty_npv,
        109.0,
        1e-12,
        "m=1 MakeWholeCall preserves redemption + remaining coupon cashflows",
    );

    // Collapsed future exercise date ex_d = pay_31 (Dirty(100) call on pay_31 -> 4.0 paid + min(V_ex, 100)):
    let bond_m1_dirty_ex = StochasticCreditCallableBondSpec::new(
        vec![c1],
        pay_31,
        105.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::Call {
            start_date: pay_31,
            end_date: pay_31,
            strike: LgmCallPutPriceQuote::Dirty(100.0),
        }],
    )
    .unwrap();
    let v_dex = eng_z
        .price(&bond_m1_dirty_ex, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        v_dex.dirty_npv,
        104.0,
        1e-12,
        "collapsed future Dirty(100) call shifts by paid_before coupon (4.0 + 100.0)",
    );

    // Disjoint collapsed dates in m==1: Call(Clean(100)) on as_of (104) + Put(Dirty(105)) on pay_31 (109).
    let bond_disjoint_m1 = StochasticCreditCallableBondSpec::new(
        vec![c1],
        pay_31,
        100.0,
        100.0,
        dc30.clone(),
        vec![
            StochasticCreditCallPutEvent::Call {
                start_date: as_of,
                end_date: as_of,
                strike: LgmCallPutPriceQuote::Clean(100.0),
            },
            StochasticCreditCallPutEvent::Put {
                start_date: pay_31,
                end_date: pay_31,
                strike: LgmCallPutPriceQuote::Dirty(105.0),
            },
        ],
    )
    .unwrap();
    let v_disj_m1 = eng_z
        .price(&bond_disjoint_m1, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        v_disj_m1.dirty_npv,
        104.0,
        1e-12,
        "m=1 disjoint collapsed call on as_of caps put on pay_31 cleanly",
    );

    // Same disjoint collapsed dates in m>1 (2Y bond): Call(Clean(100)) on as_of (104) + Put(Dirty(105)) on pay_31 (109),
    // plus a standalone collapsed future Dirty(100) call on pay_31 (4.0 paid + 100.0 call = 104.0).
    let bond_disjoint_mgt1 = StochasticCreditCallableBondSpec::new(
        vec![c1, c2, c3, c4],
        mat_2y,
        100.0,
        100.0,
        dc30.clone(),
        vec![
            StochasticCreditCallPutEvent::Call {
                start_date: as_of,
                end_date: as_of,
                strike: LgmCallPutPriceQuote::Clean(100.0),
            },
            StochasticCreditCallPutEvent::Put {
                start_date: pay_31,
                end_date: pay_31,
                strike: LgmCallPutPriceQuote::Dirty(105.0),
            },
        ],
    )
    .unwrap();
    let v_disj_mgt1 = eng_z
        .price(&bond_disjoint_mgt1, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        v_disj_mgt1.dirty_npv,
        104.0,
        1e-10,
        "m>1 disjoint collapsed call on as_of caps put on pay_31 cleanly",
    );

    let bond_mgt1_dirty_ex = StochasticCreditCallableBondSpec::new(
        vec![c1, c2, c3, c4],
        mat_2y,
        100.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::Call {
            start_date: pay_31,
            end_date: pay_31,
            strike: LgmCallPutPriceQuote::Dirty(100.0),
        }],
    )
    .unwrap();
    let v_mgt1_dex = eng_z
        .price(&bond_mgt1_dirty_ex, as_of, &rf30, &dc30, 0.0, None, 0.40)
        .unwrap();
    assert_close(
        v_mgt1_dex.dirty_npv,
        104.0,
        1e-10,
        "m>1 collapsed future Dirty(100) call on pay_31 shifts by paid_before coupon (4.0 + 100.0)",
    );

    // 5. Under r=0, sigma_r=0, zero-coupon notional==redemption==100,
    //    RecoveryOfTreasury MUST match RecoveryOfPar on collapsed future exercise ex_d = pay_31 > as_of
    //    for both m==1 and m>1 (default on (as_of, ex_d] recovers R * P_rf_rem, not R * K_dirty).
    let rf_zero = FlatForwardCurve::with_day_counter(as_of, 0.0, dc30.clone());
    let model_zero_r =
        SsrdRateCreditModel::new_constant(0.05, 0.0, 0.30, 0.02, 0.0, 0.02, 0.0).unwrap();
    let zcb_m1_call = StochasticCreditCallableBondSpec::new(
        vec![],
        pay_31,
        100.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::Call {
            start_date: pay_31,
            end_date: pay_31,
            strike: LgmCallPutPriceQuote::Clean(50.0),
        }],
    )
    .unwrap();
    let zcb_mgt1_call = StochasticCreditCallableBondSpec::new(
        vec![],
        d(2025, 9, 30),
        100.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::Call {
            start_date: pay_31,
            end_date: pay_31,
            strike: LgmCallPutPriceQuote::Clean(50.0),
        }],
    )
    .unwrap();
    let zcb_mgt1_otm = StochasticCreditCallableBondSpec::new(
        vec![],
        d(2025, 9, 30),
        100.0,
        100.0,
        dc30.clone(),
        vec![StochasticCreditCallPutEvent::Call {
            start_date: pay_31,
            end_date: pay_31,
            strike: LgmCallPutPriceQuote::Clean(99.0),
        }],
    )
    .unwrap();
    let eng_frp = StochasticCreditCallableBondEngine::new(
        model_zero_r.clone(),
        StochasticCreditPdeConfig {
            nx: 21,
            ny: 19,
            steps_per_year: 16,
            recovery_mode: StochasticCreditRecoveryMode::RecoveryOfPar,
            ..StochasticCreditPdeConfig::default()
        },
    )
    .unwrap();
    let eng_frt = StochasticCreditCallableBondEngine::new(
        model_zero_r,
        StochasticCreditPdeConfig {
            nx: 21,
            ny: 19,
            steps_per_year: 16,
            recovery_mode: StochasticCreditRecoveryMode::RecoveryOfTreasury,
            ..StochasticCreditPdeConfig::default()
        },
    )
    .unwrap();
    let v_m1_frp = eng_frp
        .price(
            &zcb_m1_call,
            as_of,
            &rf_zero,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
        )
        .unwrap();
    let v_m1_frt = eng_frt
        .price(
            &zcb_m1_call,
            as_of,
            &rf_zero,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
        )
        .unwrap();
    let q_1d = (-1.50_f64 / 365.0).exp();
    let expected_zcb_call = 0.40 * 100.0 * (1.0 - q_1d) + 50.0 * q_1d;
    assert_close(
        v_m1_frp.dirty_npv,
        expected_zcb_call,
        1e-12,
        "m=1 ZCB FRP collapsed future call exact",
    );
    assert_close(
        v_m1_frt.dirty_npv,
        v_m1_frp.dirty_npv,
        1e-12,
        "m=1 ZCB FRT == FRP collapsed future call exact",
    );
    let v_mgt1_frp = eng_frp
        .price(
            &zcb_mgt1_call,
            as_of,
            &rf_zero,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
        )
        .unwrap();
    let v_mgt1_frt = eng_frt
        .price(
            &zcb_mgt1_call,
            as_of,
            &rf_zero,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
        )
        .unwrap();
    assert_close(
        v_mgt1_frp.dirty_npv,
        expected_zcb_call,
        1e-12,
        "m>1 ZCB FRP collapsed future call exact",
    );
    assert_close(
        v_mgt1_frt.dirty_npv,
        v_mgt1_frp.dirty_npv,
        1e-12,
        "m>1 ZCB FRT == FRP collapsed future call exact",
    );
    // OTM Clean(99) call on pay_31 under high hazard must NOT spuriously exercise under FRT:
    let v_otm_frt = eng_frt
        .price(
            &zcb_mgt1_otm,
            as_of,
            &rf_zero,
            &dc30,
            0.0,
            Some(&cc_high_365),
            0.40,
        )
        .unwrap();
    assert_close(
        v_otm_frt.call_option_value,
        0.0,
        1e-10,
        "m>1 FRT OTM collapsed future call must not spuriously exercise",
    );
}

fn one_cash(date: Date, amount: f64) -> StochasticCreditCallableBondSpec<f64> {
    StochasticCreditCallableBondSpec::new(
        vec![],
        date,
        amount,
        amount,
        DayCounter::Act365Fixed,
        vec![],
    )
    .unwrap()
}

fn deterministic_engine(
    mode: StochasticCreditRecoveryMode,
) -> StochasticCreditCallableBondEngine<f64> {
    StochasticCreditCallableBondEngine::new(
        SsrdRateCreditModel::new_constant(0.05, 0., 0.3, 0., 0., 0., 0.).unwrap(),
        StochasticCreditPdeConfig {
            nx: 21,
            ny: 19,
            steps_per_year: 8,
            recovery_mode: mode,
            ..StochasticCreditPdeConfig::default()
        },
    )
    .unwrap()
}

#[test]
fn ssrd_discount_and_recovery_follow_their_own_dated_curves() {
    let origin = d(2025, 1, 1);
    let include_last = DayCounter::Act360IncludeLast;
    let european = DayCounter::Thirty360(Thirty360Convention::European);
    for (dc, start, end, rate, expected) in [
        (
            include_last,
            d(2025, 1, 2),
            d(2025, 1, 3),
            0.10,
            100. * (-0.1_f64 / 360.).exp(),
        ),
        (
            DayCounter::Act365Fixed,
            d(2025, 1, 30),
            d(2025, 1, 31),
            0.,
            100.,
        ),
    ] {
        let bond = one_cash(end, 100.);
        let rf = FlatForwardCurve::with_day_counter(origin, rate, dc.clone());
        let credit = BondCreditCurve::FlatHazardRate {
            reference_date: start,
            hazard_rate: 1.,
            day_counter: european.clone(),
        };
        // The second interval has no default risk, despite a positive discount time.
        let cc = if rate == 0. { Some(&credit) } else { None };
        for mode in [
            StochasticCreditRecoveryMode::RecoveryOfTreasury,
            StochasticCreditRecoveryMode::RecoveryOfPar,
        ] {
            let engine = deterministic_engine(mode);
            let analytical = price_stochastic_credit_bond_analytical_zero_corr(
                &engine.model,
                &bond,
                start,
                &rf,
                &dc,
                0.,
                cc,
                1.,
                mode,
            )
            .unwrap();
            let pde = engine.price(&bond, start, &rf, &dc, 0., cc, 1.).unwrap();
            let mc = price_stochastic_credit_bond_mc(
                &engine.model,
                &bond,
                start,
                &rf,
                &dc,
                0.,
                cc,
                1.,
                &StochasticCreditMcConfig {
                    num_paths: 17,
                    recovery_mode: mode,
                    ..Default::default()
                },
            )
            .unwrap();
            for price in [analytical.dirty_npv, pde.dirty_npv, mc.dirty_npv] {
                assert_close(price, expected, 1e-10, "independent market clocks");
            }
        }
    }
}

#[test]
fn ssrd_same_model_time_preserves_the_coupon_exercise_order() {
    let start = d(2025, 1, 29);
    let end = d(2025, 1, 31);
    let dc = DayCounter::Thirty360(Thirty360Convention::European);
    let rf = FlatForwardCurve::with_day_counter(start, 0., dc.clone());
    let engine = deterministic_engine(StochasticCreditRecoveryMode::RecoveryOfPar);
    let mut bond = one_cash(end, 100.);
    bond.coupons.push(LgmCallableBondCoupon {
        accrual_start: d(2024, 1, 31),
        accrual_end: end,
        payment_date: end,
        amount: 5.,
        notional: 100.,
    });
    for (call_date, expected) in [(d(2025, 1, 30), 70.), (end, 75.)] {
        bond.events = vec![StochasticCreditCallPutEvent::bermudan_call(
            call_date,
            LgmCallPutPriceQuote::Dirty(70.),
        )];
        let value = engine.price(&bond, start, &rf, &dc, 0., None, 0.).unwrap();
        assert_close(
            value.dirty_npv,
            expected,
            1e-10,
            "call in chronological order",
        );
        assert_close(
            value.straight_bond_dirty_npv,
            105.,
            1e-10,
            "coupon payable at redemption",
        );
    }
}

#[test]
fn ssrd_expiry_without_rate_time_still_knocks_out_before_payment_of_strike() {
    let start = d(2025, 1, 30);
    let expiry = d(2025, 1, 31);
    let end = d(2025, 2, 28);
    let dc = DayCounter::Thirty360(Thirty360Convention::European);
    let rf = FlatForwardCurve::with_day_counter(start, 0., dc.clone());
    let credit = piecewise_credit(start, vec![1. / 365., 1.], vec![2., 0.]);
    let engine = deterministic_engine(StochasticCreditRecoveryMode::RecoveryOfPar);
    let config = StochasticCreditMcConfig {
        num_paths: 17,
        ..Default::default()
    };
    let expected = 20. * (-2.0_f64 / 365.).exp();
    for (call, strike) in [(true, 80.), (false, 120.)] {
        let option = EuropeanRiskyBondOptionSpec::new(
            one_cash(end, 100.),
            expiry,
            LgmCallPutPriceQuote::Dirty(strike),
            call,
        )
        .unwrap();
        let pde = engine
            .price_european_option(&option, start, &rf, &dc, 0., Some(&credit), 0.)
            .unwrap();
        let mc = price_stochastic_credit_bond_option_mc(
            &engine.model,
            &option,
            start,
            &rf,
            &dc,
            0.,
            Some(&credit),
            0.,
            &config,
        )
        .unwrap();
        assert_close(pde, expected, 1e-10, "PDE knockout");
        assert_close(mc.dirty_npv, expected, 1e-10, "MC knockout");
        assert_eq!(mc.num_paths, 17);
    }
    let model = SsrdRateCreditModel::new_constant(0.05, 0.01, 0.3, 0.02, 0.1, 0.02, 0.2).unwrap();
    let mut bond = one_cash(end, 100.);
    let price = |b: &StochasticCreditCallableBondSpec<f64>| {
        price_stochastic_credit_bond_mc(&model, b, start, &rf, &dc, 0., None, 0., &config).unwrap()
    };
    let base = price(&bond);
    bond.coupons.push(LgmCallableBondCoupon {
        accrual_start: start,
        accrual_end: expiry,
        payment_date: expiry,
        amount: 0.,
        notional: 100.,
    });
    assert_eq!(price(&bond), base, "a zero-time node consumes no RNG draws");
}

#[test]
fn ssrd_single_redemption_oas_is_independent_of_face_units() {
    let start = d(2025, 1, 1);
    let end = d(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(start, 0.);
    let engine = deterministic_engine(StochasticCreditRecoveryMode::RecoveryOfPar);
    for face in [100., 1e-20] {
        let bond = one_cash(end, face);
        let target = face * (-0.0125_f64).exp();
        let p = solve_stochastic_credit_bond_oas(
            &engine,
            &bond,
            start,
            &rf,
            &dc,
            None,
            0.,
            LgmCallPutPriceQuote::Dirty(target),
            (-0.2, 0.2),
        )
        .unwrap();
        assert_close(p.oas, 0.0125, 1e-12, "single redemption spread");
        assert_close(p.oad, 1., 1e-7, "single redemption duration");
        assert_close(p.oac, 1., 1e-5, "single redemption convexity");
    }
}

#[test]
fn ssrd_zero_rate_recovery_of_par_preserves_default_mass_at_high_hazard() {
    let start = d(2025, 1, 1);
    let bond = one_cash(d(2026, 1, 1), 100.);
    let dc = DayCounter::Act365Fixed;
    let rf = flat_rf(start, 0.);
    let mode = StochasticCreditRecoveryMode::RecoveryOfPar;
    let engine = deterministic_engine(mode);
    for hazard in [50., 100., 500.] {
        let cc = flat_credit(start, hazard);
        let price = price_stochastic_credit_bond_analytical_zero_corr(
            &engine.model,
            &bond,
            start,
            &rf,
            &dc,
            0.,
            Some(&cc),
            0.4,
            mode,
        )
        .unwrap()
        .dirty_npv;
        assert_close(price, 40. + 60. * (-hazard).exp(), 2e-11, "zero-rate FRP");
    }
}

#[test]
fn ssrd_exercise_preserves_scaled_strikes_and_rejects_crossed_terms() {
    let as_of = d(2025, 1, 2);
    let maturity = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let curve = flat_rf(as_of, 0.);
    let mut engine = deterministic_engine(StochasticCreditRecoveryMode::RecoveryOfPar);
    let mut bond = make_ssrd_bond(as_of, maturity, 1e-20, 0., vec![]);
    bond.coupons[0].amount = -1.;
    assert!(bond.accrued_interest_at(d(2025, 3, 5)).is_err());
    bond.coupons[0].amount = 0.;
    bond.events = vec![
        StochasticCreditCallPutEvent::bermudan_call(maturity, LgmCallPutPriceQuote::Clean(0.8e-20)),
        StochasticCreditCallPutEvent::bermudan_put(maturity, LgmCallPutPriceQuote::Clean(0.9e-20)),
    ];
    assert!(
        engine
            .price(&bond, as_of, &curve, &dc, 0., None, 0.)
            .is_err()
    );
    for face in [1e-200, 1., 1e200] {
        let bond = make_ssrd_bond(
            as_of,
            maturity,
            face,
            0.,
            vec![StochasticCreditCallPutEvent::bermudan_call(
                maturity,
                LgmCallPutPriceQuote::Clean(0.8 * face),
            )],
        );
        engine.config.smooth_exercise_eps = Some(0.1 * face);
        let price = engine
            .price(&bond, as_of, &curve, &dc, 0., None, 0.)
            .unwrap();
        assert_close(
            price.dirty_npv / face,
            0.5 * (1.8 - 0.2_f64.hypot(0.1)),
            1e-12,
            "smoothed redemption",
        );
    }
}

#[test]
fn market_value_recovery_retains_small_representable_credit_losses() {
    let a = d(2025, 1, 1);
    let h = 2.0_f64.powi(-50);
    let face = 2.0_f64.powi(54);
    let mode = StochasticCreditRecoveryMode::RecoveryOfMarketValue;
    let pv = price_stochastic_credit_bond_analytical_zero_corr(
        &deterministic_engine(mode).model,
        &one_cash(a.add_days(365), face),
        a,
        &flat_rf(a, 0.),
        &DayCounter::Act365Fixed,
        0.,
        Some(&flat_credit(a, h)),
        0.5,
        mode,
    )
    .unwrap();
    assert_eq!(face - pv.dirty_npv, face - face * (-0.5 * h).exp());
}

fn close(observed: f64, expected: f64, tol: f64) {
    assert!(
        (observed - expected).abs() <= tol,
        "{observed:.16e} != {expected:.16e}"
    );
}

struct Issue<T: Real> {
    as_of: Date,
    exercise: Date,
    engine: StochasticCreditCallableBondEngine<T>,
    bond: StochasticCreditCallableBondSpec<T>,
    rf: FlatForwardCurve<T>,
    hazard: BondCreditCurve<T>,
}

impl<T: Real> Issue<T> {
    fn new(rate: T, h: f64, rho: f64, face: f64, strike: f64, call: bool) -> Self {
        let as_of = Date::from_ymd(2024, 1, 1).unwrap();
        let maturity = Date::from_ymd(2027, 1, 1).unwrap();
        let exercise = Date::from_ymd(2025, 7, 1).unwrap();
        let c = T::from_f64;
        let model = SsrdRateCreditModel::new_constant(
            c(0.05),
            c(0.012),
            c(0.35),
            c(h),
            c(0.12),
            c(h),
            c(rho),
        )
        .unwrap();
        let engine = StochasticCreditCallableBondEngine::new(
            model,
            StochasticCreditPdeConfig {
                nx: 19,
                ny: 15,
                steps_per_year: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let right = if call {
            StochasticCreditCallPutEvent::bermudan_call
        } else {
            StochasticCreditCallPutEvent::bermudan_put
        };
        let bond = StochasticCreditCallableBondSpec::from_fixed_schedule(
            as_of,
            maturity,
            c(face),
            c(0.058),
            Frequency::Semiannual,
            Arc::new(BitsetCalendar::null_calendar()),
            BusinessDayConvention::Unadjusted,
            DayCounter::Act365Fixed,
            vec![right(
                exercise,
                LgmCallPutPriceQuote::Clean(c(face * strike / 100.0)),
            )],
        )
        .unwrap();
        let rf = FlatForwardCurve::new(as_of, rate);
        let hazard = BondCreditCurve::FlatHazardRate {
            reference_date: as_of,
            hazard_rate: c(h),
            day_counter: DayCounter::Act365Fixed,
        };
        Self {
            as_of,
            exercise,
            engine,
            bond,
            rf,
            hazard,
        }
    }

    fn price(&self, spread: T) -> StochasticCreditBondValuation<T> {
        self.engine
            .price(
                &self.bond,
                self.as_of,
                &self.rf,
                &DayCounter::Act365Fixed,
                spread,
                Some(&self.hazard),
                T::from_f64(0.4),
            )
            .unwrap()
    }

    fn standalone(&self, spread: T) -> T {
        let mut bond = self.bond.clone();
        let (strike, call) = match bond.events.pop().unwrap() {
            StochasticCreditCallPutEvent::Call { strike, .. } => (strike, true),
            StochasticCreditCallPutEvent::Put { strike, .. } => (strike, false),
            _ => unreachable!(),
        };
        let option = EuropeanRiskyBondOptionSpec::new(bond, self.exercise, strike, call).unwrap();
        self.engine
            .price_european_option(
                &option,
                self.as_of,
                &self.rf,
                &DayCounter::Act365Fixed,
                spread,
                Some(&self.hazard),
                T::from_f64(0.4),
            )
            .unwrap()
    }

    fn oas(&self, target: T, bracket: (f64, f64)) -> StochasticCreditBondOasReport<T> {
        solve_stochastic_credit_bond_oas(
            &self.engine,
            &self.bond,
            self.as_of,
            &self.rf,
            &DayCounter::Act365Fixed,
            Some(&self.hazard),
            T::from_f64(0.4),
            LgmCallPutPriceQuote::Dirty(target),
            bracket,
        )
        .unwrap()
    }
}

#[test]
fn inactive_right_leaves_the_straight_bond_and_its_risk_unchanged() {
    let r = Dual2::<1>::variable(0.042, 0);
    let mut issue = Issue::new(r, 0.018, -0.25, 100., 200., true);
    let spread = Dual2::from_value(0.004);
    let callable = issue.price(spread);
    issue.bond.events.clear();
    let plain = issue.price(spread).dirty_npv.into_parts();
    assert_eq!(
        callable.call_option_value.into_parts(),
        Dual2::<1>::zero().into_parts()
    );
    assert_eq!(callable.straight_bond_dirty_npv.into_parts(), plain);
    assert_eq!(callable.dirty_npv.into_parts(), plain);
}

#[test]
fn one_coupon_date_right_matches_the_standalone_option_in_payment_units() {
    for (r, h, rho, k, call) in [
        (0.01, 0.168, -0.25, 100.5, true),
        (0.042, 0.018, -0.75, 105., true),
        (0.04, 0.12, -0.25, 75., false),
        (0.01, 0.168, -0.25, 1., true),
        (0.01, 0.168, -0.25, 200., false),
    ] {
        let issue = Issue::new(r, h, rho, 100., k, call);
        let v = issue.price(0.004);
        let isolated = issue.standalone(0.004);
        let premium = if call {
            v.call_option_value
        } else {
            v.put_option_value
        };
        assert!(premium >= -1e-8 && isolated >= -1e-8, "{v:?} {isolated}");
        close(premium, isolated, 1e-10);
        assert!(v.max_survival_calibration_error < 1e-12);
        if k == 100.5 {
            // Out-of-sample exercise on independent OU/Milstein paths, 1.57M paths.
            close(premium, 0.00049, 0.00013);
        }
    }
}

#[test]
fn stressed_call_reprices_its_oas_and_scales_with_the_cashflows() {
    let mut normal = None;
    for face in [100., 1e-5, 1e7] {
        let issue = Issue::new(0.01, 0.168, -0.25, face, 100.5, true);
        let v = issue.price(0.004);
        let per_100 = v.call_option_value * 100. / face;
        assert!(per_100 > 0.);
        close(per_100, *normal.get_or_insert(per_100), 1e-10);
        if face == 100. {
            let quote = issue.oas(v.dirty_npv, (-0.02, 0.12));
            close(quote.oas, 0.004, 1e-11);
            close(quote.call_option_value, v.call_option_value, 1e-10);
            close(quote.dirty_npv, v.dirty_npv, 1e-10);
            // The same spread must also be admissible at the bracket endpoint.
            let endpoint = issue.oas(v.dirty_npv, (-0.02, 0.004));
            close(endpoint.oas, 0.004, 1e-12);
            close(endpoint.call_option_value, v.call_option_value, 1e-10);
            let shifted = |r| {
                Issue::new(r, 0.168, -0.25, face, 100.5, true)
                    .price(quote.oas)
                    .dirty_npv
            };
            close(
                quote.oad,
                (shifted(0.0099) - shifted(0.0101)) / (0.0002 * v.dirty_npv),
                1e-8,
            );
        }
    }
}

#[test]
fn stressed_call_derivatives_follow_the_final_mesh() {
    let r = 0.01;
    let h = 2e-6;
    let price = |x| Issue::new(x, 0.168, -0.25, 100., 100.5, true).standalone(0.004);
    let (dn, mid, up) = (price(r - h), price(r), price(r + h));
    let issue = Issue::new(Dual2::<1>::variable(r, 0), 0.168, -0.25, 100., 100.5, true);
    let result = issue.standalone(Dual2::from_value(0.004));
    assert!(result.val > 0.);
    close(result.val, mid, 1e-12);
    close(result.d1[0], (up - dn) / (2. * h), 1e-7);
    close(result.d2[0][0], (up + dn - 2. * mid) / (h * h), 1e-4);
}

#[test]
fn isolated_rights_preserve_strike_order_and_discounted_put_call_parity() {
    // At a coupon date the strike leg is killed on default before exercise.
    let spread = 0.004;
    for (rate, hazard, rho, strikes) in [
        (0.01, 0.168, -0.25, [65., 85., 92., 95., 100.5, 120.]),
        (
            0.042,
            0.018,
            -0.75,
            [90., 100., 103.275, 103.28, 105., 115.],
        ),
    ] {
        let issue = |strike, call| Issue::new(rate, hazard, rho, 100., strike, call);
        let reference = issue(0., true).standalone(spread);
        let df = (-(rate + hazard + spread) * (547. / 365.)).exp();
        let mut previous = reference;
        for strike in strikes {
            let call = issue(strike, true).standalone(spread);
            let put = issue(strike, false).standalone(spread);
            assert!(
                call <= previous + 1e-12 && call >= -1e-12,
                "K={strike}, {call} > {previous}"
            );
            close(call - put, reference - strike * df, 1e-10);
            previous = call;
        }
    }
}

#[test]
fn single_right_oas_inverts_price_slope_and_curvature() {
    type D = Dual2<1>;
    let issue = Issue::new(D::from_value(0.01), 0.168, -0.25, 100., 92., true);
    let price = issue.price(D::variable(0.004, 0)).dirty_npv;
    let spread = issue.oas(D::variable(price.val, 0), (-0.02, 0.12)).oas;
    close(spread.val, 0.004, 1e-11);
    close(spread.d1[0] * price.d1[0], 1., 1e-11);
    close(
        spread.d2[0][0] * price.d1[0] + spread.d1[0].powi(2) * price.d2[0][0],
        0.,
        1e-11,
    );
}
