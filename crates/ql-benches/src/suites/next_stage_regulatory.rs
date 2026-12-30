//! Suites 203--210: capital buffers, DCC-GARCH, climate, credit and IRRBB.
//! Each suite hoists all specification allocations outside the timed closures
//! and compares 6-parameter central finite differences against single-pass
//! `Dual<6>` AD with componentwise parity checks across all outputs and lanes.

use crate::harness::{ComparisonRow, batched_config, run_dual_fd_comparison};
use ql_ad::{Dual, Real};

pub fn benchmark_basel_capital_buffers(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_xva::CapitalBufferSpec<T> {
        let c = T::from_f64;
        ql_xva::CapitalBufferSpec {
            cet1_capital: c(8.2),
            tier1_capital: c(9.5),
            total_capital: c(11.8),
            risk_weighted_assets: c(100.0),
            leverage_exposure: c(250.0),
            countercyclical_buffer: c(0.0),
            gsib_buffer: c(0.02),
            dsib_buffer: c(0.01),
            pillar2_buffer: c(0.0),
            distributable_earnings: c(4.0),
            capital_conservation_buffer: c(0.025),
        }
    }
    fn eval<T: Real>(spec: &mut ql_xva::CapitalBufferSpec<T>, x: [T; 6]) -> [T; 14] {
        spec.cet1_capital = x[0];
        spec.tier1_capital = x[1];
        spec.total_capital = x[2];
        spec.risk_weighted_assets = x[3];
        spec.leverage_exposure = x[4];
        spec.gsib_buffer = x[5];
        let r = ql_xva::try_evaluate_capital_buffers(spec).unwrap();
        [
            r.cet1_ratio,
            r.tier1_ratio,
            r.total_capital_ratio,
            r.leverage_ratio,
            r.bank_specific_buffer,
            r.cet1_buffer_requirement,
            r.leverage_buffer_requirement,
            r.cet1_shortfall,
            r.tier1_shortfall,
            r.total_capital_shortfall,
            r.leverage_shortfall,
            r.conservation_ratio,
            r.maximum_distribution_ratio,
            r.maximum_distribution,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [8.2, 9.5, 11.8, 100.0, 250.0, 0.02];
    let h = [1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 1e-6];
    run_dual_fd_comparison(
        "203_basel_capital_buffers",
        "Basel RBC30/LEV40 buffers 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_dcc_garch_forecast(scale: usize) -> ComparisonRow {
    const RETURNS: [[f64; 2]; 12] = [
        [0.010, 0.008],
        [-0.020, -0.012],
        [0.015, 0.020],
        [-0.005, 0.001],
        [0.011, 0.009],
        [-0.009, -0.006],
        [0.004, 0.007],
        [0.012, 0.010],
        [-0.014, -0.009],
        [0.008, 0.011],
        [-0.003, -0.005],
        [0.009, 0.006],
    ];
    fn make_spec<T: Real>() -> ql_dml::DccGarchSpec<T> {
        let c = T::from_f64;
        ql_dml::DccGarchSpec {
            returns: RETURNS.iter().map(|r| vec![c(r[0]), c(r[1])]).collect(),
            omega: vec![c(0.0001), c(0.0002)],
            alpha: vec![c(0.08), c(0.12)],
            beta: vec![c(0.88), c(0.82)],
            dcc_alpha: c(0.04),
            dcc_beta: c(0.92),
            portfolio_weights: vec![c(0.6), c(0.4)],
        }
    }
    fn eval<T: Real>(spec: &mut ql_dml::DccGarchSpec<T>, x: [T; 6]) -> [T; 5] {
        spec.omega[0] = x[0];
        spec.alpha[0] = x[1];
        spec.beta[0] = x[2];
        spec.dcc_alpha = x[3];
        spec.dcc_beta = x[4];
        spec.portfolio_weights[0] = x[5];
        let r = ql_dml::try_evaluate_dcc_garch(spec).unwrap();
        [
            r.forecast_variances[0],
            r.forecast_variances[1],
            r.correlations[1],
            r.portfolio_variance,
            r.portfolio_volatility,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [0.0001, 0.08, 0.88, 0.04, 0.92, 0.6];
    let h = [2e-8, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7];
    run_dual_fd_comparison(
        "204_dcc_garch_forecast",
        "Engle DCC-GARCH forecast 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-6,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_rma60_climate_stress(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_portfolio::ClimateStressSpec<T> {
        let c = T::from_f64;
        ql_portfolio::ClimateStressSpec {
            exposures: vec![
                ql_portfolio::ClimateExposure {
                    notional: c(100.0),
                    physical_loss_sensitivity: c(0.10),
                    transition_loss_sensitivity: c(0.20),
                    physical_liquidity_sensitivity: c(0.05),
                    transition_liquidity_sensitivity: c(0.10),
                },
                ql_portfolio::ClimateExposure {
                    notional: c(60.0),
                    physical_loss_sensitivity: c(0.15),
                    transition_loss_sensitivity: c(0.12),
                    physical_liquidity_sensitivity: c(0.08),
                    transition_liquidity_sensitivity: c(0.06),
                },
            ],
            scenarios: vec![
                ql_portfolio::ClimateScenario {
                    name: "orderly".into(),
                    horizon_years: c(2.0),
                    physical_shock: c(0.10),
                    transition_shock: c(0.20),
                    liquidity_shock: c(0.25),
                },
                ql_portfolio::ClimateScenario {
                    name: "disorderly".into(),
                    horizon_years: c(3.0),
                    physical_shock: c(0.18),
                    transition_shock: c(0.32),
                    liquidity_shock: c(0.35),
                },
            ],
            initial_capital: c(30.0),
            risk_weighted_assets: c(120.0),
            initial_liquidity_buffer: c(95.0),
            baseline_liquidity_outflows: c(40.0),
        }
    }
    fn eval<T: Real>(spec: &mut ql_portfolio::ClimateStressSpec<T>, x: [T; 6]) -> [T; 6] {
        spec.exposures[0].notional = x[0];
        spec.exposures[1].notional = x[1];
        spec.scenarios[0].physical_shock = x[2];
        spec.scenarios[0].transition_shock = x[3];
        spec.scenarios[1].transition_shock = x[4];
        spec.initial_capital = x[5];
        let r = ql_portfolio::try_evaluate_climate_stress(spec).unwrap();
        [
            r.scenarios[0].total_loss,
            r.scenarios[0].stressed_capital_ratio,
            r.scenarios[0].stressed_liquidity_ratio,
            r.scenarios[1].total_loss,
            r.worst_capital_ratio,
            r.worst_liquidity_ratio,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [100.0, 60.0, 0.10, 0.20, 0.32, 30.0];
    let h = [1e-4, 1e-4, 1e-6, 1e-6, 1e-6, 1e-4];
    run_dual_fd_comparison(
        "205_rma60_climate_stress",
        "Basel RMA60 climate stress 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_sco60_cryptoasset_exposures(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_xva::CryptoassetSpec<T> {
        let c = T::from_f64;
        ql_xva::CryptoassetSpec {
            tier1_capital: c(100.0),
            exposures: vec![
                ql_xva::CryptoassetExposure {
                    group: ql_xva::CryptoassetGroup::Group1a,
                    long_exposure: c(12.0),
                    short_exposure: T::zero(),
                    adjusted_notional: T::zero(),
                    replacement_cost: T::zero(),
                    maturity_factor: T::one(),
                    hqla_eligible: true,
                },
                ql_xva::CryptoassetExposure {
                    group: ql_xva::CryptoassetGroup::Group2a,
                    long_exposure: c(1.5),
                    short_exposure: T::zero(),
                    adjusted_notional: c(10.0),
                    replacement_cost: c(0.5),
                    maturity_factor: c(0.5),
                    hqla_eligible: false,
                },
                ql_xva::CryptoassetExposure {
                    group: ql_xva::CryptoassetGroup::Group2b,
                    long_exposure: c(1.6),
                    short_exposure: c(0.8),
                    adjusted_notional: T::zero(),
                    replacement_cost: T::zero(),
                    maturity_factor: T::one(),
                    hqla_eligible: false,
                },
            ],
            ..ql_xva::CryptoassetSpec::default()
        }
    }
    fn eval<T: Real>(spec: &mut ql_xva::CryptoassetSpec<T>, x: [T; 6]) -> [T; 7] {
        spec.tier1_capital = x[0];
        spec.exposures[0].long_exposure = x[1];
        spec.exposures[1].long_exposure = x[2];
        spec.exposures[1].adjusted_notional = x[3];
        spec.exposures[1].replacement_cost = x[4];
        spec.exposures[2].long_exposure = x[5];
        let r = ql_xva::try_evaluate_cryptoasset_exposures(spec).unwrap();
        [
            r.group2a_pfe_add_on,
            r.group2a_ead,
            r.group2a_rwa,
            r.group2a_soft_limit_excess_rwa,
            r.group2b_rwa,
            r.total_rwa,
            r.minimum_total_capital,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [100.0, 12.0, 1.5, 10.0, 0.5, 1.6];
    let h = [1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5];
    run_dual_fd_comparison(
        "206_sco60_cryptoasset_exposures",
        "Basel SCO60 cryptoasset exposures 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_sco40_gsib_score(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_portfolio::GsibScoreSpec<T> {
        let ind = |bank: f64, total: f64, w: f64| ql_portfolio::GsibIndicator {
            bank_amount: T::from_f64(bank),
            sample_total: T::from_f64(total),
            category_weight: T::from_f64(w),
        };
        ql_portfolio::GsibScoreSpec {
            size: vec![ind(0.032, 1.0, 1.0)],
            cross_jurisdictional_activity: vec![ind(0.028, 1.0, 0.5), ind(0.024, 1.0, 0.5)],
            interconnectedness: vec![ind(0.030, 1.0, 0.5), ind(0.026, 1.0, 0.5)],
            substitutability: vec![ind(0.025, 1.0, 0.5), ind(0.021, 1.0, 0.5)],
            complexity: vec![ind(0.035, 1.0, 0.5), ind(0.029, 1.0, 0.5)],
        }
    }
    fn eval<T: Real>(spec: &mut ql_portfolio::GsibScoreSpec<T>, x: [T; 6]) -> [T; 6] {
        // Scale outputs from bps to decimal ratios (1e-4) so values and partials are O(1).
        let inv_bps = T::from_f64(1.0e-4);
        spec.size[0].bank_amount = x[0];
        spec.cross_jurisdictional_activity[0].bank_amount = x[1];
        spec.interconnectedness[0].bank_amount = x[2];
        spec.substitutability[0].bank_amount = x[3];
        spec.complexity[0].bank_amount = x[4];
        spec.size[0].sample_total = x[5];
        let r = ql_portfolio::try_evaluate_gsib_score(spec).unwrap();
        [
            r.category_scores_bps[0] * inv_bps,
            r.category_scores_bps[1] * inv_bps,
            r.category_scores_bps[2] * inv_bps,
            r.category_scores_bps[3] * inv_bps,
            r.category_scores_bps[4] * inv_bps,
            r.overall_score_bps * inv_bps,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [0.032, 0.028, 0.030, 0.025, 0.035, 1.0];
    let h = [1e-6; 6];
    run_dual_fd_comparison(
        "207_sco40_gsib_score",
        "Basel SCO40 G-SIB score 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_lex_large_exposures(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_xva::LargeExposureSpec<T> {
        let c = T::from_f64;
        ql_xva::LargeExposureSpec {
            tier1_capital: c(100.0),
            reporting_bank_is_gsib: true,
            lines: vec![
                ql_xva::LargeExposureLine {
                    counterparty_id: "corp-a".into(),
                    exposure_value: c(14.0),
                    pre_mitigation_exposure: c(17.0),
                    counterparty_is_gsib: false,
                },
                ql_xva::LargeExposureLine {
                    counterparty_id: "corp-a".into(),
                    exposure_value: c(12.0),
                    pre_mitigation_exposure: c(13.0),
                    counterparty_is_gsib: false,
                },
                ql_xva::LargeExposureLine {
                    counterparty_id: "gsib-b".into(),
                    exposure_value: c(16.0),
                    pre_mitigation_exposure: c(16.0),
                    counterparty_is_gsib: true,
                },
                ql_xva::LargeExposureLine {
                    counterparty_id: "corp-c".into(),
                    exposure_value: c(18.0),
                    pre_mitigation_exposure: c(20.0),
                    counterparty_is_gsib: false,
                },
            ],
            ..ql_xva::LargeExposureSpec::default()
        }
    }
    fn eval<T: Real>(spec: &mut ql_xva::LargeExposureSpec<T>, x: [T; 6]) -> [T; 6] {
        spec.tier1_capital = x[0];
        spec.lines[0].exposure_value = x[1];
        spec.lines[1].exposure_value = x[2];
        spec.lines[2].exposure_value = x[3];
        spec.lines[3].exposure_value = x[4];
        spec.general_limit_ratio = x[5];
        let r = ql_xva::try_evaluate_large_exposures(spec).unwrap();
        [
            r.entries[0].exposure_ratio,
            r.entries[0].headroom,
            r.entries[1].exposure_ratio,
            r.entries[1].headroom,
            r.entries[2].exposure_ratio,
            r.entries[2].headroom,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [100.0, 14.0, 12.0, 16.0, 18.0, 0.25];
    let h = [1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-6];
    run_dual_fd_comparison(
        "208_lex_large_exposures",
        "Basel LEX20/LEX40 large exposures 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_srp31_checked_irrbb(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_curves::BcbsD368SixScenarioIrrbbSpec<T> {
        let c = T::from_f64;
        ql_curves::BcbsD368SixScenarioIrrbbSpec {
            bucket_midpoints_years: vec![c(0.5), c(1.5), c(3.0), c(5.0), c(10.0)],
            asset_repricing_cashflows: vec![c(20.0), c(30.0), c(40.0), c(50.0), c(35.0)],
            liability_repricing_cashflows: vec![c(12.0), c(18.0), c(22.0), c(25.0), c(15.0)],
            baseline_zero_rates: vec![c(0.020), c(0.023), c(0.026), c(0.029), c(0.032)],
            parallel_shock_bps: c(200.0),
            short_shock_bps: c(300.0),
            long_shock_bps: c(225.0),
            decay_tau_years: c(4.0),
            tier1_capital: c(100.0),
            pass_through_deposit_beta: c(0.6),
        }
    }
    fn eval<T: Real>(spec: &mut ql_curves::BcbsD368SixScenarioIrrbbSpec<T>, x: [T; 6]) -> [T; 6] {
        spec.baseline_zero_rates[0] = x[0];
        spec.baseline_zero_rates[2] = x[1];
        spec.baseline_zero_rates[4] = x[2];
        spec.parallel_shock_bps = x[3];
        spec.decay_tau_years = x[4];
        spec.pass_through_deposit_beta = x[5];
        let r = ql_curves::try_evaluate_bcbs_d368_six_scenario_irrbb(spec)
            .unwrap()
            .scenario_report;
        [
            r.baseline_eve,
            r.worst_case_delta_eveloss,
            r.parallel_up_delta_nii_1y,
            r.steepener_delta_eve,
            r.flattener_delta_eve,
            r.supervisory_outlier_ratio_tier1,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [0.020, 0.026, 0.032, 200.0, 4.0, 0.6];
    let h = [1e-6, 1e-6, 1e-6, 1e-3, 1e-5, 1e-6];
    run_dual_fd_comparison(
        "209_srp31_checked_irrbb",
        "Basel SRP31 checked IRRBB 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-6,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_bis_climate_disclosure(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_portfolio::ClimateDisclosureSpec<T> {
        let c = T::from_f64;
        ql_portfolio::ClimateDisclosureSpec {
            exposures: vec![
                ql_portfolio::ClimateDisclosureExposure {
                    sector: "energy".into(),
                    exposure: c(100.0),
                    enterprise_value: Some(c(200.0)),
                    scope1_emissions: Some(c(20.0)),
                    scope2_emissions: Some(c(10.0)),
                    scope3_emissions: Some(c(30.0)),
                    revenue: Some(c(100.0)),
                    physical_risk_score: c(0.4),
                    transition_risk_score: c(0.6),
                },
                ql_portfolio::ClimateDisclosureExposure {
                    sector: "industrials".into(),
                    exposure: c(75.0),
                    enterprise_value: Some(c(250.0)),
                    scope1_emissions: Some(c(15.0)),
                    scope2_emissions: Some(c(8.0)),
                    scope3_emissions: Some(c(25.0)),
                    revenue: Some(c(120.0)),
                    physical_risk_score: c(0.35),
                    transition_risk_score: c(0.55),
                },
                ql_portfolio::ClimateDisclosureExposure {
                    sector: "utilities".into(),
                    exposure: c(50.0),
                    enterprise_value: None,
                    scope1_emissions: None,
                    scope2_emissions: None,
                    scope3_emissions: None,
                    revenue: None,
                    physical_risk_score: c(0.45),
                    transition_risk_score: c(0.50),
                },
            ],
        }
    }
    fn eval<T: Real>(spec: &mut ql_portfolio::ClimateDisclosureSpec<T>, x: [T; 6]) -> [T; 7] {
        spec.exposures[0].exposure = x[0];
        spec.exposures[0].enterprise_value = Some(x[1]);
        spec.exposures[0].scope1_emissions = Some(x[2]);
        spec.exposures[0].revenue = Some(x[3]);
        spec.exposures[1].exposure = x[4];
        spec.exposures[2].exposure = x[5];
        let r = ql_portfolio::try_evaluate_climate_disclosure(spec).unwrap();
        [
            r.total_exposure,
            r.emissions_coverage_ratio,
            r.financed_scope1_emissions,
            r.financed_emissions,
            r.weighted_average_carbon_intensity,
            r.weighted_physical_risk,
            r.weighted_transition_risk,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [100.0, 200.0, 20.0, 100.0, 75.0, 50.0];
    let h = [1e-4, 1e-4, 1e-5, 1e-4, 1e-4, 1e-4];
    run_dual_fd_comparison(
        "210_bis_climate_disclosure",
        "Basel climate disclosure 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}
