//! Suites 203--210: capital buffers, DCC-GARCH, climate, credit and IRRBB.

use crate::harness::{BenchConfig, ComparisonRow, run_comparison};

fn config(scale: usize) -> BenchConfig {
    BenchConfig {
        warmup_iters: 0,
        samples: 1,
        iters_per_sample: scale.max(1),
    }
}

pub fn benchmark_basel_capital_buffers(scale: usize) -> ComparisonRow {
    let baseline = || {
        let cet1: f64 = 7.5 / 100.0;
        let tier1: f64 = 8.0 / 100.0;
        let total: f64 = 10.0 / 100.0;
        let leverage: f64 = 8.0 / 250.0;
        let bank_buffer: f64 = 0.025 + 0.02 + 0.01;
        let cet1_requirement: f64 = 0.045 + bank_buffer;
        let leverage_requirement: f64 = 0.03 + 0.02 * 0.5;
        let excess = (cet1 - 0.045).max(0.0);
        let conservation = if excess > bank_buffer {
            0.0
        } else if excess <= bank_buffer / 4.0 {
            1.0
        } else if excess <= bank_buffer / 2.0 {
            0.8
        } else if excess <= bank_buffer * 0.75 {
            0.6
        } else {
            0.4
        };
        cet1 + tier1
            + total
            + leverage
            + cet1_requirement
            + leverage_requirement
            + (cet1_requirement - cet1).max(0.0)
            + (0.06 - tier1).max(0.0)
            + (0.08 - total).max(0.0)
            + (leverage_requirement - leverage).max(0.0)
            + conservation
            + (1.0 - conservation) * 4.0
    };
    let sota = || {
        let report = ql_xva::try_evaluate_capital_buffers(&ql_xva::CapitalBufferSpec {
            cet1_capital: 7.5,
            tier1_capital: 8.0,
            total_capital: 10.0,
            risk_weighted_assets: 100.0,
            leverage_exposure: 250.0,
            countercyclical_buffer: 0.0,
            gsib_buffer: 0.02,
            dsib_buffer: 0.01,
            pillar2_buffer: 0.0,
            distributable_earnings: 4.0,
            capital_conservation_buffer: 0.025,
        })
        .unwrap();
        report.cet1_ratio
            + report.tier1_ratio
            + report.total_capital_ratio
            + report.leverage_ratio
            + report.cet1_buffer_requirement
            + report.leverage_buffer_requirement
            + report.cet1_shortfall
            + report.tier1_shortfall
            + report.total_capital_shortfall
            + report.leverage_shortfall
            + report.conservation_ratio
            + report.maximum_distribution
    };
    run_comparison(
        "203_basel_capital_buffers",
        "Basel RBC30/LEV40 minimum ratios, buffers and conservation ranges",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}

pub fn benchmark_dcc_garch_forecast(scale: usize) -> ComparisonRow {
    let returns = [
        [0.010, 0.008],
        [-0.020, -0.012],
        [0.015, 0.020],
        [-0.005, 0.001],
        [0.011, 0.009],
        [-0.009, -0.006],
        [0.004, 0.007],
        [0.012, 0.010],
    ];
    let baseline = || {
        let n = returns.len();
        let means = [
            returns.iter().map(|r| r[0]).sum::<f64>() / n as f64,
            returns.iter().map(|r| r[1]).sum::<f64>() / n as f64,
        ];
        let omega: [f64; 2] = [0.0001, 0.0002];
        let alpha: [f64; 2] = [0.08, 0.12];
        let beta: [f64; 2] = [0.88, 0.82];
        let mut h = [
            omega[0] / (1.0 - alpha[0] - beta[0]),
            omega[1] / (1.0 - alpha[1] - beta[1]),
        ];
        let mut previous = [0.0; 2];
        let mut z = [[0.0; 2]; 8];
        for (t, row) in returns.iter().enumerate() {
            for i in 0..2 {
                let e = row[i] - means[i];
                h[i] = omega[i] + alpha[i] * previous[i] * previous[i] + beta[i] * h[i];
                z[t][i] = e / h[i].sqrt();
                previous[i] = e;
            }
        }
        let mut qbar = [[0.0; 2]; 2];
        for row in &z {
            for i in 0..2 {
                for j in 0..2 {
                    qbar[i][j] += row[i] * row[j] / n as f64;
                }
            }
        }
        let mut q = qbar;
        for row in &z {
            for i in 0..2 {
                for j in 0..2 {
                    q[i][j] = 0.04 * row[i] * row[j] + 0.92 * q[i][j] + 0.04 * qbar[i][j];
                }
            }
        }
        let rho = q[0][1] / (q[0][0] * q[1][1]).sqrt();
        let fh = [
            omega[0] + alpha[0] * previous[0] * previous[0] + beta[0] * h[0],
            omega[1] + alpha[1] * previous[1] * previous[1] + beta[1] * h[1],
        ];
        let covariance = rho * (fh[0] * fh[1]).sqrt();
        0.6 * 0.6 * fh[0] + 0.4 * 0.4 * fh[1] + 2.0 * 0.6 * 0.4 * covariance
    };
    let sota = || {
        ql_dml::try_evaluate_dcc_garch(&ql_dml::DccGarchSpec {
            returns: returns.iter().map(|r| r.to_vec()).collect(),
            omega: vec![0.0001, 0.0002],
            alpha: vec![0.08, 0.12],
            beta: vec![0.88, 0.82],
            dcc_alpha: 0.04,
            dcc_beta: 0.92,
            portfolio_weights: vec![0.6, 0.4],
        })
        .unwrap()
        .portfolio_variance
    };
    run_comparison(
        "204_dcc_garch_forecast",
        "Engle two-stage DCC-GARCH covariance and portfolio forecast",
        config(scale),
        1e-14,
        baseline,
        sota,
    )
}

pub fn benchmark_rma60_climate_stress(scale: usize) -> ComparisonRow {
    let baseline = || {
        let physical_loss = 100.0 * 0.10 * 0.10 * 2.0;
        let transition_loss = 100.0 * 0.20 * 0.20 * 2.0;
        let total_loss = physical_loss + transition_loss;
        let capital_ratio = (20.0 - total_loss) / 100.0;
        let liquidity_impact = 100.0 * (0.05 * 0.10 + 0.10 * 0.20) * 2.0;
        let stressed_outflows = 40.0 * (1.0 + 0.25) + liquidity_impact;
        let liquidity_ratio = 80.0 / stressed_outflows;
        physical_loss
            + transition_loss
            + total_loss
            + capital_ratio
            + liquidity_impact
            + stressed_outflows
            + liquidity_ratio
    };
    let sota = || {
        let report = ql_portfolio::try_evaluate_climate_stress(&ql_portfolio::ClimateStressSpec {
            exposures: vec![ql_portfolio::ClimateExposure {
                notional: 100.0,
                physical_loss_sensitivity: 0.10,
                transition_loss_sensitivity: 0.20,
                physical_liquidity_sensitivity: 0.05,
                transition_liquidity_sensitivity: 0.10,
            }],
            scenarios: vec![ql_portfolio::ClimateScenario {
                name: "orderly".into(),
                horizon_years: 2.0,
                physical_shock: 0.10,
                transition_shock: 0.20,
                liquidity_shock: 0.25,
            }],
            initial_capital: 20.0,
            risk_weighted_assets: 100.0,
            initial_liquidity_buffer: 80.0,
            baseline_liquidity_outflows: 40.0,
        })
        .unwrap()
        .scenarios[0]
            .clone();
        report.physical_loss
            + report.transition_loss
            + report.total_loss
            + report.stressed_capital_ratio
            + report.liquidity_impact
            + report.stressed_liquidity_outflows
            + report.stressed_liquidity_ratio
    };
    run_comparison(
        "205_rma60_climate_stress",
        "Basel RMA60 physical/transition scenario capital and liquidity stress",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}

pub fn benchmark_sco60_cryptoasset_exposures(scale: usize) -> ComparisonRow {
    let baseline = || {
        let group2a_exposure: f64 = 1.5;
        let group2b_exposure: f64 = 3.0;
        let pfe = 0.32 * 1.20 * 10.0 * 0.5;
        let ead = 1.4 * (0.5 + pfe);
        let group2a_rwa = ead;
        let group2b_rwa = group2b_exposure * 12.5;
        let excess_exposure = (group2a_exposure - (1.0 - group2b_exposure).max(0.0)).max(0.0);
        let excess_rwa = excess_exposure * (12.5 - 1.0);
        let total_rwa = group2a_rwa + group2b_rwa + excess_rwa;
        group2a_exposure
            + group2b_exposure
            + 1.0
            + 2.0
            + pfe
            + ead
            + group2a_rwa
            + excess_exposure
            + excess_rwa
            + group2b_rwa
            + total_rwa
            + total_rwa * 0.08
            + 12.0
    };
    let sota = || {
        let report = ql_xva::try_evaluate_cryptoasset_exposures(&ql_xva::CryptoassetSpec {
            tier1_capital: 100.0,
            exposures: vec![
                ql_xva::CryptoassetExposure {
                    group: ql_xva::CryptoassetGroup::Group1a,
                    long_exposure: 12.0,
                    short_exposure: 0.0,
                    adjusted_notional: 0.0,
                    replacement_cost: 0.0,
                    maturity_factor: 1.0,
                    hqla_eligible: true,
                },
                ql_xva::CryptoassetExposure {
                    group: ql_xva::CryptoassetGroup::Group2a,
                    long_exposure: 1.5,
                    short_exposure: 0.0,
                    adjusted_notional: 10.0,
                    replacement_cost: 0.5,
                    maturity_factor: 0.5,
                    hqla_eligible: false,
                },
                ql_xva::CryptoassetExposure {
                    group: ql_xva::CryptoassetGroup::Group2b,
                    long_exposure: 3.0,
                    short_exposure: 1.0,
                    adjusted_notional: 0.0,
                    replacement_cost: 0.0,
                    maturity_factor: 1.0,
                    hqla_eligible: false,
                },
            ],
            ..ql_xva::CryptoassetSpec::default()
        })
        .unwrap();
        report.group2a_exposure
            + report.group2b_exposure
            + report.group2_soft_limit
            + report.group2_hard_limit
            + report.group2a_pfe_add_on
            + report.group2a_ead
            + report.group2a_rwa
            + report.group2a_soft_limit_excess
            + report.group2a_soft_limit_excess_rwa
            + report.group2b_rwa
            + report.total_rwa
            + report.minimum_total_capital
            + report.group1a_hqla_value
    };
    run_comparison(
        "206_sco60_cryptoasset_exposures",
        "Basel SCO60 Group 2 limits, SA-CCR crypto add-on and 1250% treatment",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}

pub fn benchmark_sco40_gsib_score(scale: usize) -> ComparisonRow {
    let baseline = || {
        let category = 0.03 / 1.0 * 10_000.0;
        category * 5.0 + category + 1.0 + 2.0
    };
    let sota = || {
        let indicator = |amount| ql_portfolio::GsibIndicator {
            bank_amount: amount,
            sample_total: 1.0,
            category_weight: 1.0,
        };
        let report = ql_portfolio::try_evaluate_gsib_score(&ql_portfolio::GsibScoreSpec {
            size: vec![indicator(0.03)],
            cross_jurisdictional_activity: vec![indicator(0.03)],
            interconnectedness: vec![indicator(0.03)],
            substitutability: vec![indicator(0.03)],
            complexity: vec![indicator(0.03)],
        })
        .unwrap();
        report.category_scores_bps.iter().copied().sum::<f64>()
            + report.overall_score_bps
            + f64::from(report.is_gsib)
            + f64::from(report.bucket.unwrap_or_default())
    };
    run_comparison(
        "207_sco40_gsib_score",
        "Basel SCO40 normalized G-SIB systemic score and bucket",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}

pub fn benchmark_lex_large_exposures(scale: usize) -> ComparisonRow {
    let baseline = || {
        let corp = 26.0 + 30.0 + 0.26 + 0.25 + 25.0 - 1.0 + 3.0;
        let gsib = 16.0 + 16.0 + 0.16 + 0.15 + 15.0 - 1.0 + 3.0;
        corp + gsib
    };
    let sota = || {
        let report = ql_xva::try_evaluate_large_exposures(&ql_xva::LargeExposureSpec {
            tier1_capital: 100.0,
            reporting_bank_is_gsib: true,
            lines: vec![
                ql_xva::LargeExposureLine {
                    counterparty_id: "corp".into(),
                    exposure_value: 26.0,
                    pre_mitigation_exposure: 30.0,
                    counterparty_is_gsib: false,
                },
                ql_xva::LargeExposureLine {
                    counterparty_id: "gsib".into(),
                    exposure_value: 16.0,
                    pre_mitigation_exposure: 16.0,
                    counterparty_is_gsib: true,
                },
            ],
            ..ql_xva::LargeExposureSpec::default()
        })
        .unwrap();
        report.entries.iter().fold(0.0, |sum, entry| {
            sum + entry.exposure_value
                + entry.pre_mitigation_exposure
                + entry.exposure_ratio
                + entry.applicable_limit_ratio
                + entry.limit_amount
                + entry.headroom
                + f64::from(entry.is_large_exposure)
                + f64::from(entry.requires_reporting)
                + f64::from(entry.limit_breached)
        }) + f64::from(report.largest_exposure_index.unwrap_or_default() as u32)
    };
    run_comparison(
        "208_lex_large_exposures",
        "Basel LEX20/LEX40 counterparty aggregation, thresholds and headroom",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}

pub fn benchmark_srp31_checked_irrbb(scale: usize) -> ComparisonRow {
    let baseline = || {
        let spec = ql_curves::BcbsD368SixScenarioIrrbbSpec {
            bucket_midpoints_years: vec![0.5, 2.0, 5.0],
            asset_repricing_cashflows: vec![20.0, 35.0, 50.0],
            liability_repricing_cashflows: vec![12.0, 20.0, 25.0],
            baseline_zero_rates: vec![0.02, 0.025, 0.03],
            parallel_shock_bps: 200.0,
            short_shock_bps: 300.0,
            long_shock_bps: 225.0,
            decay_tau_years: 4.0,
            tier1_capital: 100.0,
            pass_through_deposit_beta: 0.6,
        };
        let report = ql_curves::evaluate_bcbs_d368_six_scenario_irrbb(&spec);
        report.baseline_eve
            + report.scenario_delta_eves.iter().copied().sum::<f64>()
            + report.worst_case_delta_eveloss
            + report.parallel_up_delta_nii_1y
            + report.parallel_down_delta_nii_1y
            + report.steepener_delta_eve
            + report.flattener_delta_eve
            + report.supervisory_outlier_ratio_tier1
    };
    let sota = || {
        let spec = ql_curves::BcbsD368SixScenarioIrrbbSpec {
            bucket_midpoints_years: vec![0.5, 2.0, 5.0],
            asset_repricing_cashflows: vec![20.0, 35.0, 50.0],
            liability_repricing_cashflows: vec![12.0, 20.0, 25.0],
            baseline_zero_rates: vec![0.02, 0.025, 0.03],
            parallel_shock_bps: 200.0,
            short_shock_bps: 300.0,
            long_shock_bps: 225.0,
            decay_tau_years: 4.0,
            tier1_capital: 100.0,
            pass_through_deposit_beta: 0.6,
        };
        let report = ql_curves::try_evaluate_bcbs_d368_six_scenario_irrbb(&spec).unwrap();
        report.scenario_report.baseline_eve
            + report
                .scenario_report
                .scenario_delta_eves
                .iter()
                .copied()
                .sum::<f64>()
            + report.scenario_report.worst_case_delta_eveloss
            + report.scenario_report.parallel_up_delta_nii_1y
            + report.scenario_report.parallel_down_delta_nii_1y
            + report.scenario_report.steepener_delta_eve
            + report.scenario_report.flattener_delta_eve
            + report.scenario_report.supervisory_outlier_ratio_tier1
    };
    run_comparison(
        "209_srp31_checked_irrbb",
        "Basel SRP31 six-scenario EVE/two-scenario NII checked IRRBB",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}

pub fn benchmark_bis_climate_disclosure(scale: usize) -> ComparisonRow {
    let baseline = || {
        let total_exposure = 150.0;
        let financed_scope1 = 100.0 / 200.0 * 20.0;
        let financed_scope2 = 100.0 / 200.0 * 10.0;
        let financed_scope3 = 100.0 / 200.0 * 30.0;
        let financed_emissions = financed_scope1 + financed_scope2 + financed_scope3;
        let coverage = 100.0 / total_exposure;
        let waci = 100.0 * ((20.0 + 10.0) / 100.0) / total_exposure;
        financed_emissions
            + financed_scope1
            + financed_scope2
            + financed_scope3
            + coverage
            + waci
            + 0.4
            + 0.6
            + total_exposure
            + 100.0
            + 100.0 / 150.0
            + financed_emissions
            + 0.4
            + 0.6
            + 50.0
            + 50.0 / 150.0
            + 0.4
            + 0.6
    };
    let sota = || {
        let uncovered = ql_portfolio::ClimateDisclosureExposure {
            sector: "utilities".into(),
            exposure: 50.0,
            enterprise_value: None,
            scope1_emissions: None,
            scope2_emissions: None,
            scope3_emissions: None,
            revenue: None,
            physical_risk_score: 0.4,
            transition_risk_score: 0.6,
        };
        let report =
            ql_portfolio::try_evaluate_climate_disclosure(&ql_portfolio::ClimateDisclosureSpec {
                exposures: vec![
                    ql_portfolio::ClimateDisclosureExposure {
                        sector: "energy".into(),
                        exposure: 100.0,
                        enterprise_value: Some(200.0),
                        scope1_emissions: Some(20.0),
                        scope2_emissions: Some(10.0),
                        scope3_emissions: Some(30.0),
                        revenue: Some(100.0),
                        physical_risk_score: 0.4,
                        transition_risk_score: 0.6,
                    },
                    uncovered,
                ],
            })
            .unwrap();
        report.total_exposure
            + report.emissions_coverage_ratio
            + report.financed_scope1_emissions
            + report.financed_scope2_emissions
            + report.financed_scope3_emissions
            + report.financed_emissions
            + report.weighted_average_carbon_intensity
            + report.weighted_physical_risk
            + report.weighted_transition_risk
            + report.sectors.iter().fold(0.0, |sum, (_, sector)| {
                sum + sector.exposure
                    + sector.exposure_share
                    + sector.financed_emissions
                    + sector.physical_risk
                    + sector.transition_risk
            })
            + report.largest_sector_index as f64
    };
    run_comparison(
        "210_bis_climate_disclosure",
        "Basel voluntary climate disclosure financed-emissions and risk indicators",
        config(scale),
        1e-12,
        baseline,
        sota,
    )
}
