//! Suites 203--204: capital buffers and DCC-GARCH forecasts.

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
