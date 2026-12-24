//! Suites 200--202: Basel operational risk/liquidity ratios and IFRS 9 ECL.
//! Each suite pre-allocates its typed specification outside the timed loop and
//! compares 6-parameter central finite differences against single-pass `Dual<6>`
//! AD with componentwise parity checks across all outputs and derivative lanes.

use crate::harness::{ComparisonRow, batched_config, run_dual_fd_comparison};
use ql_ad::{Dual, Real};

pub fn benchmark_operational_risk_sma(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_xva::OperationalRiskSmaSpec<T> {
        ql_xva::OperationalRiskSmaSpec {
            interest_lease_dividend_component: T::from_f64(8.0e9),
            services_component: T::from_f64(12.0e9),
            financial_component: T::from_f64(15.0e9),
            annual_operational_losses: vec![
                T::from_f64(320.0e6),
                T::from_f64(340.0e6),
                T::from_f64(355.0e6),
                T::from_f64(360.0e6),
                T::from_f64(365.0e6),
                T::from_f64(380.0e6),
                T::from_f64(350.0e6),
                T::from_f64(370.0e6),
                T::from_f64(390.0e6),
                T::from_f64(410.0e6),
            ],
        }
    }
    fn eval<T: Real>(spec: &mut ql_xva::OperationalRiskSmaSpec<T>, x: [T; 6]) -> [T; 6] {
        // Inputs x are expressed in billions so outputs and partials are O(1)--O(10).
        let bn = T::from_f64(1.0e9);
        let inv_bn = T::from_f64(1.0e-9);
        spec.interest_lease_dividend_component = x[0] * bn;
        spec.services_component = x[1] * bn;
        spec.financial_component = x[2] * bn;
        spec.annual_operational_losses[0] = x[3] * bn;
        spec.annual_operational_losses[5] = x[4] * bn;
        spec.annual_operational_losses[9] = x[5] * bn;
        let r = ql_xva::try_evaluate_operational_risk_sma(spec).unwrap();
        [
            r.business_indicator_component * inv_bn,
            r.average_annual_operational_loss * inv_bn,
            r.loss_component * inv_bn,
            r.internal_loss_multiplier,
            r.operational_risk_capital * inv_bn,
            r.operational_risk_rwa * inv_bn,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [8.0, 12.0, 15.0, 0.32, 0.38, 0.41];
    let h = [1e-5; 6];
    run_dual_fd_comparison(
        "200_basel_operational_risk_sma",
        "Basel OPE25 SMA 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_basel_liquidity_ratios(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_xva::LcrSpec<T> {
        ql_xva::LcrSpec {
            hqla: ql_xva::LcrHqlaSpec::basel(
                T::from_f64(100.0),
                T::from_f64(45.0),
                T::from_f64(18.0),
            ),
            gross_outflows: T::from_f64(120.0),
            contractual_inflows: T::from_f64(60.0),
            level2_cap: T::from_f64(0.40),
            level2b_cap: T::from_f64(0.15),
            floor: T::one(),
        }
    }
    fn eval<T: Real>(spec: &mut ql_xva::LcrSpec<T>, x: [T; 6]) -> [T; 6] {
        spec.hqla.level1 = x[0];
        spec.hqla.level2a = x[1];
        spec.hqla.level2b = x[2];
        spec.gross_outflows = x[3];
        spec.contractual_inflows = x[4];
        spec.hqla.level2a_haircut = x[5];
        let r = ql_xva::try_evaluate_lcr(spec).unwrap();
        [
            r.adjusted_level1,
            r.adjusted_level2a,
            r.adjusted_level2b,
            r.hqla,
            r.net_cash_outflows,
            r.ratio,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [100.0, 45.0, 18.0, 120.0, 60.0, 0.15];
    let h = [1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-6];
    run_dual_fd_comparison(
        "201_basel_lcr_hqla_caps",
        "Basel LCR HQLA 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}

pub fn benchmark_ifrs9_scenario_ecl(scale: usize) -> ComparisonRow {
    fn make_spec<T: Real>() -> ql_credit::Ifrs9EclSpec<T> {
        let c = T::from_f64;
        ql_credit::Ifrs9EclSpec {
            scenarios: vec![
                ql_credit::Ifrs9EclScenario {
                    probability: c(0.65),
                    period_times: vec![c(0.5), c(1.0), c(1.5), c(2.0)],
                    pd: vec![c(0.01), c(0.02), c(0.03), c(0.04)],
                    lgd: vec![c(0.42); 4],
                    ead: vec![c(100.0), c(95.0), c(90.0), c(85.0)],
                    discount_factors: None,
                    effective_interest_rate: c(0.05),
                },
                ql_credit::Ifrs9EclScenario {
                    probability: c(0.35),
                    period_times: vec![c(0.5), c(1.0), c(1.5), c(2.0)],
                    pd: vec![c(0.02), c(0.035), c(0.05), c(0.065)],
                    lgd: vec![c(0.55); 4],
                    ead: vec![c(100.0), c(98.0), c(96.0), c(94.0)],
                    discount_factors: None,
                    effective_interest_rate: c(0.05),
                },
            ],
            stage: 2,
            gross_carrying_amount: c(100.0),
            existing_loss_allowance: c(1.5),
        }
    }
    fn eval<T: Real>(spec: &mut ql_credit::Ifrs9EclSpec<T>, x: [T; 6]) -> [T; 5] {
        spec.scenarios[0].pd[1] = x[0];
        spec.scenarios[0].pd[3] = x[1];
        for lgd in &mut spec.scenarios[0].lgd {
            *lgd = x[2];
        }
        spec.scenarios[0].effective_interest_rate = x[3];
        spec.scenarios[1].pd[2] = x[4];
        for lgd in &mut spec.scenarios[1].lgd {
            *lgd = x[5];
        }
        let r = ql_credit::try_evaluate_ifrs9_ecl(spec).unwrap();
        [
            r.expected_credit_loss,
            r.twelve_month_expected_credit_loss,
            r.lifetime_expected_credit_loss,
            r.net_carrying_amount,
            r.interest_income,
        ]
    }

    let mut spec_f64 = make_spec::<f64>();
    let mut spec_ad = make_spec::<Dual<6>>();
    let x0 = [0.02, 0.04, 0.42, 0.05, 0.05, 0.55];
    let h = [1e-6; 6];
    run_dual_fd_comparison(
        "202_ifrs9_scenario_weighted_ecl",
        "IFRS 9 lifetime ECL 6-param central FD vs single-pass Dual<6> AD",
        batched_config(scale),
        1e-7,
        x0,
        h,
        |x| eval(&mut spec_f64, x),
        |x| eval(&mut spec_ad, x),
    )
}
