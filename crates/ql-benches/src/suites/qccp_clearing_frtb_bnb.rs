//! Suite 166: Basel MAR21/MAR23 FRTB-SbM and CRE54 QCCP clearing capital
//! outward-rounded interval branch-and-bound with complete winner `Dual2` quote risk.

use super::frtb_bnb_common::{
    cny_qccp_quotes, def_bnb_category8_entrypoints, default_cre54_qccp_spec, mar21_sbm_spec,
};
use ql_portfolio::{
    PreparedQccpClearingFrtbBnbV17, QccpClearingFrtbAxesV17, QccpClearingFrtbBnbSpecV17,
    QccpClearingFrtbBookV17, QccpClearingFrtbContextV17, QccpClearingFrtbRouteV17,
    compare_qccp_clearing_frtb_reports_v17, prepare_qccp_clearing_frtb_bnb_v17,
    solve_qccp_clearing_frtb_bnb_v17, solve_qccp_clearing_frtb_exhaustive_v17,
};
use ql_time::Date;
use ql_xva::FRTB_SBM_QCCP_VERSION_V17;

fn fixture<const Q: usize>(wide: bool) -> QccpClearingFrtbBnbSpecV17<Q> {
    let as_of = Date::from_ymd(2026, 1, 2).unwrap();
    let (quotes, raw_values) = cny_qccp_quotes::<Q>(wide);
    let sbm = mar21_sbm_spec();
    let qccp = default_cre54_qccp_spec();

    let axes = if wide {
        let mut quote_hedges = Vec::with_capacity(16);
        quote_hedges.push(vec![0.0; Q]);
        quote_hedges.push(raw_values.iter().map(|&v| -0.90 * v).collect());
        for m in 0..14 {
            quote_hedges.push(
                (0..Q)
                    .map(|j| 0.05 + 0.032 * (m as f64) + 0.0005 * ((j % 5) as f64))
                    .collect(),
            );
        }
        QccpClearingFrtbAxesV17 {
            routes: vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
            books: vec![
                QccpClearingFrtbBookV17::Trading,
                QccpClearingFrtbBookV17::Banking,
            ],
            compression_lots: vec![0, 1, 2, 3],
            quote_hedges,
            client_account_routes: vec![None, Some(1), Some(2)],
            default_fund_routes: vec![0, 1],
        }
    } else {
        QccpClearingFrtbAxesV17 {
            routes: vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
            books: vec![
                QccpClearingFrtbBookV17::Trading,
                QccpClearingFrtbBookV17::Banking,
            ],
            compression_lots: vec![0, 2],
            quote_hedges: vec![vec![0.0; Q], vec![0.20, 0.25, 0.30, 0.35]],
            client_account_routes: vec![None, Some(1), Some(2)],
            default_fund_routes: vec![0],
        }
    };

    QccpClearingFrtbBnbSpecV17 {
        context: QccpClearingFrtbContextV17 {
            as_of,
            scenario_tag: "Normal".into(),
            reporting_currency: "CNY".into(),
            parameter_version: FRTB_SBM_QCCP_VERSION_V17.into(),
            quotes,
        },
        sbm,
        qccp,
        axes,
        capital_cap: Some(100.0),
    }
}

def_bnb_category8_entrypoints! {
    id: "166_frtb_sbm_qccp_clearing_bnb_v17",
    desc: "Prepared Basel MAR21/MAR23 FRTB-SbM + CRE54 QCCP clearing/book/compression/quote-hedge interval BnB + full winner Dual2 risk",
    prep_msg: "Suite 166 common topology preparation",
    spec: QccpClearingFrtbBnbSpecV17,
    prepared: PreparedQccpClearingFrtbBnbV17,
    bench: benchmark_qccp_clearing_frtb_bnb_v17,
    ordered: benchmark_qccp_clearing_frtb_bnb_v17_ordered,
    fixture_pub: qccp_clearing_frtb_fixture,
    prepare: prepare_qccp_clearing_frtb_bnb_v17,
    exhaustive: |p| Box::new(solve_qccp_clearing_frtb_exhaustive_v17(p, usize::MAX).unwrap()),
    bnb: |p| Box::new(solve_qccp_clearing_frtb_bnb_v17(p, usize::MAX).unwrap()),
    compare: compare_qccp_clearing_frtb_reports_v17,
    symmetric: true,
    objective: |report| report.winner.as_ref().unwrap().objective.val,
}
