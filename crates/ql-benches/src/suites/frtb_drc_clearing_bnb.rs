//! Suite 167: Basel MAR21/MAR22/MAR23 FRTB-SA (`SbM + RRAO + DRC`) and CRE54 QCCP
//! 7-axis outward-rounded interval branch-and-bound with complete winner `Dual2` quote risk.

use super::frtb_bnb_common::{
    cny_qccp_quotes, def_bnb_category8_entrypoints, default_cre54_qccp_spec, mar21_sbm_spec,
};
use ql_portfolio::{
    FrtbDrcClearingAxes, FrtbDrcClearingBnbSpec, FrtbDrcHedgeLegSpec, FrtbDrcHedgeOverlay,
    PreparedFrtbDrcClearingBnb, QccpClearingFrtbBook, QccpClearingFrtbContext,
    QccpClearingFrtbRoute, compare_frtb_drc_clearing_reports, prepare_frtb_drc_clearing_bnb,
    solve_frtb_drc_clearing_bnb, solve_frtb_drc_clearing_exhaustive,
};
use ql_time::Date;
use ql_xva::{
    FrtbDrcBucket, FrtbDrcCreditQuality, FrtbDrcInstrumentKind, FrtbDrcPosition,
    FrtbDrcRegulatoryProfile, FrtbDrcSeniority, FrtbDrcSpec,
};

fn fixture<const Q: usize>(wide: bool) -> FrtbDrcClearingBnbSpec<Q> {
    let as_of = Date::from_ymd(2026, 1, 2).unwrap();
    let (quotes, raw_values) = cny_qccp_quotes::<Q>(wide);
    let sbm = mar21_sbm_spec();

    let drc = FrtbDrcSpec {
        profile: FrtbDrcRegulatoryProfile::NfraOrder4Annex14,
        positions: vec![
            FrtbDrcPosition {
                position_id: "prc-cgb-5y".into(),
                obligor_id: "prc-sovereign".into(),
                bucket: FrtbDrcBucket::Sovereigns,
                credit_quality: FrtbDrcCreditQuality::Aa,
                sovereign_zero_rw_exempt: true,
                maturity_years: 5.0,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    face_notional: 120.0,
                    mtm_pnl: 2.0,
                },
            },
            FrtbDrcPosition {
                position_id: "asia-sov-3y".into(),
                obligor_id: "asia-sovereign".into(),
                bucket: FrtbDrcBucket::Sovereigns,
                credit_quality: FrtbDrcCreditQuality::A,
                sovereign_zero_rw_exempt: false,
                maturity_years: 3.0,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    face_notional: 60.0,
                    mtm_pnl: 1.2,
                },
            },
            FrtbDrcPosition {
                position_id: "shanghai-lgm-2y".into(),
                obligor_id: "shanghai-lgm".into(),
                bucket: FrtbDrcBucket::LocalGovernmentsMunicipalities,
                credit_quality: FrtbDrcCreditQuality::Aa,
                sovereign_zero_rw_exempt: false,
                maturity_years: 2.0,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::CoveredBond,
                    face_notional: 90.0,
                    mtm_pnl: 1.5,
                },
            },
            FrtbDrcPosition {
                position_id: "tech-cb-3y".into(),
                obligor_id: "corp-cb-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bb,
                sovereign_zero_rw_exempt: false,
                maturity_years: 0.85,
                instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                    is_long: true,
                    debt_seniority: FrtbDrcSeniority::SeniorDebt,
                    face_notional: 100.0,
                    dirty_market_value: 126.0,
                    embedded_conversion_option_value: 30.0,
                },
            },
            FrtbDrcPosition {
                position_id: "bank-sub-2y".into(),
                obligor_id: "corp-fin-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::Bbb,
                sovereign_zero_rw_exempt: false,
                maturity_years: 0.80,
                instrument: FrtbDrcInstrumentKind::CreditOrDebt {
                    is_long: true,
                    seniority: FrtbDrcSeniority::NonSeniorDebt,
                    face_notional: 80.0,
                    mtm_pnl: -2.0,
                },
            },
            FrtbDrcPosition {
                position_id: "ev-maker-eq".into(),
                obligor_id: "corp-eq-issuer".into(),
                bucket: FrtbDrcBucket::Corporates,
                credit_quality: FrtbDrcCreditQuality::B,
                sovereign_zero_rw_exempt: false,
                maturity_years: 1.5,
                instrument: FrtbDrcInstrumentKind::CashEquity {
                    is_long: true,
                    market_value: 45.0,
                    quarter_year_horizon: false,
                },
            },
        ],
    };

    let drc_overlays = vec![
        FrtbDrcHedgeOverlay {
            overlay_id: "unhedged".into(),
            legs: vec![],
            execution_carry_cost: 0.0,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "senior-cds-pack".into(),
            legs: vec![
                FrtbDrcHedgeLegSpec {
                    leg_id: "cds-sr-cb".into(),
                    obligor_id: "corp-cb-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    maturity_years: 0.85,
                    protection_notional: 64.0,
                },
                FrtbDrcHedgeLegSpec {
                    leg_id: "cds-sr-fin".into(),
                    obligor_id: "corp-fin-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::SeniorDebt,
                    maturity_years: 0.80,
                    protection_notional: 40.0,
                },
            ],
            execution_carry_cost: 1.80,
        },
        FrtbDrcHedgeOverlay {
            overlay_id: "cb-equity-and-sub-pack".into(),
            legs: vec![
                FrtbDrcHedgeLegSpec {
                    leg_id: "eq-put-cb".into(),
                    obligor_id: "corp-cb-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::Equity,
                    maturity_years: 0.85,
                    protection_notional: 42.0,
                },
                FrtbDrcHedgeLegSpec {
                    leg_id: "sub-cds-fin".into(),
                    obligor_id: "corp-fin-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::NonSeniorDebt,
                    maturity_years: 0.80,
                    protection_notional: 50.0,
                },
                FrtbDrcHedgeLegSpec {
                    leg_id: "eq-collar-ev".into(),
                    obligor_id: "corp-eq-issuer".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::B,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::Equity,
                    maturity_years: 1.5,
                    protection_notional: 28.0,
                },
            ],
            execution_carry_cost: 2.60,
        },
    ];

    let qccp = default_cre54_qccp_spec();

    let axes = if wide {
        let mut quote_hedges = Vec::with_capacity(16);
        quote_hedges.push(vec![0.0; Q]);
        quote_hedges.push(raw_values.iter().map(|&v| -0.90 * v).collect());
        for m in 0..14 {
            quote_hedges.push(
                (0..Q)
                    .map(|j| 0.08 + 0.035 * (m as f64) + 0.0005 * ((j % 5) as f64))
                    .collect(),
            );
        }
        FrtbDrcClearingAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
            compression_lots: vec![0, 2],
            drc_hedge_overlays: vec![0, 1, 2],
            quote_hedges,
            client_account_routes: vec![None, Some(1)],
            default_fund_routes: vec![0, 1],
        }
    } else {
        FrtbDrcClearingAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
            compression_lots: vec![0, 2],
            drc_hedge_overlays: vec![0, 1, 2],
            quote_hedges: vec![vec![0.0; Q], vec![0.20, 0.25, 0.30, 0.35]],
            client_account_routes: vec![None, Some(1)],
            default_fund_routes: vec![0],
        }
    };

    FrtbDrcClearingBnbSpec {
        context: QccpClearingFrtbContext {
            as_of,
            scenario_tag: "Normal".into(),
            reporting_currency: "CNY".into(),
            parameter_version: "mar21-mar22-mar23-cre54".into(),
            quotes,
        },
        sbm,
        drc,
        drc_overlays,
        qccp,
        axes,
        capital_cap: Some(100.0),
    }
}

def_bnb_category8_entrypoints! {
    id: "167_frtb_sa_drc_qccp_clearing_bnb",
    desc: "Prepared Basel MAR21/MAR22/MAR23 FRTB-SA (SbM + RRAO + DRC) + CRE54 QCCP 7-axis interval BnB + full winner Dual2 risk",
    prep_msg: "Suite 167 common topology preparation",
    spec: FrtbDrcClearingBnbSpec,
    prepared: PreparedFrtbDrcClearingBnb,
    bench: benchmark_frtb_drc_clearing_bnb,
    ordered: benchmark_frtb_drc_clearing_bnb_ordered,
    fixture_pub: frtb_drc_clearing_fixture,
    prepare: prepare_frtb_drc_clearing_bnb,
    exhaustive: |p| Box::new(solve_frtb_drc_clearing_exhaustive(p, usize::MAX).unwrap()),
    bnb: |p| Box::new(solve_frtb_drc_clearing_bnb(p, usize::MAX).unwrap()),
    compare: compare_frtb_drc_clearing_reports,
    symmetric: true,
    objective: |report| report.winner.as_ref().unwrap().objective.val,
}
