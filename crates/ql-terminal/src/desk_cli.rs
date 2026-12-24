//! Standalone specialized desk CLI selectors and headless frame renderers.

use crate::prelude::*;
use crate::{
    CamImpliedSimmMtmDesk, CrossAssetDimTarfDesk, CrossAssetXvaWorkstation, DeskWorkstation,
    FrtbCtpImaQuoteSnapshot, FrtbDrcQuoteSnapshot, FrtbQccpQuoteSnapshotV17, InstitutionalOreaDesk,
    SaCvaQuoteSnapshotV16, ScenarioKind, SotaCrossAssetDesk,
};
use ql_portfolio::cb_ascot_xva::curve_quote_v14::{
    ConvertibleCurveBootstrapConfigV14, ConvertibleCurveQuoteSlotV14, ConvertibleCurveQuoteSpecV14,
};
use ql_xva::sa_ccr_capital_v15::RegulatoryProfileV15;

/// Specialized standalone desk selectable via `--desk <name>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeskKind {
    Orea,
    DimTarf,
    CamSimm,
    SotaCrossAsset,
    XvaQuote,
    FrtbQccp,
    FrtbDrc,
    FrtbCtpIma,
    SaCva,
}

impl DeskKind {
    /// All supported standalone specialized desks in canonical order.
    pub const ALL: [Self; 9] = [
        Self::Orea,
        Self::DimTarf,
        Self::CamSimm,
        Self::SotaCrossAsset,
        Self::XvaQuote,
        Self::FrtbQccp,
        Self::FrtbDrc,
        Self::FrtbCtpIma,
        Self::SaCva,
    ];

    /// Canonical CLI identifier for this desk.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Orea => "orea",
            Self::DimTarf => "dim-tarf",
            Self::CamSimm => "cam-simm",
            Self::SotaCrossAsset => "sota-cross-asset",
            Self::XvaQuote => "xva-quote",
            Self::FrtbQccp => "frtb-qccp",
            Self::FrtbDrc => "frtb-drc",
            Self::FrtbCtpIma => "frtb-ctp-ima",
            Self::SaCva => "sa-cva",
        }
    }

    /// Parse a `--desk <name>` argument (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "orea" => Ok(Self::Orea),
            "dim-tarf" => Ok(Self::DimTarf),
            "cam-simm" => Ok(Self::CamSimm),
            "sota-cross-asset" => Ok(Self::SotaCrossAsset),
            "xva-quote" => Ok(Self::XvaQuote),
            "frtb-qccp" => Ok(Self::FrtbQccp),
            "frtb-drc" => Ok(Self::FrtbDrc),
            "frtb-ctp-ima" => Ok(Self::FrtbCtpIma),
            "sa-cva" => Ok(Self::SaCva),
            other => Err(format!(
                "unknown --desk value `{other}` (expected one of: orea, dim-tarf, cam-simm, sota-cross-asset, xva-quote, frtb-qccp, frtb-drc, frtb-ctp-ima, sa-cva)"
            )),
        }
    }
}

/// Parse a `--scenario <name>` argument (case-insensitive) into [`ScenarioKind`].
pub fn parse_scenario_cli_arg(raw: &str) -> Result<ScenarioKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "normal" => Ok(ScenarioKind::Normal),
        "vol-spike" | "vol_spike" | "vol-shock" | "equity-crash" => {
            Ok(ScenarioKind::EquityCrashMinus15Pct)
        }
        "curve-inversion" | "curve_inversion" => Ok(ScenarioKind::CurveInversion),
        "rates-plus-50bp" | "rates" => Ok(ScenarioKind::RatesPlus50Bp),
        "credit-blowout" | "credit_blowout" | "credit-widening" | "credit" => {
            Ok(ScenarioKind::CreditWideningPlus100Bp)
        }
        "stagflation" | "stagflation-plus-150bp" => Ok(ScenarioKind::StagflationPlus150Bp),
        other => Err(format!(
            "unknown --scenario value `{other}` (expected one of: normal, vol-spike, curve-inversion, credit-blowout, stagflation)"
        )),
    }
}

/// Evaluate and render a standalone specialized desk frame for `scenario`.
pub fn render_desk_frame(
    desk: DeskKind,
    scenario: ScenarioKind,
    plain: bool,
) -> Result<String, String> {
    match desk {
        DeskKind::Orea => InstitutionalOreaDesk::with_scenario(scenario)
            .render_frame()
            .map_err(|e| e.to_string()),
        DeskKind::DimTarf => CrossAssetDimTarfDesk::with_scenario(scenario)
            .render_frame()
            .map_err(|e| e.to_string()),
        DeskKind::CamSimm => CamImpliedSimmMtmDesk::with_scenario(scenario)
            .render_frame()
            .map_err(|e| e.to_string()),
        DeskKind::SotaCrossAsset => SotaCrossAssetDesk::with_scenario(scenario)
            .render_frame()
            .map_err(|e| e.to_string()),
        DeskKind::XvaQuote => {
            let mut ws = CrossAssetXvaWorkstation::with_scenario(scenario);
            let snap = ws.evaluate().map_err(|e| e.to_string())?;
            Ok(snap.render_frame(plain))
        }
        DeskKind::FrtbQccp => render_frtb_qccp_desk(scenario, plain),
        DeskKind::FrtbDrc => render_frtb_drc_desk(scenario, plain),
        DeskKind::FrtbCtpIma => render_frtb_ctp_ima_desk(scenario, plain),
        DeskKind::SaCva => render_sa_cva_desk(scenario, plain),
    }
}

fn format_panel_frame(title: &str, scenario: ScenarioKind, panel: &str, plain: bool) -> String {
    let body = if plain {
        panel.replace('\u{2014}', "--")
    } else {
        panel.to_owned()
    };
    format!(
        "================================================================================\n\
         {title} | SCENARIO: {}\n\
         ================================================================================\n\
         {}\n",
        scenario.label(),
        body.trim_start_matches('\n').trim_end(),
    )
}

fn scenario_sensitivity_scale(scenario: ScenarioKind) -> f64 {
    match scenario {
        ScenarioKind::Normal => 1.00,
        ScenarioKind::RatesPlus50Bp => 1.15,
        ScenarioKind::CurveInversion => 1.20,
        ScenarioKind::EquityCrashMinus15Pct => 1.35,
        ScenarioKind::CreditWideningPlus100Bp => 1.25,
        ScenarioKind::StagflationPlus150Bp => 1.45,
    }
}

fn scenario_workstation_market(scenario: ScenarioKind) -> MarketSnapshot {
    let mut ws = DeskWorkstation::new();
    ws.set_scenario(scenario);
    ws.scenario_market()
}

fn cli_qccp_spec(scale: f64) -> QccpSpec<f64> {
    QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![
            QccpAccountEad {
                account_id: "house-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::House,
                ead: 30.0 * scale,
                client_protection: None,
            },
            QccpAccountEad {
                account_id: "client-prot-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 45.0 * scale,
                client_protection: Some(QccpClientProtection::Protected),
            },
            QccpAccountEad {
                account_id: "client-unprot-b".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 25.0 * scale,
                client_protection: Some(QccpClientProtection::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFund {
                member_id: "cm-a".into(),
                member_prefunded: 20.0,
                ccp_own_prefunded: 12.0,
            },
            QccpDefaultFund {
                member_id: "cm-b".into(),
                member_prefunded: 15.0,
                ccp_own_prefunded: 12.0,
            },
        ],
        non_qccp_cap: Some(5.0),
    }
}

/// Build the canonical CLI FRTB quote context for `market` and `scenario`.
pub fn cli_frtb_context(
    market: &MarketSnapshot,
    scenario: ScenarioKind,
    currency: &str,
    parameter_version: &str,
) -> QccpClearingFrtbContext {
    QccpClearingFrtbContext {
        as_of: market.ref_date,
        scenario_tag: format!("{scenario:?}"),
        reporting_currency: currency.into(),
        parameter_version: parameter_version.into(),
        quotes: vec![
            QccpClearingQuoteCoordinate {
                id: "ois-1y".into(),
                raw_value: market.ois_quotes[0],
                unit: 0.01,
                display_bump: 1.0e-4,
            },
            QccpClearingQuoteCoordinate {
                id: "eq-vol".into(),
                raw_value: market.eq_vol,
                unit: 0.01,
                display_bump: 1.0e-4,
            },
        ],
    }
}

fn render_frtb_qccp_desk(scenario: ScenarioKind, plain: bool) -> Result<String, String> {
    let market = scenario_workstation_market(scenario);
    let scale = scenario_sensitivity_scale(scenario);
    let spec = QccpClearingFrtbBnbSpecV17::<2> {
        context: cli_frtb_context(&market, scenario, "CNY", FRTB_SBM_QCCP_VERSION_V17),
        sbm: FrtbSbmSpecV17 {
            profile: FrtbSbmRegulatoryProfileV17::BaselMar21,
            buckets: vec![
                FrtbSbmBucketV17 {
                    risk_class: FrtbSbmRiskClassV17::Girr,
                    bucket_id: 1,
                    delta_sensitivities: vec![3.0 * scale, -1.2 * scale],
                    delta_risk_weights: vec![0.017, 0.017],
                    vega_sensitivities: vec![0.9 * scale, 0.6 * scale],
                    vega_risk_weights: vec![0.25, 0.25],
                    curvature_up_pnl: vec![-0.08 * scale, 0.03 * scale],
                    curvature_down_pnl: vec![0.05 * scale, -0.04 * scale],
                    curvature_shock_weights: vec![0.017, 0.017],
                    intra_bucket_corr: vec![1.0, 0.40, 0.40, 1.0],
                },
                FrtbSbmBucketV17 {
                    risk_class: FrtbSbmRiskClassV17::Equity,
                    bucket_id: 1,
                    delta_sensitivities: vec![1.8 * scale, -0.5 * scale],
                    delta_risk_weights: vec![0.30, 0.35],
                    vega_sensitivities: vec![0.8 * scale, 0.4 * scale],
                    vega_risk_weights: vec![0.40, 0.40],
                    curvature_up_pnl: vec![-0.65 * scale, 0.15 * scale],
                    curvature_down_pnl: vec![0.45 * scale, -0.25 * scale],
                    curvature_shock_weights: vec![0.30, 0.35],
                    intra_bucket_corr: vec![1.0, 0.25, 0.25, 1.0],
                },
            ],
            inter_bucket_corr: vec![],
            exotic_residual_notionals: vec![6.0],
            other_residual_notionals: vec![15.0],
        },
        qccp: cli_qccp_spec(scale),
        axes: QccpClearingFrtbAxesV17 {
            routes: vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
            books: vec![
                QccpClearingFrtbBookV17::Trading,
                QccpClearingFrtbBookV17::Banking,
            ],
            compression_lots: vec![0, 1],
            quote_hedges: vec![vec![0.0, 0.0], vec![0.10, 0.15]],
            client_account_routes: vec![None, Some(1)],
            default_fund_routes: vec![0, 1],
        },
        capital_cap: None,
    };
    let prepared = prepare_qccp_clearing_frtb_bnb_v17(&spec).map_err(|e| format!("{e:?}"))?;
    let report =
        solve_qccp_clearing_frtb_bnb_v17(&prepared, usize::MAX).map_err(|e| format!("{e:?}"))?;
    let snap = FrtbQccpQuoteSnapshotV17::from_report(
        &prepared,
        &report,
        market,
        scenario,
        FRTB_SBM_QCCP_VERSION_V17,
    )
    .map_err(str::to_owned)?;
    Ok(format_panel_frame(
        "FRTB-SBM / QCCP CLEARING DESK",
        scenario,
        &snap.render_panel(),
        plain,
    ))
}

fn render_frtb_drc_desk(scenario: ScenarioKind, plain: bool) -> Result<String, String> {
    const PARAM_VERSION: &str = "basel-mar22-drc-cre54";
    let market = scenario_workstation_market(scenario);
    let scale = scenario_sensitivity_scale(scenario);
    let spec = FrtbDrcClearingBnbSpec::<2> {
        context: cli_frtb_context(&market, scenario, "CNY", PARAM_VERSION),
        sbm: FrtbSbmSpec {
            profile: FrtbSbmRegulatoryProfile::BaselMar21,
            buckets: vec![
                FrtbSbmBucket {
                    risk_class: FrtbSbmRiskClass::Girr,
                    bucket_id: 1,
                    delta_sensitivities: vec![3.0 * scale, -1.2 * scale],
                    delta_risk_weights: vec![0.017, 0.017],
                    vega_sensitivities: vec![0.9 * scale, 0.6 * scale],
                    vega_risk_weights: vec![0.25, 0.25],
                    curvature_up_pnl: vec![-0.08 * scale, 0.03 * scale],
                    curvature_down_pnl: vec![0.05 * scale, -0.04 * scale],
                    curvature_shock_weights: vec![0.017, 0.017],
                    intra_bucket_corr: vec![1.0, 0.40, 0.40, 1.0],
                },
                FrtbSbmBucket {
                    risk_class: FrtbSbmRiskClass::CsrNonSec,
                    bucket_id: 3,
                    delta_sensitivities: vec![90.0 * scale, -30.0 * scale],
                    delta_risk_weights: vec![0.030, 0.035],
                    vega_sensitivities: vec![12.0 * scale, 6.0 * scale],
                    vega_risk_weights: vec![0.30, 0.35],
                    curvature_up_pnl: vec![-0.65 * scale, 0.15 * scale],
                    curvature_down_pnl: vec![0.45 * scale, -0.25 * scale],
                    curvature_shock_weights: vec![0.30, 0.35],
                    intra_bucket_corr: vec![1.0, 0.25, 0.25, 1.0],
                },
            ],
            inter_bucket_corr: vec![],
            exotic_residual_notionals: vec![6.0],
            other_residual_notionals: vec![15.0],
        },
        drc: FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![
                FrtbDrcPosition {
                    position_id: "cb-corp-senior".into(),
                    obligor_id: "issuer-alpha".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.8,
                    instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                        is_long: true,
                        debt_seniority: FrtbDrcSeniority::SeniorDebt,
                        face_notional: 100.0,
                        dirty_market_value: 145.0 * (2.0 - scale).clamp(0.7, 1.2),
                        embedded_conversion_option_value: 55.0,
                    },
                },
                FrtbDrcPosition {
                    position_id: "eq-corp-beta".into(),
                    obligor_id: "issuer-beta".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.8,
                    instrument: FrtbDrcInstrumentKind::CashEquity {
                        is_long: true,
                        market_value: 40.0 * scale,
                        quarter_year_horizon: false,
                    },
                },
            ],
        },
        drc_overlays: vec![
            FrtbDrcHedgeOverlay {
                overlay_id: "unhedged".into(),
                legs: vec![],
                execution_carry_cost: 0.0,
            },
            FrtbDrcHedgeOverlay {
                overlay_id: "junior-eq-put".into(),
                legs: vec![FrtbDrcHedgeLegSpec {
                    leg_id: "eq-prot-alpha".into(),
                    obligor_id: "issuer-alpha".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::Equity,
                    maturity_years: 0.8,
                    protection_notional: 40.0,
                }],
                execution_carry_cost: 0.50,
            },
        ],
        qccp: cli_qccp_spec(scale),
        axes: FrtbDrcClearingAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
            compression_lots: vec![0, 1],
            drc_hedge_overlays: vec![0, 1],
            quote_hedges: vec![vec![0.0, 0.0], vec![0.10, 0.15]],
            client_account_routes: vec![None, Some(1)],
            default_fund_routes: vec![0, 1],
        },
        capital_cap: None,
    };
    let prepared = prepare_frtb_drc_clearing_bnb(&spec).map_err(|e| format!("{e:?}"))?;
    let report =
        solve_frtb_drc_clearing_bnb(&prepared, usize::MAX).map_err(|e| format!("{e:?}"))?;
    let snap =
        FrtbDrcQuoteSnapshot::from_report(&prepared, &report, market, scenario, PARAM_VERSION)
            .map_err(str::to_owned)?;
    Ok(format_panel_frame(
        "FRTB-SA / MAR22 DRC / QCCP DESK",
        scenario,
        &snap.render_panel(),
        plain,
    ))
}

fn render_frtb_ctp_ima_desk(scenario: ScenarioKind, plain: bool) -> Result<String, String> {
    const PARAM_VERSION: &str = "basel-ctp-ima-nmrf-cre54";
    let market = scenario_workstation_market(scenario);
    let scale = scenario_sensitivity_scale(scenario);
    let context = cli_frtb_context(&market, scenario, "USD", PARAM_VERSION);

    let ctp_drc = FrtbCtpDrcSpec {
        positions: vec![
            FrtbCtpPosition {
                position_id: "cdx-ig-eq-0-3".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: 0.0,
                    detachment: 0.03,
                    pool_notional: 100.0,
                    market_value: 22.0,
                    approach: SecTrancheCapitalApproach::SecIrba {
                        pool_segment: SecIrbaPoolSegment::Wholesale,
                        k_irb: 0.035 * scale,
                        pool_lgd: 0.45,
                        effective_pool_n: 125.0,
                        is_senior: false,
                        is_stc: false,
                    },
                },
            },
            FrtbCtpPosition {
                position_id: "cdx-ig-sr-7-100".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 1.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: 0.07,
                    detachment: 1.0,
                    pool_notional: 100.0,
                    market_value: 64.0,
                    approach: SecTrancheCapitalApproach::SecSa {
                        k_sa: 0.03 * scale,
                        delinquent_ratio_w: 0.0,
                        is_senior: true,
                        is_stc: false,
                        is_resecuritization: false,
                    },
                },
            },
        ],
    };

    let b1_factors = vec![
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.0,
            tranche_detachment: 0.03,
            name_id: "CDX.NA.IG".into(),
            tenor_years: 5.0,
            curve_id: "CDX.IG.5Y".into(),
        },
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.0,
            tranche_detachment: 1.0,
            name_id: "CDX.NA.IG".into(),
            tenor_years: 5.0,
            curve_id: "CDX.IG.5Y".into(),
        },
    ];
    let rw1 = csr_sec_ctp_default_risk_weight(1).map_err(|e| format!("{e:?}"))?;
    let corr1 = build_csr_sec_intra_corr_matrix(FrtbSecSbmRiskClass::CsrSecCtp, &b1_factors);
    let ctp_sbm = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![FrtbSecSbmBucket {
            bucket_id: 1,
            delta_sensitivities: vec![85.0 * scale, 30.0 * scale],
            delta_risk_weights: vec![rw1, rw1],
            vega_sensitivities: vec![6.0 * scale, 2.0 * scale],
            vega_risk_weights: vec![0.35, 0.35],
            curvature_up_pnl: vec![-2.4 * scale, -0.8 * scale],
            curvature_down_pnl: vec![-3.8 * scale, -1.1 * scale],
            curvature_shock_weights: vec![rw1, rw1],
            intra_bucket_corr: corr1,
            vega_intra_bucket_corr: None,
        }],
        custom_inter_bucket_corr: None,
    };

    let ctp_hedges = vec![FrtbCtpHedgeLotSpec {
        hedge_id: "cdx-ig-index-short".into(),
        unit_drc_positions: vec![FrtbCtpPosition {
            position_id: "ig-idx-overlay".into(),
            bucket_id: 1,
            pool_id: "CDX.NA.IG".into(),
            maturity_years: 1.0,
            instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                is_long: false,
                index_notional: 50.0,
                mtm_pnl: 0.0,
                lgd: 0.60,
                default_risk_weight: 0.02,
            },
        }],
        unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
            bucket_id: 1,
            delta_per_lot: vec![-35.0, -20.0],
            vega_per_lot: vec![-2.0, -1.0],
            curvature_up_pnl_per_lot: vec![0.9, 0.3],
            curvature_down_pnl_per_lot: vec![1.5, 0.5],
        }],
    }];

    let num_trades = 4;
    let num_scenarios = 20;
    let risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5] = std::array::from_fn(|rc| {
        std::array::from_fn(|lh| {
            std::array::from_fn(|pr| {
                let p_mult = match pr {
                    0 => 1.05 * scale,
                    1 => 0.95 * scale,
                    _ => 1.15 * scale,
                };
                (0..num_scenarios)
                    .map(|s| {
                        (0..num_trades)
                            .map(|m| {
                                let angle = (s as f64) * 0.31
                                    + (rc as f64) * 0.47
                                    + (lh as f64) * 0.19
                                    + (m as f64) * 0.73;
                                let tail_spike = if s < 2 { 0.75 } else { 0.0 };
                                p_mult * ((0.55 + 0.10 * (m as f64)) * angle.sin() + tail_spike)
                            })
                            .collect()
                    })
                    .collect()
            })
        })
    });

    let spec = FrtbCtpImaBnbSpec::<2> {
        context,
        ctp_drc,
        ctp_sbm,
        ctp_hedges,
        ctp_hedge_unit_costs: vec![0.15],
        num_trades,
        risk_class_blocks,
        desks: vec![
            FrtbImaDeskSpec {
                desk_id: "g10-rates-green".into(),
                plat_zone: PlatZone::Green,
                standalone_sa_capital: 68.0 * scale,
                drc_ima_contribution: 4.0 * scale,
                trade_indices: vec![0, 1],
            },
            FrtbImaDeskSpec {
                desk_id: "index-eq-amber".into(),
                plat_zone: PlatZone::Amber,
                standalone_sa_capital: 54.0 * scale,
                drc_ima_contribution: 3.0 * scale,
                trade_indices: vec![2, 3],
            },
        ],
        nmrf_options: vec![FrtbNmrfVendorOption {
            bucket_id: "nmrf-xccy-basis".into(),
            contribution: TradeNmrfContribution::NonIdiosyncratic(vec![5.0, 4.0, 2.5, 2.0]),
            modellable_imcc_impact_scale: 0.10,
            vendor_subscription_cost: 0.25,
        }],
        bank_wide_var_99_exceptions: 5,
        prior_59_days_imcc_ses: Some(vec![(11.0 * scale, 4.2 * scale); 59]),
        qccp: cli_qccp_spec(scale),
        axes: FrtbCtpImaBnbAxes {
            routes: vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
            ctp_hedge_lots: vec![vec![0.0], vec![1.0]],
            desk_ima_masks: vec![0b00, 0b01, 0b11],
            nmrf_subscription_masks: vec![0b0, 0b1],
            quote_hedges: vec![vec![0.0, 0.0], vec![0.10, 0.15]],
            client_account_routes: vec![None, Some(1)],
            default_fund_routes: vec![0, 1],
        },
        capital_cap: None,
    };

    let prepared = prepare_frtb_ctp_ima_bnb(&spec).map_err(|e| format!("{e:?}"))?;
    let report = solve_frtb_ctp_ima_bnb(&prepared).map_err(|e| format!("{e:?}"))?;
    let snap = FrtbCtpImaQuoteSnapshot::from_solved(&prepared, &report, market, scenario)
        .map_err(str::to_owned)?;
    Ok(format_panel_frame(
        "FRTB-CTP / FRTB-IMA / QCCP DESK",
        scenario,
        &snap.render_panel(),
        plain,
    ))
}

fn render_sa_cva_desk(scenario: ScenarioKind, plain: bool) -> Result<String, String> {
    let market = scenario_workstation_market(scenario);
    let scale = scenario_sensitivity_scale(scenario);
    let as_of = market.ref_date;
    let factor = SaCvaFactorV16 {
        factor_id: "equity".into(),
        risk_class: SaCvaRiskClassV16::Equity,
        risk_type: SaCvaRiskTypeV16::Delta,
        unit: SaCvaUnitV16::CashPerRelativeMove,
        component: SaCvaComponentV16::Spot,
        currency: None,
        bucket: 1,
        sector: Some(1),
        quality: None,
        tenor: SaCvaTenorV16::None,
        name_id: None,
        legal_group_id: None,
        index_series: None,
        qualified_index: false,
    };
    let ids = vec!["spot".into(), "vol".into()];
    let spec = SaCvaCollateralBnbSpecV16::<2> {
        context: SaCvaCollateralContextV16 {
            as_of,
            scenario_tag: format!("{scenario:?}"),
            reporting_currency: "CNY".into(),
            parameter_version: SA_CVA_PARAMETER_VERSION_V16.into(),
            quotes: ids
                .iter()
                .cloned()
                .zip([market.eq_spot, market.eq_vol * scale])
                .map(|(id, raw_value)| SaCvaQuoteCoordinateV16 {
                    id,
                    raw_value,
                    unit: 1.0,
                    display_bump: 0.01,
                })
                .collect(),
            graph: SaCvaScheduledGraphV16 {
                calibration: ConvertibleCurveQuoteSpecV14 {
                    as_of,
                    currency: ccb::Currency::Cny,
                    curves: vec![],
                    quote_ids: ids,
                    quote_units: vec![1.0; 2],
                    slots: vec![
                        ConvertibleCurveQuoteSlotV14::Spot {
                            equity_id: "spot".into(),
                        },
                        ConvertibleCurveQuoteSlotV14::Volatility {
                            factor_id: "vol".into(),
                            unit: BucketedVolQuoteUnitV14::DecimalLognormal,
                        },
                    ],
                },
                bootstrap: ConvertibleCurveBootstrapConfigV14 {
                    coordinate_brackets: vec![],
                    root_coordinate_tolerance: 1e-10,
                    residual_tolerance: 1e-10,
                    max_iterations: 100,
                    max_scaled_condition: 1e10,
                },
                curve_currencies: vec![],
                states: vec![
                    SaCvaStateNodeV16::Quote { coordinate: 0 },
                    SaCvaStateNodeV16::Quote { coordinate: 1 },
                ],
            },
            sa_cva: SaCvaSpecV16::new("CNY", vec![factor], vec![]),
            legal_sets: vec![SaCvaLegalSetV16 {
                id: "CSA".into(),
                counterparty: "bank".into(),
                own_party: "desk".into(),
                currency: "CNY".into(),
                governing_agreement: "ISDA".into(),
                ccr_risk_weight: 0.0,
                ba_sector: BaCvaSectorV16::Financial,
                quality: SaCvaQualityV16::InvestmentGrade,
                maturity: 2.0,
                margined: true,
                mpor_years: 0.04,
                threshold: 0.0,
                mta: 0.0,
                nica: 0.0,
                collateral_cap: 10_000.0,
            }],
            units: vec![SaCvaUnitV16Model {
                id: "trade".into(),
                legal_set: "CSA".into(),
                lots: 1,
                face: 1_000.0,
                maturity: 2.0,
                asset_class: SaCcrAssetClass::Fx {
                    pair: "CNY/USD".into(),
                },
                is_long: true,
                option: None,
                mtm: SaCvaAnalyticValueV16::constant(20.0 * scale),
                accounting_cva: SaCvaAnalyticValueV16::constant(1.0 * scale),
                accounting_dva: SaCvaAnalyticValueV16::constant(0.1),
                sensitivities: vec![(
                    "equity".into(),
                    SaCvaAnalyticValueV16(vec![SaCvaAnalyticTermV16 {
                        coefficient: scale,
                        powers: vec![(0, 1), (1, 2)],
                    }]),
                )],
                market_rwa: SaCvaAnalyticValueV16::constant(5.0 * scale),
            }],
            hedges: vec![],
            assets: vec![],
            transformation: None,
            novation: None,
            domain: SaCvaDecisionDomainV16::default(),
            economics: SaCvaEconomicsV16 {
                profile: RegulatoryProfileV15::BaselIII2023,
                collateral_profile: CollateralProfileV16::BaselIII2023,
                capital_ratio: 0.08,
                discounted_hurdle_annuity: 0.3,
                funding_annuity: 0.01,
                im_funding_annuity: 0.02,
                capital_cap: 10_000.0,
                im_cap: 10_000.0,
                im_model: CheckedSensitivityImModel::new(
                    vec![SensitivityImFactor {
                        id: "equity".into(),
                        risk_weight: 0.1,
                        concentration_threshold: None,
                    }],
                    &[vec![1.0]],
                )
                .map_err(|e| format!("{e:?}"))?,
                im_version: "sensitivity IM proxy".into(),
                unallocated_market_rwa: SaCvaAnalyticValueV16::constant(10.0),
                repriced_curvature: false,
            },
        },
    };
    let prepared = prepare_sa_cva_collateral_grid_v16(&spec).map_err(|e| format!("{e:?}"))?;
    let report = solve_sa_cva_collateral_bnb_v16(&prepared, 1).map_err(|e| format!("{e:?}"))?;
    let snap = SaCvaQuoteSnapshotV16::from_report(&prepared, &report, market, scenario)
        .map_err(str::to_owned)?;
    Ok(format_panel_frame(
        "MAR50 SA-CVA / COLLATERAL DESK",
        scenario,
        &snap.render_panel(),
        plain,
    ))
}
