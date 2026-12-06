//! Extended R11 statistical timing and hard numerical-parity benchmark suites
//! covering OREAnalytics CRIF ISDA SIMM v2.8, computation-graph reverse-mode AAD XVA,
//! cached `Dual2` Taylor P&L explain + Zero-to-Par conversion, multi-leg Bermudan LGM
//! convolution vs Crank–Nicolson FD, and analytic Jamshidian vs pathwise MC RPA.
//!
//! These 5 suites extend [`crate::extended_parity_suite_registry`] from 5 to 10 suites
//! while leaving the frozen 210-suite [`crate::benchmark_suite_registry`] untouched.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;

use crate::harness::{
    BenchConfig, ComparisonRow, configured_counts, def_ordered_forwarders, patch_row_parity,
    run_comparison_ordered, zero_sample_row,
};
use ql_ad::{Real, TapeScope};
use ql_credit::{
    RiskParticipationAgreement, RpaEngineConfig, RpaModel, RpaOptionExpiryPosition,
    RpaUnderlyingCashflow, SurvivalProbabilityCurve, try_price_rpa,
};
use ql_curves::{
    DepositInstrument, DiscountCurve, DiscountedIrsMultiHelper, FlatForwardCurve,
    GlobalBootstrapOptions, IrsSwapInstrument, MultiCurveHelper, MultiCurveSystem,
    OisSwapInstrument, SingleCurveMultiAdapter, YieldTermStructure,
};
use ql_instruments::SwapType;
use ql_math::PhiloxRng;
use ql_mc::QuantLibBurleySobol;
use ql_models::IrLgm1fParametrization;
use ql_portfolio::{
    MultiCurveGroupSpec, MultiCurveInstrument, MultiCurveMarketSnapshot, MultiCurvePortfolioDag,
    MultiCurveTrade, ParCurveInstrument, ParJacobianRegularization, PnlExplainEngine,
    XccyLegKind as DagXccyLegKind, XccyLegSpec, ZeroToParConverter, discount_to_zero_sensitivities,
    snapshot_factor_vector,
};
use ql_rates::{
    DatedMultiLegOption, LgmConvolutionInterpolation, LgmConvolutionQuadrature,
    LgmConvolutionSolver, LgmFdSolver, MultiLegCashflow, MultiLegExercise, MultiLegRebate,
    MultiLegSpec,
};
use ql_time::{Date, DayCounter, Frequency, Period};
use ql_xva::{
    CamConstNotionalXccyFixedFloat, CamFxForward, CamPathGenerator, CamVanillaSwap, CgXvaConfig,
    CgXvaEngine, CgXvaGradientBundle, CgXvaHazardCurveSpec, CgXvaMarketInputs, CgXvaTradeSpec,
    CgXvaZeroCurveSpec, CrifRecord, CrifRiskType, CrifSimmSideReport, SimmProductClass,
    SimmVersion, XccyLegKind as CamXccyLegKind, try_evaluate_crif_simm_portfolio,
};

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).expect("valid calendar date")
}

// ============================================================================
// Suite 1: ISDA SIMM v2.8 Multi-Risk-Class CRIF Aggregation
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CanonicalCrifKey {
    pc: SimmProductClass,
    rt: CrifRiskType,
    bucket: String,
    qualifier: String,
    label1: String,
    label2: String,
}

fn norm_ccy(ccy: &str) -> String {
    let u = ccy.trim().to_ascii_uppercase();
    if u == "CNH" { "CNY".into() } else { u }
}

fn norm_fx_pair(pair: &str) -> String {
    let t = pair.trim().to_ascii_uppercase();
    let (r1, r2) = if t.len() == 7 {
        (&t[..3], &t[4..7])
    } else {
        (&t[..3], &t[3..6])
    };
    let (c1, c2) = (norm_ccy(r1), norm_ccy(r2));
    if c1 <= c2 {
        format!("{c1}{c2}")
    } else {
        format!("{c2}{c1}")
    }
}

fn norm_ir_bucket(ccy: &str, explicit: &str) -> String {
    let t = explicit.trim();
    if !t.is_empty() {
        return t.to_string();
    }
    match ccy {
        "USD" | "EUR" | "GBP" | "AUD" | "CAD" | "CHF" | "DKK" | "HKD" | "KRW" | "NOK" | "NZD"
        | "SEK" | "SGD" | "TWD" => "1".into(),
        "JPY" => "2".into(),
        _ => "3".into(),
    }
}

/// Pre-buckets raw trade-level CRIF records into canonical netted records in `calc_ccy`,
/// preserving per-key sequential accumulation order for bit-exact SIMM parity.
fn prebucket_crif_in_calc_ccy(
    raw: &[CrifRecord<f64>],
    calc_ccy: &str,
    fx_map: &BTreeMap<String, f64>,
) -> Vec<CrifRecord<f64>> {
    use CrifRiskType as R;
    let calc_u = calc_ccy.trim().to_ascii_uppercase();
    let fx_of = |c: &str| -> f64 {
        let t = c.trim();
        if t.eq_ignore_ascii_case(&calc_u) {
            1.0
        } else {
            fx_map
                .get(t)
                .or_else(|| fx_map.get(&t.to_ascii_uppercase()))
                .copied()
                .expect("FX rate")
        }
    };

    let mut sensis: BTreeMap<CanonicalCrifKey, f64> = BTreeMap::new();
    let mut notionals: BTreeMap<String, f64> = BTreeMap::new();
    let mut factors: BTreeMap<String, f64> = BTreeMap::new();
    let mut fixed_addon = 0.0_f64;

    for rec in raw {
        match rec.risk_type {
            R::PV | R::ProductClassMultiplier => continue,
            R::AddOnNotionalFactor => {
                factors
                    .entry(rec.qualifier.trim().to_string())
                    .or_insert(rec.amount);
            }
            R::Notional => {
                *notionals
                    .entry(rec.qualifier.trim().to_string())
                    .or_insert(0.0) += rec.amount.abs() * fx_of(&rec.amount_ccy);
            }
            R::AddOnFixedAmount => fixed_addon += rec.amount * fx_of(&rec.amount_ccy),
            rt => {
                let qualifier = match rt {
                    R::IRCurve
                    | R::XCcyBasis
                    | R::Inflation
                    | R::IRVol
                    | R::InflationVol
                    | R::FX => norm_ccy(&rec.qualifier),
                    R::FXVol => norm_fx_pair(&rec.qualifier),
                    _ => rec.qualifier.trim().to_string(),
                };
                let bucket = match rt {
                    R::IRCurve => norm_ir_bucket(&qualifier, &rec.bucket),
                    R::XCcyBasis
                    | R::Inflation
                    | R::IRVol
                    | R::InflationVol
                    | R::FX
                    | R::FXVol
                    | R::BaseCorr => String::new(),
                    _ if rec.bucket.trim().eq_ignore_ascii_case("residual") => "Residual".into(),
                    _ => rec.bucket.trim().to_string(),
                };
                let has_l1 = matches!(
                    rt,
                    R::IRCurve
                        | R::IRVol
                        | R::InflationVol
                        | R::CreditQ
                        | R::CreditVol
                        | R::CreditNonQ
                        | R::CreditVolNonQ
                        | R::EquityVol
                        | R::CommodityVol
                        | R::FXVol
                );
                let has_l2 = matches!(
                    rt,
                    R::IRCurve | R::CreditQ | R::CreditNonQ | R::CreditVolNonQ
                );
                let key = CanonicalCrifKey {
                    pc: rec.product_class,
                    rt,
                    bucket,
                    qualifier,
                    label1: if has_l1 {
                        rec.label1.trim().to_ascii_lowercase()
                    } else {
                        String::new()
                    },
                    label2: if has_l2 {
                        rec.label2.trim().to_ascii_lowercase()
                    } else {
                        String::new()
                    },
                };
                *sensis.entry(key).or_insert(0.0) += rec.amount * fx_of(&rec.amount_ccy);
            }
        }
    }

    let mut out = Vec::with_capacity(sensis.len() + notionals.len() + factors.len() + 1);
    for (k, amt) in sensis {
        out.push(CrifRecord::new(
            "NET",
            k.pc,
            k.rt,
            k.qualifier,
            k.bucket,
            k.label1,
            k.label2,
            &calc_u,
            amt,
        ));
    }
    for (q, f) in factors {
        out.push(CrifRecord::new(
            "NET",
            SimmProductClass::RatesFx,
            R::AddOnNotionalFactor,
            q,
            "",
            "",
            "",
            "",
            f,
        ));
    }
    for (q, n) in notionals {
        out.push(CrifRecord::new(
            "NET",
            SimmProductClass::RatesFx,
            R::Notional,
            q,
            "",
            "",
            "",
            &calc_u,
            n,
        ));
    }
    if fixed_addon != 0.0 {
        out.push(CrifRecord::new(
            "NET",
            SimmProductClass::RatesFx,
            R::AddOnFixedAmount,
            "",
            "",
            "",
            "",
            &calc_u,
            fixed_addon,
        ));
    }
    out
}

fn build_simm_v28_raw_portfolio(wide: bool) -> (Vec<CrifRecord<f64>>, BTreeMap<String, f64>) {
    use CrifRiskType as R;
    use SimmProductClass as P;
    let fx_usd = BTreeMap::from([
        ("EUR".into(), 1.10),
        ("GBP".into(), 1.28),
        ("JPY".into(), 1.0 / 150.0),
        ("CHF".into(), 1.12),
    ]);
    let n_trades = if wide { 360usize } else { 140usize };
    let ir_ccys = ["USD", "EUR", "GBP", "JPY"];
    let ir_tenors = ["6m", "1y", "2y", "5y", "10y", "20y"];
    let vol_tenors = ["6m", "1y", "2y", "5y"];
    let cr_iss = [
        ("CORP_IG_A", "1", "5y"),
        ("CORP_IG_B", "2", "5y"),
        ("FIN_IG_C", "4", "3y"),
        ("SOV_EM_D", "7", "10y"),
    ];
    let eq_iss = [
        ("EQ_TECH_1", "5"),
        ("EQ_FIN_2", "6"),
        ("EQ_IND_3", "7"),
        ("EQ_IDX_4", "11"),
        ("EQ_VOL_5", "12"),
    ];
    let cm_iss = [
        ("WTI_CRUDE", "2"),
        ("NAT_GAS", "4"),
        ("GOLD_SPOT", "11"),
        ("COPPER_LME", "10"),
    ];
    let fx_pairs = ["EURUSD", "EUR/USD", "GBPUSD", "USDJPY", "USDCHF"];

    let mut records = Vec::with_capacity(n_trades * 15);
    records.push(CrifRecord::new(
        "PARAM",
        P::RatesFx,
        R::AddOnNotionalFactor,
        "STRUCT_OVERLAY",
        "",
        "",
        "",
        "",
        1.5,
    ));

    for t in 0..n_trades {
        let tid = format!("TRD_{t:04}");
        let s = if t % 3 == 0 { -1.0 } else { 1.0 };
        let ccy = ir_ccys[t % 4];
        let sc = if ccy == "JPY" { 150.0 } else { 1.0 };
        let boost = if ccy == "USD" { 8_500_000.0 } else { 950_000.0 };
        let sub = if t % 2 == 0 { "OIS" } else { "Libor3m" };
        let (ci, cb, ct) = cr_iss[t % 4];
        let (en, eb) = eq_iss[t % 5];
        let (mn, mb) = cm_iss[t % 4];
        let (ta, tb) = (ir_tenors[t % 6], ir_tenors[(t + 2) % 6]);
        let (v0, v1, v2) = (
            vol_tenors[t % 4],
            vol_tenors[(t + 1) % 4],
            vol_tenors[(t + 2) % 4],
        );
        let a_fx = s * (180_000.0 + 5_000.0 * ((t % 11) as f64));
        let a_cr = 32_000.0 + 1_100.0 * ((t % 9) as f64);
        let a_eq = s * (95_000.0 + 3_200.0 * ((t % 7) as f64));
        let a_cm = s * (70_000.0 + 2_100.0 * ((t % 5) as f64));

        let mut loc = |rt, q: &str, l1: &str, l2: &str, a: f64| {
            records.push(CrifRecord::new(&tid, P::RatesFx, rt, q, "", l1, l2, ccy, a));
        };
        loc(
            R::IRCurve,
            ccy,
            ta,
            sub,
            (boost + 12_500.0 * ((t % 17) as f64)) * sc,
        );
        loc(
            R::IRCurve,
            ccy,
            tb,
            "OIS",
            s * (420_000.0 + 7_500.0 * ((t % 13) as f64)) * sc,
        );
        loc(R::Inflation, ccy, "", "", s * 45_000.0 * sc);
        loc(R::PV, "", "", "", s * 25_000.0 * sc);
        if t % 6 == 0 {
            loc(R::Notional, "STRUCT_OVERLAY", "", "", s * 150_000.0 * sc);
        }

        let mut usd = |pc, rt, q: &str, b: &str, l1: &str, l2: &str, a: f64| {
            records.push(CrifRecord::new(&tid, pc, rt, q, b, l1, l2, "USD", a));
        };
        usd(P::RatesFx, R::XCcyBasis, ccy, "", "", "", s * 28_000.0);
        usd(
            P::RatesFx,
            R::IRVol,
            ccy,
            "",
            v0,
            "",
            115_000.0 + s * 25_000.0,
        );
        usd(P::RatesFx, R::FX, ir_ccys[(t % 3) + 1], "", "", "", a_fx);
        usd(
            P::RatesFx,
            R::FXVol,
            fx_pairs[t % 5],
            "",
            v1,
            "",
            65_000.0 + s * 15_000.0,
        );
        usd(P::Credit, R::CreditQ, ci, cb, ct, "senior", a_cr);
        usd(
            P::Credit,
            R::CreditVol,
            ci,
            cb,
            "5y",
            "",
            18_000.0 + s * 4_500.0,
        );
        usd(P::Equity, R::Equity, en, eb, "", "", a_eq);
        usd(
            P::Equity,
            R::EquityVol,
            en,
            eb,
            v0,
            "",
            38_000.0 + s * 8_000.0,
        );
        usd(P::Commodity, R::Commodity, mn, mb, "", "", a_cm);
        usd(
            P::Commodity,
            R::CommodityVol,
            mn,
            mb,
            v2,
            "",
            27_000.0 + s * 5_000.0,
        );
        if t % 4 == 0 {
            usd(P::RatesFx, R::InflationVol, "USD", "", "2y", "", 42_000.0);
        }
        if t % 5 == 0 {
            usd(P::Credit, R::BaseCorr, "CDX_IG", "", "3%", "", 22_000.0);
            usd(
                P::Credit,
                R::CreditNonQ,
                "CMBX_AAA",
                "1",
                "5y",
                "CMBX",
                9_500.0,
            );
            usd(
                P::Credit,
                R::CreditVolNonQ,
                "CMBX_AAA",
                "1",
                "5y",
                "CMBX",
                6_000.0,
            );
        }
        if t % 6 == 0 {
            usd(P::RatesFx, R::AddOnFixedAmount, "", "", "", "", 2_500.0);
        }
    }
    (records, fx_usd)
}

#[derive(Default, Clone)]
struct SimmBatchTrace {
    call_im: Vec<f64>,
    post_im: Vec<f64>,
    product_base_margins: Vec<f64>,
    risk_class_totals: Vec<f64>,
}

impl SimmBatchTrace {
    fn record(&mut self, call: &CrifSimmSideReport<f64>, post: &CrifSimmSideReport<f64>) {
        self.call_im.push(call.total_im);
        self.post_im.push(post.total_im);
        for rep in call.product_classes.values() {
            self.product_base_margins.push(rep.base_margin);
            self.risk_class_totals.extend_from_slice(&[
                rep.interest_rate.total,
                rep.credit_qualifying.total,
                rep.credit_non_qualifying.total,
                rep.equity.total,
                rep.commodity.total,
                rep.fx.total,
            ]);
        }
    }

    fn summary(&self) -> f64 {
        self.call_im
            .iter()
            .zip(&self.post_im)
            .enumerate()
            .map(|(i, (&c, &p))| (1.0 + 0.05 * (i as f64)) * (c + p) * 1e-6)
            .sum()
    }
}

fn push_pcm_rows(buf: &mut Vec<CrifRecord<f64>>, mults: &[f64; 4]) {
    let labels = [
        (SimmProductClass::RatesFx, "RatesFX"),
        (SimmProductClass::Credit, "Credit"),
        (SimmProductClass::Equity, "Equity"),
        (SimmProductClass::Commodity, "Commodity"),
    ];
    for (idx, &(pc, lbl)) in labels.iter().enumerate() {
        buf.push(CrifRecord::new(
            "PCM",
            pc,
            CrifRiskType::ProductClassMultiplier,
            lbl,
            "",
            "",
            "",
            "",
            mults[idx],
        ));
    }
}

pub fn benchmark_crif_simm_v28_portfolio_aggregation_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r11_01_crif_simm_v28_portfolio_aggregation";
    let desc = "ISDA SIMM v2.8 multi-risk-class CRIF aggregation: repeated raw per-trade bucket reconstruction vs pre-bucketed canonical netted CRIF";
    let tol = 1e-12;
    let (warmup_iters, samples) = configured_counts(1, 5);
    if samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let (raw_records, fx_usd) = build_simm_v28_raw_portfolio(wide);
    let overlays: Vec<[f64; 4]> = if wide {
        vec![
            [1.00, 1.00, 1.00, 1.00],
            [1.08, 1.05, 1.00, 1.00],
            [1.15, 1.10, 1.05, 1.00],
            [1.20, 1.12, 1.08, 1.05],
            [1.25, 1.15, 1.10, 1.08],
            [1.30, 1.20, 1.15, 1.10],
        ]
    } else {
        vec![
            [1.00, 1.00, 1.00, 1.00],
            [1.10, 1.05, 1.00, 1.00],
            [1.20, 1.12, 1.08, 1.04],
            [1.30, 1.18, 1.12, 1.08],
        ]
    };

    let last_base = RefCell::new(SimmBatchTrace::default());
    let last_sota = RefCell::new(SimmBatchTrace::default());

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let raw = black_box(raw_records.as_slice());
            let mut trace = SimmBatchTrace::default();
            let mut buf = Vec::with_capacity(raw.len() + 4);
            for mults in &overlays {
                buf.clear();
                buf.extend_from_slice(raw);
                push_pcm_rows(&mut buf, mults);
                let rep = try_evaluate_crif_simm_portfolio(&buf, SimmVersion::V2_8, "USD", &fx_usd)
                    .expect("baseline SIMM v2.8");
                trace.record(&rep.call, &rep.post);
            }
            let summary = trace.summary();
            *last_base.borrow_mut() = trace;
            summary
        },
        || {
            let raw = black_box(raw_records.as_slice());
            let mut pre = prebucket_crif_in_calc_ccy(raw, "USD", &fx_usd);
            let base_len = pre.len();
            let mut trace = SimmBatchTrace::default();
            for mults in &overlays {
                pre.truncate(base_len);
                push_pcm_rows(&mut pre, mults);
                let rep = try_evaluate_crif_simm_portfolio(&pre, SimmVersion::V2_8, "USD", &fx_usd)
                    .expect("SOTA pre-bucketed SIMM v2.8");
                trace.record(&rep.call, &rep.post);
            }
            let summary = trace.summary();
            *last_sota.borrow_mut() = trace;
            summary
        },
    );

    let base = last_base.into_inner();
    let sota = last_sota.into_inner();
    assert_eq!(base.call_im.len(), overlays.len());
    assert_eq!(sota.call_im.len(), overlays.len());
    assert!(
        (sota.call_im[0] - sota.post_im[0]).abs() > 1.0,
        "SIMM v2.8 curvature must distinguish Call ({}) vs Post ({})",
        sota.call_im[0],
        sota.post_im[0]
    );

    let mut max_diff = 0.0_f64;
    for (a, b) in sota
        .call_im
        .iter()
        .zip(&base.call_im)
        .chain(sota.post_im.iter().zip(&base.post_im))
        .chain(
            sota.product_base_margins
                .iter()
                .zip(&base.product_base_margins),
        )
        .chain(sota.risk_class_totals.iter().zip(&base.risk_class_totals))
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Suite 1 SIMM bit mismatch: {a:.17e} vs {b:.17e}"
        );
        max_diff = max_diff.max((a - b).abs());
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 2: Computation-Graph XVA Reverse-Mode AAD Netting-Set Greeks
// ============================================================================

fn flatten_cg_gradients(bundle: &CgXvaGradientBundle) -> Vec<f64> {
    let mut out = Vec::with_capacity(32);
    for row in &bundle.d_zero_rates {
        out.extend_from_slice(row);
    }
    out.extend_from_slice(&bundle.d_fx_spots);
    out.extend_from_slice(&bundle.d_cpty_hazard_rates);
    out.extend_from_slice(&bundle.d_own_hazard_rates);
    out.extend_from_slice(&[
        bundle.d_funding_borrow_spread,
        bundle.d_funding_lend_spread,
        bundle.d_im_funding_spread,
    ]);
    out
}

#[derive(Default, Clone)]
struct CgXvaGreeksOutput {
    cva: f64,
    total_xva: f64,
    cva_grads: Vec<f64>,
    total_xva_grads: Vec<f64>,
    tape_ops: usize,
}

impl CgXvaGreeksOutput {
    fn summary(&self) -> f64 {
        let n = self.cva_grads.len().max(1) as f64;
        self.cva
            + self.total_xva
            + self
                .cva_grads
                .iter()
                .zip(&self.total_xva_grads)
                .enumerate()
                .map(|(i, (&gc, &gt))| ((1.0 + 0.03 * (i as f64)) / n) * (gc + gt) * 1e-2)
                .sum::<f64>()
    }
}

fn build_cg_xva_fixture(wide: bool) -> (CgXvaMarketInputs<f64>, Vec<CgXvaTradeSpec>, Vec<f64>) {
    let (pillars, usd_z, eur_z, gbp_z) = if wide {
        (
            vec![0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.043, 0.041, 0.039, 0.038, 0.0375, 0.037],
            vec![0.029, 0.028, 0.027, 0.0265, 0.026, 0.0255],
            vec![0.046, 0.044, 0.042, 0.041, 0.0405, 0.040],
        )
    } else {
        (
            vec![0.5, 1.0, 2.0, 3.0, 5.0],
            vec![0.043, 0.041, 0.039, 0.038, 0.037],
            vec![0.029, 0.028, 0.027, 0.026, 0.0255],
            vec![0.046, 0.044, 0.042, 0.041, 0.040],
        )
    };
    let zc = |ccy: &str, zero_rates: Vec<f64>| CgXvaZeroCurveSpec {
        ccy: ccy.into(),
        pillar_times: pillars.clone(),
        zero_rates,
    };
    let market = CgXvaMarketInputs {
        reference_date: ymd(2026, 2, 2),
        zero_curves: vec![zc("USD", usd_z), zc("EUR", eur_z), zc("GBP", gbp_z)],
        ir_reversions: vec![0.05, 0.04, 0.045],
        ir_vols: vec![0.010, 0.009, 0.011],
        fx_spots: vec![1.10, 1.27],
        fx_vols: vec![0.10, 0.095],
        correlation: vec![
            vec![1.00, 0.45, 0.40, -0.20, -0.15],
            vec![0.45, 1.00, 0.55, 0.25, 0.10],
            vec![0.40, 0.55, 1.00, 0.12, 0.22],
            vec![-0.20, 0.25, 0.12, 1.00, 0.48],
            vec![-0.15, 0.10, 0.22, 0.48, 1.00],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0, 3.0, 5.0],
            hazard_rates: vec![0.015, 0.019, 0.023, 0.027],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 2.0, 3.0, 5.0],
            hazard_rates: vec![0.008, 0.010, 0.012, 0.014],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.0065,
        funding_lend_spread: 0.0032,
        im_funding_spread: 0.0048,
        csa_threshold: None,
    };

    let swap = |ccy_idx, notional, fixed_rate, years: usize, is_payer| {
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx,
            notional,
            fixed_rate,
            start_time: 0.0,
            payment_times: (1..=years).map(|k| k as f64).collect(),
            accruals: vec![1.0; years],
            is_payer,
        })
    };
    // Notionals in $M so XVA & sensitivities are O(0.01..5.0) for tight absolute parity.
    let trades = vec![
        swap(0, 5.0, 0.033, 4, true),
        swap(1, 3.0, 0.031, 3, false),
        swap(2, 2.5, 0.040, 4, true),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2.0, 1.115, 2.0, true)),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(2, 1.5, 1.285, 1.5, false)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 3.3,
            foreign_notional: 3.0,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            domestic_leg: CamXccyLegKind::Floating { spread: 0.001 },
            foreign_leg: CamXccyLegKind::Fixed { rate: 0.028 },
            receive_foreign_leg: true,
            exchange_initial_notional: false,
            exchange_final_notional: true,
        }),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 2,
            domestic_notional: 2.54,
            foreign_notional: 2.0,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0],
            accruals: vec![1.0, 1.0, 1.0, 1.0],
            domestic_leg: CamXccyLegKind::Fixed { rate: 0.039 },
            foreign_leg: CamXccyLegKind::Floating { spread: 0.0015 },
            receive_foreign_leg: false,
            exchange_initial_notional: false,
            exchange_final_notional: true,
        }),
    ];
    (market, trades, vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
}

pub fn benchmark_cg_xva_reverse_aad_netting_set_greeks_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r11_02_cg_xva_reverse_aad_netting_set_greeks";
    let desc = "CgXvaEngine netting-set CVA & Total-XVA Greeks: 2*N central-FD MC bump-and-revalue vs single-pass ArenaTape reverse-mode AAD";
    let tol = 1e-4;
    let (warmup_iters, samples) = configured_counts(1, 5);
    if samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let (market, trades, exposure_times) = build_cg_xva_fixture(wide);
    let engine = CgXvaEngine::new(
        CgXvaConfig::default()
            .with_paths(if wide { 128 } else { 64 })
            .with_seed(0x2026_1102)
            .with_path_generator(CamPathGenerator::PhiloxAntithetic)
            .with_mpor_years(10.0 / 252.0),
    );
    let h = 1e-6_f64;

    let last_fd = RefCell::new(CgXvaGreeksOutput::default());
    let last_aad = RefCell::new(CgXvaGreeksOutput::default());

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let m0 = black_box(&market);
            let base = engine
                .try_evaluate_cg_xva(m0, &trades, &exposure_times)
                .expect("primal CG XVA");
            let mut m_buf = m0.clone();
            let (mut cva_grads, mut tot_grads) = (Vec::with_capacity(32), Vec::with_capacity(32));

            let mut bump =
                |m: &mut CgXvaMarketInputs<f64>,
                 apply: &mut dyn FnMut(&mut CgXvaMarketInputs<f64>, f64)| {
                    apply(m, h);
                    let up = engine
                        .try_evaluate_cg_xva(m, &trades, &exposure_times)
                        .expect("FD up");
                    apply(m, -2.0 * h);
                    let dn = engine
                        .try_evaluate_cg_xva(m, &trades, &exposure_times)
                        .expect("FD dn");
                    apply(m, h);
                    cva_grads.push((up.cva - dn.cva) / (2.0 * h));
                    tot_grads.push((up.total_xva - dn.total_xva) / (2.0 * h));
                };
            for c in 0..m0.zero_curves.len() {
                for j in 0..m0.zero_curves[c].zero_rates.len() {
                    bump(&mut m_buf, &mut |m, d| m.zero_curves[c].zero_rates[j] += d);
                }
            }
            for f in 0..m0.fx_spots.len() {
                bump(&mut m_buf, &mut |m, d| m.fx_spots[f] += d);
            }
            for j in 0..m0.cpty_hazard.hazard_rates.len() {
                bump(&mut m_buf, &mut |m, d| m.cpty_hazard.hazard_rates[j] += d);
            }
            for j in 0..m0.own_hazard.hazard_rates.len() {
                bump(&mut m_buf, &mut |m, d| m.own_hazard.hazard_rates[j] += d);
            }
            bump(&mut m_buf, &mut |m, d| m.funding_borrow_spread += d);
            bump(&mut m_buf, &mut |m, d| m.funding_lend_spread += d);
            bump(&mut m_buf, &mut |m, d| m.im_funding_spread += d);

            let out = CgXvaGreeksOutput {
                cva: base.cva,
                total_xva: base.total_xva,
                cva_grads,
                total_xva_grads: tot_grads,
                tape_ops: 0,
            };
            let summary = out.summary();
            *last_fd.borrow_mut() = out;
            summary
        },
        || {
            let rep = engine
                .try_compute_cg_xva_aad_greeks(black_box(&market), &trades, &exposure_times)
                .expect("reverse-mode AAD CG XVA");
            let out = CgXvaGreeksOutput {
                cva: rep.valuation.cva,
                total_xva: rep.valuation.total_xva,
                cva_grads: flatten_cg_gradients(&rep.cva_gradients),
                total_xva_grads: flatten_cg_gradients(&rep.total_xva_gradients),
                tape_ops: rep.tape_ops,
            };
            let summary = out.summary();
            *last_aad.borrow_mut() = out;
            summary
        },
    );

    let fd = last_fd.into_inner();
    let aad = last_aad.into_inner();
    assert!(aad.tape_ops > 0, "AAD sweep must record ArenaTape ops");
    assert_eq!(fd.cva_grads.len(), aad.cva_grads.len());

    let mut max_diff = (fd.cva - aad.cva)
        .abs()
        .max((fd.total_xva - aad.total_xva).abs());
    assert!(
        max_diff < 1e-12,
        "Suite 2 primal CVA/TotalXVA mismatch: {max_diff:.3e}"
    );
    for i in 0..fd.cva_grads.len() {
        let dc = (fd.cva_grads[i] - aad.cva_grads[i]).abs();
        let dt = (fd.total_xva_grads[i] - aad.total_xva_grads[i]).abs();
        assert!(
            dc < tol && dt < tol,
            "Suite 2 grad[{i}] mismatch: dc={dc:.3e}, dt={dt:.3e}"
        );
        max_diff = max_diff.max(dc).max(dt);
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 3: Cached Dual2 Hessian Historical Taylor P&L + Zero-to-Par Conversion
// ============================================================================

fn tight_bootstrap_opts() -> GlobalBootstrapOptions {
    GlobalBootstrapOptions {
        accuracy: 1e-14,
        ..GlobalBootstrapOptions::default()
    }
}

fn build_usd_dual_curve_system(as_of: Date, q: &[f64; 5]) -> MultiCurveSystem {
    let dc = DayCounter::Act365Fixed;
    let (m6, y1, y2) = (
        as_of.add_period(Period::Months(6), false),
        as_of.add_period(Period::Years(1), false),
        as_of.add_period(Period::Years(2), false),
    );
    let ois = |end, fixed_rate| {
        Arc::new(SingleCurveMultiAdapter::from_owned(
            0,
            OisSwapInstrument {
                start: as_of,
                end,
                fixed_rate,
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )) as Arc<dyn MultiCurveHelper>
    };
    let irs = |end, fixed_rate| {
        Arc::new(
            DiscountedIrsMultiHelper::new(
                1,
                0,
                IrsSwapInstrument {
                    start: as_of,
                    end,
                    fixed_rate,
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
            )
            .with_float_leg(Frequency::Quarterly, dc.clone())
            .with_curve_day_counter(dc.clone()),
        ) as Arc<dyn MultiCurveHelper>
    };
    let helpers: Vec<Arc<dyn MultiCurveHelper>> = vec![
        Arc::new(SingleCurveMultiAdapter::from_owned(
            0,
            DepositInstrument::new(as_of, m6, q[0], dc.clone()),
        )),
        ois(y1, q[1]),
        ois(y2, q[2]),
        irs(y1, q[3]),
        irs(y2, q[4]),
    ];
    MultiCurveSystem::from_helpers_with_options(as_of, 2, &helpers, &tight_bootstrap_opts())
        .expect("USD dual-curve bootstrap")
}

fn usd_par_curve_instruments(as_of: Date) -> Vec<ParCurveInstrument> {
    let dc = DayCounter::Act365Fixed;
    let (m6, y1, y2) = (
        as_of.add_period(Period::Months(6), false),
        as_of.add_period(Period::Years(1), false),
        as_of.add_period(Period::Years(2), false),
    );
    let irs = |end| {
        ParCurveInstrument::dual_curve_irs(
            1,
            0,
            as_of,
            end,
            Frequency::Annual,
            dc.clone(),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        )
    };
    vec![
        ParCurveInstrument::deposit(0, as_of, m6, dc.clone()),
        ParCurveInstrument::ois(0, as_of, y1, Frequency::Annual, dc.clone()),
        ParCurveInstrument::ois(0, as_of, y2, Frequency::Annual, dc.clone()),
        irs(y1),
        irs(y2),
    ]
}

fn price_usd_dual_curve_benchmark_swap<T: Real>(
    disc: &DiscountCurve<T>,
    proj: &DiscountCurve<T>,
    as_of: Date,
) -> T {
    let dc = DayCounter::Act365Fixed;
    let end = as_of.add_period(Period::Months(21), false);
    let (mut fixed_pv, mut prev) = (T::zero(), as_of);
    while prev < end {
        let next = prev.add_period(Period::Months(6), false).min(end);
        fixed_pv += disc.discount_factor(dc.year_fraction(as_of, next, None, None))
            * (10.0 * 0.0445 * dc.year_fraction(prev, next, None, None));
        prev = next;
    }
    let (mut float_pv, mut prev_f) = (T::zero(), as_of);
    while prev_f < end {
        let next_f = prev_f.add_period(Period::Months(3), false).min(end);
        let t1 = dc.year_fraction(as_of, prev_f, None, None);
        let t2 = dc.year_fraction(as_of, next_f, None, None);
        float_pv += (proj.discount_factor(t1) / proj.discount_factor(t2) - T::one())
            * disc.discount_factor(t2)
            * 10.0;
        prev_f = next_f;
    }
    float_pv - fixed_pv
}

fn build_r11_pnl_snapshot(as_of: Date) -> MultiCurveMarketSnapshot {
    let dc = DayCounter::Act365Fixed;
    let opts = tight_bootstrap_opts();
    let (m6, y1, y2) = (
        as_of.add_period(Period::Months(6), false),
        as_of.add_period(Period::Years(1), false),
        as_of.add_period(Period::Years(2), false),
    );
    let dep = || MultiCurveInstrument::Deposit {
        curve_idx: 0,
        start: as_of,
        end: m6,
        day_counter: dc.clone(),
    };
    let ois = |end| MultiCurveInstrument::OisSwap {
        curve_idx: 0,
        start: as_of,
        end,
        frequency: Frequency::Annual,
        day_counter: dc.clone(),
    };
    let irs = |end| MultiCurveInstrument::DiscountedIrs {
        proj_idx: 1,
        disc_idx: 0,
        pillar_curve_idx: 1,
        start: as_of,
        end,
        fixed_frequency: Frequency::Annual,
        fixed_day_counter: dc.clone(),
        float_frequency: Some(Frequency::Quarterly),
        float_day_counter: Some(dc.clone()),
        curve_day_counter: Some(dc.clone()),
    };
    let usd = MultiCurveGroupSpec::new("USD", 2)
        .with_options(opts.clone())
        .with_instrument(dep(), 0.0440)
        .with_instrument(ois(y1), 0.0435)
        .with_instrument(ois(y2), 0.0425)
        .with_instrument(irs(y1), 0.0465)
        .with_instrument(irs(y2), 0.0455);
    let eur = MultiCurveGroupSpec::new("EUR", 1)
        .with_options(opts)
        .with_instrument(dep(), 0.0290)
        .with_instrument(ois(y1), 0.0285)
        .with_instrument(ois(y2), 0.0275);

    MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd, eur],
        fx_spots: vec![1.10],
        ir_lgm_alphas: vec![0.0085, 0.0075],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![0.11],
        correlations: vec![0.35, -0.18, 0.22],
        eq_spots: vec![],
        eq_vols: vec![],
    }
}

fn build_r11_pnl_portfolio(as_of: Date) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);
    vec![
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 1,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 50.0,
            fixed_rate: 0.0430,
            start: as_of,
            end: y2,
            fixed_frequency: Frequency::Annual,
            float_frequency: Frequency::Quarterly,
            fixed_dc: dc.clone(),
            float_dc: dc.clone(),
            curve_dc: dc.clone(),
            swap_type: SwapType::Payer,
        },
        MultiCurveTrade::ConstNotionalXccyFixedFloat {
            id: 2,
            domestic_leg: XccyLegSpec {
                curve_group: 0,
                disc_curve_idx: 0,
                notional: 55.0,
                kind: DagXccyLegKind::Floating {
                    proj_curve_idx: 1,
                    spread: 0.001,
                },
                frequency: Frequency::Semiannual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            foreign_leg: XccyLegSpec {
                curve_group: 1,
                disc_curve_idx: 0,
                notional: 50.0,
                kind: DagXccyLegKind::Fixed { fixed_rate: 0.029 },
                frequency: Frequency::Annual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            fx_index: 0,
            start: as_of,
            end: y2,
            receive_foreign: true,
        },
        MultiCurveTrade::FxForward {
            id: 3,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            foreign_notional: 40.0,
            strike_rate: 1.115,
            maturity_date: y1,
            curve_dc: dc,
            long_foreign: true,
        },
        MultiCurveTrade::CcLgmFxOption {
            id: 4,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            dom_lgm_idx: 0,
            for_lgm_idx: 1,
            fx_vol_idx: 0,
            corr_dom_for_idx: 0,
            corr_dom_fx_idx: 1,
            corr_for_fx_idx: 2,
            notional: 35.0,
            strike: 1.11,
            expiry: 1.5,
            is_call: true,
        },
    ]
}

#[derive(Default, Clone)]
struct PnlParBatchOutput {
    scenario_pnls: Vec<f64>,
    delta_only_pnls: Vec<f64>,
    usd_par_dv01: [f64; 5],
    par_stress_invariance_err: f64,
}

impl PnlParBatchOutput {
    fn summary(&self) -> f64 {
        let n = self.scenario_pnls.len().max(1) as f64;
        self.scenario_pnls.iter().sum::<f64>() / n
            + self.usd_par_dv01.iter().map(|&d| d * 1e-4).sum::<f64>()
    }
}

pub fn benchmark_dag_dual2_pnl_explain_and_par_conversion_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r11_03_dag_dual2_pnl_explain_and_par_conversion";
    let desc = "Historical scenario P&L + Par DV01: full-reval multi-curve re-bootstrap per scenario vs cached Dual2 Hessian Taylor + ZeroToParConverter";
    let tol = 5e-4;
    let (warmup_iters, samples) = configured_counts(1, 5);
    if samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let as_of = ymd(2026, 2, 2);
    let base_snap = build_r11_pnl_snapshot(as_of);
    let trades = build_r11_pnl_portfolio(as_of);
    let n_scenarios = if wide { 48usize } else { 20usize };

    let rng = PhiloxRng::new(0x2026_1103);
    let q0 = snapshot_factor_vector(&base_snap);
    let (mut scenario_snaps, mut factor_shifts, mut usd_par_shifts) = (
        Vec::with_capacity(n_scenarios),
        Vec::with_capacity(n_scenarios),
        Vec::with_capacity(n_scenarios),
    );
    for s in 0..n_scenarios {
        let (g0, g1, g2, g3) = (
            rng.normal4(s as u64, 0),
            rng.normal4(s as u64, 1),
            rng.normal4(s as u64, 2),
            rng.normal4(s as u64, 3),
        );
        let mut snap = base_snap.clone();
        let usd_sh = [
            (2.5e-4 * g0[0]).clamp(-6e-4, 6e-4),
            (3.0e-4 * g0[1]).clamp(-7e-4, 7e-4),
            (3.5e-4 * g0[2]).clamp(-8e-4, 8e-4),
            (3.0e-4 * g0[3]).clamp(-7e-4, 7e-4),
            (3.5e-4 * g1[0]).clamp(-8e-4, 8e-4),
        ];
        for (q, &dq) in snap.curve_groups[0].quotes.iter_mut().zip(&usd_sh) {
            *q += dq;
        }
        let eur_sh = [
            (2.5e-4 * g1[1]).clamp(-6e-4, 6e-4),
            (3.0e-4 * g1[2]).clamp(-7e-4, 7e-4),
            (3.5e-4 * g1[3]).clamp(-8e-4, 8e-4),
        ];
        for (q, &dq) in snap.curve_groups[1].quotes.iter_mut().zip(&eur_sh) {
            *q += dq;
        }
        snap.fx_spots[0] += (3.5e-3 * g2[0]).clamp(-8e-3, 8e-3);
        snap.ir_lgm_alphas[0] += (1.5e-4 * g2[1]).clamp(-4e-4, 4e-4);
        snap.ir_lgm_alphas[1] += (1.5e-4 * g2[2]).clamp(-4e-4, 4e-4);
        snap.fx_vols[0] += (1.8e-3 * g2[3]).clamp(-4e-3, 4e-3);
        snap.correlations[0] += (6.0e-3 * g3[0]).clamp(-1.5e-2, 1.5e-2);
        snap.correlations[1] += (5.0e-3 * g3[1]).clamp(-1.2e-2, 1.2e-2);
        snap.correlations[2] += (5.0e-3 * g3[2]).clamp(-1.2e-2, 1.2e-2);

        let q1 = snapshot_factor_vector(&snap);
        factor_shifts.push(q1.iter().zip(&q0).map(|(&a, &b)| a - b).collect());
        scenario_snaps.push(snap);
        usd_par_shifts.push(usd_sh);
    }

    let base_usd_quotes: [f64; 5] = base_snap.curve_groups[0]
        .quotes
        .as_slice()
        .try_into()
        .expect("5 USD quotes");
    let usd_par_insts = usd_par_curve_instruments(as_of);

    let pnl_engine = PnlExplainEngine::new();
    let fd_bump = 1e-5_f64;
    let last_base = RefCell::new(PnlParBatchOutput::default());
    let last_sota = RefCell::new(PnlParBatchOutput::default());
    let last_invariance_err = RefCell::new(0.0_f64);

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let base_npv = MultiCurvePortfolioDag::new()
                .evaluate_portfolio(&trades, black_box(&base_snap))
                .expect("full-reval base")
                .total_npv;
            let snaps = black_box(scenario_snaps.as_slice());
            let scenario_pnls: Vec<f64> = snaps
                .iter()
                .map(|snap| {
                    MultiCurvePortfolioDag::new()
                        .evaluate_portfolio(&trades, snap)
                        .expect("full-reval scenario")
                        .total_npv
                        - base_npv
                })
                .collect();
            let mut usd_par_dv01 = [0.0_f64; 5];
            for (k, slot) in usd_par_dv01.iter_mut().enumerate() {
                let (mut q_up, mut q_dn) = (base_usd_quotes, base_usd_quotes);
                q_up[k] += fd_bump;
                q_dn[k] -= fd_bump;
                let s_up = build_usd_dual_curve_system(as_of, &q_up);
                let s_dn = build_usd_dual_curve_system(as_of, &q_dn);
                let v_up =
                    price_usd_dual_curve_benchmark_swap(&s_up.curves[0], &s_up.curves[1], as_of);
                let v_dn =
                    price_usd_dual_curve_benchmark_swap(&s_dn.curves[0], &s_dn.curves[1], as_of);
                *slot = (v_up - v_dn) / (2.0 * fd_bump);
            }
            let out = PnlParBatchOutput {
                scenario_pnls,
                delta_only_pnls: Vec::new(),
                usd_par_dv01,
                par_stress_invariance_err: 0.0,
            };
            let summary = out.summary();
            *last_base.borrow_mut() = out;
            summary
        },
        || {
            let mut base_dag = MultiCurvePortfolioDag::new();
            let cached_hessian = base_dag
                .evaluate_with_quote_hessian(&trades, black_box(&base_snap))
                .expect("EOD Dual2 quote Hessian");
            let base_usd_sys = &base_dag
                .cached_curve_group(0)
                .expect("USD dual-curve group")
                .system;
            let par_converter = ZeroToParConverter::from_multicurve_system(
                base_usd_sys,
                &usd_par_insts,
                ParJacobianRegularization::default(),
            )
            .expect("USD ZeroToParConverter");

            let guard = TapeScope::guard();
            let (disc_vars, proj_vars) = TapeScope::with_active(|t| {
                (
                    base_usd_sys.curves[0]
                        .discounts
                        .iter()
                        .map(|&p| t.input(p))
                        .collect::<Vec<_>>(),
                    base_usd_sys.curves[1]
                        .discounts
                        .iter()
                        .map(|&p| t.input(p))
                        .collect::<Vec<_>>(),
                )
            });
            let swap_ad = price_usd_dual_curve_benchmark_swap(
                &base_usd_sys.curves[0].to_ad_curve(&disc_vars),
                &base_usd_sys.curves[1].to_ad_curve(&proj_vars),
                as_of,
            );
            let adj = TapeScope::gradient_from(swap_ad);
            let d_v_dp: Vec<f64> = disc_vars
                .iter()
                .chain(&proj_vars)
                .map(|&v| adj.gradient(v))
                .collect();
            if let Some(mut tape) = guard.stop() {
                tape.clear();
            }
            let delta_zero_usd =
                discount_to_zero_sensitivities(&base_usd_sys.curves, &d_v_dp).expect("zero sensis");
            let par_vec = par_converter
                .convert_zero_to_par(&delta_zero_usd)
                .expect("zero-to-par");
            let mut usd_par_dv01 = [0.0_f64; 5];
            usd_par_dv01.copy_from_slice(&par_vec);

            let taylor = pnl_engine
                .evaluate_historical_taylor_pnls(
                    &cached_hessian,
                    black_box(factor_shifts.as_slice()),
                )
                .expect("historical Taylor P&Ls");
            let out = PnlParBatchOutput {
                scenario_pnls: taylor.iter().map(|p| p.total_taylor_pnl).collect(),
                delta_only_pnls: taylor.iter().map(|p| p.first_order_delta_pnl).collect(),
                usd_par_dv01,
                par_stress_invariance_err: 0.0,
            };
            let summary = out.summary();
            *last_sota.borrow_mut() = out;
            summary
        },
    );

    // Post-timing first-order P&L invariance verification across all par stress scenarios.
    {
        let base_usd_sys = build_usd_dual_curve_system(as_of, &base_usd_quotes);
        let par_converter = ZeroToParConverter::from_multicurve_system(
            &base_usd_sys,
            &usd_par_insts,
            ParJacobianRegularization::default(),
        )
        .expect("USD ZeroToParConverter");
        let sota_dv01 = last_sota.borrow().usd_par_dv01;
        let delta_zero_usd = par_converter
            .convert_par_to_zero(&sota_dv01)
            .expect("par-to-zero");
        let mut max_inv = 0.0_f64;
        for par_sh in &usd_par_shifts {
            let dz = par_converter
                .convert_par_stress_to_zero_shifts(par_sh)
                .expect("par stress");
            let lhs: f64 = delta_zero_usd.iter().zip(&dz).map(|(&a, &b)| a * b).sum();
            let rhs: f64 = sota_dv01.iter().zip(par_sh).map(|(&a, &b)| a * b).sum();
            max_inv = max_inv.max((lhs - rhs).abs());
        }
        *last_invariance_err.borrow_mut() = max_inv;
    }
    last_sota.borrow_mut().par_stress_invariance_err = *last_invariance_err.borrow();

    let base = last_base.into_inner();
    let sota = last_sota.into_inner();
    assert_eq!(base.scenario_pnls.len(), n_scenarios);

    let (mut max_taylor_err, mut max_delta_err) = (0.0_f64, 0.0_f64);
    for s in 0..n_scenarios {
        let t_err = (sota.scenario_pnls[s] - base.scenario_pnls[s]).abs();
        let d_err = (sota.delta_only_pnls[s] - base.scenario_pnls[s]).abs();
        assert!(
            t_err < tol,
            "Suite 3 scenario {s} Taylor diff={t_err:.3e} >= {tol:.3e}"
        );
        max_taylor_err = max_taylor_err.max(t_err);
        max_delta_err = max_delta_err.max(d_err);
    }
    assert!(
        max_taylor_err < max_delta_err,
        "Taylor error ({max_taylor_err:.3e}) must improve on first-order Delta ({max_delta_err:.3e})"
    );

    let mut max_par_err = 0.0_f64;
    for k in 0..5 {
        let rel = (sota.usd_par_dv01[k] - base.usd_par_dv01[k]).abs()
            / base.usd_par_dv01[k].abs().max(1.0);
        assert!(rel < 1e-5, "Suite 3 USD Par DV01[{k}] rel err={rel:.3e}");
        max_par_err = max_par_err.max(rel);
    }
    assert!(
        sota.par_stress_invariance_err < 1e-11,
        "Suite 3 P&L invariance failed"
    );

    patch_row_parity(
        &mut row,
        max_taylor_err
            .max(max_par_err)
            .max(sota.par_stress_invariance_err),
    );
    row
}

// ============================================================================
// Suite 4: Multi-Leg Bermudan LGM Convolution vs Crank–Nicolson FD
// ============================================================================

fn build_multileg_bermudan_fixture(
    wide: bool,
) -> (
    Date,
    DayCounter,
    FlatForwardCurve<f64>,
    FlatForwardCurve<f64>,
    IrLgm1fParametrization<f64>,
    DatedMultiLegOption<f64>,
) {
    let as_of = ymd(2026, 1, 5);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.031, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.0355, dc.clone());
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.011).expect("LGM1F");

    let n_years = if wide { 9i32 } else { 6i32 };
    let (mut fixed_flows, mut ibor_flows, mut ois_flows, mut ex_dates, mut rebates) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for yr in 0..n_years {
        let (s, e) = (ymd(2027 + yr, 1, 5), ymd(2028 + yr, 1, 5));
        let tau = dc.year_fraction(s, e, None, None);
        let notl = 1.0 - 0.05 * (yr as f64);
        ex_dates.push(s);
        rebates.push(MultiLegRebate {
            amount: -0.0015,
            payment_date: s,
        });
        fixed_flows.push(MultiLegCashflow::FixedCoupon {
            accrual_start: s,
            accrual_end: e,
            payment_date: e,
            notional: notl,
            rate: 0.0365,
            accrual_fraction: tau,
        });
        ibor_flows.push(MultiLegCashflow::IborCoupon {
            accrual_start: s,
            accrual_end: e,
            fixing_date: s,
            fixing_start: s,
            fixing_end: e,
            payment_date: e,
            notional: 0.60 * notl,
            accrual_fraction: tau,
            index_accrual_fraction: tau,
            gearing: 1.0,
            spread: 0.0015,
            cap: Some(0.058),
            floor: Some(0.012),
            historical_fixing: None,
        });
        ois_flows.push(MultiLegCashflow::OisCoupon {
            accrual_start: s,
            accrual_end: e,
            payment_date: e,
            notional: 0.40 * notl,
            accrual_fraction: tau,
            gearing: 1.0,
            spread: 0.0020,
            cap: None,
            floor: Some(0.012),
            accrued_compound_factor: None,
            remaining_start: None,
        });
    }

    let opt = DatedMultiLegOption::new(
        vec![
            MultiLegSpec {
                is_payer: true,
                cashflows: fixed_flows,
            },
            MultiLegSpec {
                is_payer: false,
                cashflows: ibor_flows,
            },
            MultiLegSpec {
                is_payer: false,
                cashflows: ois_flows,
            },
        ],
        MultiLegExercise::Bermudan {
            exercise_dates: ex_dates,
            rebates: Some(rebates),
        },
        None,
        false,
    )
    .expect("valid 3-leg Bermudan option");

    (as_of, dc, disc, fwd, lgm, opt)
}

#[derive(Default, Clone)]
struct BermudanValuationTrace {
    npv: f64,
    underlying_npv: f64,
    european_npvs: Vec<f64>,
}

pub fn benchmark_multileg_bermudan_lgm_convolution_vs_fd_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r11_04_multileg_bermudan_lgm_convolution_vs_fd";
    let desc = "DatedMultiLegOption 3-leg Bermudan: fine Crank-Nicolson Rannacher LgmFdSolver PDE rollback vs single-step Hagan LgmConvolutionSolver";
    let tol = 5e-4;
    let (warmup_iters, samples) = configured_counts(1, 5);
    if samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let (as_of, dc, disc, fwd, lgm, opt) = build_multileg_bermudan_fixture(wide);
    let fd_solver = LgmFdSolver::new(if wide { 301 } else { 251 }, if wide { 96 } else { 72 })
        .expect("FD solver");
    let conv_solver = LgmConvolutionSolver::with_options(
        6.0,
        8,
        6.0,
        14,
        LgmConvolutionQuadrature::HaganLinear,
        LgmConvolutionInterpolation::Linear,
        None,
    )
    .expect("Hagan convolution solver");

    let last_fd = RefCell::new(BermudanValuationTrace::default());
    let last_conv = RefCell::new(BermudanValuationTrace::default());

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let v = fd_solver
                .price(black_box(&opt), as_of, &lgm, &disc, &fwd, &dc)
                .expect("FD Bermudan");
            let npv = v.npv;
            *last_fd.borrow_mut() = BermudanValuationTrace {
                npv: v.npv,
                underlying_npv: v.underlying_npv,
                european_npvs: v.european_npvs,
            };
            npv
        },
        || {
            let v = conv_solver
                .price(black_box(&opt), as_of, &lgm, &disc, &fwd, &dc)
                .expect("Conv Bermudan");
            let npv = v.npv;
            *last_conv.borrow_mut() = BermudanValuationTrace {
                npv: v.npv,
                underlying_npv: v.underlying_npv,
                european_npvs: v.european_npvs,
            };
            npv
        },
    );

    let (fd, conv) = (last_fd.into_inner(), last_conv.into_inner());
    assert_eq!(fd.european_npvs.len(), conv.european_npvs.len());
    let max_euro = conv.european_npvs.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        conv.npv > max_euro + 1e-4,
        "Bermudan PV must strictly exceed best European"
    );

    let mut max_diff = (fd.npv - conv.npv)
        .abs()
        .max((fd.underlying_npv - conv.underlying_npv).abs());
    for (i, (&ef, &ec)) in fd.european_npvs.iter().zip(&conv.european_npvs).enumerate() {
        let diff = (ef - ec).abs();
        assert!(
            diff < tol,
            "Suite 4 European[{i}] diff={diff:.3e} >= {tol:.3e}"
        );
        max_diff = max_diff.max(diff);
    }
    assert!(
        max_diff < tol,
        "Suite 4 Bermudan Conv vs FD max_diff={max_diff:.3e} >= {tol:.3e}"
    );

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 5: RPA Analytic Hull-White Jamshidian vs Pathwise Hull-White MC
// ============================================================================

fn step_dates(start: Date, step_days: i32, n_periods: usize) -> Vec<Date> {
    (0..=n_periods)
        .map(|k| Date::from_days(start.days() + (k as i32) * step_days))
        .collect()
}

#[derive(Default, Clone)]
struct RpaCompareTrace {
    protection_leg_npv: f64,
    fair_fee_rate: f64,
    npv: f64,
    option_pvs: Vec<f64>,
}

impl RpaCompareTrace {
    fn summary(&self) -> f64 {
        self.protection_leg_npv + self.fair_fee_rate
    }
}

/// Self-contained pathwise Hull-White 1F (LGM numeraire measure) + survival-weighted
/// Monte Carlo RPA engine matching the dual-curve cashflow & fee convention of `try_price_rpa`.
#[allow(clippy::too_many_arguments)]
fn price_rpa_pathwise_hw_mc(
    rpa: &RiskParticipationAgreement<f64>,
    disc: &FlatForwardCurve<f64>,
    fwd: &FlatForwardCurve<f64>,
    credit: &SurvivalProbabilityCurve<f64>,
    a: f64,
    sigma: f64,
    dc: &DayCounter,
    n_paths: usize,
    seed: u32,
) -> RpaCompareTrace {
    let as_of = disc.reference_date();
    let (s_date, pe_date) = (rpa.protection_start.max(as_of), rpa.protection_end);
    let mut gdates = vec![s_date, pe_date];
    for leg in &rpa.underlying_legs {
        for cf in &leg.cashflows {
            let d = match *cf {
                RpaUnderlyingCashflow::FloatingCoupon { accrual_end, .. } => accrual_end,
                RpaUnderlyingCashflow::FixedCoupon { payment_date, .. }
                | RpaUnderlyingCashflow::Simple { payment_date, .. } => payment_date,
            };
            if d > s_date && d < pe_date {
                gdates.push(d);
            }
        }
    }
    gdates.sort();
    gdates.dedup();
    let gtimes: Vec<f64> = gdates
        .iter()
        .map(|&d| dc.year_fraction(as_of, d, None, None))
        .collect();
    let n_int = gtimes.len().saturating_sub(1);

    let hw_h = |t: f64| {
        if a.abs() < 1e-8 {
            t
        } else {
            (1.0 - (-a * t).exp()) / a
        }
    };
    let hw_zeta = |t: f64| {
        if t <= 0.0 {
            0.0
        } else if a.abs() < 1e-8 {
            sigma * sigma * t
        } else {
            sigma * sigma * ((2.0 * a * t).exp() - 1.0) / (2.0 * a)
        }
    };

    let (mut step_stds, mut interval_dps) = (Vec::with_capacity(n_int), Vec::with_capacity(n_int));
    let mut interval_terms: Vec<Vec<(f64, f64, f64)>> = Vec::with_capacity(n_int);
    let mut prev_zeta = 0.0_f64;

    for w in gtimes.windows(2) {
        let t_mid = 0.5 * (w[0] + w[1]);
        let zeta_m = hw_zeta(t_mid);
        step_stds.push((zeta_m - prev_zeta).max(0.0).sqrt());
        prev_zeta = zeta_m;
        interval_dps.push(credit.default_probability(w[0], w[1]));

        let mut terms = Vec::new();
        for leg in &rpa.underlying_legs {
            let sgn = if leg.is_payer { -1.0 } else { 1.0 };
            for cf in &leg.cashflows {
                match *cf {
                    RpaUnderlyingCashflow::FixedCoupon {
                        payment_date,
                        notional,
                        rate,
                        accrual_fraction,
                        ..
                    } => {
                        let tp = dc.year_fraction(as_of, payment_date, None, None);
                        if tp > t_mid + 1e-12 {
                            let h = hw_h(tp);
                            terms.push((
                                sgn * notional * rate * accrual_fraction * disc.discount_factor(tp),
                                h,
                                0.5 * h * h * zeta_m,
                            ));
                        }
                    }
                    RpaUnderlyingCashflow::FloatingCoupon {
                        accrual_start,
                        accrual_end,
                        payment_date,
                        notional,
                        gearing,
                        spread,
                        accrual_fraction,
                        known_fixing,
                    } => {
                        let tp = dc.year_fraction(as_of, payment_date, None, None);
                        if tp > t_mid + 1e-12 {
                            let dfp = disc.discount_factor(tp);
                            if let Some(fix) = known_fixing {
                                let h = hw_h(tp);
                                terms.push((
                                    sgn * notional
                                        * (gearing * fix + spread)
                                        * accrual_fraction
                                        * dfp,
                                    h,
                                    0.5 * h * h * zeta_m,
                                ));
                            } else {
                                let ts =
                                    dc.year_fraction(as_of, accrual_start, None, None).max(0.0);
                                let te = dc.year_fraction(as_of, accrual_end, None, None).max(0.0);
                                let ratio = fwd.discount_factor(ts) / fwd.discount_factor(te);
                                let (hs, he) = (hw_h(ts.max(t_mid)), hw_h(tp));
                                terms.push((
                                    sgn * notional * gearing * ratio * dfp,
                                    hs,
                                    0.5 * hs * hs * zeta_m,
                                ));
                                terms.push((
                                    sgn * notional * (spread * accrual_fraction - gearing) * dfp,
                                    he,
                                    0.5 * he * he * zeta_m,
                                ));
                            }
                        }
                    }
                    RpaUnderlyingCashflow::Simple {
                        payment_date,
                        amount,
                    } => {
                        let tp = dc.year_fraction(as_of, payment_date, None, None);
                        if tp > t_mid + 1e-12 {
                            let h = hw_h(tp);
                            terms.push((
                                sgn * amount * disc.discount_factor(tp),
                                h,
                                0.5 * h * h * zeta_m,
                            ));
                        }
                    }
                }
            }
        }
        interval_terms.push(terms);
    }

    let mut sobol = QuantLibBurleySobol::try_new(n_int, seed).expect("Sobol QMC");
    let (mut eps, mut sum_opt) = (vec![0.0_f64; n_int], vec![0.0_f64; n_int]);
    for _ in 0..n_paths {
        sobol.next_normal_point(&mut eps).expect("Sobol draw");
        let mut z = 0.0_f64;
        for m in 0..n_int {
            z += step_stds[m] * eps[m];
            let v: f64 = interval_terms[m]
                .iter()
                .map(|&(c, h, h2z)| c * (-h * z - h2z).exp())
                .sum();
            if v > 0.0 {
                sum_opt[m] += v;
            }
        }
    }

    let inv_n = 1.0 / (n_paths as f64);
    let option_pvs: Vec<f64> = sum_opt.iter().map(|&s| s * inv_n).collect();
    let ee_sum: f64 = interval_dps
        .iter()
        .zip(&option_pvs)
        .map(|(&dp, &v)| dp * v)
        .sum();
    let protection_leg_npv = rpa.participation_rate * (1.0 - rpa.recovery_rate) * ee_sum;

    let (mut fee_leg_npv, mut risky_annuity) = (0.0_f64, 0.0_f64);
    for c in &rpa.protection_fee_coupons {
        if c.payment_date <= as_of {
            continue;
        }
        let tp = dc.year_fraction(as_of, c.payment_date, None, None);
        let us = c.notional
            * c.day_counter
                .year_fraction(c.accrual_start, c.accrual_end, None, None)
            * disc.discount_factor(tp)
            * credit.survival_probability(tp);
        fee_leg_npv += us * c.fee_rate;
        risky_annuity += us;
        if rpa.settles_accrual && c.accrual_start.max(as_of) < c.accrual_end {
            let es = c.accrual_start.max(as_of);
            let mid = Date::from_days(es.days() + (c.accrual_end.days() - es.days()) / 2);
            let ua = c.notional
                * c.day_counter
                    .year_fraction(c.accrual_start, mid, None, None)
                * disc.discount_factor(dc.year_fraction(as_of, mid, None, None))
                * credit.default_probability(
                    dc.year_fraction(as_of, es, None, None),
                    dc.year_fraction(as_of, c.accrual_end, None, None),
                );
            fee_leg_npv += ua * c.fee_rate;
            risky_annuity += ua;
        }
    }

    let npv = if rpa.protection_fee_payer {
        protection_leg_npv - fee_leg_npv
    } else {
        fee_leg_npv - protection_leg_npv
    };
    RpaCompareTrace {
        protection_leg_npv,
        fair_fee_rate: protection_leg_npv / risky_annuity,
        npv,
        option_pvs,
    }
}

pub fn benchmark_rpa_analytic_jamshidian_vs_hybrid_mc_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r11_05_rpa_analytic_jamshidian_vs_hybrid_mc";
    let desc = "RiskParticipationAgreement dual-curve Hull-White 1F: pathwise survival-weighted HW Monte Carlo vs analytic Jamshidian option representation";
    let tol = 5e-4;
    let (warmup_iters, samples) = configured_counts(1, 5);
    if samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let as_of = ymd(2026, 2, 2);
    let dc = DayCounter::Act365Fixed;
    let n_years = if wide { 7usize } else { 5usize };
    let fixed_dates = step_dates(as_of, 360, n_years);
    let float_dates = step_dates(as_of, 180, n_years * 2);
    let fee_dates = step_dates(as_of, 90, n_years * 4);
    let mat = *fixed_dates.last().expect("maturity");

    let disc = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.037, dc.clone());
    let credit = SurvivalProbabilityCurve::try_new(
        as_of,
        vec![1.0, 3.0, 5.0, 7.5],
        vec![0.016, 0.022, 0.028, 0.032],
    )
    .expect("survival curve");

    let (a, sigma) = (0.04, 0.013);
    let model = RpaModel::HullWhite1F {
        mean_reversion: a,
        volatility: sigma,
    };
    let cfg = RpaEngineConfig {
        max_gap_days: None,
        expiry_position: RpaOptionExpiryPosition::Mid,
        day_counter: dc.clone(),
    };
    let rpa = RiskParticipationAgreement::vanilla_swap(
        &fixed_dates,
        &float_dates,
        &fee_dates,
        1.0,
        0.0385,
        0.0,
        true,
        0.0015,
        true,
        0.80,
        0.40,
        as_of,
        mat,
        true,
        dc.clone(),
    )
    .expect("dual-curve swap RPA");

    let n_paths = if wide { 32_768usize } else { 16_384usize };
    let last_mc = RefCell::new(RpaCompareTrace::default());
    let last_analytic = RefCell::new(RpaCompareTrace::default());

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let out = price_rpa_pathwise_hw_mc(
                black_box(&rpa),
                &disc,
                &fwd,
                &credit,
                a,
                sigma,
                &dc,
                n_paths,
                0x2026_1105,
            );
            let summary = out.summary();
            *last_mc.borrow_mut() = out;
            summary
        },
        || {
            let v = try_price_rpa(black_box(&rpa), &disc, &fwd, &credit, &model, &cfg)
                .expect("analytic RPA");
            let out = RpaCompareTrace {
                protection_leg_npv: v.protection_leg_npv,
                fair_fee_rate: v.fair_fee_rate.expect("positive annuity"),
                npv: v.npv,
                option_pvs: v.option_pvs,
            };
            let summary = out.summary();
            *last_analytic.borrow_mut() = out;
            summary
        },
    );

    let (mc, an) = (last_mc.into_inner(), last_analytic.into_inner());
    assert_eq!(mc.option_pvs.len(), an.option_pvs.len());
    assert!(an.protection_leg_npv > 0.0 && an.fair_fee_rate > 0.0);

    let mut max_diff = (mc.protection_leg_npv - an.protection_leg_npv)
        .abs()
        .max((mc.fair_fee_rate - an.fair_fee_rate).abs())
        .max((mc.npv - an.npv).abs());
    for (m, (&omc, &oan)) in mc.option_pvs.iter().zip(&an.option_pvs).enumerate() {
        let d = (omc - oan).abs();
        assert!(
            d < tol,
            "Suite 5 interval[{m}] option PV diff={d:.3e} >= {tol:.3e}"
        );
        max_diff = max_diff.max(d);
    }
    assert!(
        max_diff < tol,
        "Suite 5 RPA max_diff={max_diff:.3e} >= {tol:.3e}"
    );

    patch_row_parity(&mut row, max_diff);
    row
}

def_ordered_forwarders! {
    benchmark_crif_simm_v28_portfolio_aggregation => benchmark_crif_simm_v28_portfolio_aggregation_ordered,
    benchmark_cg_xva_reverse_aad_netting_set_greeks => benchmark_cg_xva_reverse_aad_netting_set_greeks_ordered,
    benchmark_dag_dual2_pnl_explain_and_par_conversion => benchmark_dag_dual2_pnl_explain_and_par_conversion_ordered,
    benchmark_multileg_bermudan_lgm_convolution_vs_fd => benchmark_multileg_bermudan_lgm_convolution_vs_fd_ordered,
    benchmark_rpa_analytic_jamshidian_vs_hybrid_mc => benchmark_rpa_analytic_jamshidian_vs_hybrid_mc_ordered,
}
