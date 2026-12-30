use nalgebra::DMatrix;
use ql_ad::{Real, TapeScope, TapeVar};
use ql_credit::{
    CalibratedCreditCurve, CdsQuote, CreditDefaultSwap, IsdaCdsEngine, ProtectionSide,
    SurvivalProbabilityCurve,
};
use ql_curves::{
    DepositInstrument, DiscountCurve, DiscountedIrsMultiHelper, FraInstrument,
    GlobalBootstrapOptions, IrsSwapInstrument, MultiCurveHelper, MultiCurveSystem,
    OisSwapInstrument, SingleCurveMultiAdapter, YieldTermStructure,
};
use ql_instruments::SwapType;
use ql_math::{PhiloxRng, inv_norm_cdf, norm_pdf};
use ql_portfolio::{
    BacktestBenchmarkKind, BaselTrafficLightZone, CreditZeroPillarKind, DslScenarioSpec,
    EsMurphyPoint, MarketRiskBacktestError, MarketRiskBacktester, MultiCurveGroupSpec,
    MultiCurveInstrument, MultiCurveMarketSnapshot, MultiCurvePortfolioDag, MultiCurveTrade,
    ParCdsInstrument, ParCurveInstrument, ParJacobianRegularization, ParSensitivityError,
    PnlExplainEngine, PnlExplainRequest, XccyLegKind, XccyLegSpec, ZeroToParConverter,
    acerbi_szekely_es_backtest, apply_hazard_shifts_to_credit_curve, apply_zero_shifts_to_curves,
    basel_traffic_light, basel_traffic_light_bounds, christoffersen_test,
    discount_to_zero_sensitivities, kupiec_pof_test, snapshot_factor_vector,
    try_acerbi_szekely_z1_z2, try_es_murphy_diagram, try_fz0_score, try_taylor_pnl_components,
    zero_to_discount_sensitivities,
};
use ql_scripting::{HistoricalFixings, compile_dsl_fuzzy, parse_script_dsl};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::collections::BTreeMap;
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn tight_opts() -> GlobalBootstrapOptions {
    GlobalBootstrapOptions {
        accuracy: 1e-14,
        ..GlobalBootstrapOptions::default()
    }
}

// ============================================================================
// 1. Zero-to-Par Conversion Tests (Single-Curve IR, Multi-Curve IR, Credit CDS, Regularization)
// ============================================================================

fn build_single_curve_system(as_of: Date, quotes: &[f64; 5]) -> MultiCurveSystem {
    let dc = DayCounter::Act365Fixed;
    let m6 = as_of.add_period(Period::Months(6), false);
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);
    let y3 = as_of.add_period(Period::Years(3), false);
    let y5 = as_of.add_period(Period::Years(5), false);

    let helpers: Vec<Arc<dyn MultiCurveHelper>> = vec![
        Arc::new(SingleCurveMultiAdapter::from_owned(
            0,
            DepositInstrument::new(as_of, m6, quotes[0], dc.clone()),
        )),
        Arc::new(SingleCurveMultiAdapter::from_owned(
            0,
            FraInstrument {
                fixing_start: m6,
                fixing_end: y1,
                quote: quotes[1],
                day_counter: dc.clone(),
            },
        )),
        Arc::new(SingleCurveMultiAdapter::from_owned(
            0,
            OisSwapInstrument {
                start: as_of,
                end: y2,
                fixed_rate: quotes[2],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )),
        Arc::new(DiscountedIrsMultiHelper::new(
            0,
            0,
            IrsSwapInstrument {
                start: as_of,
                end: y3,
                fixed_rate: quotes[3],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )),
        Arc::new(DiscountedIrsMultiHelper::new(
            0,
            0,
            IrsSwapInstrument {
                start: as_of,
                end: y5,
                fixed_rate: quotes[4],
                frequency: Frequency::Annual,
                day_counter: dc,
            },
        )),
    ];
    MultiCurveSystem::from_helpers_with_options(as_of, 1, &helpers, &tight_opts()).unwrap()
}

fn single_curve_par_instruments(as_of: Date) -> Vec<ParCurveInstrument> {
    let dc = DayCounter::Act365Fixed;
    let m6 = as_of.add_period(Period::Months(6), false);
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);
    let y3 = as_of.add_period(Period::Years(3), false);
    let y5 = as_of.add_period(Period::Years(5), false);
    vec![
        ParCurveInstrument::deposit(0, as_of, m6, dc.clone()),
        ParCurveInstrument::fra(0, m6, y1, dc.clone()),
        ParCurveInstrument::ois(0, as_of, y2, Frequency::Annual, dc.clone()),
        ParCurveInstrument::single_curve_irs(0, as_of, y3, Frequency::Annual, dc.clone()),
        ParCurveInstrument::single_curve_irs(0, as_of, y5, Frequency::Annual, dc),
    ]
}

fn price_off_market_swap<T: ql_ad::Real>(
    curve: &DiscountCurve<T>,
    as_of: Date,
    notional: f64,
    fixed_rate: f64,
) -> T {
    let dc = DayCounter::Act365Fixed;
    let end = as_of.add_period(Period::Years(4), false);
    let mut fixed_pv = T::zero();
    let mut prev = as_of;
    let step = Period::from(Frequency::Semiannual);
    while prev < end {
        let next = prev.add_period(step, false).min(end);
        let tau = dc.year_fraction(prev, next, None, None);
        let t = dc.year_fraction(as_of, next, None, None);
        fixed_pv += curve.discount_factor(t) * (notional * fixed_rate * tau);
        prev = next;
    }
    let t_end = dc.year_fraction(as_of, end, None, None);
    let float_pv = (T::one() - curve.discount_factor(t_end)) * notional;
    float_pv - fixed_pv
}

#[test]
fn zero_to_par_single_curve_roundtrip_and_bump_rebootstrap_parity() {
    let as_of = d(2026, 2, 2);
    let base_quotes = [0.0410, 0.0425, 0.0440, 0.0455, 0.0470];
    let system = build_single_curve_system(as_of, &base_quotes);
    let curve = &system.curves[0];
    let instruments = single_curve_par_instruments(as_of);

    let converter = ZeroToParConverter::from_discount_curve(
        curve,
        &instruments,
        ParJacobianRegularization::default(),
    )
    .unwrap();

    assert_eq!(converter.dim(), 5);
    assert!(converter.regularized_indices().is_empty());
    assert!(converter.condition_number_inf().is_finite());

    // Base par rates recover bootstrapped market quotes.
    for (i, (&par, &q)) in converter
        .base_par_rates()
        .iter()
        .zip(base_quotes.iter())
        .enumerate()
    {
        assert!(
            (par - q).abs() < 1e-12,
            "pillar {i}: par={par} != quote={q}"
        );
    }

    // Compute exact discount-factor sensitivities of an off-market 4Y payer swap via ArenaTape.
    let notional = 1_000_000.0;
    let fixed_rate = 0.0420;
    let guard = TapeScope::guard();
    let vars: Vec<TapeVar<f64>> = curve
        .discounts
        .iter()
        .map(|&p| TapeScope::with_active(|t| t.input(p)))
        .collect();
    let ad_curve = curve.to_ad_curve(&vars);
    let npv_ad = price_off_market_swap(&ad_curve, as_of, notional, fixed_rate);
    let adj = TapeScope::gradient_from(npv_ad);
    let d_v_dp: Vec<f64> = vars.iter().map(|&v| adj.gradient(v)).collect();
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    let delta_zero = discount_to_zero_sensitivities(std::slice::from_ref(curve), &d_v_dp).unwrap();
    let d_v_dp_rt =
        zero_to_discount_sensitivities(std::slice::from_ref(curve), &delta_zero).unwrap();
    for (a, b) in d_v_dp.iter().zip(d_v_dp_rt.iter()) {
        assert!((a - b).abs() < 1e-10, "dp roundtrip mismatch: {a} vs {b}");
    }

    // (a) Zero -> Par -> Zero roundtrip < 1e-12.
    let delta_par = converter.convert_zero_to_par(&delta_zero).unwrap();
    let delta_zero_rt = converter.convert_par_to_zero(&delta_par).unwrap();
    for (i, (&orig, &rt)) in delta_zero.iter().zip(delta_zero_rt.iter()).enumerate() {
        let err = (orig - rt).abs();
        assert!(
            err < 1e-12 * orig.abs().max(1.0),
            "pillar {i} roundtrip err={err:e} (orig={orig}, rt={rt})"
        );
    }

    // (b) Exact parity against MultiCurveSystem analytical par DV01 (< 1e-10) and
    //     central-difference bump-and-rebootstrap par DV01 (< 1e-6 relative / absolute).
    let (_v_sys, sys_par_dv01) = system
        .try_value_and_par_dv01(|nodes| {
            let cs = system.to_ad_curves(nodes);
            price_off_market_swap(&cs[0], as_of, notional, fixed_rate)
        })
        .unwrap();

    let h = 1e-5;
    for k in 0..5 {
        let mut q_up = base_quotes;
        let mut q_dn = base_quotes;
        q_up[k] += h;
        q_dn[k] -= h;
        let sys_up = build_single_curve_system(as_of, &q_up);
        let sys_dn = build_single_curve_system(as_of, &q_dn);
        let v_up = price_off_market_swap(&sys_up.curves[0], as_of, notional, fixed_rate);
        let v_dn = price_off_market_swap(&sys_dn.curves[0], as_of, notional, fixed_rate);
        let fd_par = (v_up - v_dn) / (2.0 * h);

        let err_sys = (delta_par[k] - sys_par_dv01[k]).abs();
        assert!(
            err_sys < 1e-8 * sys_par_dv01[k].abs().max(1.0),
            "pillar {k}: converter={} vs system={}",
            delta_par[k],
            sys_par_dv01[k]
        );
        let rel_fd_err = (delta_par[k] - fd_par).abs() / fd_par.abs().max(1.0);
        assert!(
            rel_fd_err < 1e-6,
            "pillar {k}: converter={} vs bump-rebootstrap={fd_par} (rel_err={rel_fd_err:e})",
            delta_par[k]
        );
    }

    // (c) Par-stress scenario conversion Δz = J^{-1} Δc^par + first-order P&L invariance.
    let par_stress = [1e-4, 2e-4, -1.5e-4, 3e-4, 2.5e-4];
    let zero_stress = converter
        .convert_par_stress_to_zero_shifts(&par_stress)
        .unwrap();
    let par_stress_rt = converter
        .convert_zero_shifts_to_par_shifts(&zero_stress)
        .unwrap();
    for (a, b) in par_stress.iter().zip(par_stress_rt.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let pnl_zero: f64 = delta_zero
        .iter()
        .zip(zero_stress.iter())
        .map(|(a, b)| a * b)
        .sum();
    let pnl_par: f64 = delta_par
        .iter()
        .zip(par_stress.iter())
        .map(|(a, b)| a * b)
        .sum();
    assert!(
        (pnl_zero - pnl_par).abs() < 1e-10 * pnl_par.abs().max(1.0),
        "P&L invariance failed: {pnl_zero} vs {pnl_par}"
    );

    // Shifted curve par rates match base_quotes + par_stress up to O(||Δc||^2).
    let shifted_curves =
        apply_zero_shifts_to_curves(std::slice::from_ref(curve), &zero_stress).unwrap();
    for (i, inst) in instruments.iter().enumerate() {
        let shifted_par = inst.try_par_rate(&shifted_curves).unwrap();
        let target = base_quotes[i] + par_stress[i];
        assert!(
            (shifted_par - target).abs() < 1e-6,
            "instrument {i}: shifted_par={shifted_par} vs target={target}"
        );
    }

    // Scaled ORE shift-size conversion check.
    let zero_shifts = [1e-4; 5];
    let par_shifts = [2e-4, 1e-4, 1e-4, 0.5e-4, 1e-4];
    let scaled_zero: Vec<f64> = delta_zero
        .iter()
        .zip(zero_shifts.iter())
        .map(|(d, s)| d * s)
        .collect();
    let scaled_par = converter
        .convert_zero_to_par_scaled(&scaled_zero, &zero_shifts, &par_shifts)
        .unwrap();
    for k in 0..5 {
        assert!((scaled_par[k] - delta_par[k] * par_shifts[k]).abs() < 1e-10);
    }
}

#[test]
fn zero_to_par_multicurve_dual_curve_irs_parity() {
    let as_of = d(2026, 2, 2);
    let dc = DayCounter::Act365Fixed;
    let m6 = as_of.add_period(Period::Months(6), false);
    let y1 = as_of.add_period(Period::Years(1), false);
    let y2 = as_of.add_period(Period::Years(2), false);

    let build_mc = |q: &[f64; 5]| -> MultiCurveSystem {
        let helpers: Vec<Arc<dyn MultiCurveHelper>> = vec![
            Arc::new(SingleCurveMultiAdapter::from_owned(
                0,
                DepositInstrument::new(as_of, m6, q[0], dc.clone()),
            )),
            Arc::new(SingleCurveMultiAdapter::from_owned(
                0,
                OisSwapInstrument {
                    start: as_of,
                    end: y1,
                    fixed_rate: q[1],
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
            )),
            Arc::new(SingleCurveMultiAdapter::from_owned(
                0,
                OisSwapInstrument {
                    start: as_of,
                    end: y2,
                    fixed_rate: q[2],
                    frequency: Frequency::Annual,
                    day_counter: dc.clone(),
                },
            )),
            Arc::new(
                DiscountedIrsMultiHelper::new(
                    1,
                    0,
                    IrsSwapInstrument {
                        start: as_of,
                        end: y1,
                        fixed_rate: q[3],
                        frequency: Frequency::Annual,
                        day_counter: dc.clone(),
                    },
                )
                .with_float_leg(Frequency::Quarterly, dc.clone()),
            ),
            Arc::new(
                DiscountedIrsMultiHelper::new(
                    1,
                    0,
                    IrsSwapInstrument {
                        start: as_of,
                        end: y2,
                        fixed_rate: q[4],
                        frequency: Frequency::Annual,
                        day_counter: dc.clone(),
                    },
                )
                .with_float_leg(Frequency::Quarterly, dc.clone()),
            ),
        ];
        MultiCurveSystem::from_helpers_with_options(as_of, 2, &helpers, &tight_opts()).unwrap()
    };

    let base_q = [0.038, 0.039, 0.041, 0.042, 0.044];
    let system = build_mc(&base_q);
    let par_insts = vec![
        ParCurveInstrument::deposit(0, as_of, m6, dc.clone()),
        ParCurveInstrument::ois(0, as_of, y1, Frequency::Annual, dc.clone()),
        ParCurveInstrument::ois(0, as_of, y2, Frequency::Annual, dc.clone()),
        ParCurveInstrument::dual_curve_irs(
            1,
            0,
            as_of,
            y1,
            Frequency::Annual,
            dc.clone(),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
        ParCurveInstrument::dual_curve_irs(
            1,
            0,
            as_of,
            y2,
            Frequency::Annual,
            dc.clone(),
            Frequency::Quarterly,
            dc.clone(),
            dc.clone(),
        ),
    ];

    let conv = ZeroToParConverter::from_multicurve_system(
        &system,
        &par_insts,
        ParJacobianRegularization::None,
    )
    .unwrap();

    // Cross-curve Jacobian block: 2Y dual-curve IRS depends on OIS discount pillars.
    assert!(conv.jacobian()[(4, 1)].abs() > 1e-6);

    // Price an off-market 18M dual-curve IRS projecting on curve 1 and discounting on curve 0.
    let end_18m = as_of.add_period(Period::Months(18), false);
    let price_dual = |curves: &[DiscountCurve<TapeVar<f64>>]| -> TapeVar<f64> {
        let disc = &curves[0];
        let proj = &curves[1];
        let mut fix = TapeVar::zero();
        let mut flt = TapeVar::zero();
        let mut prev = as_of;
        let step = Period::from(Frequency::Quarterly);
        while prev < end_18m {
            let next = prev.add_period(step, false).min(end_18m);
            let t1 = dc.year_fraction(as_of, prev, None, None);
            let t2 = dc.year_fraction(as_of, next, None, None);
            let tau = dc.year_fraction(prev, next, None, None);
            let p_d = disc.discount_factor(t2);
            fix += p_d * (1_000_000.0 * 0.040 * tau);
            flt += (proj.discount_factor(t1) / proj.discount_factor(t2) - TapeVar::one())
                * p_d
                * 1_000_000.0;
            prev = next;
        }
        flt - fix
    };

    let guard = TapeScope::guard();
    let vars: Vec<TapeVar<f64>> = system
        .parameters
        .iter()
        .map(|&p| TapeScope::with_active(|t| t.input(p)))
        .collect();
    let ad_curves = system.to_ad_curves(&vars);
    let npv_ad = price_dual(&ad_curves);
    let adj = TapeScope::gradient_from(npv_ad);
    let d_v_dp: Vec<f64> = vars.iter().map(|&v| adj.gradient(v)).collect();
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    let delta_zero = discount_to_zero_sensitivities(&system.curves, &d_v_dp).unwrap();
    let delta_par = conv.convert_zero_to_par(&delta_zero).unwrap();
    let delta_zero_rt = conv.convert_par_to_zero(&delta_par).unwrap();
    for (a, b) in delta_zero.iter().zip(delta_zero_rt.iter()) {
        assert!((a - b).abs() < 1e-12 * a.abs().max(1.0));
    }

    let (_v, sys_par) = system
        .try_value_and_par_dv01(|nodes| price_dual(&system.to_ad_curves(nodes)))
        .unwrap();
    for k in 0..5 {
        assert!(
            (delta_par[k] - sys_par[k]).abs() < 1e-8 * sys_par[k].abs().max(1.0),
            "pillar {k}: {} vs {}",
            delta_par[k],
            sys_par[k]
        );
    }
}

#[test]
fn zero_to_par_credit_cds_roundtrip_and_bump_rebootstrap_parity() {
    let as_of = d(2026, 2, 2);
    let recovery = 0.40;
    let discount = DiscountCurve::new(
        as_of,
        vec![1.0, 3.0, 5.0, 10.0],
        vec![
            (-0.04 * 1.0_f64).exp(),
            (-0.042 * 3.0_f64).exp(),
            (-0.044 * 5.0_f64).exp(),
            (-0.046 * 10.0_f64).exp(),
        ],
    );
    let quotes = [
        CdsQuote {
            maturity_years: 1.0,
            par_spread: 0.0080,
        },
        CdsQuote {
            maturity_years: 3.0,
            par_spread: 0.0110,
        },
        CdsQuote {
            maturity_years: 5.0,
            par_spread: 0.0135,
        },
        CdsQuote {
            maturity_years: 10.0,
            par_spread: 0.0160,
        },
    ];
    let calibrated =
        CalibratedCreditCurve::bootstrap(as_of, discount.clone(), recovery, &quotes).unwrap();
    let par_cds: Vec<ParCdsInstrument> = quotes
        .iter()
        .map(|q| ParCdsInstrument::quarterly(q.maturity_years, recovery).unwrap())
        .collect();

    let conv = ZeroToParConverter::from_credit_curve(
        &calibrated.curve,
        &discount,
        &par_cds,
        CreditZeroPillarKind::PiecewiseHazardRate,
        ParJacobianRegularization::None,
    )
    .unwrap();

    for (i, (&par, q)) in conv.base_par_rates().iter().zip(quotes.iter()).enumerate() {
        assert!(
            (par - q.par_spread).abs() < 1e-10,
            "CDS pillar {i}: par={par} vs quote={}",
            q.par_spread
        );
    }

    // Off-market 4Y CDS trade
    let trade = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 10_000_000.0,
        running_spread: 0.0100,
        recovery_rate: recovery,
        payment_times: (1..=16).map(|i| i as f64 * 0.25).collect(),
        accrual_fractions: vec![0.25; 16],
    };

    // Raw hazard-rate sensitivities via ArenaTape.
    let guard = TapeScope::guard();
    let h_vars: Vec<TapeVar<f64>> = calibrated
        .curve
        .hazard_rates
        .iter()
        .map(|&h| TapeScope::with_active(|t| t.input(h)))
        .collect();
    let disc_ad = discount.to_ad_curve(
        &discount
            .discounts
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect::<Vec<_>>(),
    );
    let credit_ad = calibrated.curve.to_ad(&h_vars);
    let val_ad = IsdaCdsEngine::try_price(&trade, &disc_ad, &credit_ad).unwrap();
    let adj = TapeScope::gradient_from(val_ad.npv);
    let delta_hazard: Vec<f64> = h_vars.iter().map(|&v| adj.gradient(v)).collect();
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // Roundtrip < 1e-12.
    let delta_par = conv.convert_zero_to_par(&delta_hazard).unwrap();
    let delta_hazard_rt = conv.convert_par_to_zero(&delta_par).unwrap();
    for (a, b) in delta_hazard.iter().zip(delta_hazard_rt.iter()) {
        assert!((a - b).abs() < 1e-12 * a.abs().max(1.0));
    }

    // Parity against CalibratedCreditCurve::value_and_par_cs01 and bump-and-rebootstrap.
    let (_v, cal_par_cs01) = calibrated.value_and_par_cs01(|c| {
        let d_tv = discount.to_ad_curve(
            &discount
                .discounts
                .iter()
                .copied()
                .map(TapeVar::from_f64)
                .collect::<Vec<_>>(),
        );
        IsdaCdsEngine::price(&trade, &d_tv, c).npv
    });
    let bump = 1e-5;
    for k in 0..quotes.len() {
        assert!(
            (delta_par[k] - cal_par_cs01[k]).abs() < 1e-8 * cal_par_cs01[k].abs().max(1.0),
            "CDS pillar {k}: converter={} vs calibrated={}",
            delta_par[k],
            cal_par_cs01[k]
        );
        let mut q_up = quotes;
        let mut q_dn = quotes;
        q_up[k].par_spread += bump;
        q_dn[k].par_spread -= bump;
        let c_up =
            SurvivalProbabilityCurve::bootstrap_quotes(as_of, discount.clone(), recovery, &q_up)
                .unwrap();
        let c_dn =
            SurvivalProbabilityCurve::bootstrap_quotes(as_of, discount.clone(), recovery, &q_dn)
                .unwrap();
        let v_up = IsdaCdsEngine::price(&trade, &discount, &c_up).npv;
        let v_dn = IsdaCdsEngine::price(&trade, &discount, &c_dn).npv;
        let fd_cs01 = (v_up - v_dn) / (2.0 * bump);
        let rel_err = (delta_par[k] - fd_cs01).abs() / fd_cs01.abs().max(1.0);
        assert!(
            rel_err < 1e-6,
            "CDS pillar {k}: converter={} vs fd={fd_cs01} (rel_err={rel_err:e})",
            delta_par[k]
        );
    }

    // Also verify AverageHazardRate pillar parameterization & stress shift mapping.
    let conv_avg = ZeroToParConverter::from_credit_curve(
        &calibrated.curve,
        &discount,
        &par_cds,
        CreditZeroPillarKind::AverageHazardRate,
        ParJacobianRegularization::None,
    )
    .unwrap();
    let stress_s = [2e-4, 3e-4, 4e-4, 5e-4];
    let dz_avg = conv_avg
        .convert_par_stress_to_zero_shifts(&stress_s)
        .unwrap();
    let shifted_credit = apply_hazard_shifts_to_credit_curve(
        &calibrated.curve,
        &dz_avg,
        CreditZeroPillarKind::AverageHazardRate,
    )
    .unwrap();
    for (i, inst) in par_cds.iter().enumerate() {
        let s_new = inst.try_par_spread(&discount, &shifted_credit).unwrap();
        let target = quotes[i].par_spread + stress_s[i];
        assert!(
            (s_new - target).abs() < 1e-5,
            "CDS average-hazard stress pillar {i}: got {s_new}, expected {target}"
        );
    }
}

#[test]
fn par_cds_preserves_the_quoted_end_and_all_stub_accruals() {
    for maturity in [1e-14, 0.25f64.next_down(), 1., 1f64.next_up(), 1.125] {
        let q = ParCdsInstrument::quarterly(maturity, 0.4).unwrap();
        assert_eq!(q.payment_times.last(), Some(&maturity));
        assert_eq!(q.payment_times.len(), (maturity * 4.).ceil() as usize);
        assert!(q.accrual_fractions.iter().all(|x| *x > 0.));
        assert_eq!(q.accrual_fractions.iter().sum::<f64>(), maturity);
    }
    assert!(ParCdsInstrument::quarterly(f64::MAX, 0.4).is_err());
}

#[test]
fn par_stress_zero_and_uniform_average_hazard_shifts_preserve_local_forwards() {
    let curve =
        SurvivalProbabilityCurve::new(Date::EPOCH, vec![1., 2., 3.], vec![0.02, 1e-20, 0.008]);
    let average = CreditZeroPillarKind::AverageHazardRate;
    assert_eq!(
        apply_hazard_shifts_to_credit_curve(&curve, &[0.; 3], average).unwrap(),
        curve
    );
    let shifted = apply_hazard_shifts_to_credit_curve(&curve, &[1e-20; 3], average).unwrap();
    assert_eq!(shifted.hazard_rates[1], 2e-20);
    assert!(apply_hazard_shifts_to_credit_curve(&curve, &[0., -1e-20, 0.], average).is_err());
}

#[test]
fn par_rate_conversions_preserve_finite_cash_and_reject_unrepresentable_results() {
    let converter = ZeroToParConverter::from_jacobian(
        DMatrix::identity(1, 1),
        vec![0.],
        ParJacobianRegularization::None,
    )
    .unwrap();
    for (cash, shift) in [(1e308, 1e-20), (1e-308, 1e20)] {
        assert_eq!(
            converter
                .convert_zero_to_par_scaled(&[cash], &[shift], &[shift])
                .unwrap(),
            [cash]
        );
    }
    assert!(
        converter
            .convert_zero_to_par_scaled(&[1e308], &[1.], &[2.])
            .is_err()
    );
    let ordinary = DiscountCurve::new(Date::EPOCH, vec![2.], vec![0.9]);
    assert!(discount_to_zero_sensitivities(&[ordinary], &[1e308]).is_err());
    for (t, p, s) in [(1e-100, 1e-250, 1e300), (1e100, 1e250, 1e-300)] {
        let curves = [DiscountCurve::new(Date::EPOCH, vec![t], vec![p])];
        let dz = discount_to_zero_sensitivities(&curves, &[s]).unwrap();
        assert!((dz[0] / (-(t * s) * p) - 1.).abs() < 5e-16);
        let back = zero_to_discount_sensitivities(&curves, &dz).unwrap();
        assert!((back[0] / s - 1.).abs() < 5e-16);
    }
    for (p, shift) in [(1e-300, -800.), (1e300, 800.)] {
        let curve = DiscountCurve::new(Date::EPOCH, vec![1.], vec![p]);
        let result = apply_zero_shifts_to_curves(&[curve], &[shift]).unwrap();
        assert!((result[0].discounts[0].ln() - (p.ln() - shift)).abs() < 1e-12);
    }
}

#[test]
fn taylor_cash_terms_scale_before_multiplication_and_differentiate_cross_risk() {
    let x = ql_ad::Dual2::<2>::variable(1., 0) * 1e-154;
    let y = ql_ad::Dual2::<2>::variable(1., 1) * 1e-154;
    let zero = ql_ad::Dual2::zero();
    let h = ql_ad::Dual2::from_value(1e308);
    let (_, pure, cross, total) =
        try_taylor_pnl_components(&[zero; 2], &[zero, h, h, zero], &[x, y]).unwrap();
    assert_eq!(pure.into_parts(), zero.into_parts());
    for v in [cross.val, total.d1[0], total.d1[1], total.d2[0][1]] {
        assert!((v - 1.).abs() < 5e-16);
    }
    let h = f64::from_bits(1);
    let (_, pure, _, _) = try_taylor_pnl_components(&[0.], &[h], &[1e160]).unwrap();
    assert!((pure / ((h * 1e160) * 0.5e160) - 1.).abs() < 5e-16);
}

#[test]
fn zero_to_par_regularization_handles_small_and_zero_diagonals() {
    let singular_j = DMatrix::from_row_slice(3, 3, &[1.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.3, 1.0]);
    let base = vec![0.03, 0.04, 0.05];

    // Without regularization, singular Jacobian must be rejected.
    let err = ZeroToParConverter::from_jacobian(
        singular_j.clone(),
        base.clone(),
        ParJacobianRegularization::None,
    )
    .unwrap_err();
    assert!(matches!(err, ParSensitivityError::SingularJacobian { .. }));

    // DiagonalFloor floors diagonal index 1 to 0.01 and succeeds cleanly.
    let conv_floor = ZeroToParConverter::from_jacobian(
        singular_j.clone(),
        base.clone(),
        ParJacobianRegularization::DiagonalFloor { threshold: 0.01 },
    )
    .unwrap();
    assert_eq!(conv_floor.regularized_indices(), &[1]);
    assert!((conv_floor.regularized_jacobian()[(1, 1)] - 0.01).abs() < 1e-15);
    let dz = vec![10.0, -5.0, 3.0];
    let dp = conv_floor.convert_zero_to_par(&dz).unwrap();
    let dz_rt = conv_floor.convert_par_to_zero(&dp).unwrap();
    for (a, b) in dz.iter().zip(dz_rt.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // Tikhonov ridge adds lambda preserving negative diagonal sign.
    let small_neg_j = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.25, -0.002]);
    let conv_tikh = ZeroToParConverter::from_jacobian(
        small_neg_j,
        vec![0.02, 0.03],
        ParJacobianRegularization::Tikhonov {
            threshold: 0.01,
            lambda: 0.05,
        },
    )
    .unwrap();
    assert_eq!(conv_tikh.regularized_indices(), &[1]);
    assert!((conv_tikh.regularized_jacobian()[(1, 1)] - (-0.052)).abs() < 1e-15);
}

// ============================================================================
// 2. P&L Explain Engine Tests (Cubic Convergence, Block Decomposition, Theta/Dirty P&L)
// ============================================================================

fn build_pnl_explain_snapshot(as_of: Date) -> MultiCurveMarketSnapshot {
    let dc = DayCounter::Act365Fixed;
    let usd_group = MultiCurveGroupSpec::new("USD", 2)
        .with_options(tight_opts())
        .with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Months(6), false),
                day_counter: dc.clone(),
            },
            0.0440,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0435,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0425,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0465,
        )
        .with_instrument(
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: 1,
                disc_idx: 0,
                pillar_curve_idx: 1,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                fixed_frequency: Frequency::Annual,
                fixed_day_counter: dc.clone(),
                float_frequency: Some(Frequency::Quarterly),
                float_day_counter: Some(dc.clone()),
                curve_day_counter: Some(dc.clone()),
            },
            0.0455,
        );

    let eur_group = MultiCurveGroupSpec::new("EUR", 1)
        .with_options(tight_opts())
        .with_instrument(
            MultiCurveInstrument::Deposit {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Months(6), false),
                day_counter: dc.clone(),
            },
            0.0290,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(1), false),
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
            0.0285,
        )
        .with_instrument(
            MultiCurveInstrument::OisSwap {
                curve_idx: 0,
                start: as_of,
                end: as_of.add_period(Period::Years(2), false),
                frequency: Frequency::Annual,
                day_counter: dc,
            },
            0.0275,
        );

    MultiCurveMarketSnapshot {
        ref_date: as_of,
        curve_groups: vec![usd_group, eur_group],
        fx_spots: vec![1.10],
        ir_lgm_alphas: vec![0.0085, 0.0075],
        ir_lgm_reversions: vec![0.03, 0.025],
        fx_vols: vec![0.11],
        correlations: vec![0.35, -0.18, 0.22],
        eq_spots: vec![100.0],
        eq_vols: vec![0.22],
    }
}

fn build_pnl_explain_portfolio(as_of: Date, fx_opt_expiry: f64) -> Vec<MultiCurveTrade> {
    let dc = DayCounter::Act365Fixed;
    let dsl_src = r#"
        var coupon = 0.0;
        event 0.5 {
            if (spot(0) >= 101.0) {
                coupon = 0.05;
            } else {
                coupon = 0.015;
            }
            pay(coupon, 0.5);
        }
        event 1.0 {
            pay(1.0 + 0.008 * (spot(0) - 95.0), 1.0);
        }
    "#;
    let prog = parse_script_dsl(dsl_src).unwrap();
    let compiled = compile_dsl_fuzzy(&prog, 5.0, HistoricalFixings::default()).unwrap();

    vec![
        MultiCurveTrade::MultiCurveIrsSwap {
            id: 1,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 1,
            fx_index: None,
            notional: 100.0,
            fixed_rate: 0.0430,
            start: as_of,
            end: as_of.add_period(Period::Years(2), false),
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
                notional: 110.0,
                kind: XccyLegKind::Floating {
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
                notional: 100.0,
                kind: XccyLegKind::Fixed { fixed_rate: 0.029 },
                frequency: Frequency::Annual,
                accrual_dc: dc.clone(),
                curve_dc: dc.clone(),
                exchange_notionals: true,
            },
            fx_index: 0,
            start: as_of,
            end: as_of.add_period(Period::Years(2), false),
            receive_foreign: true,
        },
        MultiCurveTrade::FxForward {
            id: 3,
            dom_curve_group: 0,
            dom_disc_curve_idx: 0,
            for_curve_group: 1,
            for_disc_curve_idx: 0,
            fx_index: 0,
            foreign_notional: 80.0,
            strike_rate: 1.115,
            maturity_date: as_of.add_period(Period::Years(1), false),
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
            notional: 50.0,
            strike: 1.12,
            expiry: fx_opt_expiry,
            is_call: true,
        },
        MultiCurveTrade::SavineDslNote {
            id: 5,
            compiled,
            currency_curves: vec![(0, 0)],
            currency_fx_indices: vec![None],
            horizon_override: Some(1.0),
            notional: 10.0,
            scenario: DslScenarioSpec::GbmMonteCarlo {
                n_paths: 64,
                seed: 42,
                eq_indices: vec![0],
                asset_currencies: vec![0],
                dividend_yields: vec![0.01],
            },
        },
    ]
}

fn perturb_snapshot(base: &MultiCurveMarketSnapshot, scale: f64) -> MultiCurveMarketSnapshot {
    let mut s = base.clone();
    // Perturb all factor domains simultaneously.
    let usd_dir = [0.0040, 0.0055, 0.0070, 0.0050, 0.0065];
    for (q, dq) in s.curve_groups[0].quotes.iter_mut().zip(usd_dir.iter()) {
        *q += scale * dq;
    }
    let eur_dir = [-0.0030, -0.0045, -0.0060];
    for (q, dq) in s.curve_groups[1].quotes.iter_mut().zip(eur_dir.iter()) {
        *q += scale * dq;
    }
    s.fx_spots[0] += scale * 0.06;
    s.eq_spots[0] += scale * 4.0;
    s.ir_lgm_alphas[0] += scale * 0.0015;
    s.ir_lgm_alphas[1] += scale * 0.0012;
    s.fx_vols[0] += scale * 0.018;
    s.eq_vols[0] += scale * 0.025;
    s.correlations[0] += scale * 0.08;
    s.correlations[1] += scale * 0.06;
    s.correlations[2] -= scale * 0.07;
    s
}

#[test]
fn seasoned_projection_only_ois_reprices_its_pillar_and_quote_risk() {
    let today = d(2026, 1, 1);
    let end = d(2027, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let mut dag = MultiCurvePortfolioDag::new();
    let mut market = build_pnl_explain_snapshot(today);
    let strike = 0.04;
    // One payment is left. For annual coupons the preceding payment settled today.
    for (start, frequency, accrual) in [
        (today.add_days(-30), Frequency::Once, 395. / 365.),
        (today.add_days(-365), Frequency::Annual, 1.),
    ] {
        let ois = MultiCurveInstrument::OisSwap {
            curve_idx: 0,
            start,
            end,
            frequency,
            day_counter: dc.clone(),
        };
        market.curve_groups = vec![
            MultiCurveGroupSpec::new("USD", 1)
                .with_options(tight_opts())
                .with_instrument(ois, strike),
        ];
        let trades = [MultiCurveTrade::domestic_ois_swap(
            1,
            1e8,
            strike,
            start,
            end,
            frequency,
            dc.clone(),
            SwapType::Payer,
        )];
        for quote in [strike, 0.038] {
            market.curve_groups[0].quotes[0] = quote;
            let mark = dag.evaluate_with_quote_hessian(&trades, &market).unwrap();
            let fresh = MultiCurvePortfolioDag::new()
                .evaluate_with_quote_hessian(&trades, &market)
                .unwrap();
            assert_eq!(mark.total_npv, fresh.total_npv);
            assert_eq!(mark.quote_deltas, fresh.quote_deltas);
            assert_eq!(mark.quote_hessian, fresh.quote_hessian);
            let ann = 1e8 * accrual / (1. + quote);
            let delta = ann * (1. + strike) / (1. + quote);
            assert!((mark.total_npv - ann * (quote - strike)).abs() < 1e-6);
            assert!((mark.quote_deltas[0] - delta).abs() < 1e-5);
            assert!((mark.quote_hessian[(0, 0)] + 2. * delta / (1. + quote)).abs() < 1e-5);
        }
    }
    let paid = ParCurveInstrument::ois(0, today.add_days(-365), today, Frequency::Annual, dc);
    assert!(
        paid.try_par_rate(&dag.cached_curve_group(0).unwrap().system.curves)
            .is_err()
    );
}

#[test]
fn par_conversion_requires_a_current_calibration() {
    let date = d(2026, 2, 2);
    let system = build_single_curve_system(date, &[0.03, 0.031, 0.032, 0.033, 0.034]);
    let instruments = single_curve_par_instruments(date);
    let convert = |s: &MultiCurveSystem| {
        ZeroToParConverter::from_multicurve_system(s, &instruments, Default::default())
    };
    let control = convert(&system).unwrap();
    for field in 0..4 {
        let mut stale = system.clone();
        match field {
            0 => stale.parameters[0] += 0.01,
            1 => stale.quotes[0] += 0.01,
            2 => stale.curves[0].discounts[0] += 0.01,
            _ => stale.sensitivity.j_q[(0, 0)] += 0.01,
        }
        assert!(!stale.matches_snapshot());
        assert!(matches!(
            convert(&stale),
            Err(ParSensitivityError::Curve(_))
        ));
    }
    assert_eq!(convert(&system).unwrap().jacobian(), control.jacobian());
}

#[test]
fn clean_pnl_rejects_relabelled_quotes_and_changes_outside_the_factor_vector() {
    use ql_portfolio::PnlExplainError;
    let date = d(2026, 2, 2);
    let base = build_pnl_explain_snapshot(date);
    let trades = build_pnl_explain_portfolio(date, 1.5);
    let mut dag = MultiCurvePortfolioDag::new();
    let engine = PnlExplainEngine::new();
    let warm = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    let mut reordered = base.clone();
    reordered.curve_groups[0].instruments.swap(1, 2);
    reordered.curve_groups[0].quotes.swap(1, 2);
    // Reordering whole OIS rows leaves the market unchanged but moves the delta buckets.
    let mark = MultiCurvePortfolioDag::new()
        .evaluate_portfolio(&trades, &reordered)
        .unwrap();
    assert!((mark.total_npv - warm.total_npv).abs() < 1e-6);
    let mut renamed = base.clone();
    renamed.curve_groups[0].name = "GBP".into();
    let mut rolled = base.clone();
    rolled.curve_groups[0].reference_dates = vec![date, date.add_days(1)];
    for other in [reordered, renamed, rolled] {
        assert_eq!(base.risk_factor_layout(), other.risk_factor_layout());
        assert!(matches!(
            engine.explain_clean(&mut dag, &trades, &base, &other),
            Err(PnlExplainError::LayoutMismatch(_))
        ));
        assert!(matches!(
            engine.explain_stress(&mut dag, &trades, &base, &other),
            Err(PnlExplainError::LayoutMismatch(_))
        ));
    }
    let mut dynamics = base.clone();
    dynamics.ir_lgm_reversions[0] += 0.1;
    assert_eq!(
        snapshot_factor_vector(&dynamics),
        snapshot_factor_vector(&base)
    );
    assert!(matches!(
        engine.explain_clean(&mut dag, &trades, &base, &dynamics),
        Err(PnlExplainError::InvalidRequest(_))
    ));
    assert_eq!(dag.total_trades_recomputed(), warm.total_trades_recomputed);
    let mut explicit = base.clone();
    explicit.curve_groups[0].reference_dates = vec![date; 2];
    let report = engine
        .explain_clean(&mut dag, &trades, &base, &explicit)
        .unwrap();
    assert_eq!(report.portfolio.full_reval_clean_pnl, 0.);
    assert_eq!(dag.last_trades_recomputed(), 0);

    let stress = engine
        .explain_stress(&mut dag, &trades, &base, &dynamics)
        .unwrap();
    assert!(stress.factor_shifts.iter().all(|&x| x == 0.));
    let p = stress.portfolio;
    assert_ne!(p.full_reval_clean_pnl, 0.);
    assert_eq!(p.full_reval_clean_pnl, p.unexplained_pnl);
    assert_eq!(p.taylor_explained_pnl, 0.);
    assert_eq!(p.base_npv, warm.total_npv);
    for row in stress.trades {
        let a = row.attribution;
        assert_eq!(a.unexplained_pnl, a.full_reval_clean_pnl);
        assert_eq!(a.taylor_explained_pnl, 0.);
    }

    // Neither a quote shock nor an instrument reordering can be hidden
    // inside a model change.
    dynamics.fx_spots[0] += 0.01;
    assert!(matches!(
        engine.explain_stress(&mut dag, &trades, &base, &dynamics),
        Err(PnlExplainError::InvalidRequest(_))
    ));
    dynamics
        .ir_lgm_reversions
        .clone_from(&base.ir_lgm_reversions);
    assert_eq!(
        engine
            .explain_stress(&mut dag, &trades, &base, &dynamics)
            .unwrap(),
        engine
            .explain_clean(&mut dag, &trades, &base, &dynamics)
            .unwrap()
    );
}

#[test]
fn pnl_breakdown_preserves_cached_portfolio_and_does_not_publish_partial_books() {
    let as_of = d(2026, 2, 2);
    let base = build_pnl_explain_snapshot(as_of);
    let mut trades = build_pnl_explain_portfolio(as_of, 1.5);
    let engine = PnlExplainEngine::new();
    let mut dag = MultiCurvePortfolioDag::new();
    let warm = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    trades.reverse();
    let report = engine
        .explain_clean(&mut dag, &trades, &base, &base)
        .unwrap();
    assert!(
        report
            .trades
            .iter()
            .map(|r| r.trade_id)
            .eq(trades.iter().map(|t| t.id()))
    );
    assert_eq!(dag.total_trades_recomputed(), trades.len());
    let mut invalid = trades.clone();
    if let MultiCurveTrade::MultiCurveIrsSwap { notional, .. } = invalid.last_mut().unwrap() {
        *notional = f64::NAN;
    }
    let moved = perturb_snapshot(&base, 0.2);
    assert!(
        engine
            .explain_clean(&mut dag, &invalid, &moved, &moved)
            .is_err()
    );
    assert_eq!(
        dag.total_curve_groups_rebuilt(),
        warm.total_curve_groups_rebuilt
    );
    assert_eq!(dag.cached_trade_count(), trades.len());
    trades.reverse();
    let hit = dag.evaluate_with_quote_hessian(&trades, &base).unwrap();
    assert_eq!(hit.last_trades_recomputed, 0);
    assert_eq!(hit.quote_hessian, warm.quote_hessian);
}

#[test]
fn pnl_explain_cubic_convergence_and_trade_portfolio_reconciliation() {
    let as_of = d(2026, 2, 2);
    let base = build_pnl_explain_snapshot(as_of);
    let trades = build_pnl_explain_portfolio(as_of, 1.5);
    let engine = PnlExplainEngine::new();
    let mut dag = MultiCurvePortfolioDag::new();

    let scales = [1.0, 0.5, 0.25];
    let mut unexplained = Vec::with_capacity(scales.len());

    for &h in &scales {
        let target = perturb_snapshot(&base, h);
        let report = engine
            .explain_clean(&mut dag, &trades, &base, &target)
            .unwrap();
        let p = &report.portfolio;

        // Factor block partition identities.
        let delta_sum =
            p.ir_delta_pnl + p.fx_delta_pnl + p.eq_delta_pnl + p.vol_vega_pnl + p.corr_pnl;
        assert!((delta_sum - p.first_order_delta_pnl).abs() < 1e-12);
        assert!((p.ir_delta_pnl_by_group.iter().sum::<f64>() - p.ir_delta_pnl).abs() < 1e-12);
        assert!(
            (p.ir_vol_vega_pnl + p.fx_vol_vega_pnl + p.eq_vol_vega_pnl - p.vol_vega_pnl).abs()
                < 1e-12
        );
        assert!((p.pure_gamma_pnl + p.cross_gamma_pnl - p.second_order_gamma_pnl).abs() < 1e-12);
        let block_gamma_sum = p.ir_gamma_pnl
            + p.fx_gamma_pnl
            + p.eq_gamma_pnl
            + p.vol_gamma_pnl
            + p.corr_gamma_pnl
            + p.cross_asset_gamma_pnl;
        assert!((block_gamma_sum - p.second_order_gamma_pnl).abs() < 1e-12);
        assert!(
            (p.full_reval_clean_pnl - p.taylor_explained_pnl - p.unexplained_pnl).abs() < 1e-12
        );

        // Confirm every risk block is genuinely active.
        assert!(p.ir_delta_pnl.abs() > 1e-4);
        assert!(p.fx_delta_pnl.abs() > 1e-4);
        assert!(p.eq_delta_pnl.abs() > 1e-4);
        assert!(p.vol_vega_pnl.abs() > 1e-5);
        assert!(p.corr_pnl.abs() > 1e-6);
        assert!(p.pure_gamma_pnl.abs() > 1e-6);
        assert!(p.cross_gamma_pnl.abs() > 1e-6);

        // Trade rows sum identically to portfolio attribution.
        assert_eq!(report.trades.len(), trades.len());
        let sum_clean: f64 = report
            .trades
            .iter()
            .map(|r| r.attribution.full_reval_clean_pnl)
            .sum();
        let sum_delta: f64 = report
            .trades
            .iter()
            .map(|r| r.attribution.first_order_delta_pnl)
            .sum();
        let sum_pure_g: f64 = report
            .trades
            .iter()
            .map(|r| r.attribution.pure_gamma_pnl)
            .sum();
        let sum_cross_g: f64 = report
            .trades
            .iter()
            .map(|r| r.attribution.cross_gamma_pnl)
            .sum();
        let sum_unexp: f64 = report
            .trades
            .iter()
            .map(|r| r.attribution.unexplained_pnl)
            .sum();
        assert!((sum_clean - p.full_reval_clean_pnl).abs() < 1e-11);
        assert!((sum_delta - p.first_order_delta_pnl).abs() < 1e-11);
        assert!((sum_pure_g - p.pure_gamma_pnl).abs() < 1e-11);
        assert!((sum_cross_g - p.cross_gamma_pnl).abs() < 1e-11);
        assert!((sum_unexp - p.unexplained_pnl).abs() < 1e-11);

        unexplained.push(p.unexplained_pnl.abs());
    }

    // Cubic convergence O(h^3): |ε(h/2)| / |ε(h)| -> 1/8 = 0.125.
    let ratio_1 = unexplained[1] / unexplained[0];
    let ratio_2 = unexplained[2] / unexplained[1];
    assert!(
        (ratio_1 - 0.125).abs() < 0.015,
        "expected cubic ratio ~0.125 for h -> h/2, got {ratio_1} (eps={unexplained:?})"
    );
    assert!(
        (ratio_2 - 0.125).abs() < 0.008,
        "expected cubic ratio ~0.125 for h/2 -> h/4, got {ratio_2} (eps={unexplained:?})"
    );
}

#[test]
fn pnl_explain_theta_rolldown_dirty_and_historical_taylor_parity() {
    let t0 = d(2026, 2, 2);
    let t1 = t0.add_period(Period::Days(30), false);
    let base = build_pnl_explain_snapshot(t0);
    let target = perturb_snapshot(&base, 0.25);
    let aged_base = build_pnl_explain_snapshot(t1);
    let aged_target = perturb_snapshot(&aged_base, 0.25);

    let trades_t0 = build_pnl_explain_portfolio(t0, 1.5);
    let trades_t1 = build_pnl_explain_portfolio(t0, 1.5 - 30.0 / 365.0);

    let mut cashflows = BTreeMap::new();
    cashflows.insert(1, 0.45);
    cashflows.insert(2, -0.15);

    let engine = PnlExplainEngine::new();
    let mut dag = MultiCurvePortfolioDag::new();
    let req = PnlExplainRequest::clean(&trades_t0, &base, &target)
        .with_aged_base(&aged_base)
        .with_aged_target(&aged_target)
        .with_aged_trades(&trades_t1)
        .with_realized_cashflows(cashflows);

    let report = engine.explain(&mut dag, &req).unwrap();
    let p = &report.portfolio;

    // An additional realized cash payment enters both dirty values equally.
    // It must not change the mixed market/time move or the dirty residual.
    let mut paid = req.clone();
    paid.realized_cashflows_by_trade.insert(1, 1e17);
    let with_payment = engine.explain(&mut dag, &paid).unwrap().portfolio;
    assert_eq!(p.time_market_cross_pnl, with_payment.time_market_cross_pnl);
    assert_eq!(p.unexplained_dirty_pnl, with_payment.unexplained_dirty_pnl);

    assert!((p.realized_cashflows - 0.30).abs() < 1e-15);
    assert!(p.aged_base_npv.is_some());
    assert!(p.aged_target_npv.is_some());
    assert!(
        (p.theta_and_rolldown_pnl - (p.aged_base_npv.unwrap() - p.base_npv + 0.30)).abs() < 1e-12
    );
    assert!(
        (p.full_reval_dirty_pnl - (p.aged_target_npv.unwrap() - p.base_npv + 0.30)).abs() < 1e-12
    );
    assert!(
        (p.full_reval_dirty_pnl
            - (p.full_reval_clean_pnl + p.theta_and_rolldown_pnl + p.time_market_cross_pnl))
            .abs()
            < 1e-12
    );
    assert!(
        (p.taylor_explained_dirty_pnl - (p.theta_and_rolldown_pnl + p.taylor_explained_pnl)).abs()
            < 1e-12
    );

    // Verify aged_target_snapshot without aged_base_snapshot attributes theta cleanly when delta_q = 0,
    // and mismatched or backward aged ref_dates are rejected.
    let req_aged_target_only = PnlExplainRequest::clean(&trades_t0, &base, &base)
        .with_aged_target(&aged_base)
        .with_aged_trades(&trades_t1);
    let rpt_to = engine.explain(&mut dag, &req_aged_target_only).unwrap();
    assert!(rpt_to.portfolio.unexplained_dirty_pnl.abs() < 1e-12);

    let prior_date = t0.add_period(Period::Days(-5), false);
    let bad_aged = build_pnl_explain_snapshot(prior_date);
    let req_bad_date =
        PnlExplainRequest::clean(&trades_t0, &base, &target).with_aged_base(&bad_aged);
    assert!(engine.explain(&mut dag, &req_bad_date).is_err());

    // HistoricalSensiPnlCalculator batch Taylor evaluation matches explain_clean identically.
    let base_summary = dag.evaluate_with_quote_hessian(&trades_t0, &base).unwrap();
    let q0 = snapshot_factor_vector(&base);
    let q1 = snapshot_factor_vector(&target);
    let dq: Vec<f64> = q1.iter().zip(q0.iter()).map(|(a, b)| a - b).collect();
    let hist = engine
        .evaluate_historical_taylor_pnls(&base_summary, std::slice::from_ref(&dq))
        .unwrap();
    assert_eq!(hist.len(), 1);
    assert!((hist[0].first_order_delta_pnl - p.first_order_delta_pnl).abs() < 1e-12);
    assert!((hist[0].pure_gamma_pnl - p.pure_gamma_pnl).abs() < 1e-12);
    assert!((hist[0].cross_gamma_pnl - p.cross_gamma_pnl).abs() < 1e-12);
    assert!((hist[0].total_taylor_pnl - p.taylor_explained_pnl).abs() < 1e-12);

    // Generic <T: Real> Taylor component rollback hygiene on error.
    let guard = TapeScope::guard();
    let before = TapeScope::with_active(|t| t.ops.len());
    let g_tv = vec![TapeScope::with_active(|t| t.input(1.0))];
    let h_tv = vec![TapeScope::with_active(|t| t.input(f64::NAN))];
    let d_tv = vec![TapeScope::with_active(|t| t.input(0.1))];
    let ops_after_inputs = TapeScope::with_active(|t| t.ops.len());
    assert!(ops_after_inputs > before);
    let err = try_taylor_pnl_components(&g_tv, &h_tv, &d_tv);
    assert!(err.is_err());
    let ops_after_err = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(ops_after_err, ops_after_inputs);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

// ============================================================================
// 3. Regulatory Market Risk Backtesting Tests (Basel, Kupiec, Christoffersen, Acerbi-Szekely, SIMM)
// ============================================================================

#[test]
fn basel_traffic_light_250_day_schedule_and_arbitrary_n_binomial_scaling() {
    let rag = [0.95, 0.9999];
    assert_eq!(basel_traffic_light_bounds(250, 0.99, rag).unwrap(), [4, 9]);

    let expected_250 = [
        (0, BaselTrafficLightZone::Green, 3.00),
        (4, BaselTrafficLightZone::Green, 3.00),
        (5, BaselTrafficLightZone::Amber, 3.40),
        (6, BaselTrafficLightZone::Amber, 3.50),
        (7, BaselTrafficLightZone::Amber, 3.65),
        (8, BaselTrafficLightZone::Amber, 3.75),
        (9, BaselTrafficLightZone::Amber, 3.85),
        (10, BaselTrafficLightZone::Red, 4.00),
        (15, BaselTrafficLightZone::Red, 4.00),
    ];
    for (exc, exp_zone, exp_k) in expected_250 {
        let res = basel_traffic_light(250, exc, 0.99, rag).unwrap();
        assert_eq!(res.zone, exp_zone, "exceptions={exc}");
        assert!(
            (res.capital_multiplier - exp_k).abs() < 1e-12,
            "exceptions={exc}: k={} vs {exp_k}",
            res.capital_multiplier
        );
    }

    // Verify exact binomial quantile scaling for arbitrary sample sizes N >= 1.
    for n in [1usize, 5, 50, 100, 250, 500, 1000] {
        let bounds = basel_traffic_light_bounds(n, 0.99, rag).unwrap();
        assert!(bounds[0] <= bounds[1]);
        assert!(bounds[1] <= n);
        // Check quantile definition: CDF(bound + 1) >= level, and if bound > 0 then CDF(bound) < level.
        for (&b, &lvl) in bounds.iter().zip(rag.iter()) {
            let next_k = (b + 1).min(n);
            let res_next = basel_traffic_light(n, next_k, 0.99, rag).unwrap();
            assert!(
                res_next.binomial_cdf >= lvl - 1e-12,
                "N={n}, b={b}, lvl={lvl}: cdf({})={}",
                next_k,
                res_next.binomial_cdf
            );
            if b > 0 {
                let res_b = basel_traffic_light(n, b, 0.99, rag).unwrap();
                assert!(
                    res_b.binomial_cdf < lvl + 1e-12,
                    "N={n}, b={b}, lvl={lvl}: cdf({b})={}",
                    res_b.binomial_cdf
                );
            }
        }
    }
    // At N=500, 99% VaR: expected exceptions = 5 -> Green max = 8, Amber max = 14.
    assert_eq!(basel_traffic_light_bounds(500, 0.99, rag).unwrap(), [8, 14]);
}

#[test]
fn kupiec_pof_exact_boundaries_and_known_values() {
    // 0 exceptions boundary (exact limit -2*N*ln(1-p), no NaN).
    let k0 = kupiec_pof_test(250, 0, 0.99).unwrap();
    let expected_lr0 = -2.0 * 250.0 * (0.99_f64).ln();
    assert!((k0.lr_uc - expected_lr0).abs() < 1e-12);
    assert!(k0.p_value.is_finite() && k0.p_value > 0.0 && k0.p_value < 0.05);

    // N exceptions boundary (exact limit -2*N*ln(p), no NaN).
    let kn = kupiec_pof_test(50, 50, 0.99).unwrap();
    let expected_lrn = -2.0 * 50.0 * (0.01_f64).ln();
    assert!((kn.lr_uc - expected_lrn).abs() < 1e-12);
    assert!(kn.p_value.is_finite() && kn.p_value < 1e-10);

    // Exact nominal failure rate -> LR_uc = 0, p_value = 1.
    let k_exact = kupiec_pof_test(1000, 10, 0.99).unwrap();
    assert!(k_exact.lr_uc.abs() < 1e-14);
    assert!((k_exact.p_value - 1.0).abs() < 1e-14);

    // 10 exceptions in 250 days at 99% VaR.
    let k10 = kupiec_pof_test(250, 10, 0.99).unwrap();
    let manual_lr = 2.0 * (10.0 * (0.04_f64 / 0.01).ln() + 240.0 * (0.96_f64 / 0.99).ln());
    assert!((k10.lr_uc - manual_lr).abs() < 1e-12);
    assert!(k10.p_value < 0.001);
}

#[test]
fn backtest_kupiec_likelihood_is_stable_near_both_probability_limits() {
    for q in [f64::from_bits(1), 1e-30, 1.0_f64.next_down()] {
        // Half of the sample breaches, so the fitted likelihood is (1/4)^(N/2).
        let expected = -100.0 * (4.0_f64.ln() + q.ln() + (-q).ln_1p());
        let result = kupiec_pof_test(100, 50, q).unwrap();
        assert!(
            (result.lr_uc / expected - 1.).abs() < 1e-14,
            "{q}: {result:?}"
        );
        assert_eq!(result.p_value, 0.0);
    }
    let all = kupiec_pof_test(100, 100, 1e-30).unwrap();
    assert!((all.lr_uc / 2e-28 - 1.0).abs() < 1e-14);
    let near = kupiec_pof_test(1_000_000, 500_001, 0.5).unwrap();
    assert!((near.lr_uc - 4e-6).abs() < 1e-14);
}

#[test]
fn backtest_var_and_es_share_the_same_exceedances_for_every_benchmark() {
    use BacktestBenchmarkKind::*;
    let bt = MarketRiskBacktester::new(0.75, 2.).unwrap();
    for (kind, indices) in [
        (SimmMargin, &[1, 2, 3][..]),
        (HistoricalSimulation, &[3][..]),
    ] {
        let report = bt
            .backtest_var_and_es_scalar(&[-10., -11., -12., -13.], 10., 12., kind)
            .unwrap();
        assert_eq!(report.exception_indices, indices);
        let es = report.acerbi_szekely.unwrap();
        assert_eq!(es.exceptions, indices.len());
        let sum = if kind == SimmMargin { 3. } else { 13. / 12. };
        assert!((es.z1.unwrap() - (1. - sum / indices.len() as f64)).abs() < 1e-14);
        assert!((es.z2 - (1. - sum)).abs() < 1e-14);
    }
}

#[test]
fn backtest_moments_preserve_representable_extreme_cash_scales() {
    use BacktestBenchmarkKind::*;
    let bt = MarketRiskBacktester::new(0.75, 0.).unwrap();
    for kind in [
        HistoricalSimulation,
        HistoricalTaylorSensi,
        ParametricNormal,
    ] {
        let moments = bt.benchmark_var_and_es(&[-1e308; 16], kind).unwrap();
        assert_eq!(moments, (1e308, 1e308));
    }
    // At 75% confidence the tail includes the worst loss and half the next tied loss.
    let tail = bt
        .benchmark_var_and_es(&[-3., 1., -6., 0., -3., 2.], HistoricalSimulation)
        .unwrap();
    assert_eq!(tail, (3., 5.));
    let tiny = f64::from_bits(1);
    assert_eq!(
        bt.benchmark_var_and_es(&[-tiny], HistoricalSimulation)
            .unwrap(),
        (tiny, tiny)
    );
    let (var, es) = bt
        .benchmark_var_and_es(&[-1., 1.], ParametricNormal)
        .unwrap();
    for scale in [1e-250, 1e200] {
        let (v, e) = bt
            .benchmark_var_and_es(&[-scale, scale], ParametricNormal)
            .unwrap();
        assert!((v / scale - var).abs() < 1e-14);
        assert!((e / scale - es).abs() < 1e-14);
    }
    assert!(matches!(
        bt.benchmark_var_and_es(&[-f64::MAX, f64::MAX], ParametricNormal),
        Err(MarketRiskBacktestError::NonFiniteValue(_))
    ));
    let report = bt
        .backtest_var_scalar(&[0., 0.], f64::MAX, SimmMargin)
        .unwrap();
    assert_eq!(report.mean_risk_threshold, f64::MAX);
}

#[test]
fn christoffersen_edge_cases_and_clustered_vs_independent_exceptions() {
    // With no exceptions, LR_cc is the null deviance of 249 transitions.
    let zeros = vec![false; 250];
    let c0 = christoffersen_test(&zeros, 0.99).unwrap();
    assert_eq!((c0.n00, c0.n01, c0.n10, c0.n11), (249, 0, 0, 0));
    assert_eq!(c0.lr_ind, 0.0);
    assert_eq!(c0.p_value_ind, 1.0);
    let k0 = kupiec_pof_test(249, 0, 0.99).unwrap();
    assert!((c0.lr_cc - k0.lr_uc).abs() < 1e-13);
    assert!((c0.p_value_cc - (-0.5 * c0.lr_cc).exp()).abs() < 1e-14);

    // All N exceptions: finite, LR_ind = 0, no NaN.
    let ones = vec![true; 40];
    let cn = christoffersen_test(&ones, 0.99).unwrap();
    assert_eq!((cn.n00, cn.n01, cn.n10, cn.n11), (0, 0, 0, 39));
    assert_eq!(cn.lr_ind, 0.0);
    assert!(cn.p_value_cc.is_finite());

    // Single observation N = 1.
    let c1 = christoffersen_test(&[true], 0.99).unwrap();
    assert_eq!((c1.n00, c1.n01, c1.n10, c1.n11), (0, 0, 0, 0));
    assert_eq!(c1.lr_ind, 0.0);

    // Clustered vs independent with identical N=250, x=5.
    let mut clustered = vec![false; 250];
    for flag in &mut clustered[100..105] {
        *flag = true;
    }
    let mut independent = vec![false; 250];
    for idx in [20, 70, 120, 170, 220] {
        independent[idx] = true;
    }

    let cc_clust = christoffersen_test(&clustered, 0.99).unwrap();
    let cc_indep = christoffersen_test(&independent, 0.99).unwrap();
    assert_eq!((cc_clust.n01, cc_clust.n11, cc_clust.n10), (1, 4, 1));
    assert_eq!((cc_indep.n01, cc_indep.n11, cc_indep.n10), (5, 0, 5));

    // Clustered exceptions trigger massive LR_ind and tiny p_value_ind; spaced ones pass cleanly.
    assert!(cc_clust.lr_ind > 25.0);
    assert!(cc_clust.p_value_ind < 1e-6);
    assert!(cc_clust.p_value_cc < 1e-5);
    assert!(cc_indep.lr_ind < 0.5);
    assert!(cc_indep.p_value_ind > 0.5);
    assert!(cc_clust.lr_cc > cc_indep.lr_cc + 20.0);
    assert!((cc_clust.p_value_cc - (-0.5 * cc_clust.lr_cc).exp()).abs() < 1e-14);
    assert!((cc_indep.p_value_cc - (-0.5 * cc_indep.lr_cc).exp()).abs() < 1e-14);
}

#[test]
fn binomial_traffic_light_compares_before_rounding_the_tail() {
    // At k=3 and n=24 the exact CDF is
    // (7^24 + 24×7^23 + 276×7^22 + 2024×7^21) / 8^24.
    let lo = 0.6475648632839055_f64;
    let r = basel_traffic_light(24, 3, 0.875, [lo, lo.next_up()]).unwrap();
    assert_eq!(r.rag_bounds, [2, 3]);
    assert_eq!(r.zone, BaselTrafficLightZone::Amber);
    // Compare the two cutoffs on opposite sides of CDF(125).
    let lo = 0.5252061065736547_f64;
    let r = basel_traffic_light(250, 125, 0.5, [lo, lo.next_up()]).unwrap();
    assert_eq!(r.rag_bounds, [124, 125]);
    assert_eq!(r.zone, BaselTrafficLightZone::Amber);
    // The per-day miss probability rounds to one, its thousandth power does not.
    let tiny = 1e-17_f64;
    let r = basel_traffic_light(1000, 1000, tiny, [0.95, 0.9999]).unwrap();
    assert_eq!(r.binomial_upper_tail, (1000. * (-tiny).ln_1p()).exp());
}

#[test]
fn conditional_coverage_uses_the_same_transitions_in_both_likelihoods() {
    let c = 0.99_f64;
    for (flags, prob) in [([true, false], c), ([false, true], 1. - c)] {
        let r = christoffersen_test(&flags, c).unwrap();
        assert_eq!(r.exceptions, 1);
        assert_eq!(r.lr_ind, 0.);
        // One deterministic transition in the fitted chain has unit likelihood.
        assert!((r.lr_cc + 2. * prob.ln()).abs() < 1e-14);
        assert!((r.p_value_cc - prob).abs() < 1e-14);
    }
    let r = christoffersen_test(&[true], c).unwrap();
    assert_eq!((r.lr_cc, r.p_value_cc), (0., 1.));
    // Conditioning on the first flag leaves one transition of each type.
    let r = christoffersen_test(&[true, true, false, false, true], c).unwrap();
    assert_eq!((r.n00, r.n01, r.n10, r.n11), (1, 1, 1, 1));
    let expected = (0.5_f64.powi(4) / (c * (1. - c)).powi(2)).ln() * 2.;
    assert!((r.lr_cc - expected).abs() < 1e-13);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn very_long_symmetric_panel_keeps_the_central_count() {
    // At an odd size the CDF at floor(n/2) is exactly 1/2.
    let n = usize::MAX;
    let bound = basel_traffic_light_bounds(n, 0.5, [0.5_f64.next_up(), 0.5000000001]).unwrap();
    assert_eq!(bound, [n / 2, n / 2]);
    for x in [n / 2, n / 2 + 1] {
        let r = kupiec_pof_test(n, x, 0.5).unwrap();
        assert!((r.lr_uc * n as f64 - 1.).abs() < 1e-14);
    }
}

#[test]
fn fz0_joint_forecast_comparison_and_scale() {
    for scale in [1., 100.] {
        let mut pnls = [0.; 20];
        pnls[..3].copy_from_slice(&[-4. * scale, -2. * scale, 4. * scale]);
        let score = |v, e| try_fz0_score(&pnls, &[v * scale; 20], &[e * scale; 20], 0.95).unwrap();
        let base = score(2., 4.);
        assert!((base - (4. * scale).ln()).abs() < 1e-14);
        assert!((score(1., 3.) - base - (2. / 3. + 0.75_f64.ln())).abs() < 1e-14);
    }
    // A single daily score can exceed f64::MAX while its mean is representable.
    let pnl = [-1e308, 0., 0., 0.];
    let score = try_fz0_score(&pnl, &[0.5; 4], &[0.5; 4], 0.5).unwrap();
    assert_eq!(score, 1e308);
    assert!(try_fz0_score(&pnl[..1], &[0.5], &[0.5], 0.5).is_err());
}

#[test]
fn es_murphy_diagram_groups_ties_and_integrates_to_fz0() {
    let pnl = [0., 0., 0., -4.];
    let v = [1.; 4];
    let points = try_es_murphy_diagram(&pnl, &v, &[3.; 4], &v, &[5.; 4], 0.75).unwrap();
    assert_eq!(
        points,
        [
            EsMurphyPoint {
                threshold: 3.,
                left_limit: 0.,
                difference: 1.
            },
            EsMurphyPoint {
                threshold: 5.,
                left_limit: -1.,
                difference: 0.
            },
        ]
    );

    // Direct signed P&L scores at each knot, including a VaR tie.
    let pnl = [-2., 1., -7., -4.];
    let (va, ea) = ([2., 1., 3., 1.], [3., 2., 5., 3.]);
    let (vb, eb) = ([1., 2., 2., 3.], [2., 4., 3., 5.]);
    let points = try_es_murphy_diagram(&pnl, &va, &ea, &vb, &eb, 0.75).unwrap();
    assert_eq!(points.len(), 4);
    for (p, x) in points.iter().zip([2., 3., 4., 5.]) {
        assert_eq!(p.threshold, x);
        for (ties, actual) in [(false, p.left_limit), (true, p.difference)] {
            let score = |v: [f64; 4], e: [f64; 4]| {
                (0..4)
                    .filter(|&i| e[i] < x || (ties && e[i] == x))
                    .map(|i| v[i] - x - (pnl[i] + v[i]).min(0.) / 0.25)
                    .sum::<f64>()
                    / 4.
            };
            assert_eq!(actual, score(va, ea) - score(vb, eb));
        }
    }
    let last = points.last().unwrap();
    assert_ne!(last.difference, 0.);
    let mut integral = last.difference / last.threshold;
    for pair in points.windows(2) {
        let (a, b) = (pair[0].threshold, pair[1].threshold);
        let slope = (pair[1].left_limit - pair[0].difference) / (b - a);
        integral += (pair[0].difference - slope * a) * (1. / a - 1. / b) + slope * (b / a).ln();
    }
    let fz = |v: &[f64], e: &[f64]| try_fz0_score(&pnl, v, e, 0.75).unwrap();
    assert!((integral - (fz(&va, &ea) - fz(&vb, &eb))).abs() < 1e-14);
}

#[test]
fn es_murphy_diagram_validates_both_forecasts_and_handles_large_losses() {
    let diagram = |pnl: &[f64], va: &[f64], ea: &[f64], vb: &[f64], eb: &[f64]| {
        try_es_murphy_diagram(pnl, va, ea, vb, eb, 0.75)
    };
    assert!(diagram(&[], &[], &[], &[], &[]).is_err());
    assert!(diagram(&[0.], &[1.], &[1.], &[], &[2.]).is_err());
    assert!(diagram(&[0.], &[0.], &[1.], &[1.], &[2.]).is_err());
    assert!(diagram(&[0.], &[1.], &[1.], &[2.], &[1.]).is_err());
    assert!(diagram(&[0.], &[1.], &[1.], &[1.], &[f64::NAN]).is_err());
    assert!(diagram(&[-1e308], &[1.], &[1.], &[1.], &[2.]).is_err());
    let joined = diagram(&[-1e308], &[1.], &[2.], &[2.], &[2.]).unwrap();
    assert_eq!(joined[0].difference, 3.);
    let separate = diagram(
        &[-1e308, 0., 0., 0.],
        &[1.; 4],
        &[1.; 4],
        &[1.; 4],
        &[2.; 4],
    )
    .unwrap();
    assert_eq!(separate[0].difference, 1e308);
    assert_eq!(separate[1].difference, 0.);
    let mixed = diagram(
        &[-1e300, -1e150, -8.],
        &[1.; 3],
        &[1.; 3],
        &[1.; 3],
        &[2.; 3],
    )
    .unwrap();
    assert_eq!(mixed[1].difference, 0.);
    let endpoint = try_es_murphy_diagram(&[0.], &[1.], &[1.], &[1.], &[f64::MAX], 0.1).unwrap();
    assert_eq!(endpoint[1].left_limit, -f64::MAX);
    assert_eq!(endpoint[1].difference, 0.);
}

#[test]
fn fz0_checks_forecasts_and_differentiates_selected_exceedances() {
    assert!(try_fz0_score::<f64>(&[], &[], &[], 0.95).is_err());
    assert!(try_fz0_score(&[0.], &[], &[2.], 0.95).is_err());
    for (pnl, var, es, confidence) in [
        (f64::NAN, 1., 2., 0.95),
        (0., 0., 2., 0.95),
        (0., 1., f64::INFINITY, 0.95),
        (0., 1., 2., 1.),
    ] {
        assert!(try_fz0_score(&[pnl], &[var], &[es], confidence).is_err());
    }

    let _guard = TapeScope::guard();
    let input = |v| TapeScope::with_active(|t| t.input(v));
    let (pnl, tie, var, es) = (input(-6.), input(-2.), input(2.), input(4.));
    let before = TapeScope::with_active(|t| t.ops.len());
    assert!(try_fz0_score(&[pnl, tie], &[var, es], &[es, var], 0.5).is_err());
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);

    let score = try_fz0_score(&[pnl, tie], &[var; 2], &[es; 2], 0.5).unwrap();
    let grad = TapeScope::gradient_from(score);
    assert_eq!(grad.gradient(pnl), -0.25);
    assert_eq!(grad.gradient(tie), 0.);
    assert_eq!(grad.gradient(var), 0.);
    assert_eq!(grad.gradient(es), -0.125);
}

#[test]
fn exactly_independent_transition_frequencies_have_unit_p_value() {
    // Transition counts [[9,6],[6,4]] have identical conditional hit rates.
    let mut flags = vec![false; 10];
    flags.extend([true; 5]);
    flags.push(false);
    flags.extend(std::iter::repeat_n([true, false], 5).flatten());
    let r = christoffersen_test(&flags, 0.99).unwrap();
    assert_eq!([r.n00, r.n01, r.n10, r.n11], [9, 6, 6, 4]);
    assert_eq!(r.lr_ind, 0.);
    assert_eq!(r.p_value_ind, 1.);
}

#[test]
fn acerbi_szekely_es_edge_cases_and_gaussian_unbiasedness() {
    // Zero exceptions -> Z1 = None, Z2 = +1.0.
    let pnls_safe = vec![1.0; 100];
    let vars = vec![2.0; 100];
    let ess = vec![3.0; 100];
    let z_zero = acerbi_szekely_es_backtest(&pnls_safe, &vars, &ess, 0.975, 0.0).unwrap();
    assert_eq!(z_zero.exceptions, 0);
    assert_eq!(z_zero.z1, None);
    assert!((z_zero.z2 - 1.0).abs() < 1e-14);

    // Underestimated ES -> strongly negative Z1 and Z2.
    let mut pnls_bad = vec![0.5; 100];
    for p in &mut pnls_bad[0..6] {
        *p = -6.0; // loss = 6.0 > VaR = 2.0, vs predicted ES = 3.0 -> ratio = 2.0
    }
    let z_bad = acerbi_szekely_es_backtest(&pnls_bad, &vars, &ess, 0.975, 0.0).unwrap();
    assert_eq!(z_bad.exceptions, 6);
    // Z1 = 1 - (6 * 2.0 / 6) = -1.0; Z2 = 1 - (6 * 2.0) / (100 * 0.025) = 1 - 4.8 = -3.8
    assert!((z_bad.z1.unwrap() - (-1.0)).abs() < 1e-12);
    assert!((z_bad.z2 - (-3.8)).abs() < 1e-12);

    // Large-sample Gaussian simulation verifying E[Z_1] ≈ 0 and E[Z_2] ≈ 0 under true law.
    let n_sim = 400_000usize;
    let rng = PhiloxRng::new(2026_1206);
    let mu = 0.05;
    let sigma = 1.75;
    let mut pnls_gauss = Vec::with_capacity(n_sim);
    for blk in 0..(n_sim / 4) {
        for z in rng.normal4(blk as u64, 0) {
            pnls_gauss.push(mu + sigma * z);
        }
    }

    for &conf in &[0.975, 0.99] {
        let z_q = inv_norm_cdf(conf);
        let true_var = -mu + sigma * z_q;
        let true_es = -mu + sigma * norm_pdf(z_q) / (1.0 - conf);

        let bt = MarketRiskBacktester::new(conf, 0.0).unwrap();
        let report = bt
            .backtest_var_and_es_scalar(
                &pnls_gauss,
                true_var,
                true_es,
                BacktestBenchmarkKind::ParametricNormal,
            )
            .unwrap();
        let as_res = report.acerbi_szekely.unwrap();
        // Monte Carlo standard error of Z2 is ~ 1 / sqrt(N * (1 - conf)).
        let approx_se_z2 = 1.0 / ((n_sim as f64) * (1.0 - conf)).sqrt();
        assert!(
            as_res.z1.unwrap().abs() < 0.015,
            "conf={conf}: expected Z1 ≈ 0, got {}",
            as_res.z1.unwrap()
        );
        assert!(
            as_res.z2.abs() < 3.0 * approx_se_z2,
            "conf={conf}: expected Z2 ≈ 0 (3*SE = {:.4}), got {}",
            3.0 * approx_se_z2,
            as_res.z2
        );
    }

    // Generic <T: Real> AD derivative & rollback hygiene check on try_acerbi_szekely_z1_z2.
    let guard = TapeScope::guard();
    let es_var = TapeScope::with_active(|t| t.input(3.0));
    let pnls_tv = vec![TapeVar::from_f64(-6.0), TapeVar::from_f64(1.0)];
    let vars_tv = vec![TapeVar::from_f64(2.0); 2];
    let ess_tv = vec![es_var; 2];
    let (z1_tv, z2_tv, n_exc) =
        try_acerbi_szekely_z1_z2(&pnls_tv, &vars_tv, &ess_tv, 0.5, 0.0).unwrap();
    assert_eq!(n_exc, 1);
    let adj = TapeScope::gradient_from(z2_tv);
    // Z2 = 1 - (6 / es) / (2 * 0.5) = 1 - 6 / es => dZ2/d(es) = +6 / es^2 = 6/9 = 2/3.
    assert!((adj.gradient(es_var) - 6.0 / 9.0).abs() < 1e-12);
    assert!((z1_tv.unwrap().val - (-1.0)).abs() < 1e-12);

    // Rollback on invalid non-positive ES.
    let bad_es = vec![TapeScope::with_active(|t| t.input(0.0)); 2];
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let err = try_acerbi_szekely_z1_z2(&pnls_tv, &vars_tv, &bad_es, 0.99, 0.0);
    assert!(matches!(
        err,
        Err(MarketRiskBacktestError::NonPositiveExpectedShortfall { index: 0, .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn bilateral_simm_and_benchmark_var_es_end_to_end() {
    let bt = MarketRiskBacktester::new(0.99, 0.01).unwrap();

    // Bilateral SIMM with asymmetric Call vs Post margins (ORE max(margin, exception_threshold)).
    let mut pnls = vec![0.0; 250];
    // 3 large positive P&Ls (> max(10.0, 0.01) = 10.0) -> Call exceptions = 3 (Green)
    pnls[10] = 12.0;
    pnls[40] = 11.5;
    pnls[90] = 10.02;
    // Boundary non-exception (9.995 <= max(10.0, 0.01) = 10.0)
    pnls[95] = 9.995;
    // 6 large negative P&Ls (-pnl > max(8.0, 0.01) = 8.0) -> Post exceptions = 6 (Amber, k=3.50)
    for &idx in &[20, 50, 80, 120, 160, 200] {
        pnls[idx] = -9.5;
    }

    let summary = bt.backtest_bilateral_simm_scalar(&pnls, 10.0, 8.0).unwrap();
    assert_eq!(summary.observations, 250);
    assert_eq!(summary.call_exceptions, 3);
    assert_eq!(summary.post_exceptions, 6);
    assert_eq!(summary.rag_bounds, [4, 9]);
    assert_eq!(summary.call_report.basel.zone, BaselTrafficLightZone::Green);
    assert!((summary.call_report.basel.capital_multiplier - 3.00).abs() < 1e-12);
    assert_eq!(summary.post_report.basel.zone, BaselTrafficLightZone::Amber);
    assert!((summary.post_report.basel.capital_multiplier - 3.50).abs() < 1e-12);

    // Zero-margin dust floor: max(0.0, 0.01) = 0.01 suppresses 0.005 noise and flags 0.02!
    let zero_im_pnls = vec![0.005, 0.02, -0.005, -0.02];
    let zero_im_summary = bt
        .backtest_bilateral_simm_scalar(&zero_im_pnls, 0.0, 0.0)
        .unwrap();
    assert_eq!(zero_im_summary.call_exceptions, 1);
    assert_eq!(zero_im_summary.post_exceptions, 1);

    // Benchmark VaR/ES calculation across HistoricalSimulation, HistoricalTaylorSensi, ParametricNormal.
    let rng = PhiloxRng::new(99);
    let mut hist_pnls = Vec::with_capacity(500);
    for blk in 0..125u64 {
        for z in rng.normal4(blk, 0) {
            hist_pnls.push(z * 2.0);
        }
    }
    let (hs_var, hs_es) = bt
        .benchmark_var_and_es(&hist_pnls, BacktestBenchmarkKind::HistoricalSimulation)
        .unwrap();
    let (ht_var, ht_es) = bt
        .benchmark_var_and_es(&hist_pnls, BacktestBenchmarkKind::HistoricalTaylorSensi)
        .unwrap();
    let (pn_var, pn_es) = bt
        .benchmark_var_and_es(&hist_pnls, BacktestBenchmarkKind::ParametricNormal)
        .unwrap();
    assert_eq!(hs_var, ht_var);
    assert_eq!(hs_es, ht_es);
    assert!(hs_es >= hs_var && hs_var > 0.0);
    assert!(pn_es > pn_var && pn_var > 0.0);

    let rpt = bt
        .backtest_var_and_es_scalar(
            &hist_pnls,
            pn_var,
            pn_es,
            BacktestBenchmarkKind::ParametricNormal,
        )
        .unwrap();
    assert_eq!(rpt.observations, 500);
    assert_eq!(rpt.basel.rag_bounds, [8, 14]);
    assert!(rpt.acerbi_szekely.is_some());
}

#[test]
fn basel_upper_quantiles_keep_exact_ties_and_distinguish_adjacent_levels() {
    // At P(X<=3)=(1+6+15+20)/64, three exceptions trigger Amber.
    let p = 42.0_f64 / 64.;
    for (level, zone, bounds) in [
        (p.next_down(), BaselTrafficLightZone::Amber, [2, 3]),
        (p, BaselTrafficLightZone::Amber, [2, 3]),
        (p.next_up(), BaselTrafficLightZone::Green, [3, 3]),
    ] {
        let r = basel_traffic_light(6, 3, 0.5, [level, 0.828125]).unwrap();
        assert_eq!(r.rag_bounds, bounds);
        assert_eq!(r.zone, zone);
        assert_eq!(r.binomial_cdf, p);
        assert_eq!(r.binomial_upper_tail, p);
    }
    let tiny = f64::from_bits(1);
    let r = basel_traffic_light(2, 1, tiny, [0.95, 0.9999]).unwrap();
    assert_eq!(r.binomial_cdf, 2. * tiny);
    // With binary64 c=0.99 the exact P(X > 31) is 3.39428260388830e-16,
    // a little more than 3 * 2^-53. Comparing 1 - tail loses that difference.
    let step = f64::EPSILON / 2.;
    assert_eq!(
        basel_traffic_light_bounds(500, 0.99, [1. - 4. * step, 1. - 3. * step]).unwrap(),
        [30, 31]
    );
}

#[test]
fn acerbi_scales_ratios_before_overflow_and_keeps_small_mean_severity() {
    let v = f64::MAX / 2.;
    let es = [1.; 8];
    let vars = [0.125; 8];
    let mut pnls = [0.; 8];
    pnls[..4].fill(-v);
    for expected in [es, [0.25, 1., 1., 1., 1., 1., 1., 1.]] {
        let r = acerbi_szekely_es_backtest(&pnls, &vars, &expected, 0.5, 0.).unwrap();
        let ratio = if expected[0] == 1. { 0.5 } else { 0.875 };
        assert_eq!(r.exceptions, 4);
        assert!((r.mean_exceedance_loss_to_es_ratio.unwrap() / f64::MAX - ratio).abs() < 1e-14);
        assert!((r.z1.unwrap() / f64::MAX + ratio).abs() < 1e-14);
        assert!((r.z2 / f64::MAX + ratio).abs() < 1e-14);
    }
    let r = acerbi_szekely_es_backtest(&[-1e-20], &[1e-21], &[1.], 0.9, 0.).unwrap();
    assert_eq!(r.mean_exceedance_loss_to_es_ratio, Some(1e-20));
    assert!(matches!(
        acerbi_szekely_es_backtest(&[-v; 8], &vars, &es, 0.9, 0.),
        Err(MarketRiskBacktestError::NonFiniteValue(_))
    ));
}
#[test]
fn par_jacobian_transposed_pillar_units_keep_both_sensitivity_directions() {
    let (a, b) = (1e175, 1e-175);
    let c = ZeroToParConverter::from_jacobian(
        DMatrix::from_row_slice(2, 2, &[a, b, a, -b]),
        vec![0.; 2],
        ParJacobianRegularization::None,
    )
    .unwrap();
    for (risk, expected) in [([a, b], [1., 0.]), ([a, -b], [0., 1.])] {
        let converted = c.convert_zero_to_par(&risk).unwrap();
        for i in 0..2 {
            assert!((converted[i] - expected[i]).abs() < 1e-14, "{converted:?}");
        }
    }
    let c = ZeroToParConverter::from_jacobian(
        DMatrix::from_row_slice(2, 2, &[1e308, 1e308, 1., -1.]),
        vec![0.; 2],
        ParJacobianRegularization::None,
    )
    .unwrap();
    assert_eq!(
        c.convert_zero_shifts_to_par_shifts(&[2., -2.]).unwrap(),
        [0., 4.]
    );
}

#[test]
fn par_jacobian_preserves_duality_under_independent_quote_units() {
    for (a, b) in [(1., 1.), (1e308, 1e308), (1e-180, 1e180), (1e180, 1e-180)] {
        // dc = diag(a,b) [dz0 + dz1, dz1 - dz0]. Both solves should undo
        // the change of quote units in opposite directions.
        let c = ZeroToParConverter::from_jacobian(
            DMatrix::from_row_slice(2, 2, &[a, a, -b, b]),
            vec![0.; 2],
            ParJacobianRegularization::None,
        )
        .unwrap();
        let shifts = c.convert_par_stress_to_zero_shifts(&[a, b]).unwrap();
        let risk = c.convert_zero_to_par(&[1., 3.]).unwrap();
        assert!(shifts[0].abs() < 1e-14 && (shifts[1] - 1.).abs() < 1e-14);
        assert!((risk[0] * a - 2.).abs() < 1e-14 && (risk[1] * b - 1.).abs() < 1e-14);
        let zero = c.convert_par_to_zero(&risk).unwrap();
        assert!((zero[0] - 1.).abs() < 1e-14 && (zero[1] - 3.).abs() < 1e-14);
        assert!(matches!(
            ZeroToParConverter::from_jacobian(
                DMatrix::from_row_slice(2, 2, &[a, a, b, b]),
                vec![0.; 2],
                ParJacobianRegularization::None,
            ),
            Err(ParSensitivityError::SingularJacobian { .. })
        ));
    }
}

#[test]
fn scaled_par_cash_and_condition_number_survive_extreme_jacobian_units() {
    let converter = ZeroToParConverter::from_jacobian(
        DMatrix::from_element(1, 1, 1e200),
        vec![0.],
        ParJacobianRegularization::None,
    )
    .unwrap();
    let par = converter
        .convert_zero_to_par_scaled(&[1e-200], &[1.], &[1e200])
        .unwrap();
    assert!((par[0] / 1e-200 - 1.).abs() < 5e-16);
    let converter = ZeroToParConverter::from_jacobian(
        DMatrix::from_row_slice(2, 2, &[1e308, 1e308, 0., 1e308]),
        vec![0.; 2],
        ParJacobianRegularization::None,
    )
    .unwrap();
    assert!((converter.condition_number_inf() - 4.).abs() < 2e-15);
}

#[test]
fn taylor_hedges_net_before_rounding_in_values_and_mixed_risk() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    let x = D::variable(1., 0);
    let y = D::variable(1., 1);
    let h = 1e20;
    // The hedge legs cancel. The surviving polynomial is x y + 1.5 x² y.
    let grad = [h, 1., -h].map(|g| y * g);
    let hess = [h, h, 1., h, 1., -h, 1., -h, -h].map(|a| y * a);
    let (delta, pure, cross, total) = try_taylor_pnl_components(&grad, &hess, &[x; 3]).unwrap();
    assert_eq!(
        (delta.val, pure.val, cross.val, total.val),
        (1., 0.5, 1., 2.5)
    );
    assert_eq!(total.d1, [4., 2.5]);
    assert_eq!(total.d2, [[3., 4.], [4., 0.]]);
    // Individually overflowing terms cancel within each reported component.
    let m = 1e308;
    assert_eq!(
        try_taylor_pnl_components(&[m, -m], &[m, m, -m, -m], &[2., 2.]).unwrap(),
        (0., 0., 0., 0.)
    );
    let e = f64::EPSILON;
    let r = try_taylor_pnl_components(&[1. + e, -1.], &[0.; 4], &[1. - e, 1.]).unwrap();
    assert_eq!(r.0, -e * e);
    assert_eq!(r.3, -e * e);
    // Keep the unequal H10 entry even when H01 + H10 rounds to H01.
    let m = 2_f64.powi(25);
    let small = 2_f64.powi(-30);
    let h = [0., m, 0., small, 0., -m, 0., 4., 0.];
    let r = try_taylor_pnl_components(&[0.; 3], &h, &[1.; 3]).unwrap();
    assert_eq!(r.2, 2. + small / 2.);
    assert_eq!(r.3, r.2);
    let guard = TapeScope::guard_with_capacity(128);
    let v = TapeScope::with_active(|t| t.input(1.));
    let (delta, _, _, total) = try_taylor_pnl_components(
        &grad.map(|d| TapeVar::from_f64(d.val)),
        &hess.map(|d| TapeVar::from_f64(d.val)),
        &[v; 3],
    )
    .unwrap();
    assert_eq!(TapeScope::gradient_from(delta).gradient(v), 1.);
    assert_eq!(TapeScope::gradient_from(total).gradient(v), 4.);
    drop(guard);
}

#[test]
fn clean_dirty_and_realized_cash_survive_unrelated_large_marks_in_either_order() {
    let date = d(2025, 1, 6);
    let base = build_pnl_explain_snapshot(date);
    let mut target = base.clone();
    target.fx_spots[0] += 0.125;
    let mut book = build_pnl_explain_portfolio(date, 1.25);
    let mut dag = MultiCurvePortfolioDag::new();
    let engine = PnlExplainEngine::new();
    for cash in [[1e20, 1., -1e20], [1e20, -1e20, 1.], [1e308, 1e308, -1e308]] {
        let cfs = BTreeMap::from([(1, cash[0]), (2, cash[1]), (3, cash[2]), (999, 5.)]);
        let request = PnlExplainRequest::clean(&book, &base, &base).with_realized_cashflows(cfs);
        let r = engine.explain(&mut dag, &request).unwrap();
        let wanted = if cash[0] == 1e308 { 1e308 } else { 1. };
        assert_eq!(r.portfolio.realized_cashflows, wanted);
        assert_eq!(r.portfolio.full_reval_dirty_pnl, wanted);
    }
    let one = engine
        .explain_clean(&mut dag, &book[2..3], &base, &target)
        .unwrap()
        .portfolio;
    assert!(one.full_reval_clean_pnl > 9.);
    if let MultiCurveTrade::MultiCurveIrsSwap { notional, .. } = &mut book[0] {
        *notional = 1e22;
    }
    let mut trades = [book[0].clone(), book[2].clone()];
    for breakdown in [true, false] {
        trades.reverse();
        let req = PnlExplainRequest::clean(&trades, &base, &target)
            .with_aged_base(&base)
            .with_aged_target(&target)
            .with_realized_cashflows(BTreeMap::from([(3, 1.)]))
            .with_trade_breakdown(breakdown);
        let r = engine.explain(&mut dag, &req).unwrap();
        assert_eq!(r.portfolio.full_reval_clean_pnl, one.full_reval_clean_pnl);
        assert_eq!(
            r.portfolio.full_reval_dirty_pnl,
            one.full_reval_clean_pnl + 1.
        );
        assert_eq!(r.portfolio.time_market_cross_pnl, 0.);
        assert_eq!(r.trades.len(), if breakdown { 2 } else { 0 });
        for (row, trade) in r.trades.iter().zip(&trades) {
            assert_eq!(row.trade_id, trade.id());
        }
    }
}

#[test]
fn mean_threshold_and_tail_scores_keep_offsetting_risk_lanes() {
    use ql_ad::Dual2;
    let m = MarketRiskBacktester::new(0.99, 0.).unwrap();
    let r = m
        .backtest_var(
            &[0., 0., 0.],
            &[1e20, 1., -1e20],
            BacktestBenchmarkKind::HistoricalSimulation,
        )
        .unwrap();
    assert_eq!(r.mean_risk_threshold, 1. / 3.);
    type D = Dual2<2>;
    let x = D::variable(0., 0);
    let y = D::variable(1., 1);
    let pnls = [1e20, 1., -1e20].map(|s| x * y * s - 2.);
    let ones = [D::one(); 3];
    let (z1, z2, n) = try_acerbi_szekely_z1_z2(&pnls, &ones, &ones, 0.5, 0.).unwrap();
    let score = try_fz0_score(&pnls, &ones, &ones, 0.5).unwrap();
    assert_eq!(n, 3);
    for (value, derivative) in [(z1.unwrap(), 1. / 3.), (z2, 2. / 3.), (score, -2. / 3.)] {
        assert_eq!(value.d1[0], derivative);
        assert_eq!(value.d2[0][1], derivative);
    }
}

#[test]
fn par_solve_and_reconstruction_keep_signed_hedge_residuals() {
    let j = DMatrix::from_row_slice(3, 3, &[1., 1., 1., 0., 1., 0., 0., 0., 1.]);
    let converter = |a| {
        ZeroToParConverter::from_jacobian(a, vec![0.; 3], ParJacobianRegularization::None).unwrap()
    };
    let t = converter(j.transpose());
    let c = converter(j);
    // Row one sums the three signed shifts. The inverse subtracts the two hedges.
    for [a, b] in [[1e20, -1.], [-1., 1e20]] {
        let v = [1e20, a, b];
        let h = [1e20, -a, -b];
        assert_eq!(
            c.convert_zero_shifts_to_par_shifts(&h).unwrap(),
            [1., -a, -b]
        );
        assert_eq!(t.convert_par_to_zero(&h).unwrap(), [1., -a, -b]);
        assert_eq!(c.convert_par_stress_to_zero_shifts(&v).unwrap(), [1., a, b]);
        assert_eq!(t.convert_zero_to_par(&v).unwrap(), [1., a, b]);
    }
}

#[test]
fn par_mixed_pillar_and_quote_scales_keep_representable_inverses() {
    // J = R A C. Multiply by [1,-2,3] before applying the output units.
    let r = [1e50, 1e-50, 1.];
    let c = [1e200, 1e-200, 1.];
    let a = [
        [1.25, 0.125, 0.125],
        [0.25, 1.25, 0.125],
        [0.25, 0.25, 1.25],
    ];
    let mut j = DMatrix::from_fn(3, 3, |i, k| r[i] * a[i][k] * c[k]);
    let cv =
        ZeroToParConverter::from_jacobian(j.clone(), vec![0.; 3], ParJacobianRegularization::None)
            .unwrap();
    let z = cv
        .convert_par_stress_to_zero_shifts(&[1.375 * r[0], -1.875 * r[1], 3.5])
        .unwrap();
    let p = cv
        .convert_zero_to_par(&[1.5 * c[0], -1.625 * c[1], 3.625])
        .unwrap();
    for (i, y) in [1., -2., 3.].into_iter().enumerate() {
        assert!((z[i] * c[i] - y).abs() < 1e-13, "{z:?}");
        assert!((p[i] * r[i] - y).abs() < 1e-13, "{p:?}");
    }
    for k in 0..3 {
        j[(1, k)] = j[(0, k)];
    }
    assert!(matches!(
        ZeroToParConverter::from_jacobian(j, vec![0.; 3], ParJacobianRegularization::None),
        Err(ParSensitivityError::SingularJacobian { .. })
    ));
}

#[test]
fn normal_benchmark_retains_dispersion_beside_a_large_common_offset() {
    let c = 0.99;
    let bt = MarketRiskBacktester::new(c, 0.).unwrap();
    let z = inv_norm_cdf(c);
    // Equal frequencies at a and a+1 give sample variance n/[4(n−1)].
    let a = 1e12;
    let n = 10000;
    let sd = 0.5 * ((n as f64) / ((n - 1) as f64)).sqrt();
    let exact = [sd * z - (a + 0.5), sd * norm_pdf(z) / (1. - c) - (a + 0.5)];
    let mut values = vec![a; n];
    values[n / 2..].fill(a + 1.);
    for _ in 0..2 {
        let (v, e) = bt
            .benchmark_var_and_es(&values, BacktestBenchmarkKind::ParametricNormal)
            .unwrap();
        for (x, y) in [v, e].into_iter().zip(exact) {
            assert!((x - y).abs() <= y.next_up() - y, "{x} vs {y}");
        }
        values.reverse();
    }
    let p = f64::from_bits(1);
    assert_eq!(
        bt.benchmark_var_and_es(&[p], BacktestBenchmarkKind::ParametricNormal)
            .unwrap(),
        (-p, -p)
    );
}
