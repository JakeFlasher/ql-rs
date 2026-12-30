use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{
    CalibratedCurveSystem, CalibratedSpreadCurveSystem, DiscountCurve, DiscountedIrsMultiHelper,
    FixingPolicy, FlatForwardCurve, IndexFixings, IrsSwapInstrument, MultiCurveHelper,
    MultiCurveSystem, RateIndex, SingleCurveHelper, SingleCurveMultiAdapter, TodayFixing,
    YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{
    DatedOisError, DatedOisRateHelper, DatedOisTerms, DatedOvernightFuture,
    DatedOvernightFutureRateHelper, DatedSwapPayment, FixedRateBondSpec, OisMaturity, OisPayment,
    OisSwapBuilder, OvernightAveraging, OvernightConvention, OvernightFutureConvexity,
    OvernightFutureError, SofrFutureTenor, SwapType, TimeBasket, TimeBasketError, YieldCashflow,
};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency, Period};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual:.16e}, expected {expected:.16e} (diff {:.3e} > tol {tol:.3e})",
        (actual - expected).abs()
    );
}

fn build_sofr_ois_helper(
    as_of: Date,
    sofr: &Arc<RateIndex>,
    cal: &Arc<BitsetCalendar>,
    fixings: &IndexFixings,
    curve_dc: &DayCounter,
    tenor: Period,
    quote: f64,
) -> Result<DatedOisRateHelper, DatedOisError> {
    let pay = OisPayment {
        calendar: cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 2,
    };
    let built = OisSwapBuilder::new(as_of, *b"USD", OisMaturity::Tenor(tenor), cal.clone()).build(
        DatedOisTerms {
            side: SwapType::Payer,
            notional: 1_000_000.0,
            index: sofr.clone(),
            fixed_tenor: Period::Years(1),
            overnight_tenor: Period::Years(1),
            fixed_clock: DayCounter::Act360,
            overnight_clock: DayCounter::Act360,
            fixed_payment: pay,
            overnight_payment: pay,
            overnight_convention: OvernightConvention::default(),
        },
    )?;
    DatedOisRateHelper::try_new(
        built.swap,
        as_of,
        fixings.clone(),
        FixingPolicy::default(),
        curve_dc.clone(),
        0.0,
        quote,
    )
}

#[test]
fn hull_white_convexity_matches_ho_lee_limit_and_exact_ad_across_zero_mean_reversion() {
    let t1 = 0.50_f64;
    let t2 = 0.75_f64;
    let delta = t2 - t1;
    let tau = 91.0 / 360.0;
    let fwd = 0.045;
    let sigma = 0.011;

    // 1. Exact Ho-Lee (a = 0) analytical limit for both Arithmetic and Compounded
    let ho_lee_arith = sigma * sigma * (t2.powi(3) - t1.powi(3)) / (6.0 * tau);
    let c_arith_0 = OvernightFutureConvexity::HullWhite {
        mean_reversion: 0.0,
        sigma,
    }
    .rate_adjustment(t1, t2, tau, fwd, OvernightAveraging::Arithmetic)
    .unwrap();
    close(
        c_arith_0,
        ho_lee_arith,
        1e-16,
        "Ho-Lee arithmetic convexity",
    );

    let gamma_0_expected =
        sigma * sigma * delta * (0.5 * t1 * t1 + t1 * delta + delta * delta / 3.0);
    let gamma_0 =
        OvernightFutureConvexity::hull_white_compounded_log_convexity(0.0, sigma, t1, t2).unwrap();
    close(
        gamma_0,
        gamma_0_expected,
        1e-16,
        "Ho-Lee compounded log convexity",
    );

    let ho_lee_comp = (1.0 + fwd * tau) * gamma_0_expected.exp_m1() / tau;
    let c_comp_0 = OvernightFutureConvexity::HullWhite {
        mean_reversion: 0.0,
        sigma,
    }
    .rate_adjustment(t1, t2, tau, fwd, OvernightAveraging::Compounded)
    .unwrap();
    close(c_comp_0, ho_lee_comp, 1e-16, "Ho-Lee compounded convexity");

    // 2. Continuity across zero and the OU moment series thresholds.
    for &a_tiny in &[-1e-11, -1e-9, 1e-9, 1e-11] {
        let ca = OvernightFutureConvexity::HullWhite {
            mean_reversion: a_tiny,
            sigma,
        }
        .rate_adjustment(t1, t2, tau, fwd, OvernightAveraging::Arithmetic)
        .unwrap();
        let cc = OvernightFutureConvexity::HullWhite {
            mean_reversion: a_tiny,
            sigma,
        }
        .rate_adjustment(t1, t2, tau, fwd, OvernightAveraging::Compounded)
        .unwrap();
        close(ca, ho_lee_arith, 1e-13, "near-zero arithmetic continuity");
        close(cc, ho_lee_comp, 1e-13, "near-zero compounded continuity");
    }

    for a_switch in [0.25 / t1, 0.5 / t1, 0.5 / delta, 2. / delta] {
        for avg in [
            OvernightAveraging::Arithmetic,
            OvernightAveraging::Compounded,
        ] {
            let left = OvernightFutureConvexity::HullWhite {
                mean_reversion: a_switch * (1.0 - 1e-12),
                sigma,
            }
            .rate_adjustment(t1, t2, tau, fwd, avg)
            .unwrap();
            let right = OvernightFutureConvexity::HullWhite {
                mean_reversion: a_switch * (1.0 + 1e-12),
                sigma,
            }
            .rate_adjustment(t1, t2, tau, fwd, avg)
            .unwrap();
            close(left, right, 1e-15, "switch-point continuity");
        }
    }

    // 3. Dual<1>, Dual2<2>, and TapeVar<f64> first & second derivatives at BOTH a = 0.0 and a = 0.12
    for &a0 in &[0.0, 0.12] {
        for avg in [
            OvernightAveraging::Arithmetic,
            OvernightAveraging::Compounded,
        ] {
            let eval_f64 = |a: f64, s: f64| {
                OvernightFutureConvexity::HullWhite {
                    mean_reversion: a,
                    sigma: s,
                }
                .rate_adjustment(t1, t2, tau, fwd, avg)
                .unwrap()
            };

            let da = Dual::<1>::variable(a0, 0);
            let ds_const = Dual::<1>::from_value(sigma);
            let d1_a = OvernightFutureConvexity::HullWhite {
                mean_reversion: da,
                sigma: ds_const,
            }
            .rate_adjustment(t1, t2, tau, Dual::from_value(fwd), avg)
            .unwrap();

            let j_a = Dual2::<2>::variable(a0, 0);
            let j_s = Dual2::<2>::variable(sigma, 1);
            let jet = OvernightFutureConvexity::HullWhite {
                mean_reversion: j_a,
                sigma: j_s,
            }
            .rate_adjustment(t1, t2, tau, Dual2::from_value(fwd), avg)
            .unwrap();
            assert!(jet.all_lanes_finite());
            close(d1_a.d[0], jet.d1[0], 1e-15, "Dual vs Dual2 d/da");

            let guard = TapeScope::guard_with_hessian();
            let ta = TapeScope::with_active(|t| t.input(a0));
            let ts = TapeScope::with_active(|t| t.input(sigma));
            let tout = OvernightFutureConvexity::HullWhite {
                mean_reversion: ta,
                sigma: ts,
            }
            .rate_adjustment(t1, t2, tau, TapeVar::from_f64(fwd), avg)
            .unwrap();
            let mut tape = guard.stop().unwrap();
            let (t_val, t_grad, t_hess) = tape.value_grad_and_hessian(&tout, &[ta, ts]);
            tape.clear();

            close(t_val, jet.val, 1e-16, "TapeVar vs Dual2 primal");
            close(t_grad[0], jet.d1[0], 1e-15, "TapeVar vs Dual2 grad[0]");
            close(t_grad[1], jet.d1[1], 1e-15, "TapeVar vs Dual2 grad[1]");
            close(t_hess[0][0], jet.d2[0][0], 1e-14, "TapeVar vs Dual2 H[0,0]");
            close(t_hess[0][1], jet.d2[0][1], 1e-14, "TapeVar vs Dual2 H[0,1]");
            close(t_hess[1][1], jet.d2[1][1], 1e-14, "TapeVar vs Dual2 H[1,1]");

            let ha = 1e-5;
            let hs = 1e-6;
            let fd_da = (eval_f64(a0 + ha, sigma) - eval_f64(a0 - ha, sigma)) / (2.0 * ha);
            let fd_ds = (eval_f64(a0, sigma + hs) - eval_f64(a0, sigma - hs)) / (2.0 * hs);
            let fd_daa =
                (eval_f64(a0 + ha, sigma) + eval_f64(a0 - ha, sigma) - 2.0 * jet.val) / (ha * ha);
            let fd_dss =
                (eval_f64(a0, sigma + hs) + eval_f64(a0, sigma - hs) - 2.0 * jet.val) / (hs * hs);
            let fd_das = (eval_f64(a0 + ha, sigma + hs)
                - eval_f64(a0 + ha, sigma - hs)
                - eval_f64(a0 - ha, sigma + hs)
                + eval_f64(a0 - ha, sigma - hs))
                / (4.0 * ha * hs);

            close(jet.d1[0], fd_da, 1e-10, "d/da vs central FD");
            close(jet.d1[1], fd_ds, 1e-10, "d/dsigma vs central FD");
            close(jet.d2[0][0], fd_daa, 1e-8, "d2/da2 vs central FD");
            close(jet.d2[1][1], fd_dss, 1e-7, "d2/dsigma2 vs central FD");
            close(jet.d2[0][1], fd_das, 1e-8, "d2/da dsigma vs central FD");
        }
    }
}

#[test]
fn sofr_strip_bootstraps_1m_3m_futures_and_ois_across_all_curve_systems_with_exact_quote_hessians()
{
    let as_of = d(2026, 2, 2);
    let sofr = Arc::new(RateIndex::sofr());
    let cal = Arc::new(BitsetCalendar::us_sofr());
    let fixings = Arc::new(IndexFixings::empty(&sofr));
    let policy = FixingPolicy::default();
    let dc = DayCounter::Act365Fixed;

    // 1M Mar 2026 (Arithmetic), 3M Jun 2026 IMM (Compounded), 3M Sep 2026 IMM (Compounded),
    // plus 1Y and 2Y SOFR OIS swaps.
    let fut_1m = DatedOvernightFuture::sofr(2026, 3, SofrFutureTenor::Monthly).unwrap();
    let fut_3m_mar = DatedOvernightFuture::sofr(2026, 6, SofrFutureTenor::Quarterly).unwrap();
    let fut_3m_jun = DatedOvernightFuture::sofr(2026, 9, SofrFutureTenor::Quarterly).unwrap();

    let hw = OvernightFutureConvexity::HullWhite {
        mean_reversion: 0.05,
        sigma: 0.0090,
    };
    let base_quotes = [95.65, 95.50, 95.35, 0.0465, 0.0445];

    let make_helpers = |q: &[f64]| -> (
        DatedOvernightFutureRateHelper,
        DatedOvernightFutureRateHelper,
        DatedOvernightFutureRateHelper,
        DatedOisRateHelper,
        DatedOisRateHelper,
    ) {
        let h0 = DatedOvernightFutureRateHelper::try_new(
            fut_1m.clone(),
            as_of,
            fixings.clone(),
            policy,
            TodayFixing::Forecast,
            dc.clone(),
            q[0],
            hw,
        )
        .unwrap();
        let h1 = DatedOvernightFutureRateHelper::try_new(
            fut_3m_mar.clone(),
            as_of,
            fixings.clone(),
            policy,
            TodayFixing::Forecast,
            dc.clone(),
            q[1],
            hw,
        )
        .unwrap();
        let h2 = DatedOvernightFutureRateHelper::try_new(
            fut_3m_jun.clone(),
            as_of,
            fixings.clone(),
            policy,
            TodayFixing::Forecast,
            dc.clone(),
            q[2],
            OvernightFutureConvexity::Constant(0.0002),
        )
        .unwrap();
        let h3 = build_sofr_ois_helper(as_of, &sofr, &cal, &fixings, &dc, Period::Years(1), q[3])
            .unwrap();
        let h4 = build_sofr_ois_helper(as_of, &sofr, &cal, &fixings, &dc, Period::Years(2), q[4])
            .unwrap();
        (h0, h1, h2, h3, h4)
    };

    assert_eq!(
        make_helpers(&base_quotes).0.averaging(),
        OvernightAveraging::Arithmetic
    );
    assert_eq!(
        make_helpers(&base_quotes).1.averaging(),
        OvernightAveraging::Compounded
    );

    // -------------------------------------------------------------------------
    // System A: Single-curve bootstrap + CalibratedCurveSystem (IFT DV01 & Hessian)
    // -------------------------------------------------------------------------
    let build_single_sys = |q: &[f64]| -> CalibratedCurveSystem {
        let (h0, h1, h2, h3, h4) = make_helpers(q);
        let refs: [&dyn SingleCurveHelper; 5] = [&h0, &h1, &h2, &h3, &h4];
        CalibratedCurveSystem::from_single_curve_helpers(as_of, &refs).unwrap()
    };

    let (h0, h1, h2, h3, h4) = make_helpers(&base_quotes);
    let refs: [&dyn SingleCurveHelper; 5] = [&h0, &h1, &h2, &h3, &h4];
    let pw_curve = bootstrap_piecewise_curve_helpers(as_of, &refs).unwrap();
    for (idx, h) in refs.iter().enumerate() {
        assert!(
            h.residual_curve(&pw_curve).abs() < 1e-13,
            "single-curve helper {idx} residual = {:.3e}",
            h.residual_curve(&pw_curve)
        );
    }
    close(
        h0.implied_price(&pw_curve, hw).unwrap(),
        base_quotes[0],
        1e-11,
        "1M SOFR implied futures price",
    );
    close(
        h1.implied_price(&pw_curve, hw).unwrap(),
        base_quotes[1],
        1e-11,
        "3M Mar SOFR implied futures price",
    );
    close(
        <DatedOvernightFutureRateHelper as MultiCurveHelper>::quote_derivative(
            &h0,
            std::slice::from_ref(&pw_curve),
        ),
        0.01,
        1e-16,
        "quote_derivative is +0.01",
    );

    let sys = build_single_sys(&base_quotes);
    let times = sys.curves[0].times.clone();
    let query_t = 0.85;
    let pricer = |nodes: &[TapeVar<f64>]| {
        let c = DiscountCurve::new(as_of, times.clone(), nodes.to_vec());
        (c.discount_factor(0.45) + c.discount_factor(query_t) * 2.0) * 1_000_000.0
    };
    let (v0, dv01, gamma) = sys.try_value_par_dv01_and_gamma(pricer).unwrap();
    let eval_single = |q: &[f64]| {
        let c = &build_single_sys(q).curves[0];
        (c.discount_factor(0.45) + c.discount_factor(query_t) * 2.0) * 1_000_000.0
    };
    for i in 0..base_quotes.len() {
        let step_i = if i < 3 { 1e-3 } else { 1e-5 };
        let (mut qp, mut qm) = (base_quotes.to_vec(), base_quotes.to_vec());
        qp[i] += step_i;
        qm[i] -= step_i;
        let fd_grad = (eval_single(&qp) - eval_single(&qm)) / (2.0 * step_i);
        close(
            dv01[i],
            fd_grad,
            1e-4 * fd_grad.abs().max(1.0),
            "CalibratedCurveSystem DV01",
        );
        for j in i..base_quotes.len() {
            let step_j = if j < 3 { 1e-3 } else { 1e-5 };
            let fd_h = if i == j {
                (eval_single(&qp) + eval_single(&qm) - 2.0 * v0) / (step_i * step_i)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                );
                pp[i] += step_i;
                pp[j] += step_j;
                pm[i] += step_i;
                pm[j] -= step_j;
                mp[i] -= step_i;
                mp[j] += step_j;
                mm[i] -= step_i;
                mm[j] -= step_j;
                (eval_single(&pp) - eval_single(&pm) - eval_single(&mp) + eval_single(&mm))
                    / (4.0 * step_i * step_j)
            };
            close(
                gamma[(i, j)],
                fd_h,
                5e-3 * fd_h.abs().max(1.0),
                "CalibratedCurveSystem quote Hessian",
            );
        }
    }

    // -------------------------------------------------------------------------
    // System B: CalibratedSpreadCurveSystem (IFT DV01 & Dual2 Quote Hessian)
    // -------------------------------------------------------------------------
    let build_spread_sys = |q: &[f64]| {
        let base = FlatForwardCurve::with_day_counter(as_of, 0.04, dc.clone());
        let (h0, h1, h2, h3, h4) = make_helpers(q);
        let refs: [&dyn SingleCurveHelper; 5] = [&h0, &h1, &h2, &h3, &h4];
        CalibratedSpreadCurveSystem::from_helpers_continuous(base, &refs).unwrap()
    };
    let spread_sys = build_spread_sys(&base_quotes);
    for (idx, h) in refs.iter().enumerate() {
        let r = h.residual_yts(&spread_sys.curve).unwrap();
        assert!(r.abs() < 1e-13, "spread helper {idx} residual = {r:.3e}");
    }
    let (sv0, s_dv01, s_gamma) = spread_sys
        .try_value_par_dv01_and_gamma(|sp_vars| {
            let ad_curve = spread_sys.to_ad_spread_curve(sp_vars);
            (ad_curve.discount_factor(0.45) + ad_curve.discount_factor(query_t) * 2.0) * 1_000_000.0
        })
        .unwrap();
    let eval_spread = |q: &[f64]| {
        let c = &build_spread_sys(q).curve;
        (c.discount_factor(0.45) + c.discount_factor(query_t) * 2.0) * 1_000_000.0
    };
    for i in 0..base_quotes.len() {
        let step_i = if i < 3 { 1e-3 } else { 1e-5 };
        let (mut qp, mut qm) = (base_quotes.to_vec(), base_quotes.to_vec());
        qp[i] += step_i;
        qm[i] -= step_i;
        let fd_grad = (eval_spread(&qp) - eval_spread(&qm)) / (2.0 * step_i);
        close(
            s_dv01[i],
            fd_grad,
            1e-4 * fd_grad.abs().max(1.0),
            "CalibratedSpreadCurveSystem DV01",
        );
        for j in i..3 {
            let step_j = 1e-3;
            let fd_h = if i == j {
                (eval_spread(&qp) + eval_spread(&qm) - 2.0 * sv0) / (step_i * step_i)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                    base_quotes.to_vec(),
                );
                pp[i] += step_i;
                pp[j] += step_j;
                pm[i] += step_i;
                pm[j] -= step_j;
                mp[i] -= step_i;
                mp[j] += step_j;
                mm[i] -= step_i;
                mm[j] -= step_j;
                (eval_spread(&pp) - eval_spread(&pm) - eval_spread(&mp) + eval_spread(&mm))
                    / (4.0 * step_i * step_j)
            };
            close(
                s_gamma[(i, j)],
                fd_h,
                5e-3 * fd_h.abs().max(1.0),
                "CalibratedSpreadCurveSystem quote Hessian",
            );
        }
    }

    // -------------------------------------------------------------------------
    // System C: MultiCurveSystem via BOTH SingleCurveMultiAdapter & direct MultiCurveHelper
    // -------------------------------------------------------------------------
    let multi_quotes = [95.65, 95.50, 95.35, 0.0465, 0.0495];
    let build_multi_sys = |q: &[f64]| -> MultiCurveSystem {
        let (h0, h1, h2, h3, _) = make_helpers(&[q[0], q[1], q[2], q[3], 0.0445]);
        // Mix direct MultiCurveHelper (curve 0) + SingleCurveMultiAdapter (curve 0) + IRS on curve 1
        let irs_1y = DiscountedIrsMultiHelper::new(
            1,
            0,
            IrsSwapInstrument {
                start: as_of,
                end: d(2027, 2, 4),
                fixed_rate: q[4],
                frequency: Frequency::Semiannual,
                day_counter: dc.clone(),
            },
        );
        let helpers: Vec<Box<dyn MultiCurveHelper>> = vec![
            Box::new(h0.with_curve_index(0)),
            Box::new(SingleCurveMultiAdapter::from_owned(0, h1)),
            Box::new(h2.with_curve_index(0)),
            Box::new(SingleCurveMultiAdapter::from_owned(0, h3)),
            Box::new(irs_1y),
        ];
        MultiCurveSystem::from_helpers(as_of, 2, &helpers).unwrap()
    };

    let m_sys = build_multi_sys(&multi_quotes);
    assert!(m_sys.max_abs_residual < 1e-13);
    let m_ois_times = m_sys.curves[0].times.clone();
    let m_fwd_times = m_sys.curves[1].times.clone();
    let (mv0, m_dv01, m_gamma) = m_sys
        .try_value_par_dv01_and_gamma(|params| {
            let ko = m_ois_times.len();
            let c0 = DiscountCurve::new(as_of, m_ois_times.clone(), params[..ko].to_vec());
            let c1 = DiscountCurve::new(as_of, m_fwd_times.clone(), params[ko..].to_vec());
            (c0.discount_factor(0.55) + c1.discount_factor(0.90)) * 1_000_000.0
        })
        .unwrap();
    let eval_multi = |q: &[f64]| {
        let s = build_multi_sys(q);
        (s.curves[0].discount_factor(0.55) + s.curves[1].discount_factor(0.90)) * 1_000_000.0
    };
    for i in 0..multi_quotes.len() {
        let step_i = if i < 3 { 1e-2 } else { 1e-4 };
        let (mut qp, mut qm) = (multi_quotes.to_vec(), multi_quotes.to_vec());
        qp[i] += step_i;
        qm[i] -= step_i;
        let fd_grad = (eval_multi(&qp) - eval_multi(&qm)) / (2.0 * step_i);
        close(
            m_dv01[i],
            fd_grad,
            1e-4 * fd_grad.abs().max(1.0),
            "MultiCurveSystem DV01",
        );
        for j in i..multi_quotes.len() {
            let step_j = if j < 3 { 1e-2 } else { 1e-4 };
            let fd_h = if i == j {
                (eval_multi(&qp) + eval_multi(&qm) - 2.0 * mv0) / (step_i * step_i)
            } else {
                let (mut pp, mut pm, mut mp, mut mm) = (
                    multi_quotes.to_vec(),
                    multi_quotes.to_vec(),
                    multi_quotes.to_vec(),
                    multi_quotes.to_vec(),
                );
                pp[i] += step_i;
                pp[j] += step_j;
                pm[i] += step_i;
                pm[j] -= step_j;
                mp[i] -= step_i;
                mp[j] += step_j;
                mm[i] -= step_i;
                mm[j] -= step_j;
                (eval_multi(&pp) - eval_multi(&pm) - eval_multi(&mp) + eval_multi(&mm))
                    / (4.0 * step_i * step_j)
            };
            close(
                m_gamma[(i, j)],
                fd_h,
                5e-3 * fd_h.abs().max(1.0),
                "MultiCurveSystem quote Hessian",
            );
        }
    }
}

#[test]
fn hull_white_convexity_excludes_the_whole_known_weekend_reset() {
    let friday = d(2025, 4, 4);
    let monday = d(2025, 4, 7);
    let tuesday = d(2025, 4, 8);
    let index = Arc::new(RateIndex::sofr());
    let history = Arc::new(IndexFixings::try_new(&index, vec![(friday, 0.03)]).unwrap());
    let curve = FlatForwardCurve::new(friday, 0.);
    let sigma = 0.1;
    let hw = OvernightFutureConvexity::HullWhite {
        mean_reversion: 0.,
        sigma,
    };
    for avg in [
        OvernightAveraging::Arithmetic,
        OvernightAveraging::Compounded,
    ] {
        let helper = |end, policy, clock| {
            DatedOvernightFutureRateHelper::try_with_policy(
                DatedOvernightFuture::try_new(index.clone(), friday, end, avg).unwrap(),
                friday,
                history.clone(),
                policy,
                clock,
                97.,
                hw,
            )
            .unwrap()
        };
        let fixed = helper(monday, FixingPolicy::default(), DayCounter::Act365Fixed);
        let known = fixed.forward_rate(&curve).unwrap();
        close(known, 0.03, 1e-16, "Friday fixing covers three days");
        assert_eq!(fixed.implied_futures_rate(&curve, hw).unwrap(), known);
        assert_eq!(
            fixed
                .implied_futures_rate(&curve, OvernightFutureConvexity::Constant(0.001))
                .unwrap(),
            known + 0.001
        );

        // Only Monday carries stochastic risk. The Ho-Lee integral is
        // annualized by the full four-day contractual span.
        let mixed = helper(tuesday, FixingPolicy::default(), DayCounter::Act365Fixed);
        let fwd = 0.03 * 3. / 4.;
        let tau = 4. / 360.;
        let t1: f64 = 3. / 365.;
        let t2: f64 = 4. / 365.;
        let dt = t2 - t1;
        let adj = match avg {
            OvernightAveraging::Arithmetic => {
                sigma * sigma * (t2.powi(3) - t1.powi(3)) / (6. * tau)
            }
            OvernightAveraging::Compounded => {
                let gamma = sigma * sigma * dt * (t1 * t1 / 2. + dt * t1 + dt * dt / 3.);
                (1. + fwd * tau) * gamma.exp_m1() / tau
            }
        };
        close(
            mixed.implied_futures_rate(&curve, hw).unwrap(),
            fwd + adj,
            2e-16,
            "seasoned rate",
        );

        // Friday is unpublished until Monday. A stored print must not
        // shorten the future's uncertainty window under this policy.
        for (dc, end_time) in [
            (DayCounter::Act365Fixed, t2),
            (DayCounter::Act360IncludeLast, 5. / 360.),
        ] {
            let unpublished = helper(
                tuesday,
                FixingPolicy {
                    basis: ql_curves::FixingBasis::PublicationDate,
                    ..Default::default()
                },
                dc,
            );
            close(
                unpublished.implied_futures_rate(&curve, hw).unwrap(),
                hw.rate_adjustment(0., end_time, tau, 0., avg).unwrap(),
                1e-18,
                "unpublished fixing",
            );
        }
        for bad in [-0.5, 200.] {
            assert_eq!(
                mixed.residual_generic(&curve, bad),
                Err(OvernightFutureError::InvalidQuote)
            );
        }
    }
}

#[test]
fn seasoned_future_today_fixing_and_tape_rollback_on_error() {
    let sofr = Arc::new(RateIndex::sofr());
    let fut = DatedOvernightFuture::sofr(2026, 3, SofrFutureTenor::Monthly).unwrap();
    let as_of = d(2026, 3, 5); // Thursday inside March 2026
    let dc = DayCounter::Act360;

    // Historical fixings including Friday Feb 27 (spanning Sunday March 1) + March 2, 3, 4
    let hist = Arc::new(
        IndexFixings::try_new(
            &sofr,
            vec![
                (d(2026, 2, 27), 0.0428),
                (d(2026, 3, 2), 0.0430),
                (d(2026, 3, 3), 0.0432),
                (d(2026, 3, 4), 0.0435),
            ],
        )
        .unwrap(),
    );

    let h_forecast = DatedOvernightFutureRateHelper::try_new(
        fut.clone(),
        as_of,
        hist.clone(),
        FixingPolicy::default(),
        TodayFixing::Forecast,
        dc.clone(),
        95.60,
        OvernightFutureConvexity::HullWhite {
            mean_reversion: 0.03,
            sigma: 0.008,
        },
    )
    .unwrap();
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.044, dc.clone());
    assert!(
        h_forecast
            .implied_price(&curve, h_forecast.convexity())
            .unwrap()
            .is_finite()
    );

    // Require today's fixing when publication lag is 0 on custom overnight index:
    let custom_on = Arc::new(
        RateIndex::overnight(
            "USD-ON-0D",
            Arc::new(BitsetCalendar::us_sofr()),
            0,
            0,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let fut_custom = DatedOvernightFuture::try_new(
        custom_on.clone(),
        d(2026, 3, 2),
        d(2026, 4, 1),
        OvernightAveraging::Compounded,
    )
    .unwrap();
    let hist_custom = Arc::new(
        IndexFixings::try_new(
            &custom_on,
            vec![
                (d(2026, 3, 2), 0.0430),
                (d(2026, 3, 3), 0.0432),
                (d(2026, 3, 4), 0.0435),
            ],
        )
        .unwrap(),
    );
    let h_require = DatedOvernightFutureRateHelper::try_new(
        fut_custom,
        as_of,
        hist_custom,
        FixingPolicy::default(),
        TodayFixing::Require,
        dc.clone(),
        95.60,
        OvernightFutureConvexity::Constant(0.0),
    )
    .unwrap();

    // Verify invalid constructor inputs
    assert_eq!(
        DatedOvernightFutureRateHelper::try_new(
            fut.clone(),
            as_of,
            hist.clone(),
            FixingPolicy::default(),
            TodayFixing::Forecast,
            dc.clone(),
            200.0,
            OvernightFutureConvexity::Constant(0.0),
        )
        .unwrap_err(),
        OvernightFutureError::InvalidQuote
    );
    assert_eq!(
        DatedOvernightFutureRateHelper::try_new(
            fut.clone(),
            as_of,
            hist.clone(),
            FixingPolicy::default(),
            TodayFixing::Forecast,
            dc.clone(),
            -0.5,
            OvernightFutureConvexity::Constant(0.0),
        )
        .unwrap_err(),
        OvernightFutureError::InvalidQuote
    );
    assert_eq!(
        DatedOvernightFutureRateHelper::try_new(
            fut.clone(),
            d(2026, 4, 1),
            hist.clone(),
            FixingPolicy::default(),
            TodayFixing::Forecast,
            dc.clone(),
            95.50,
            OvernightFutureConvexity::Constant(0.0),
        )
        .unwrap_err(),
        OvernightFutureError::Expired
    );
    assert_eq!(
        DatedOvernightFutureRateHelper::try_new(
            fut,
            as_of,
            hist,
            FixingPolicy::default(),
            TodayFixing::Forecast,
            dc.clone(),
            95.50,
            OvernightFutureConvexity::HullWhite {
                mean_reversion: 0.03,
                sigma: -0.001,
            },
        )
        .unwrap_err(),
        OvernightFutureError::InvalidQuote
    );

    // Verify TapeScope::rollback_on_err leaves active tape clean on fallible <T: Real> errors
    let guard = TapeScope::guard();
    let df_var = TapeScope::with_active(|t| t.input(0.995));
    let _anchor = df_var * 2.0;
    let ops_before = TapeScope::with_active(|t| t.ops.len());

    let ad_curve = DiscountCurve::new(as_of, vec![0.25], vec![df_var]);
    assert!(h_require.residual(&ad_curve).is_err());
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    let mr_var = df_var * 0.1;
    let bad_sigma_var = -(df_var * 0.01);
    let fwd_var = df_var * 0.04;
    let ops_before_hw = TapeScope::with_active(|t| t.ops.len());
    assert!(
        OvernightFutureConvexity::HullWhite {
            mean_reversion: mr_var,
            sigma: bad_sigma_var,
        }
        .rate_adjustment(0.1, 0.4, 0.25, fwd_var, OvernightAveraging::Compounded)
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before_hw);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn time_basket_treats_reference_date_cash_as_immediate() {
    let today = Date::EPOCH;
    let end = today.add_days(29);
    let dc = DayCounter::Act360IncludeLast;
    let basket = TimeBasket::try_from_entries([(today, 100.)]).unwrap();
    let curve = DiscountCurve::new(today, vec![30. / 360.], vec![0.95]);
    assert_eq!(basket.present_value(&curve, &dc).unwrap(), 100.);
    let rolled = basket.pv_redistribute(&[end], &curve, &dc).unwrap();
    assert_eq!(rolled.amount_at(end), 100. / 0.95);
}

#[test]
fn time_basket_conserves_cash_first_moment_exact_pv_and_ad_sensitivities() {
    let ref_date = d(2026, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::us_government_bond());

    // 1. FixedRateBondSpec -> TimeBasket
    let bond = FixedRateBondSpec::new(
        d(2025, 7, 15),
        d(2028, 7, 15),
        0.04,
        Frequency::Semiannual,
        1_000.0,
        cal.clone(),
        BusinessDayConvention::Following,
        dc.clone(),
    )
    .resolve(ref_date);
    let bond_basket = TimeBasket::<f64>::from_fixed_rate_bond(ref_date, &dc, &bond).unwrap();
    assert_eq!(bond_basket.len(), 5);
    close(
        bond_basket.total_amount(),
        5.0 * 20.0 + 1_000.0,
        1e-12,
        "bond total cashflow",
    );

    // 2. Algebraic operations + SwapPaymentEntry constructors
    let b1 = TimeBasket::from_swap_payments(&[
        DatedSwapPayment::new(d(2026, 2, 10), 120.0),
        DatedSwapPayment::new(d(2026, 5, 20), 250.0),
        DatedSwapPayment::new(d(2026, 5, 20), 50.0),
        DatedSwapPayment::new(d(2026, 11, 5), -80.0),
        DatedSwapPayment::new(d(2027, 8, 19), 410.0),
    ])
    .unwrap();
    assert_eq!(b1.len(), 4);
    close(
        b1.amount_at(d(2026, 5, 20)),
        300.0,
        1e-15,
        "merged duplicate date",
    );

    let b2 = TimeBasket::from_swap_payments(&[
        YieldCashflow {
            payment_date: d(2026, 5, 20),
            amount: 100.0,
            coupon: None,
        },
        YieldCashflow {
            payment_date: d(2027, 2, 1),
            amount: 60.0,
            coupon: None,
        },
    ])
    .unwrap();
    let diff = b1.checked_add(&b2).unwrap().checked_sub(&b2).unwrap();
    close(
        diff.total_amount(),
        b1.total_amount(),
        1e-13,
        "(b1 + b2) - b2 total",
    );
    close(
        b1.scale(2.5).unwrap().total_amount(),
        2.5 * b1.total_amount(),
        1e-13,
        "scaled total",
    );

    // 3. Linear redistribute: conservation of total cashflow (with exterior dates) and
    //    exact conservation of dc first moment on interior dates.
    let pillars = [d(2026, 3, 1), d(2026, 9, 1), d(2027, 3, 1), d(2027, 6, 1)];
    let redist_all = b1.redistribute(&pillars, &dc).unwrap();
    assert_eq!(redist_all.len(), pillars.len());
    close(
        redist_all.total_amount(),
        b1.total_amount(),
        1e-12,
        "redistribute total cashflow conservation",
    );

    let interior = TimeBasket::try_from_entries([
        (d(2026, 4, 15), 175.0),
        (d(2026, 7, 10), -45.0),
        (d(2026, 12, 22), 320.0),
        (d(2027, 4, 18), 90.0),
    ])
    .unwrap();
    let interior_redist = interior.redistribute(&pillars, &dc).unwrap();
    close(
        interior_redist.total_amount(),
        interior.total_amount(),
        1e-13,
        "interior total cashflow",
    );
    let moment = |tb: &TimeBasket<f64>| -> f64 {
        tb.iter()
            .map(|(&dt, &amt)| dc.year_fraction(ref_date, dt, None, None) * amt)
            .sum()
    };
    close(
        moment(&interior_redist),
        moment(&interior),
        1e-13,
        "interior first moment conservation",
    );

    // 4. pv_redistribute: exact PV invariance under non-flat DiscountCurve + Dual/Dual2/TapeVar AD
    let curve_times = vec![0.25, 0.75, 1.25, 2.0];
    let curve_dfs = vec![0.989, 0.965, 0.941, 0.905];
    let disc_curve = DiscountCurve::new(ref_date, curve_times.clone(), curve_dfs.clone());

    let pv_orig = b1.present_value(&disc_curve, &dc).unwrap();
    let pv_bucketed = b1.pv_redistribute(&pillars, &disc_curve, &dc).unwrap();
    let pv_after = pv_bucketed.present_value(&disc_curve, &dc).unwrap();
    close(
        pv_after,
        pv_orig,
        1e-12,
        "exact PV invariance of pv_redistribute",
    );

    // Verify Dual<1>, Dual2<2>, and TapeVar sensitivities of bucketed pillar cash wrt curve DFs & amounts
    let target_pillar = pillars[1];
    let eval_pillar_f64 = |amt0: f64, df1: f64| -> f64 {
        let tb = TimeBasket::from_swap_payments(&[
            (d(2026, 5, 20), amt0),
            (d(2026, 11, 5), -80.0),
            (d(2027, 8, 19), 410.0),
        ])
        .unwrap();
        let c = DiscountCurve::new(
            ref_date,
            curve_times.clone(),
            vec![0.989, df1, 0.941, 0.905],
        );
        tb.pv_redistribute(&pillars, &c, &dc)
            .unwrap()
            .amount_at(target_pillar)
    };

    let d_amt = Dual::<1>::variable(300.0, 0);
    let tb_d1 = TimeBasket::from_swap_payments(&[
        (d(2026, 5, 20), d_amt),
        (d(2026, 11, 5), Dual::from_value(-80.0)),
        (d(2027, 8, 19), Dual::from_value(410.0)),
    ])
    .unwrap();
    let c_d1 = DiscountCurve::new(
        ref_date,
        curve_times.clone(),
        curve_dfs.iter().copied().map(Dual::from_value).collect(),
    );
    let out_d1 = tb_d1
        .pv_redistribute(&pillars, &c_d1, &dc)
        .unwrap()
        .amount_at(target_pillar);

    let j_amt = Dual2::<2>::variable(300.0, 0);
    let j_df1 = Dual2::<2>::variable(0.965, 1);
    let tb_d2 = TimeBasket::from_swap_payments(&[
        (d(2026, 5, 20), j_amt),
        (d(2026, 11, 5), Dual2::from_value(-80.0)),
        (d(2027, 8, 19), Dual2::from_value(410.0)),
    ])
    .unwrap();
    let c_d2 = DiscountCurve::new(
        ref_date,
        curve_times.clone(),
        vec![
            Dual2::from_value(0.989),
            j_df1,
            Dual2::from_value(0.941),
            Dual2::from_value(0.905),
        ],
    );
    let out_d2 = tb_d2
        .pv_redistribute(&pillars, &c_d2, &dc)
        .unwrap()
        .amount_at(target_pillar);

    let guard = TapeScope::guard_with_hessian();
    let t_amt = TapeScope::with_active(|t| t.input(300.0));
    let t_df1 = TapeScope::with_active(|t| t.input(0.965));
    let tb_tv = TimeBasket::from_swap_payments(&[
        (d(2026, 5, 20), t_amt),
        (d(2026, 11, 5), TapeVar::from_f64(-80.0)),
        (d(2027, 8, 19), TapeVar::from_f64(410.0)),
    ])
    .unwrap();
    let c_tv = DiscountCurve::new(
        ref_date,
        curve_times.clone(),
        vec![
            TapeVar::from_f64(0.989),
            t_df1,
            TapeVar::from_f64(0.941),
            TapeVar::from_f64(0.905),
        ],
    );
    let out_tv = tb_tv
        .pv_redistribute(&pillars, &c_tv, &dc)
        .unwrap()
        .amount_at(target_pillar);
    let mut tape = guard.stop().unwrap();
    let (tv_val, tv_grad, tv_hess) = tape.value_grad_and_hessian(&out_tv, &[t_amt, t_df1]);
    tape.clear();

    close(out_d1.d[0], out_d2.d1[0], 1e-14, "Dual vs Dual2 d/damt");
    close(tv_val, out_d2.val, 1e-14, "TapeVar vs Dual2 primal");
    close(tv_grad[0], out_d2.d1[0], 1e-14, "TapeVar vs Dual2 grad[0]");
    close(tv_grad[1], out_d2.d1[1], 1e-13, "TapeVar vs Dual2 grad[1]");
    close(
        tv_hess[0][1],
        out_d2.d2[0][1],
        1e-13,
        "TapeVar vs Dual2 H[0,1]",
    );
    close(
        tv_hess[1][1],
        out_d2.d2[1][1],
        1e-12,
        "TapeVar vs Dual2 H[1,1]",
    );

    let ha = 1e-3;
    let hd1 = 1e-6;
    let hd2 = 1e-4;
    close(
        out_d2.d1[0],
        (eval_pillar_f64(300.0 + ha, 0.965) - eval_pillar_f64(300.0 - ha, 0.965)) / (2.0 * ha),
        1e-10,
        "TimeBasket d/damt vs FD",
    );
    close(
        out_d2.d1[1],
        (eval_pillar_f64(300.0, 0.965 + hd1) - eval_pillar_f64(300.0, 0.965 - hd1)) / (2.0 * hd1),
        1e-8,
        "TimeBasket d/ddf vs FD",
    );
    close(
        out_d2.d2[1][1],
        (eval_pillar_f64(300.0, 0.965 + hd2) + eval_pillar_f64(300.0, 0.965 - hd2)
            - 2.0 * out_d2.val)
            / (hd2 * hd2),
        1e-5,
        "TimeBasket d2/ddf2 vs FD",
    );

    // 5. Error variants + TapeScope::rollback_on_err
    assert_eq!(
        b1.redistribute(&[], &dc).unwrap_err(),
        TimeBasketError::EmptyPillars
    );
    assert_eq!(
        b1.redistribute(&[d(2026, 6, 1), d(2026, 6, 1)], &dc)
            .unwrap_err(),
        TimeBasketError::UnsortedOrDuplicatePillars
    );
    assert_eq!(
        b1.redistribute(&[d(2026, 7, 1), d(2026, 6, 1)], &dc)
            .unwrap_err(),
        TimeBasketError::UnsortedOrDuplicatePillars
    );
    // Saturday -> Sunday has 0 business days under Business252
    let b252 = DayCounter::Business252(cal);
    assert_eq!(
        b1.redistribute(&[d(2026, 2, 7), d(2026, 2, 8)], &b252)
            .unwrap_err(),
        TimeBasketError::InvalidDayCounter
    );

    let guard = TapeScope::guard();
    let v = TapeScope::with_active(|t| t.input(50.0));
    let mut tb_err = TimeBasket::new();
    tb_err.insert_add(d(2026, 5, 20), v * 2.0).unwrap();
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(
        tb_err
            .insert_add(d(2026, 5, 20), TapeVar::from_f64(f64::NAN))
            .unwrap_err(),
        TimeBasketError::NonFiniteAmount
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    assert_eq!(
        tb_err
            .redistribute(&[d(2026, 6, 1), d(2026, 5, 1)], &dc)
            .unwrap_err(),
        TimeBasketError::UnsortedOrDuplicatePillars
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn pillar_cash_is_invariant_to_its_own_discount_and_preserves_signed_offsets() {
    let a = d(2021, 1, 1);
    let b = d(2022, 1, 1);
    let c = d(2023, 1, 1);
    let dc = DayCounter::Act365Fixed;
    for (cash, rate) in [(1e-200, 200.), (1e250, -100.)] {
        let curve = FlatForwardCurve::new(a, Dual2::<1>::variable(rate, 0));
        let v = Dual2::from_value(cash);
        let x = TimeBasket::try_from_entries([(c, v)]).unwrap();
        let y = x.pv_redistribute(&[a, b, c], &curve, &dc).unwrap();
        assert_eq!(y.amount_at(c).into_parts(), v.into_parts());
    }
    let basket = TimeBasket::try_from_entries([(a, 1e16), (b, -0.5), (c, -1e16)]).unwrap();
    let unit = FlatForwardCurve::new(a, 0.);
    assert_eq!(basket.total_amount(), -0.5);
    assert_eq!(basket.present_value(&unit, &dc).unwrap(), -0.5);
    assert_eq!(basket.redistribute(&[a], &dc).unwrap().amount_at(a), -0.5);
}

#[test]
fn same_day_basket_construction_nets_signed_observations_in_order() {
    let when = d(2021, 7, 1);
    let tiny = Dual2::<1>::variable(-0.5, 0);
    let rows = [
        (when, Dual2::from_value(1e16)),
        (when, tiny),
        (when, Dual2::from_value(-1e16)),
    ];
    for basket in [
        TimeBasket::try_from_entries(rows),
        TimeBasket::from_swap_payments(&rows),
    ] {
        assert_eq!(
            basket.unwrap().amount_at(when).into_parts(),
            tiny.into_parts()
        );
    }
}

#[test]
fn a_small_source_keeps_its_forward_cash_on_a_distant_pillar() {
    let a = d(2021, 1, 1);
    let b = d(2022, 1, 1);
    let c = d(2023, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let rate = 330.;
    let cash = f64::from_bits(1);
    let basket = TimeBasket::try_from_entries([(b, cash)]).unwrap();
    let curve = FlatForwardCurve::new(a, rate);
    let result = basket.pv_redistribute(&[a, c], &curve, &dc).unwrap();
    close(
        result.amount_at(c) / (cash * rate.exp() * 0.5),
        1.,
        2e-15,
        "cash on second date",
    );
}

#[test]
fn coupon_and_principal_fit_after_applying_the_payment_frequency() {
    let a = d(2021, 1, 1);
    let b = d(2021, 4, 1);
    let dc = DayCounter::Act365Fixed;
    let spec = FixedRateBondSpec::new(
        a,
        b,
        2.,
        Frequency::Quarterly,
        1e308,
        Arc::new(BitsetCalendar::null_calendar()),
        BusinessDayConvention::Unadjusted,
        dc.clone(),
    );
    let resolved = spec.resolve(a);
    let basket = TimeBasket::<f64>::from_fixed_rate_bond(a, &dc, &resolved).unwrap();
    close(
        basket.amount_at(b) / 1e308,
        1.5,
        2e-15,
        "quarterly coupon and principal",
    );
}
