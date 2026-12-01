use ql_ad::{Dual, Dual2, Real};
use ql_curves::{Compounding, FlatForwardCurve, InterestRate, YieldTermStructure};
use ql_fixed_income::*;
use ql_instruments::{DatedBondPrice, DatedFixedBond, FixedBondPayments};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "mismatch: actual={actual:.16}, expected={expected:.16}, diff={:.3e}, tol={tol:.3e}",
        (actual - expected).abs()
    );
}

fn null_calendar(from: Date, to: Date) -> Arc<BitsetCalendar> {
    let span = (to.days() - from.days() + 1) as usize;
    Arc::new(
        BitsetCalendar::from_business_day_mask("null", from, to, &vec![true; span])
            .expect("valid all-open calendar"),
    )
}

fn make_bullet_bond(
    cal: &BitsetCalendar,
    issue: Date,
    years: i32,
    coupon: f64,
    dc: DayCounter,
) -> DatedFixedBond {
    let maturity = issue.add_months(12 * years, false);
    let sched = ScheduleBuilder::new(issue, maturity, Period::Years(1), Arc::new(cal.clone()))
        .convention(Bdc::Unadjusted)
        .termination_convention(Bdc::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
    let rate = InterestRate::try_new(coupon, dc, Compounding::Simple).unwrap();
    DatedFixedBond::from_schedule(
        &sched,
        Period::Years(1),
        rate,
        100.0,
        FixedBondPayments {
            calendar: cal,
            convention: Bdc::Unadjusted,
            payment_lag_days: 0,
            ex_coupon_days: None,
            redemption_per_100: 100.0,
        },
    )
    .unwrap()
}

fn model_clean_price<T: Real, C: YieldTermStructure<T> + ?Sized>(
    bond: &DatedFixedBond,
    settlement: Date,
    curve: &C,
    dc: &DayCounter,
) -> T {
    let helper = BondFitHelper::new(bond, settlement, DatedBondPrice::Clean(T::from_f64(100.0)));
    let ref_d = curve.reference_date();
    let ds = curve.discount_factor(dc.year_fraction(ref_d, settlement, None, None));
    let face = bond.outstanding_face(settlement).unwrap();
    let acc = bond.accrued_per_100(settlement).unwrap();
    let mut dirty = T::zero();
    for cf in bond
        .cashflows()
        .iter()
        .filter(|f| f.payment_date > settlement)
    {
        let dp = curve.discount_factor(dc.year_fraction(ref_d, cf.payment_date, None, None));
        dirty += (dp / ds) * ((cf.amount / face) * 100.0);
    }
    let _ = helper;
    dirty - acc
}

#[test]
fn cpp_quantlib_evaluator_and_calibration_parity_across_all_families() {
    let today = Date::from_ymd(2025, 1, 15).unwrap();
    let max_date = Date::from_ymd(2055, 1, 15).unwrap();
    let dc = DayCounter::Act365Fixed;

    // 1. Nelson-Siegel evaluator & kappa=0 removable-singularity limit (`test-suite/fittedbonddiscountcurve.cpp`)
    let ns_eval = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        NelsonSiegelBondFit::quantlib_kappa(),
        vec![0.04, -0.015, 0.02, 0.5],
    )
    .unwrap();
    near(ns_eval.discount_factor(1.0), 0.968_696_350_275_773_5, 1e-15);
    near(ns_eval.discount_factor(5.0), 0.817_936_437_512_201, 1e-15);
    near(ns_eval.zero_rate(5.0), 0.040_194_130_030_274_24, 1e-15);
    // Analytical instantaneous forward `0.04 + 0.035 * exp(-2.5)` vs QuantLib central-FD `forwardRate(5.0, 5.0)` (`dt = 1e-4` -> ~2e-13 FD error)
    near(
        ns_eval.instantaneous_forward(5.0),
        0.04 + 0.035 * (-2.5_f64).exp(),
        1e-16,
    );
    near(
        ns_eval.instantaneous_forward(5.0),
        0.042_872_974_952_055_2,
        5e-13,
    );

    // Equivalence between Tau (tau = 2.0) and QuantLib Kappa (kappa = 0.5)
    let ns_tau_eval = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        NelsonSiegelBondFit::new(),
        vec![0.04, -0.015, 0.02, 2.0],
    )
    .unwrap();
    near(
        ns_tau_eval.discount_factor(5.0),
        ns_eval.discount_factor(5.0),
        1e-15,
    );

    let ns_kappa_zero = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        NelsonSiegelBondFit::quantlib_kappa(),
        vec![0.03, 0.02, 0.01, 0.0],
    )
    .unwrap();
    near(ns_kappa_zero.zero_rate(5.0), 0.05, 1e-15);

    // 2. Svensson evaluator + kappa1=kappa2=0 limit
    let sv_eval = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        SvenssonBondFit::quantlib_kappa(),
        vec![0.042, -0.018, 0.025, -0.012, 0.8, 0.2],
    )
    .unwrap();
    near(sv_eval.discount_factor(2.0), 0.925_708_893_681_556_3, 1e-15);
    near(
        sv_eval.discount_factor(10.0),
        0.675_012_850_827_668_2,
        1e-15,
    );
    near(sv_eval.zero_rate(10.0), 0.039_302_355_002_762_06, 1e-15);

    let sv_zero = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        SvenssonBondFit::quantlib_kappa(),
        vec![0.03, 0.02, 0.01, 0.005, 0.0, 0.0],
    )
    .unwrap();
    near(sv_zero.zero_rate(5.0), 0.05, 1e-15);

    // 3. ExponentialSplines (constrained & unconstrained, fixed & free kappa)
    let es_c_fixed = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        ExponentialSplinesBondFit::new(true, 3, Some(0.1)),
        vec![0.3, 0.5],
    )
    .unwrap();
    near(
        es_c_fixed.discount_factor(1.0),
        0.796_995_819_871_445_3,
        1e-15,
    );
    near(
        es_c_fixed.discount_factor(7.0),
        0.234_524_364_067_254_7,
        1e-15,
    );

    let es_u_free = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        ExponentialSplinesBondFit::new(false, 3, None),
        vec![0.2, 0.3, 0.5, 0.1],
    )
    .unwrap();
    near(
        es_u_free.discount_factor(1.0),
        es_c_fixed.discount_factor(1.0),
        1e-15,
    );

    // 4. CubicBSplines evaluator (`Examples/FittedBondCurve.cpp` knot vector)
    let knots = vec![
        -30.0, -20.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0,
    ];
    let cbs_eval = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        CubicBSplinesBondFit::new(knots.clone(), true),
        vec![0.98, 0.85, 0.72, 0.60, 0.50, 0.42],
    )
    .unwrap();
    near(cbs_eval.discount_factor(0.0), 1.0, 1e-15);
    near(cbs_eval.discount_factor(3.0), 1.040_86, 1e-14);
    near(
        cbs_eval.discount_factor(12.0),
        0.801_346_666_666_666_5,
        1e-14,
    );

    // 5. SimplePolynomial evaluator
    let sp_eval = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        max_date,
        SimplePolynomialBondFit::new(3, true),
        vec![-0.03, 0.00045, -0.0000045],
    )
    .unwrap();
    near(sp_eval.discount_factor(4.0), 0.886_912, 1e-15);

    // 6. C++ QuantLib T+2 bond quotes, default inverse-modified-duration weights, and Svensson fit
    let cal = null_calendar(today.add_days(-30), Date::from_ymd(2046, 1, 1).unwrap());
    let settle = today.add_days(2);
    let maturities = [1, 2, 3, 5, 7, 10, 15, 20];
    let coupons = [0.025, 0.028, 0.031, 0.035, 0.037, 0.039, 0.041, 0.042];
    let cpp_clean = [
        99.020_083_242_993_08,
        97.865_405_873_640_3,
        97.316_615_208_991_92,
        97.399_192_763_390_76,
        97.929_430_309_781_11,
        99.079_593_763_721_45,
        100.907_947_776_668_3,
        102.132_086_803_624_7,
    ];
    let cpp_weights = [
        0.823_640_134_074_130_1,
        0.418_101_404_414_903_6,
        0.283_578_608_975_561_5,
        0.176_552_190_620_751_5,
        0.131_061_740_840_915_2,
        0.097_292_360_095_164_66,
        0.071_501_876_102_968_85,
        0.058_865_441_098_754_73,
    ];

    let mut helpers = Vec::new();
    for i in 0..8 {
        let bond = make_bullet_bond(&cal, today, maturities[i], coupons[i], dc.clone());
        let implied = model_clean_price(&bond, settle, &sv_eval, &dc);
        near(implied, cpp_clean[i], 1e-11);
        helpers.push(BondFitHelper::new(
            &bond,
            settle,
            DatedBondPrice::Clean(cpp_clean[i]),
        ));
    }

    let sv_fitted =
        FittedBondDiscountCurve::fit(today, dc.clone(), &helpers, SvenssonBondFit::new()).unwrap();
    assert!(sv_fitted.converged());
    assert!(sv_fitted.rmse() < 1e-10);
    for (w_actual, w_cpp) in sv_fitted.weights().iter().zip(cpp_weights) {
        near(*w_actual, w_cpp, 1e-12);
    }
    // Exact true-curve recovery (`< 1e-12`) AND C++ QuantLib `LevenbergMarquardt` parity (`< 2e-8`, C++ stopped at cost=6.6e-13)
    near(
        sv_fitted.discount_factor(6.0),
        sv_eval.discount_factor(6.0),
        1e-12,
    );
    near(sv_fitted.discount_factor(6.0), 0.787_256_509_715_475, 2e-8);

    // 7. SpreadedBondFit C++ QuantLib `SpreadFittingMethod` parity
    let base_curve = FlatForwardCurve::new(today, 0.015);
    let cpp_spread_clean = [
        97.820_887_779_023_5,
        95.545_611_432_338_59,
        93.672_750_056_321_15,
        90.836_115_036_232_8,
        88.635_246_076_546_3,
        86.377_028_770_959_2,
    ];
    let mut spread_helpers = Vec::new();
    for i in 0..6 {
        let bond = make_bullet_bond(&cal, today, maturities[i], coupons[i], dc.clone());
        spread_helpers.push(BondFitHelper::new(
            &bond,
            settle,
            DatedBondPrice::Clean(cpp_spread_clean[i]),
        ));
    }
    let spread_fitted = FittedBondDiscountCurve::fit_spreaded(
        today,
        dc.clone(),
        &spread_helpers,
        SpreadedBondFit::new(NelsonSiegelBondFit::new(), &base_curve),
    )
    .unwrap();
    assert!(spread_fitted.rmse() < 1e-10);
    // Exact true-curve recovery (`< 1e-12`) AND C++ QuantLib `SpreadFittingMethod` LM parity (`< 1e-8`)
    near(
        spread_fitted.discount_factor(4.0),
        ns_eval.discount_factor(4.0) * (-0.015 * 4.0_f64).exp(),
        1e-12,
    );
    near(
        spread_fitted.discount_factor(4.0),
        0.804_270_334_520_789,
        1e-8,
    );
    near(
        spread_fitted.zero_rate(4.0),
        ns_eval.zero_rate(4.0) + 0.015,
        1e-12,
    );
    near(spread_fitted.zero_rate(4.0), 0.054_454_957_337_999_02, 1e-8);
}

#[test]
fn synthetic_exact_recovery_across_all_six_families_and_l2_regularization() {
    let today = Date::from_ymd(2025, 3, 3).unwrap();
    let dc = DayCounter::Act365Fixed;
    let cal = null_calendar(today.add_days(-10), Date::from_ymd(2056, 1, 1).unwrap());
    let settle = today.add_days(1);
    let tenors = [1, 2, 3, 4, 5, 7, 10, 12, 15, 20];

    let build_helpers_from_curve = |curve: &dyn YieldTermStructure<f64>, use_dirty: bool| {
        tenors
            .iter()
            .enumerate()
            .map(|(idx, &yr)| {
                let bond =
                    make_bullet_bond(&cal, today, yr, 0.025 + 0.0015 * idx as f64, dc.clone());
                let clean = model_clean_price(&bond, settle, curve, &dc);
                let quote = if use_dirty {
                    DatedBondPrice::Dirty(clean + bond.accrued_per_100(settle).unwrap())
                } else {
                    DatedBondPrice::Clean(clean)
                };
                BondFitHelper::new(&bond, settle, quote)
            })
            .collect::<Vec<_>>()
    };

    // (a) NelsonSiegelBondFit
    let true_ns = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        Date::from_ymd(2050, 3, 3).unwrap(),
        NelsonSiegelBondFit::new(),
        vec![0.045, -0.02, 0.015, 2.2],
    )
    .unwrap();
    let ns_helpers = build_helpers_from_curve(&true_ns, false);
    let fit_ns =
        FittedBondDiscountCurve::fit(today, dc.clone(), &ns_helpers, NelsonSiegelBondFit::new())
            .unwrap();
    assert!(fit_ns.rmse() < 1e-11, "NS rmse={}", fit_ns.rmse());
    for t in [0.5, 2.5, 8.0, 18.0] {
        near(fit_ns.zero_rate(t), true_ns.zero_rate(t), 1e-10);
    }

    // (b) ExponentialSplinesBondFit (free kappa & L-BFGS-B check)
    let true_es = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        Date::from_ymd(2050, 3, 3).unwrap(),
        ExponentialSplinesBondFit::new(true, 4, None),
        vec![-0.15, 0.25, 0.10, 0.06],
    )
    .unwrap();
    let es_helpers = build_helpers_from_curve(&true_es, true);
    let fit_es = FittedBondDiscountCurve::fit(
        today,
        dc.clone(),
        &es_helpers,
        ExponentialSplinesBondFit::new(true, 4, None),
    )
    .unwrap();
    assert!(fit_es.rmse() < 1e-9, "ES rmse={}", fit_es.rmse());

    // (c) CubicBSplinesBondFit
    let knots = vec![-20.0, -10.0, 0.0, 3.0, 7.0, 12.0, 20.0, 25.0, 30.0];
    let cbs_method = CubicBSplinesBondFit::new(knots, true);
    let true_cbs = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        Date::from_ymd(2050, 3, 3).unwrap(),
        cbs_method.clone(),
        vec![0.95, 0.78, 0.61, 0.48],
    )
    .unwrap();
    let cbs_helpers = build_helpers_from_curve(&true_cbs, false);
    let fit_cbs = FittedBondDiscountCurve::fit_with_options(
        today,
        dc.clone(),
        &cbs_helpers,
        cbs_method,
        &BondFitOptions {
            optimizer: FittedBondOptimizer::LbfgsB,
            ..BondFitOptions::default()
        },
    )
    .unwrap();
    assert!(fit_cbs.rmse() < 1e-9, "CBS rmse={}", fit_cbs.rmse());

    // (d) SimplePolynomialBondFit (DiscountFactor & ZeroYield)
    let sp_method = SimplePolynomialBondFit::new(3, true);
    let true_sp = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        Date::from_ymd(2050, 3, 3).unwrap(),
        sp_method,
        vec![-0.028, 0.0004, -0.000003],
    )
    .unwrap();
    let sp_helpers = build_helpers_from_curve(&true_sp, false);
    let fit_sp = FittedBondDiscountCurve::fit(today, dc.clone(), &sp_helpers, sp_method).unwrap();
    assert!(fit_sp.rmse() < 1e-11, "SP rmse={}", fit_sp.rmse());

    let sp_zy = SimplePolynomialBondFit::zero_yield(2);
    let true_zy = FittedBondDiscountCurve::from_parameters(
        today,
        dc.clone(),
        Date::from_ymd(2050, 3, 3).unwrap(),
        sp_zy,
        vec![0.025, 0.001, -0.00002],
    )
    .unwrap();
    let zy_helpers = build_helpers_from_curve(&true_zy, false);
    let fit_zy = FittedBondDiscountCurve::fit(today, dc.clone(), &zy_helpers, sp_zy).unwrap();
    assert!(
        fit_zy.rmse() < 1e-11,
        "SP zero-yield rmse={}",
        fit_zy.rmse()
    );

    // (e) L2 regularization penalty & strict validation checks
    assert_eq!(
        FittedBondDiscountCurve::fit_with_options(
            today,
            dc.clone(),
            &ns_helpers,
            NelsonSiegelBondFit::new(),
            &BondFitOptions {
                l2_penalty: Some(vec![1.0; 4]),
                initial_guess: None,
                ..BondFitOptions::default()
            },
        )
        .unwrap_err(),
        FittedBondCurveError::L2PenaltyRequiresGuess
    );

    let prior = vec![0.03, 0.0, 0.0, 2.0];
    let fit_weak_l2 = FittedBondDiscountCurve::fit_with_options(
        today,
        dc.clone(),
        &ns_helpers,
        NelsonSiegelBondFit::new(),
        &BondFitOptions {
            initial_guess: Some(prior.clone()),
            l2_penalty: Some(vec![1e-3; 4]),
            ..BondFitOptions::default()
        },
    )
    .unwrap();
    let fit_strong_l2 = FittedBondDiscountCurve::fit_with_options(
        today,
        dc.clone(),
        &ns_helpers,
        NelsonSiegelBondFit::new(),
        &BondFitOptions {
            initial_guess: Some(prior.clone()),
            l2_penalty: Some(vec![1e3; 4]),
            ..BondFitOptions::default()
        },
    )
    .unwrap();
    let dist = |p: &[f64]| -> f64 {
        p.iter()
            .zip(&prior)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    };
    assert!(dist(fit_strong_l2.parameters()) < dist(fit_weak_l2.parameters()));
}

#[test]
fn dual_and_dual2_ift_quote_and_base_curve_sensitivities_match_finite_differences() {
    let today = Date::from_ymd(2025, 6, 2).unwrap();
    let dc = DayCounter::Act365Fixed;
    let cal = null_calendar(today.add_days(-10), Date::from_ymd(2040, 1, 1).unwrap());
    let settle = today.add_days(2);

    let maturities = [1, 2, 4, 7, 10];
    let coupons = [0.025, 0.028, 0.032, 0.036, 0.039];
    // Deliberately humped, noisy overdetermined quotes (5 bonds > 4 NS parameters, nonzero beta_2)
    // to exercise BOTH the Gauss-Newton J^T W J term AND the residual-Hessian & duration-weight IFT terms!
    let market_quotes = [99.45, 99.15, 98.05, 97.65, 97.45];
    let bonds: Vec<_> = maturities
        .iter()
        .zip(coupons)
        .map(|(&yr, cpn)| make_bullet_bond(&cal, today, yr, cpn, dc.clone()))
        .collect();
    let target_bond = make_bullet_bond(&cal, today, 6, 0.035, dc.clone());

    // 1. First-order `Dual<5>` quote sensitivities on downstream bond pricing
    let dual_helpers: Vec<BondFitHelper<Dual<5>>> = bonds
        .iter()
        .enumerate()
        .map(|(i, b)| {
            BondFitHelper::new(
                b,
                settle,
                DatedBondPrice::Clean(Dual::<5>::variable(market_quotes[i], i)),
            )
        })
        .collect();
    let fitted_dual =
        FittedBondDiscountCurve::fit(today, dc.clone(), &dual_helpers, NelsonSiegelBondFit::new())
            .unwrap();
    let downstream_dual = model_clean_price(&target_bond, settle, &fitted_dual, &dc);

    let eps = 1e-5;
    for k in 0..5 {
        let mut q_plus = market_quotes;
        let mut q_minus = market_quotes;
        q_plus[k] += eps;
        q_minus[k] -= eps;

        let hp: Vec<_> = bonds
            .iter()
            .zip(q_plus)
            .map(|(b, q)| BondFitHelper::new(b, settle, DatedBondPrice::Clean(q)))
            .collect();
        let hm: Vec<_> = bonds
            .iter()
            .zip(q_minus)
            .map(|(b, q)| BondFitHelper::new(b, settle, DatedBondPrice::Clean(q)))
            .collect();
        let cp = FittedBondDiscountCurve::fit(today, dc.clone(), &hp, NelsonSiegelBondFit::new())
            .unwrap();
        let cm = FittedBondDiscountCurve::fit(today, dc.clone(), &hm, NelsonSiegelBondFit::new())
            .unwrap();
        let fd = (model_clean_price(&target_bond, settle, &cp, &dc)
            - model_clean_price(&target_bond, settle, &cm, &dc))
            / (2.0 * eps);
        near(downstream_dual.d[k], fd, 2e-6);
    }

    // 2. Second-order `Dual2<2>` Hessian check on `SpreadedBondFit` wrt (quote_0, base_rate)
    let eval_spreaded_dual2 = |q0: Dual2<2>, r_base: Dual2<2>| -> Dual2<2> {
        let mut hs = Vec::with_capacity(5);
        for (i, b) in bonds.iter().enumerate() {
            let q = if i == 0 {
                q0
            } else {
                Dual2::from_value(market_quotes[i])
            };
            hs.push(
                BondFitHelper::new(b, settle, DatedBondPrice::Clean(q))
                    .with_weight(1.0)
                    .unwrap(),
            );
        }
        let base = FlatForwardCurve::new(today, r_base);
        let curve = FittedBondDiscountCurve::fit_spreaded(
            today,
            dc.clone(),
            &hs,
            SpreadedBondFit::new(SimplePolynomialBondFit::new(3, true), base),
        )
        .unwrap();
        model_clean_price(&target_bond, settle, &curve, &dc)
    };

    let out_d2 = eval_spreaded_dual2(
        Dual2::<2>::variable(market_quotes[0], 0),
        Dual2::<2>::variable(0.015, 1),
    );

    let eval_f64 = |q0: f64, r_base: f64| -> f64 {
        let mut hs = Vec::with_capacity(5);
        for (i, b) in bonds.iter().enumerate() {
            let q = if i == 0 { q0 } else { market_quotes[i] };
            hs.push(
                BondFitHelper::new(b, settle, DatedBondPrice::Clean(q))
                    .with_weight(1.0)
                    .unwrap(),
            );
        }
        let base = FlatForwardCurve::new(today, r_base);
        let curve = FittedBondDiscountCurve::fit_spreaded(
            today,
            dc.clone(),
            &hs,
            SpreadedBondFit::new(SimplePolynomialBondFit::new(3, true), base),
        )
        .unwrap();
        model_clean_price(&target_bond, settle, &curve, &dc)
    };

    let hq = 1e-4;
    let hr = 1e-5;
    let f00 = eval_f64(market_quotes[0], 0.015);
    let fd_q = (eval_f64(market_quotes[0] + hq, 0.015) - eval_f64(market_quotes[0] - hq, 0.015))
        / (2.0 * hq);
    let fd_r = (eval_f64(market_quotes[0], 0.015 + hr) - eval_f64(market_quotes[0], 0.015 - hr))
        / (2.0 * hr);
    let fd_qq = (eval_f64(market_quotes[0] + hq, 0.015) - 2.0 * f00
        + eval_f64(market_quotes[0] - hq, 0.015))
        / (hq * hq);
    let fd_rr = (eval_f64(market_quotes[0], 0.015 + hr) - 2.0 * f00
        + eval_f64(market_quotes[0], 0.015 - hr))
        / (hr * hr);
    let fd_qr = (eval_f64(market_quotes[0] + hq, 0.015 + hr)
        - eval_f64(market_quotes[0] + hq, 0.015 - hr)
        - eval_f64(market_quotes[0] - hq, 0.015 + hr)
        + eval_f64(market_quotes[0] - hq, 0.015 - hr))
        / (4.0 * hq * hr);

    near(out_d2.val, f00, 1e-12);
    near(out_d2.d1[0], fd_q, 1e-6);
    near(out_d2.d1[1], fd_r, 1e-6);
    near(out_d2.d2[0][0], fd_qq, 2e-5);
    near(out_d2.d2[0][1], fd_qr, 2e-5);
    near(out_d2.d2[1][1], fd_rr, 5e-3);
}
