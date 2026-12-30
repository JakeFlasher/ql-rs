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
    let jacobian = fitted_dual.ift_parameter_jacobian().unwrap();

    let eps = 1e-5;
    for k in 0..5 {
        for (i, parameter) in fitted_dual.parameters().iter().enumerate() {
            near(jacobian[(i, k)], parameter.d[k], 2e-8);
        }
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

#[test]
fn nested_zero_yield_fit_preserves_quote_derivatives_through_fourth_order() {
    type J = ql_ad::Jet1<ql_ad::Jet1<Dual2<1>>>;
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let cal = null_calendar(a, a.add_days(365));
    let dc = DayCounter::Act365Fixed;
    let bond = make_bullet_bond(&cal, a, 1, 0., dc.clone());
    let p = J::variable(ql_ad::Jet1::variable(Dual2::variable(0.97, 0)));
    let helper = BondFitHelper::new(&bond, a, DatedBondPrice::Dirty(p * 100.))
        .with_weight(1.)
        .unwrap();
    let fit =
        FittedBondDiscountCurve::fit(a, dc, &[helper], SimplePolynomialBondFit::zero_yield(0))
            .unwrap();
    let expected = -p.ln();
    let y = fit.parameters()[0];
    near(y.dv.val(), expected.dv.val(), 1e-12);
    near(y.dv.dv.val, expected.dv.dv.val, 1e-12);
    near(y.dv.dv.d1[0], expected.dv.dv.d1[0], 1e-12);
    near(y.dv.dv.d2[0][0], expected.dv.dv.d2[0][0], 1e-11);
    near(fit.discount_factor(1.).dv.dv.d2[0][0], 0., 1e-11);
}

#[test]
fn same_day_settlement_in_a_fitted_curve_has_unit_discount() {
    type D = Dual2<1>;
    let today = Date::from_ymd(2025, 1, 15).unwrap();
    let maturity = today.add_months(12, false);
    let calendar = null_calendar(today, maturity);
    let dc = DayCounter::Act360IncludeLast;
    let bond = make_bullet_bond(&calendar, today, 1, 0., dc.clone());
    let t = 366. / 360.;
    let method = SimplePolynomialBondFit::new(1, true);
    for slope in [-0.04, 0.02] {
        let q = 100. * (1. + slope * t);
        let helper = BondFitHelper::new(&bond, today, DatedBondPrice::Dirty(D::variable(q, 0)));
        let direct = FittedBondDiscountCurve::from_parameters(
            today,
            dc.clone(),
            maturity,
            method,
            vec![slope],
        )
        .unwrap();
        near(direct.implied_quote(&helper).unwrap(), q, 2e-14);

        let calibrated =
            FittedBondDiscountCurve::fit(today, dc.clone(), &[helper], method).unwrap();
        let p = calibrated.parameters()[0];
        near(p.val, slope, 2e-12);
        near(p.d1[0], 0.01 / t, 2e-12);
        near(p.d2[0][0], 0., 2e-12);
    }
}

#[test]
fn fitted_jacobian_includes_duration_weights_and_their_normalization() {
    type D = Dual2<2>;
    let today = Date::from_ymd(2025, 1, 15).unwrap();
    let cal = null_calendar(today, today.add_months(24, false));
    let dc = DayCounter::Act365Fixed;
    let method = SimplePolynomialBondFit::new(1, true);
    let q = [D::variable(97., 0), D::variable(85., 1)];
    let [first, second] = [1, 2].map(|n| make_bullet_bond(&cal, today, n, 0., dc.clone()));
    let helpers = [
        BondFitHelper::new(&first, today, DatedBondPrice::Dirty(q[0])),
        BondFitHelper::new(&second, today, DatedBondPrice::Dirty(q[1])),
    ];

    for (fixed_first, penalty) in [(false, 0.), (false, 2_000.), (true, 0.)] {
        let mut h = helpers.clone();
        let mut w = [
            D::from_value(100.) / q[0],
            (D::from_value(100.) / q[1]).sqrt() / 2.,
        ];
        if fixed_first {
            h[0] = h[0].clone().with_weight(0.6).unwrap();
            w[0] = D::from_value(0.6);
        } else {
            let norm = (w[0] * w[0] + w[1] * w[1]).sqrt();
            w = w.map(|x| x / norm);
        }
        let opt = BondFitOptions {
            initial_guess: Some(vec![-0.05]),
            l2_penalty: Some(vec![penalty]),
            ..BondFitOptions::default()
        };
        let curve =
            FittedBondDiscountCurve::fit_with_options(today, dc.clone(), &h, method, &opt).unwrap();
        // D(t)=1+b*t, so the exact weighted optimum is a scalar quotient.
        let mut numerator = D::from_value(-0.05 * penalty);
        let mut denominator = D::from_value(penalty);
        for i in 0..2 {
            let j = 100. * (i + 1) as f64;
            numerator += w[i] * w[i] * (q[i] - 100.) * j;
            denominator += w[i] * w[i] * j * j;
        }
        let expected = numerator / denominator;
        let b = curve.parameters()[0];
        let jac = curve.ift_parameter_jacobian().unwrap();
        near(b.val, expected.val, 2e-12);
        for i in 0..2 {
            near(b.d1[i], expected.d1[i], 2e-12);
            near(jac[(0, i)], expected.d1[i], 2e-12);
            for j in 0..2 {
                near(b.d2[i][j], expected.d2[i][j], 2e-12);
            }
        }
    }
}

#[test]
fn fitted_exactly_pinned_coefficient_has_no_quote_exposure() {
    let today = Date::from_ymd(2025, 1, 15).unwrap();
    let cal = null_calendar(today, today.add_months(12, false));
    let dc = DayCounter::Act365Fixed;
    let bond = make_bullet_bond(&cal, today, 1, 0., dc.clone());
    let quote = Dual::<1>::variable(100., 0);
    let helper = BondFitHelper::new(&bond, today, DatedBondPrice::Dirty(quote));
    let options = BondFitOptions {
        lower_bounds: Some(vec![0.]),
        upper_bounds: Some(vec![0.]),
        ..BondFitOptions::default()
    };
    let curve = FittedBondDiscountCurve::fit_with_options(
        today,
        dc,
        &[helper],
        SimplePolynomialBondFit::new(1, true),
        &options,
    )
    .unwrap();
    assert_eq!(curve.parameters()[0].d, [0.]);
    assert_eq!(curve.ift_parameter_jacobian().unwrap()[(0, 0)], 0.);
}

#[test]
fn fitted_methods_reject_unrepresentable_dimensions() {
    assert!(SimplePolynomialBondFit::try_new(usize::MAX, false).is_err());
    assert!(ExponentialSplinesBondFit::try_new(false, usize::MAX, None).is_err());
}

#[test]
fn fitted_underdetermined_model_does_not_publish_a_spurious_price_jacobian() {
    use ql_ad::TapeScope;
    let today = Date::from_ymd(2025, 1, 15).unwrap();
    let cal = null_calendar(today, today.add_months(12, false));
    let dc = DayCounter::Act365Fixed;
    let bond = make_bullet_bond(&cal, today, 1, 0., dc.clone());
    let method = SimplePolynomialBondFit::new(2, true);
    let helper = BondFitHelper::new(&bond, today, DatedBondPrice::Dirty(97.));
    let fit =
        || FittedBondDiscountCurve::fit(today, dc.clone(), std::slice::from_ref(&helper), method);
    let direct = fit().unwrap();
    assert!(direct.ift_parameter_jacobian().is_none());

    let _guard = TapeScope::guard_with_hessian();
    let q = TapeScope::with_active(|t| t.input(97.));
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(fit().unwrap().parameters(), direct.parameters());
    let live = BondFitHelper::new(&bond, today, DatedBondPrice::Dirty(q));
    assert!(matches!(
        FittedBondDiscountCurve::fit(today, dc, &[live], method),
        Err(FittedBondCurveError::SingularJacobian)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn fitted_discount_checks_and_base_validation_preserve_the_callers_tape() {
    use ql_ad::TapeScope;
    let today = Date::from_ymd(2025, 1, 15).unwrap();
    let maturity = today.add_months(12, false);
    let _guard = TapeScope::guard_with_hessian();
    let r = TapeScope::with_active(|t| t.input(0.03));
    let slope = TapeScope::with_active(|t| t.input(-1.1));
    let before = TapeScope::with_active(|t| t.len());
    let curve = FittedBondDiscountCurve::from_spread_parameters(
        today,
        DayCounter::Act365Fixed,
        maturity,
        SpreadedBondFit::new(
            SimplePolynomialBondFit::new(1, true),
            FlatForwardCurve::new(today.add_days(-1), r),
        ),
        vec![slope],
    )
    .unwrap();
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(curve.try_discount_checked(1.).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn duration_weighted_fit_keeps_price_sensitivities_in_quote_units() {
    use ql_instruments::DatedPrincipal;
    let a = Date::EPOCH;
    for face in [1e-310, 100., 1e308] {
        let bond = DatedFixedBond::try_new(
            a,
            vec![],
            vec![DatedPrincipal {
                payment_date: a.add_days(730),
                face_repaid: face,
                amount: face,
            }],
        )
        .unwrap();
        let q = Dual2::<1>::variable(95., 0);
        let h = BondFitHelper::new(&bond, a, DatedBondPrice::Dirty(q));
        let c = FittedBondDiscountCurve::fit(
            a,
            DayCounter::Act365Fixed,
            &[h],
            SimplePolynomialBondFit::new(1, true),
        )
        .unwrap();
        // D(2) = 1 + 2b, independently of face.
        let b = c.parameters()[0];
        near(b.val, -0.025, 1e-14);
        near(b.d1[0], 0.005, 1e-14);
        near(b.d2[0][0], 0., 1e-14);
    }
}

#[test]
fn convergence_and_risk_describe_the_final_polished_fit() {
    use ql_ad::{TapeScope, TapeVar};
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let cal = null_calendar(a, a.add_days(3700));
    let dc = DayCounter::Act365Fixed;
    let bond = make_bullet_bond(&cal, a, 1, 0., dc.clone());
    let h = BondFitHelper::new(&bond, a, DatedBondPrice::Dirty(80.));
    let options = BondFitOptions {
        initial_guess: Some(vec![0.]),
        max_iterations: 1,
        ..Default::default()
    };
    let c = FittedBondDiscountCurve::fit_with_options(
        a,
        dc.clone(),
        &[h],
        SimplePolynomialBondFit::zero_yield(0),
        &options,
    )
    .unwrap();
    near(c.rmse(), 0., 1e-12);
    assert!(c.converged());
    near(
        c.ift_parameter_jacobian().unwrap()[(0, 0)],
        -1. / 80.,
        1e-14,
    );

    let hs = [(1, 95.), (2, 89.), (3, 80.), (4, 75.), (5, 70.), (10, 60.)].map(|(n, q)| {
        let bond = DatedFixedBond::try_new(
            a,
            vec![],
            vec![ql_instruments::DatedPrincipal {
                payment_date: a.add_days(n * 365),
                face_repaid: 100.,
                amount: 100.,
            }],
        )
        .unwrap();
        BondFitHelper::new(&bond, a, DatedBondPrice::Dirty(q))
    });
    let options = BondFitOptions {
        initial_guess: Some(vec![0.1, 0., 0.1, 3.]),
        ..options
    };
    let c = FittedBondDiscountCurve::fit_with_options(
        a,
        dc.clone(),
        &hs,
        NelsonSiegelBondFit::new(),
        &options,
    )
    .unwrap();
    // Independently check the stationarity condition for the constant zero-rate shift.
    let mut slope = 0.;
    for (h, w) in hs.iter().zip(c.weights()) {
        let p = c.implied_quote(h).unwrap();
        let t = f64::from(h.latest_payment_date() - a) / 365.;
        slope -= w * w * t * p * (p - h.quote_value());
    }
    assert!(slope.abs() > 1e-5);
    assert!(!c.converged());
    assert!(c.ift_parameter_jacobian().is_none());
    let _g = TapeScope::guard();
    let active = hs.map(|h| {
        let q = TapeScope::with_active(|tx| tx.input(h.quote_value()));
        BondFitHelper::<TapeVar>::new(h.bond(), a, DatedBondPrice::Dirty(q))
    });
    let before = TapeScope::with_active(|tx| tx.len());
    assert!(matches!(
        FittedBondDiscountCurve::fit_with_options(
            a,
            dc,
            &active,
            NelsonSiegelBondFit::new(),
            &options
        ),
        Err(FittedBondCurveError::OptimizationFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|tx| tx.len()), before);
}

#[test]
fn fitted_and_standalone_svensson_preserve_the_supplied_positive_time_scales() {
    type J = Dual2<1>;
    let c = J::from_value;
    let today = Date::EPOCH;
    for tau in [1.5, 1e-14] {
        let decay = J::variable(1., 0) * tau;
        let standalone = NelsonSiegelSvensson {
            reference_date: today,
            beta0: c(0.03),
            beta1: c(-0.02),
            beta2: c(0.01),
            beta3: c(0.),
            tau1: decay,
            tau2: c(2.),
        };
        let curve = FittedBondDiscountCurve::from_parameters(
            today,
            DayCounter::Act365Fixed,
            today.add_days(3650),
            SvenssonBondFit::new(),
            vec![c(0.03), c(-0.02), c(0.01), c(0.), decay, c(2.)],
        )
        .unwrap();
        for (z, f) in [
            (
                standalone.zero_rate(c(tau)),
                standalone.forward_rate(c(tau)),
            ),
            (curve.zero_rate(tau), curve.instantaneous_forward(tau)),
        ] {
            // At t = tau, the weighted sum of the two spot loadings reduces to 2%.
            near(z.val, 0.02, 1e-16);
            near(f.val, 0.03 - 0.01 / std::f64::consts::E, 1e-16);
            near(z.d1[0], z.val - f.val, 1e-16);
            near(f.d1[0], -0.02 / std::f64::consts::E, 1e-16);
        }
    }
}

#[test]
fn large_face_svensson_duration_and_dollar_risk_use_different_units() {
    let curve = NelsonSiegelSvensson {
        reference_date: Date::EPOCH,
        beta0: 0.03,
        beta1: -0.02,
        beta2: 0.01,
        beta3: 0.,
        tau1: 1.,
        tau2: 2.,
    };
    for amount in [-1e308, 1e308] {
        let risk = analyze_tuckman_key_rate_durations_and_pca_hedge(&TuckmanKeyRateDurationSpec {
            nss_curve: curve,
            cashflow_times: vec![5.],
            cashflow_amounts: vec![amount],
            key_rate_tenors: vec![1., 5., 10.],
            pca_decay_lambda: 0.5,
            benchmark_hedge_tenors: [1., 5., 10.],
        });
        near(risk.dirty_price / amount, curve.discount_factor(5.), 1e-14);
        near(risk.effective_duration, 5., 1e-14);
        near(risk.effective_convexity, 25., 1e-13);
        near(risk.key_rate_durations[1], 5., 1e-14);
        near(risk.key_rate_convexities[1], 25., 1e-13);
        near(
            risk.key_rate_dv01s[1] / amount,
            0.0005 * curve.discount_factor(5.),
            1e-16,
        );
    }
}

#[test]
fn per_100_terms_and_fit_helper_preserve_a_tiny_redemption() {
    let a = Date::EPOCH;
    let maturity = a.add_days(365);
    let cash = f64::from_bits(1);
    let bond = DatedFixedBond::try_new(
        a,
        vec![],
        vec![ql_instruments::DatedPrincipal {
            payment_date: maturity,
            face_repaid: 100.,
            amount: cash,
        }],
    )
    .unwrap();
    let helper = BondFitHelper::new(&bond, a, DatedBondPrice::Dirty(100.));
    let dc = DayCounter::Act365Fixed;
    let flat = FittedBondDiscountCurve::from_parameters(
        a,
        dc.clone(),
        maturity,
        SimplePolynomialBondFit::new(1, true),
        vec![0.],
    )
    .unwrap();
    let terms =
        DatedBondTerms::try_from_dated_fixed_bond(&bond, a, dc, Compounding::Continuous).unwrap();
    assert_eq!(flat.implied_quote(&helper).unwrap(), cash);
    assert_eq!(terms.redemption_per_100(), cash);
}

#[test]
fn weighted_fit_and_quote_risk_ignore_common_residual_units() {
    type J = Dual2<1>;
    let today = Date::from_ymd(2025, 1, 1).unwrap();
    let dc = DayCounter::Act365Fixed;
    let cal = null_calendar(today, today.add_days(730));
    let helpers = [(1, J::variable(97., 0)), (2, J::from_value(86.))].map(|(year, quote)| {
        let b = make_bullet_bond(&cal, today, year, 0., dc.clone());
        BondFitHelper::new(&b, today, DatedBondPrice::Dirty(quote))
    });
    let prior = -0.05;
    let method = SimplePolynomialBondFit::new(1, true);
    for optimizer in [
        FittedBondOptimizer::LbfgsB,
        FittedBondOptimizer::LevenbergMarquardt,
    ] {
        for (scale, lambda) in [
            (1e-180, 0.),
            (1e-60, 0.),
            (1., 0.),
            (1e-60, 2000.),
            (1., 2000.),
            (1e120, 2000.),
        ] {
            let options = BondFitOptions {
                initial_guess: Some(vec![prior]),
                weights: Some(vec![scale; 2]),
                l2_penalty: Some(vec![lambda * scale * scale]),
                optimizer,
                ..Default::default()
            };
            let fit = FittedBondDiscountCurve::fit_with_options(
                today,
                dc.clone(),
                &helpers,
                method,
                &options,
            )
            .unwrap();
            // The one-parameter discount D(t) = 1 + b t has linear normal equations.
            let expected = (-3100. + lambda * prior) / (50_000. + lambda);
            let slope = 100. / (50_000. + lambda);
            let errors = (3. + 100. * expected).powi(2) + (14. + 200. * expected).powi(2);
            let cost = (errors + lambda * (expected - prior).powi(2)) * scale * scale;
            assert!(fit.converged());
            assert_eq!(fit.weights(), &[scale; 2]);
            near(fit.minimum_cost_value(), cost, cost * 1e-12);
            near(fit.rmse(), (errors / 2.).sqrt(), 1e-13);
            let p = fit.parameters()[0];
            near(p.val, expected, 1e-13);
            near(p.d1[0], slope, 1e-14);
            near(p.d2[0][0], 0., 1e-14);
            let jac = fit.ift_parameter_jacobian().unwrap();
            near(jac[(0, 0)], slope, 1e-14);
            near(jac[(0, 1)], 2. * slope, 1e-14);
        }
    }
}

#[test]
fn bound_quote_risk_follows_the_direction_of_the_gradient() {
    type D = Dual<1>;
    let today = Date::from_ymd(2025, 1, 1).unwrap();
    let dc = DayCounter::Act365Fixed;
    let cal = null_calendar(today, today.add_days(365));
    let b = make_bullet_bond(&cal, today, 1, 0., dc.clone());
    let method = SimplePolynomialBondFit::new(1, true);
    let options = BondFitOptions {
        initial_guess: Some(vec![0.]),
        lower_bounds: Some(vec![-0.1]),
        upper_bounds: Some(vec![0.]),
        ..Default::default()
    };
    for (q, w, slope) in [
        (105., 1e-6, 0.),
        (100. + 1e-12, 1., 0.),
        (100. - 1e-9, 1., 0.01),
    ] {
        let helper = BondFitHelper::new(&b, today, DatedBondPrice::Dirty(D::variable(q, 0)))
            .with_weight(w)
            .unwrap();
        let fit = FittedBondDiscountCurve::fit_with_options(
            today,
            dc.clone(),
            &[helper],
            method,
            &options,
        )
        .unwrap();
        near(fit.parameters()[0].val, ((q - 100.) / 100.).min(0.), 1e-13);
        near(fit.parameters()[0].d[0], slope, 1e-14);
        near(fit.ift_parameter_jacobian().unwrap()[(0, 0)], slope, 1e-14);
    }
}

#[test]
fn optimizer_bounds_preserve_the_decay_domain_of_direct_parameters() {
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let dc = DayCounter::Act365Fixed;
    let maturity = a.add_days(365);
    let b = make_bullet_bond(&null_calendar(a, maturity), a, 1, 0., dc.clone());
    let h = BondFitHelper::new(&b, a, DatedBondPrice::Dirty(97.));
    for (family, x, invalid) in [
        (
            BondFitFamily::from(NelsonSiegelBondFit::new()),
            vec![0.03, 0., 0., -1.],
            Some(3),
        ),
        (
            SvenssonBondFit::new().into(),
            vec![0.03, 0., 0., 0., 1., 0.],
            Some(5),
        ),
        (
            ExponentialSplinesBondFit::new(true, 1, None).into(),
            vec![0.],
            Some(0),
        ),
        (
            NelsonSiegelBondFit::new().into(),
            vec![0.03, 0., 0., f64::from_bits(1)],
            None,
        ),
        (
            SvenssonBondFit::quantlib_kappa().into(),
            vec![0.03, 0., 0., 0., 0., 0.],
            None,
        ),
    ] {
        let direct = FittedBondDiscountCurve::from_parameters(
            a,
            dc.clone(),
            maturity,
            family.clone(),
            x.clone(),
        );
        let opt = BondFitOptions {
            initial_guess: Some(x.clone()),
            lower_bounds: Some(x.clone()),
            upper_bounds: Some(x.clone()),
            ..Default::default()
        };
        let fit = FittedBondDiscountCurve::fit_with_options(
            a,
            dc.clone(),
            std::slice::from_ref(&h),
            family,
            &opt,
        );
        if let Some(index) = invalid {
            assert!(matches!(
                direct,
                Err(FittedBondCurveError::InvalidMethod(_))
            ));
            assert_eq!(
                fit.unwrap_err(),
                FittedBondCurveError::InvalidBounds { index }
            );
        } else {
            assert_eq!(fit.unwrap().parameters(), direct.unwrap().parameters());
        }
    }
}
