use ql_ad::Real;
use ql_curves::*;
use ql_time::*;

#[test]
fn macro_affine_risk_matches_the_quoted_yield_and_annual_discount() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    let mut spec = AngPiazzesiMacroAffineYieldSpec {
        short_rate: Dual2::variable(-0.02, 0),
        inflation: Dual2::variable(0.01, 1),
        output_gap: c(-0.01),
        risk_aversion: c(1.25),
        maturity: c(0.),
        liquidity_premium: c(0.),
    };
    for t in [0., 0.25, 2., 10.] {
        spec.maturity = c(t);
        assert!(spec.validate().is_ok());
        let r = evaluate_ang_piazzesi_macro_affine_yield(&spec);
        let price = (r.yield_rate + 1.).powf(-t);
        assert_eq!(r.inflation_beta.val, r.yield_rate.d1[1]);
        assert_eq!(r.inflation_beta.d1, r.yield_rate.d2[1]);
        assert!((r.duration.val + price.d1[0] / price.val).abs() < 1e-14);
        assert!((r.convexity.val - price.d2[0][0] / price.val).abs() < 2e-13);
    }
    spec.short_rate = c(-1.5);
    assert!(spec.validate().is_err());
    spec.short_rate = c(0.);
    spec.maturity = c(-1.);
    assert!(spec.validate().is_err());
}

#[test]
fn macro_affine_quote_retains_small_terms_after_cancellation() {
    let spec = AngPiazzesiMacroAffineYieldSpec {
        short_rate: 0.1,
        inflation: 1e-18,
        output_gap: -0.4,
        risk_aversion: 0.,
        maturity: 5.,
        liquidity_premium: 0.,
    };
    assert_eq!(
        evaluate_ang_piazzesi_macro_affine_yield(&spec).yield_rate,
        5e-19
    );
    let extreme = AngPiazzesiMacroAffineYieldSpec {
        short_rate: 1.6e308,
        inflation: 1.2e308,
        output_gap: -7.2e307,
        risk_aversion: -1.7e308,
        liquidity_premium: -9.6e307,
        ..spec
    };
    assert!(extreme.validate().is_ok());
    let y = evaluate_ang_piazzesi_macro_affine_yield(&extreme).yield_rate;
    assert!((y / 1e308 - 1.743).abs() < 1e-15);
}

#[test]
fn fmm_caplet_keeps_short_dates_small_notionals_and_negative_discount_rates() {
    let mut spec = LyashenkoMercurioFmmInArrearsCapletSpec {
        notional_n: 0.25,
        forward_rfr_rate_f0: 0.00045,
        caplet_strike_k: 0.00035,
        fixing_start_years_t0: 0.,
        accrual_fraction_tau: 1. / 52.,
        forward_vol_sigma_f: 0.,
        ois_discount_rate_r: -0.02,
    };
    let deterministic = evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(&spec);
    let intrinsic = 0.25 / 52. * (0.02_f64 / 52.).exp() * 0.0001;
    assert!((deterministic.forward_looking_ibor_caplet_npv - intrinsic).abs() < 1e-20);
    assert!((deterministic.backward_looking_in_arrears_caplet_npv - intrinsic).abs() < 1e-20);
    assert_eq!(deterministic.in_arrears_accrual_volatility_premium, 0.);

    spec.caplet_strike_k = spec.forward_rfr_rate_f0;
    spec.forward_vol_sigma_f = 0.24;
    let spot = evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(&spec);
    assert_eq!(spot.forward_looking_ibor_caplet_npv, 0.);
    assert_eq!(spot.forward_looking_integrated_variance, 0.);
    assert!((spot.effective_in_arrears_black_vol - 0.24 / 3_f64.sqrt()).abs() < 1e-15);
    assert!(spot.in_arrears_accrual_volatility_premium > 0.);
}

#[test]
fn rfr_caplet_zero_volatility_is_discounted_intrinsic() {
    let mut spec = LyashenkoMercurioRfrInArrearsCapletSpec {
        forward_rfr_rate_f0: 0.042,
        strike_rate_k: 0.042,
        fixing_start_years_t_prev: 0.5,
        accrual_fraction_tau: 0.25,
        rfr_forward_volatility_sigma: 0.,
        discount_factor_p_ti: 0.968,
    };
    let atm = evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(&spec);
    assert_eq!(atm.in_arrears_rfr_caplet_pv, 0.);
    spec.strike_rate_k = 0.04;
    let itm = evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(&spec);
    assert!((itm.in_arrears_rfr_caplet_pv - 100. * 0.968 * 0.25 * 0.002).abs() < 1e-15);
}

#[test]
fn discount_short_end_log_linear_anchor() {
    let c = DiscountCurve::new(
        Date::from_ymd(2024, 1, 1).unwrap(),
        vec![1.0, 2.0],
        vec![0.95, 0.90],
    );
    assert!((c.discount_factor(0.5) - 0.95f64.sqrt()).abs() < 1e-12);
}

#[test]
fn curve_nan_and_zero_length_forward_boundaries() {
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let c = DiscountCurve::new(date, vec![1.0], vec![0.95]);
    assert!(c.discount_factor(f64::NAN).is_nan());
    let flat = FlatForwardCurve::new(date, 0.03);
    assert!((flat.forward_rate(date, date, DayCounter::Act365Fixed) - 0.03).abs() < 1e-14);
}

#[test]
fn hagan_west_rejects_non_finite_or_unbounded_grids() {
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let base = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: date,
        pillar_times: vec![1.0, 2.0],
        par_swap_quotes: vec![0.03, 0.04],
        payment_frequency_per_year: 2,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: 1.0,
    };
    let mut nan = base.clone();
    nan.pillar_times[0] = f64::NAN;
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&nan).is_err());
    let mut non_monotone = base.clone();
    non_monotone.pillar_times = vec![2.0, 1.0];
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&non_monotone).is_err());
    let mut huge = base;
    huge.pillar_times = vec![1e12];
    huge.par_swap_quotes = vec![0.03];
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&huge).is_err());
}

#[test]
fn hagan_west_flat_end_intervals_keep_their_smooth_quote_risk() {
    use ql_ad::{Dual, Dual2};
    let r = 0.03;
    let curve = MonotoneConvexZeroCurve::new(
        Date::EPOCH,
        vec![1., 2.],
        vec![Dual2::from_value(r), Dual2::<1>::variable(r, 0)],
    );
    // The boundary relation makes the two integrated corrections −3(r2−r1)/16
    // at their midpoints even when both endpoint deviations are zero.
    for (time, d_log_discount, d_forward) in [(0.5, 3. / 16., -0.125), (1.5, -13. / 16., 2.125)] {
        let discount = curve.discount_factor(time);
        assert!((discount.d1[0] - d_log_discount * discount.val).abs() < 1e-14);
        assert!((discount.d2[0][0] - d_log_discount * d_log_discount * discount.val).abs() < 1e-14);
        assert!((curve.instantaneous_forward(time).d1[0] - d_forward).abs() < 1e-14);
    }

    let report =
        try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: Date::EPOCH,
            pillar_times: vec![1., 2.],
            par_swap_quotes: vec![Dual::from_value(r), Dual::<1>::variable(r, 0)],
            payment_frequency_per_year: 1,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: 0.5,
        })
        .unwrap();
    let discount = report.query_discount_factor;
    let dr2_dq2 = (2. + r) / (2. * (1. + r));
    assert!((discount.d[0] - discount.val * (3. / 16.) * dr2_dq2).abs() < 1e-12);
}

#[test]
fn hagan_west_checked_curve_rejects_underflow_and_infeasible_positivity() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let q = TapeScope::with_active(|t| t.input(0.05));
    let before = TapeScope::with_active(|t| t.len());
    let mut spec = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: Date::EPOCH,
        pillar_times: vec![1., 2.],
        par_swap_quotes: vec![q, q],
        payment_frequency_per_year: 1,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: 1e6,
    };
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&spec).is_err());
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    spec.query_time = 1.5;
    spec.par_swap_quotes[1] = c(0.01);
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&spec).is_err());
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    assert!(
        MonotoneConvexZeroCurve::try_with_options(
            Date::EPOCH,
            vec![1., 2.],
            vec![q, c(0.01)],
            true,
            false
        )
        .is_err()
    );
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    spec.enforce_positivity = false;
    let signed = try_bootstrap_hagan_west_monotone_convex_curve(&spec).unwrap();
    assert!(signed.discrete_forwards[1].val() < 0.);
}

#[test]
fn hagan_west_finds_interior_trough_in_a_one_day_interval() {
    use ql_ad::Dual;
    let end = 1. + 1. / 365.;
    let c = Dual::<1>::from_value;
    let mut spec = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: Date::EPOCH,
        pillar_times: vec![1., end, 30.],
        par_swap_quotes: vec![c(0.03), Dual::variable(0.0298, 0), c(0.035)],
        payment_frequency_per_year: 1,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: (1. + end) * 0.5,
    };
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&spec).is_err());
    spec.enforce_positivity = false;
    let report = try_bootstrap_hagan_west_monotone_convex_curve(&spec).unwrap();
    let fd = report.discrete_forwards[1].val;
    let g0 = report.nodal_forwards[1].val - fd;
    let g1 = report.nodal_forwards[2].val - fd;
    assert!(g0 > 0. && g1 > 0.);
    let t = 1. + (end - 1.) * g1 / (g0 + g1);
    let at_trough = report.curve.instantaneous_forward(t);
    let min = report.min_instantaneous_forward;
    assert!(min.val < report.query_instantaneous_forward.val);
    assert!((min.val - at_trough.val).abs() < 1e-14);
    // At a smooth minimum the motion of the extremum has zero first-order effect.
    assert!((min.d[0] - at_trough.d[0]).abs() < 1e-9);
}

#[test]
fn hagan_west_preserves_a_short_pillar_quote_when_discount_rounds_to_one() {
    use ql_ad::Dual2;
    let t = 1e-15;
    let q = 0.03;
    let spec = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: Date::EPOCH,
        pillar_times: vec![t],
        par_swap_quotes: vec![Dual2::<1>::variable(q, 0)],
        payment_frequency_per_year: 1,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: t,
    };
    let rate = try_bootstrap_hagan_west_monotone_convex_curve(&spec)
        .unwrap()
        .calibrated_zero_rates[0];
    let growth = 1. + q * t;
    assert!((rate.val - (q * t).ln_1p() / t).abs() < 1e-15);
    assert!((rate.d1[0] - 1. / growth).abs() < 1e-14);
    assert!((rate.d2[0][0] / t + 1. / growth.powi(2)).abs() < 1e-14);
}

#[test]
fn nested_hagan_west_quote_risk_matches_annual_swap_identities() {
    use ql_ad::{Dual2, Jet1};

    type J = Jet1<Dual2<2>>;
    let fit = |times: Vec<f64>, quotes: Vec<J>| {
        try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: Date::EPOCH,
            query_time: *times.last().unwrap(),
            pillar_times: times,
            par_swap_quotes: quotes,
            payment_frequency_per_year: 1,
            enforce_positivity: true,
            ameliorate_slopes: false,
        })
        .unwrap()
    };
    // At par, q(D(1) + D(2)) = 1 - D(2) with D(2) = D(1)^2.
    let q = J::variable(Dual2::variable(0.03, 0));
    let report = fit(vec![2.], vec![q]);
    let r = report.calibrated_zero_rates[0];
    let growth = 1. + q.val();
    assert!((r.val() - growth.ln()).abs() < 1e-14);
    assert!((r.dv.val - growth.recip()).abs() < 1e-14);
    assert!((r.dv.d1[0] + growth.powi(-2)).abs() < 1e-14);
    assert!((r.dv.d2[0][0] - 2. * growth.powi(-3)).abs() < 1e-13);
    assert!((report.query_discount_factor.dv.d2[0][0] + 24. * growth.powi(-5)).abs() < 1e-12);

    // Three distinct maturities give D(i) = (1 - q_i sum_{j<i} D(j)) / (1 + q_i).
    let quotes = vec![
        J::variable(Dual2::from_value(0.02)),
        J::constant(Dual2::variable(0.03, 0)),
        J::constant(Dual2::variable(0.04, 1)),
    ];
    let d3 = fit(vec![1., 2., 3.], quotes).query_discount_factor;
    assert!((d3.dv.d2[0][1] + (1.02_f64 * 1.03 * 1.04).powi(-2)).abs() < 1e-13);
}

#[test]
fn hagan_west_reprices_short_final_coupons_with_quote_risk() {
    use ql_ad::Dual2;
    for (maturity, regular_payments) in [(0.25, 0), (1.25, 2)] {
        let quote = Dual2::<1>::variable(0.04, 0);
        let spec = HaganWestMonotoneConvexBootstrapSpec {
            reference_date: Date::EPOCH,
            pillar_times: vec![maturity],
            par_swap_quotes: vec![quote],
            payment_frequency_per_year: 2,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: maturity,
        };
        let report = try_bootstrap_hagan_west_monotone_convex_curve(&spec).unwrap();
        let discount = report.query_discount_factor;
        let mut annuity = discount * 0.25;
        for i in 1..=regular_payments {
            annuity += report.curve.discount_factor(i as f64 * 0.5) * 0.5;
        }
        let par = discount + quote * annuity;
        assert!((par.val - 1.).abs() < 1e-14, "{par:?}");
        assert!(par.d1[0].abs() < 1e-14 && par.d2[0][0].abs() < 1e-13);
        if regular_payments == 0 {
            assert!((discount.val - 1. / 1.01).abs() < 1e-14);
            assert!((discount.d1[0] + 0.25 / 1.01_f64.powi(2)).abs() < 1e-14);
            assert!((discount.d2[0][0] - 0.125 / 1.01_f64.powi(3)).abs() < 1e-14);
        }
    }
}

#[test]
fn basis_swap_uses_contract_dates_accruals_and_each_curves_clock() {
    use ql_ad::Dual2;
    let start = Date::from_ymd(2024, 1, 15).unwrap();
    let c = Dual2::<1>::from_value;
    let first = DiscountCurve::new(start, vec![0.25, 0.5], vec![c(0.99), c(0.96)]);
    let second = DiscountCurve::new(
        start.add_months(-3, false),
        vec![0.25, 0.5, 0.75],
        vec![c(0.98), c(0.94), c(0.90)],
    );
    let discount = DiscountCurve::new(
        start.add_months(-6, false),
        vec![0.5, 0.75, 1.],
        vec![c(0.98), Dual2::variable(0.96, 0), c(0.92)],
    );
    for months in [1, 4, 6] {
        let swap = BasisSwapInstrument {
            start,
            end: start.add_months(months, false),
            spread: 0.0025,
            day_counter: DayCounter::Thirty360Euro,
        };
        let got = swap.residual_two_curves(&first, &second, &discount);
        let reference = TenorBasisMultiHelper::new(
            0,
            0,
            1,
            2,
            swap.start,
            swap.end,
            Frequency::Quarterly,
            Frequency::Quarterly,
            swap.spread,
            swap.day_counter.clone(),
        );
        let expected = reference.par_spread(&first, &second, &discount) - swap.spread;
        assert!(
            (got.val - expected.val).abs() < 1e-14,
            "{months}: {got:?} vs {expected:?}"
        );
        assert!((got.d1[0] - expected.d1[0]).abs() < 1e-14);
        assert!((got.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
    }
}

#[test]
fn once_pays_only_at_maturity_in_pricing_and_bootstrap() {
    let start = Date::from_ymd(2023, 1, 2).unwrap();
    let swap = OisSwapInstrument {
        start,
        end: start.add_months(36, false),
        fixed_rate: 0.04,
        frequency: Frequency::Once,
        day_counter: DayCounter::Thirty360Euro,
    };
    let d = 1. / 1.12;
    let proj = DiscountCurve::new(start, vec![1., 3.], vec![0.96, d]);
    let disc = DiscountCurve::new(start, vec![1., 3.], vec![0.95, 0.89]);
    assert!(swap.residual(&proj).abs() < 1e-14);
    let irs = IrsSwapInstrument {
        start,
        end: swap.end,
        fixed_rate: swap.fixed_rate,
        frequency: swap.frequency,
        day_counter: swap.day_counter.clone(),
    };
    assert!(irs.residual_with_discount(&proj, &disc).abs() < 1e-14);
    let fit = CalibratedCurveSystem::from_single_curve_helpers(start, &[&swap]).unwrap();
    assert!((fit.parameters[0] - d).abs() < 1e-14);
    assert!((fit.jvp(&[1.])[0] + 3. * d * d).abs() < 1e-13);
}

#[test]
fn forward_rate_survives_extreme_common_carry_without_weakening_projection_checks() {
    use ql_ad::Dual2;
    let origin = Date::EPOCH;
    let start = origin.add_days(3650);
    let end = start.add_days(1);
    let tau = 1. / 365_f64;
    let dc = DayCounter::Act365Fixed;
    for rate in [-100., 100.] {
        let c = ZeroCurve::new(origin, vec![1.], vec![Dual2::<1>::variable(rate, 0)]);
        let f = c.forward_rate(start, end, dc.clone());
        let expected = (rate * tau).exp();
        assert!((f.val - (rate * tau).exp_m1() / tau).abs() < 2e-10, "{f:?}");
        assert!((f.d1[0] - expected).abs() < 1e-12 && (f.d2[0][0] - tau * expected).abs() < 1e-14);
        assert!(matches!(
            forecast_log_growth(start, end, &c, &dc),
            Err(RateIndexError::InvalidProjection)
        ));
    }
}

#[test]
fn distant_flat_daily_forward_keeps_exact_accrual_risk() {
    use ql_ad::Dual2;
    let origin = Date::EPOCH;
    let start = origin.add_days(40 * 365);
    let end = start.add_days(1);
    let daily = DayCounter::Act365Fixed;
    for r in [-1e-20, 1e-20, 0., 0.035] {
        let c = FlatForwardCurve::new(origin, Dual2::<1>::variable(r, 0));
        let f = c.forward_rate(start, end, daily.clone());
        let expected = (r / 365.).exp();
        assert!((f.d1[0] - expected).abs() < 2e-15);
        assert!((f.d2[0][0] - expected / 365.).abs() < 2e-17);
        // Inclusive clocks count the extra day in the accrual denominator.
        let f = c.forward_rate(
            origin.add_days(1),
            origin.add_days(2),
            DayCounter::Act360IncludeLast,
        );
        assert!((f.d1[0] - (r / 360.).exp() * 0.5).abs() < 2e-15);
    }
}

#[test]
fn short_tenors_recover_flat_carry_away_from_the_reference_date() {
    use ql_ad::{Dual2, TapeScope};
    for r in [-0.03, 0.03] {
        let flat = FlatForwardCurve::new(Date::EPOCH, r);
        let zero = ZeroCurve::new(Date::EPOCH, vec![1.], vec![r]);
        for curve in [&flat as &dyn YieldTermStructure, &zero] {
            for (s, t) in [(1., 1. + 1e-12), (1. + 1e-12, 1.), (10., 10_f64.next_up())] {
                let (d0, d1) = (curve.discount_factor(s), curve.discount_factor(t));
                let x = r * (t - s);
                assert_eq!(log_discount_ratio(curve, s, d0, t, d1), x);
                assert_eq!(discount_growth(curve, s, d0, t, d1), x.exp_m1());
            }
        }
    }

    // Discount nodes are authoritative even if the implied zeros are close.
    let (a, b) = (1., 1. + 1e-12);
    let x = Dual2::<2>::variable(0.9, 0);
    let y = Dual2::<2>::variable(0.9_f64.next_down(), 1);
    let curve = DiscountCurve::new(Date::EPOCH, vec![a, b], vec![x, y]);
    let g = log_discount_ratio(&curve, a, x, b, y);
    assert_eq!(g.val, ((x.val - y.val) / y.val).ln_1p());
    assert!((g.d1[0] * x.val - 1.).abs() < 5e-16);
    assert!((g.d1[1] * y.val + 1.).abs() < 5e-16);

    // Close dates can erase a rate derivative even if both discounts are
    // normal and far from par. Include a shared and an independent quote.
    let (a, b) = (10., 10_f64.next_up());
    let growth = |r: Dual2<2>, shock: Dual2<2>| {
        let c = FlatForwardCurve::new(Date::EPOCH, r);
        log_discount_ratio(&c, a, c.discount_factor(a) * shock, b, c.discount_factor(b))
    };
    let g = growth(Dual2::variable(0.03, 0), Dual2::variable(1., 1));
    assert_eq!(g.d1, [b - a, 1.]);
    assert_eq!(g.d2, [[0., 0.], [0., -1.]]);
    let guard = TapeScope::guard_with_hessian();
    let (r, shock) = TapeScope::with_active(|t| (t.input(0.03), t.input(1.)));
    let c = FlatForwardCurve::new(Date::EPOCH, r);
    let g = log_discount_ratio(&c, a, c.discount_factor(a) * shock, b, c.discount_factor(b));
    let (_, d1, d2) = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&g, &[r, shock]);
    assert_eq!(d1, [b - a, 1.]);
    assert_eq!(d2, [vec![0., 0.], vec![0., -1.]]);
}

#[test]
fn log_ratio_recovers_small_levels_without_replacing_discount_risk() {
    use ql_ad::{Dual2, TapeScope};
    let c = FlatForwardCurve::new(Date::EPOCH, Dual2::<3>::variable(-1e-20, 2));
    let a = Dual2::variable(1., 0);
    let b = Dual2::variable(1., 1);
    let g = log_discount_ratio(&c, 1., a, 2., b);
    assert_eq!(g.val, -1e-20);
    assert_eq!(g.d1, [1., -1., 0.]);
    assert_eq!(g.d2, [[-1., 0., 0.], [0., 1., 0.], [0.; 3]]);

    let _guard = TapeScope::guard_with_hessian();
    let (a, b, r) = TapeScope::with_active(|t| (t.input(1.), t.input(1.), t.input(1e-20)));
    let c = ZeroCurve::new(Date::EPOCH, vec![0.5, 2.5], vec![r, r]);
    let g = log_discount_ratio(&c, 1., a, 2., b);
    let grad = TapeScope::gradient_from(g);
    assert_eq!(g.val, 1e-20);
    assert_eq!(
        [grad.gradient(a), grad.gradient(b), grad.gradient(r)],
        [1., -1., 0.]
    );
}

#[test]
fn forward_and_helpers_keep_rates_below_a_discount_ulp() {
    use ql_ad::Dual2;
    let origin = Date::EPOCH;
    let dc = DayCounter::Act365Fixed;
    for start in [origin, origin.add_days(365)] {
        let end = start.add_days(365);
        let deposit = DepositInstrument::new(start, end, 0., dc.clone());
        let fra = FraInstrument {
            fixing_start: start,
            fixing_end: end,
            quote: 0.,
            day_counter: dc.clone(),
        };
        let ois = OisSwapInstrument {
            start,
            end,
            fixed_rate: 0.,
            frequency: Frequency::Annual,
            day_counter: dc.clone(),
        };
        let irs = IrsSwapInstrument {
            start,
            end,
            fixed_rate: 0.,
            frequency: Frequency::Annual,
            day_counter: dc.clone(),
        };
        for rate in [-1e-20, 1e-20, -1.2e-16, 1.2e-16] {
            let curve = FlatForwardCurve::new(origin, Dual2::<1>::variable(rate, 0));
            let growth = forecast_log_growth(start, end, &curve, &dc).unwrap();
            assert!(
                (growth.val / rate - 1.).abs() < 1e-14,
                "{growth:?} vs {rate}"
            );
            assert!((growth.d1[0] - 1.).abs() < 1e-14 && growth.d2[0][0].abs() < 1e-14);
            for forward in [
                curve.forward_rate(start, end, dc.clone()),
                deposit.par_rate(&curve),
                fra.par_rate(&curve),
                ois.par_rate(&curve),
                irs.par_rate_with_discount(&curve, &curve),
            ] {
                assert!(
                    (forward.val / rate.exp_m1() - 1.).abs() < 1e-14,
                    "{forward:?} vs {rate}"
                );
                assert!((forward.d1[0] - rate.exp()).abs() < 1e-14);
                assert!((forward.d2[0][0] - rate.exp()).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn curve_origin_is_time_zero_even_when_accrual_counts_the_last_day() {
    let start = Date::EPOCH;
    let end = start.add_days(29);
    let dc = DayCounter::Act360IncludeLast;
    let tau = 30. / 360.;
    assert_eq!(curve_time(&dc, start, start), 0.);
    assert_eq!(curve_time(&dc, start, end), tau);
    assert_eq!(dc.year_fraction(start, start, None, None), 1. / 360.);
    let curve = DiscountCurve::new(start, vec![tau], vec![0.99]);
    let discount = CashflowDiscount::new(&curve, &dc, start).unwrap();
    assert!((discount.at(end).unwrap() - 0.99).abs() < 1e-15);
    assert!((forecast_log_growth(start, end, &curve, &dc).unwrap() + 0.99_f64.ln()).abs() < 1e-15);
    let forward = (1. / 0.99 - 1.) / tau;
    assert!((curve.forward_rate(start, end, dc.clone()) - forward).abs() < 1e-14);
    let deposit = DepositInstrument::new(start, end, forward, dc.clone());
    assert!(deposit.residual(&curve).abs() < 1e-14);
    let swap = IrsSwapInstrument {
        start,
        end,
        fixed_rate: forward,
        frequency: Frequency::Quarterly,
        day_counter: dc.clone(),
    };
    let multi = DiscountedIrsMultiHelper::new(0, 0, swap).with_curve_day_counter(dc.clone());
    assert!((multi.par_rate(&curve, &curve) - forward).abs() < 1e-14);
    let implied = ImpliedYieldCurve::try_new(&curve, start, dc).unwrap();
    assert_eq!(implied.shift_time(), 0.);
    assert_eq!(implied.reference_discount_factor(), 1.);
}

#[test]
fn coupon_entitlement_ends_on_the_ex_date_independently_of_principal() {
    let settlement = Date::from_ymd(2026, 1, 30).unwrap();
    let mut dates = SwapValuationDates::at(settlement);
    for include in [false, true] {
        dates.include_settlement_payments = include;
        for days in [-1, 0, 1] {
            let pay = settlement.add_days(days);
            let due = days > 0 || (days == 0 && include);
            assert_eq!(dates.entitled(pay), due);
            assert_eq!(dates.entitled_coupon(pay, None), due);
            for gap in [0, -1, -2] {
                let ex = pay.add_days(gap);
                assert_eq!(dates.entitled_coupon(pay, Some(ex)), due && ex > settlement);
            }
        }
    }
}

#[test]
fn same_clock_time_cash_has_no_numeraire_risk_but_retains_its_payment_date() {
    use ql_ad::{Dual2, TapeScope};
    let date = |year, day| Date::from_ymd(year, 1, day).unwrap();
    let origin = date(2024, 30);
    let npv = date(2025, 30);
    let pay = date(2025, 31);
    let dc = DayCounter::Thirty360Euro;
    let dates = SwapValuationDates::at(npv);
    assert!(!dates.entitled(npv) && dates.entitled(pay));
    let curve = DiscountCurve::new(origin, vec![1.], vec![Dual2::<1>::variable(0.95, 0)]);
    let cash = CashflowDiscount::new(&curve, &dc, npv).unwrap();
    let a = cash
        .fixed_annuity(&[(npv, 0.5), (pay, 0.5)], 1e18, dates)
        .unwrap();
    assert_eq!((a.val, a.d1, a.d2), (5e17, [0.], [[0.]]));
    let _guard = TapeScope::guard_with_hessian();
    let q = TapeScope::with_active(|t| t.input(1e-40));
    let curve = DiscountCurve::new(origin, vec![1.], vec![q]);
    let cash = CashflowDiscount::new(&curve, &dc, npv).unwrap();
    for when in [npv, pay] {
        let v = cash.at(when).unwrap();
        assert_eq!(v.val, 1.);
        assert_eq!(TapeScope::gradient_from(v).gradient(q), 0.);
    }
    let incl = DayCounter::Act360IncludeLast;
    let cash = CashflowDiscount::new(&curve, &incl, origin).unwrap();
    assert!(matches!(
        cash.at(origin.add_days(-1)),
        Err(DatedCashflowError::Terms)
    ));
}

#[test]
fn fixed_annuity_scales_discount_accrual_and_notional_together() {
    let origin = Date::EPOCH;
    let pay = origin.add_days(365);
    for (df, tau, notional, expected) in [(1e308, 2., 0.01, 2e306), (1e-310, 1e-20, 1e308, 1e-22)] {
        let curve = DiscountCurve::new(origin, vec![1.], vec![df]);
        let cash = CashflowDiscount::new(&curve, &DayCounter::Act365Fixed, origin).unwrap();
        let a = cash
            .fixed_annuity(&[(pay, tau)], notional, SwapValuationDates::at(origin))
            .unwrap();
        assert!((a / expected - 1.).abs() < 1e-13);
    }
}

#[test]
fn one_coupon_basis_preserves_tiny_gross_and_net_accruals() {
    let start = Date::EPOCH;
    let swap = BasisSwapInstrument {
        start,
        end: start.add_days(73),
        spread: 0.,
        day_counter: DayCounter::Act365Fixed,
    };
    let disc = FlatForwardCurve::new(start, 0.);
    for (a, b) in [(-1e-20, 1e-20), (-250., -230.)] {
        let c1 = FlatForwardCurve::new(start, a);
        let c2 = FlatForwardCurve::new(start, b);
        let expected = ((a - b) / 5.).exp_m1() * (b / 5.).exp() * 5.;
        let v = swap.residual_two_curves(&c1, &c2, &disc);
        assert!((v / expected - 1.).abs() < 1e-13, "{v} vs {expected}");
    }
}

#[test]
fn one_coupon_basis_is_independent_of_the_common_payment_discount() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let origin = Date::EPOCH;
    let leg1 = FlatForwardCurve::new(origin, D::from_value(0.04));
    let leg2 = FlatForwardCurve::new(origin, D::from_value(0.03));
    let start = origin.add_days(30 * 365);
    let swap = BasisSwapInstrument {
        start,
        end: start.add_days(40),
        spread: 0.,
        day_counter: DayCounter::Act365Fixed,
    };
    let tau = 40. / 365_f64;
    let expected = ((0.04 * tau).exp_m1() - (0.03 * tau).exp_m1()) / tau;
    for r in [-1.2, 0., 1.2] {
        let disc = FlatForwardCurve::new(origin, D::variable(r, 0));
        let v = swap.residual_two_curves(&leg1, &leg2, &disc);
        assert!(
            (v.val - expected).abs() < 2e-14 && v.d1[0].abs() < 1e-14 && v.d2[0][0].abs() < 1e-12,
            "{v:?}"
        );
    }
}

#[test]
fn discounted_irs_uses_each_curves_own_reference_date() {
    use ql_ad::Dual2;
    let start = Date::from_ymd(2023, 1, 1).unwrap();
    let swap = IrsSwapInstrument {
        start,
        end: start.add_months(12, false),
        fixed_rate: 0.0,
        frequency: Frequency::Semiannual,
        day_counter: DayCounter::Thirty360Euro,
    };
    let p = Dual2::<1>::from_value;
    let d = Dual2::variable(0.92, 0);
    let projection = DiscountCurve::new(start, vec![0.5, 1.0], vec![p(0.99), p(0.91)]);
    let discount = DiscountCurve::new(
        start.add_months(-3, false),
        vec![0.25, 0.75, 1.25],
        vec![p(0.99), d, p(0.78)],
    );
    // Both payments fall exactly on discount pillars, three months past projection time.
    let expected = (d * (1.0 / 0.99 - 1.0) + 0.78 * (0.99 / 0.91 - 1.0)) / ((d + 0.78) * 0.5);
    let actual = swap.par_rate_with_discount(&projection, &discount);
    let explicit = DiscountedIrsMultiHelper::new(0, 1, swap)
        .with_curve_day_counter(DayCounter::Thirty360Euro)
        .par_rate(&projection, &discount);
    assert_eq!(actual.into_parts(), explicit.into_parts());
    assert!((actual.val - expected.val).abs() < 1e-14);
    assert!((actual.d1[0] - expected.d1[0]).abs() < 1e-14);
    assert!((actual.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
}

#[test]
fn meeting_jump_bootstrap_needs_a_bounded_payment_grid_and_post_meeting_exposure() {
    let fit = |meeting, maturity| {
        CalibratedMeetingJumpOisCurve::bootstrap_from_ois_swaps(
            Date::EPOCH,
            0.015,
            &[meeting],
            &[maturity],
            &[0.04],
        )
    };
    for (meeting, maturity) in [(0.5, 0.5), (0.25, 10_001.0)] {
        assert!(matches!(
            fit(meeting, maturity),
            Err(BootstrapError::InvalidInput)
        ));
    }
    let calibrated = fit(0.25, 0.5).unwrap();
    let expected_jump = (0.02_f64.ln_1p() - 0.015 * 0.5) / 0.25;
    assert!((calibrated.curve.meeting_jumps[0] - expected_jump).abs() < 1e-13);
    assert!((calibrated.sensitivity.vjp(&[1.0])[0] - 2.0 / 1.02).abs() < 1e-12);
}

#[test]
fn multicurve_bootstrap_and_ift_par_dv01_gamma_parity() {
    let ref_date = Date::from_ymd(2024, 1, 1).unwrap();
    let ois_quotes = [0.04, 0.042, 0.045];
    let fwd_quotes = [0.045, 0.047, 0.050];

    let build_system = |oq: &[f64; 3], fq: &[f64; 3]| {
        let d1 = DepositInstrument::new(
            ref_date,
            ref_date.add_days(365),
            oq[0],
            DayCounter::Act365Fixed,
        );
        let o2 = OisSwapInstrument {
            start: ref_date,
            end: ref_date.add_days(365 * 2),
            fixed_rate: oq[1],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        };
        let o3 = OisSwapInstrument {
            start: ref_date,
            end: ref_date.add_days(365 * 3),
            fixed_rate: oq[2],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        };
        let ois_helpers: [&dyn SingleCurveHelper; 3] = [&d1, &o2, &o3];

        let irs = vec![
            IrsSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(365),
                fixed_rate: fq[0],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            },
            IrsSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(365 * 2),
                fixed_rate: fq[1],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            },
            IrsSwapInstrument {
                start: ref_date,
                end: ref_date.add_days(365 * 3),
                fixed_rate: fq[2],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            },
        ];
        let sys =
            CalibratedCurveSystem::from_multicurve_helpers(ref_date, &ois_helpers, &irs).unwrap();
        for h in ois_helpers {
            assert!(h.residual_curve(&sys.curves[0]).abs() < 1e-12);
        }
        for h in &irs {
            assert!(
                h.residual_with_discount(&sys.curves[1], &sys.curves[0])
                    .abs()
                    < 1e-12
            );
        }
        sys
    };

    let sys = build_system(&ois_quotes, &fwd_quotes);
    let times = vec![1.0, 2.0, 3.0];

    let price_swap = |params: &[ql_ad::TapeVar<f64>]| {
        let ois_c = DiscountCurve::new(ref_date, times.clone(), params[0..3].to_vec());
        let fwd_c = DiscountCurve::new(ref_date, times.clone(), params[3..6].to_vec());
        let mut npv = ql_ad::TapeVar::from_f64(0.0);
        for i in 1..=3 {
            let t = i as f64;
            let t_prev = (i - 1) as f64;
            let df = ois_c.discount_factor(t);
            let fwd = fwd_c.discount_factor(t_prev) / fwd_c.discount_factor(t) - 1.0;
            npv += (fwd - 0.048) * df * 1_000_000.0;
        }
        npv
    };

    let (_base_npv, dv01, gamma) = sys.value_par_dv01_and_gamma(price_swap);
    assert_eq!(dv01.len(), 6);
    assert_eq!(gamma.nrows(), 6);
    assert!(gamma.norm() > 1.0);

    let bump = 1e-5;
    for idx in 0..6 {
        let mut oq_p = ois_quotes;
        let mut fq_p = fwd_quotes;
        let mut oq_m = ois_quotes;
        let mut fq_m = fwd_quotes;
        if idx < 3 {
            oq_p[idx] += bump;
            oq_m[idx] -= bump;
        } else {
            fq_p[idx - 3] += bump;
            fq_m[idx - 3] -= bump;
        }
        let sys_p = build_system(&oq_p, &fq_p);
        let sys_m = build_system(&oq_m, &fq_m);
        let (vp, _) = sys_p.value_and_par_dv01(price_swap);
        let (vm, _) = sys_m.value_and_par_dv01(price_swap);
        let fd_dv01 = (vp - vm) / (2.0 * bump);
        assert!(
            (dv01[idx] - fd_dv01).abs() < 1e-2,
            "idx {idx}: ift={} fd={}",
            dv01[idx],
            fd_dv01
        );
    }
}

#[test]
fn market_context_ad_preserves_custom_and_named_curves() {
    use std::sync::Arc;
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let curve = DiscountCurve::new(date, vec![1.0, 2.0], vec![0.97, 0.93]);
    let context = MarketContext::new()
        .with_reference_date(date)
        .with_discount_curve(DiscountCurveId::Custom(7), curve.clone())
        .with_forward_curve(ForwardIndexId::Custom(11), curve)
        .with_discount("DeskCurve", Arc::new(FlatForwardCurve::new(date, 0.03)));
    let _guard = ql_ad::TapeScope::guard();
    let ad = context.to_ad();
    assert!(ad.discount("custom(7)").is_some());
    assert!(ad.forward("CUSTOM(11)").is_some());
    assert!(ad.discount("deskcurve").is_some());
    let typed = ad
        .discount_curve(DiscountCurveId::Custom(7))
        .expect("typed custom curve");
    let node = typed.discounts[0];
    let output = ad
        .discount("Custom(7)")
        .expect("named typed curve")
        .discount_factor(1.0);
    assert!(output.val() > 0.0);
    let gradient = ql_ad::TapeScope::gradient_from(output).gradient(node);
    assert!(gradient.abs() > 1e-12, "typed curve gradient was detached");
}

#[test]
fn single_curve_swap_residual_schedule_and_ad_equivalence() {
    use ql_ad::Dual2;
    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    for frequency in [Frequency::Annual, Frequency::Semiannual] {
        for dc in [DayCounter::Act365Fixed, DayCounter::Act360] {
            for (start_days, end_days) in [(0, 730), (91, 800), (0, 0), (10, 0)] {
                let start = reference.add_days(start_days);
                let end = reference.add_days(end_days);
                let ois = OisSwapInstrument {
                    start,
                    end,
                    fixed_rate: 0.02,
                    frequency,
                    day_counter: dc.clone(),
                };
                let irs = IrsSwapInstrument {
                    start,
                    end,
                    fixed_rate: 0.02,
                    frequency,
                    day_counter: dc.clone(),
                };
                for rate in [-0.02, 0.0, 0.03, f64::NAN] {
                    let curve = FlatForwardCurve::new(reference, rate);
                    let a = ois.residual(&curve);
                    let b = irs.residual(&curve);
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                    if start < end && rate.is_finite() {
                        let curve_ad =
                            FlatForwardCurve::new(reference, Dual2::<1>::variable(rate, 0));
                        let ad = ois.residual(&curve_ad);
                        assert_eq!(ad.into_parts(), irs.residual(&curve_ad).into_parts());
                        let h = 1e-5;
                        let up = ois.residual(&FlatForwardCurve::new(reference, rate + h));
                        let dn = ois.residual(&FlatForwardCurve::new(reference, rate - h));
                        assert!((ad.d1[0] - (up - dn) / (2.0 * h)).abs() < 1e-8);
                        assert!((ad.d2[0][0] - (up + dn - 2.0 * a) / (h * h)).abs() < 1e-5);
                    } else if start == end || rate.is_nan() || rate == 0.0 {
                        assert!(a.is_nan());
                    } else {
                        assert!(a.is_infinite());
                        assert_eq!(a.is_sign_negative(), rate > 0.0);
                    }
                }
            }
        }
    }
}

#[test]
fn discount_curve_exposes_integration_knots() {
    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    let curve = DiscountCurve::new(reference, vec![1.0, 3.0], vec![0.98, 0.91]);
    assert_eq!(curve.integration_knots(), &[1.0, 3.0]);
    let slice = DiscountCurveSlice::new(reference, &curve.times, &curve.discounts);
    assert_eq!(slice.integration_knots(), &[1.0, 3.0]);
}

mod analytic_gamma {
    use super::*;
    use nalgebra::DMatrix;
    use ql_ad::{Dual2, TapeScope, TapeVar};
    use std::cell::Cell;

    fn price<T: Real>(p: &[T]) -> T {
        (p[0] * p[1]).exp() * 0.25 + p[0] / p[2] + p[1].pow(p[2]) + (p[0] - p[2]).norm_cdf()
    }

    fn assert_jet<const N: usize>(actual: (f64, Vec<f64>, DMatrix<f64>), expected: Dual2<N>) {
        let (value, gradient, gamma) = actual;
        assert!((value - expected.val).abs() < 1e-13);
        assert_eq!(gradient.len(), N);
        assert_eq!(gamma.shape(), (N, N));
        for (i, &g) in gradient.iter().enumerate() {
            assert!((g - expected.d1[i]).abs() < 1e-13, "gradient[{i}]");
            for (j, &h) in expected.d2[i].iter().enumerate() {
                assert!(
                    (gamma[(i, j)] - h).abs() < 1e-13,
                    "gamma[{i}][{j}]: {} != {h}",
                    gamma[(i, j)]
                );
            }
        }
    }

    #[test]
    fn quote_gamma_uses_one_unbumped_pricer_call_and_restores_outer_tape() {
        let parameters = [0.8, 0.6, 1.1];
        let jacobian = DMatrix::from_row_slice(3, 2, &[0.7, -0.2, 0.1, 0.6, -0.3, 0.4]);
        let j_theta =
            DMatrix::from_row_slice(3, 3, &[2.0, 0.3, 0.1, 0.1, 1.5, -0.2, 0.0, 0.4, 1.2]);
        let j_q = -&j_theta * &jacobian;
        let system = CalibratedCurveSystem::new(
            parameters.to_vec(),
            vec![0.01, 0.02],
            j_theta,
            j_q,
            Vec::new(),
        );
        let seeded: Vec<Dual2<2>> = parameters
            .iter()
            .enumerate()
            .map(|(i, &val)| Dual2 {
                val,
                d1: [jacobian[(i, 0)], jacobian[(i, 1)]],
                d2: [[0.0; 2]; 2],
            })
            .collect();

        let _outer = TapeScope::guard();
        let outer_var = TapeScope::with_active(|t| t.input(2.0));
        let calls = Cell::new(0);
        let actual = system.value_par_dv01_and_gamma(|p| {
            calls.set(calls.get() + 1);
            assert_eq!(calls.get(), 1, "pricer was replayed");
            assert!(TapeScope::with_active(|t| t.hessian_enabled()));
            for (p, value) in p.iter().zip(parameters) {
                assert_eq!(p.val, value, "pillar was bumped");
            }
            price(p)
        });
        assert_eq!(calls.get(), 1);
        assert_jet(actual, price(&seeded));

        assert_jet(
            system.value_par_dv01_and_gamma(|_| TapeVar::from_f64(7.0)),
            Dual2::<2>::from_value(7.0),
        );
        assert!(
            std::panic::catch_unwind(|| {
                system.value_par_dv01_and_gamma(|_| panic!("pricer failed"))
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.tape_id), outer_var.tape_id);
        assert_eq!(
            TapeScope::gradient_from(outer_var * outer_var).gradient(outer_var),
            4.0
        );
    }

    #[test]
    fn calibrated_quote_gamma_matches_closed_form_dual2_bootstrap() {
        let reference = Date::from_ymd(2025, 1, 1).unwrap();
        for quotes in [[0.02, 0.03, 0.04], [0.0; 3]] {
            let deposit = DepositInstrument::new(
                reference,
                reference.add_days(365),
                quotes[0],
                DayCounter::Act365Fixed,
            );
            let swaps = [2, 3].map(|years| OisSwapInstrument {
                start: reference,
                end: reference.add_days(365 * years),
                fixed_rate: quotes[years as usize - 1],
                frequency: Frequency::Annual,
                day_counter: DayCounter::Act365Fixed,
            });
            let helpers: [&dyn SingleCurveHelper; 3] = [&deposit, &swaps[0], &swaps[1]];
            let system =
                CalibratedCurveSystem::from_single_curve_helpers(reference, &helpers).unwrap();
            let q: [Dual2<3>; 3] = std::array::from_fn(|i| Dual2::variable(quotes[i], i));
            let d0 = 1.0 / (q[0] + 1.0);
            let d1 = (1.0 - q[1] * d0) / (q[1] + 1.0);
            let d2 = (1.0 - q[2] * (d0 + d1)) / (q[2] + 1.0);
            let discounts = [d0, d1, d2];
            for nonlinear in [false, true] {
                let calls = Cell::new(0);
                let actual = system.value_par_dv01_and_gamma(|p| {
                    calls.set(calls.get() + 1);
                    assert_eq!(calls.get(), 1, "pricer was replayed");
                    if nonlinear { price(p) } else { p[2] }
                });
                let expected = if nonlinear { price(&discounts) } else { d2 };
                assert_jet(actual, expected);
            }
        }
    }
}

#[test]
fn log_linear_pillars_return_the_stored_discount_and_its_full_jet() {
    use ql_ad::{Dual2, TapeScope};
    let date = Date::EPOCH;
    let times = [1., 2., 3.];
    let levels = [1e-200, 1e200, 1e-180];
    let discounts: Vec<_> = levels
        .into_iter()
        .enumerate()
        .map(|(i, d)| Dual2::<3>::variable(d, i))
        .collect();
    let owned = DiscountCurve::new(date, times.to_vec(), discounts.clone());
    let slice = DiscountCurveSlice::new(date, &times, &discounts);
    for (t, q) in times.into_iter().zip(discounts.iter()) {
        for v in [owned.discount_factor(t), slice.discount_factor(t)] {
            assert_eq!((v.val, v.d1, v.d2), (q.val, q.d1, q.d2));
        }
    }
    let _guard = TapeScope::guard_with_hessian();
    let live = TapeScope::with_active(|t| levels.map(|d| t.input(d)));
    let curve = DiscountCurveSlice::new(date, &times, &live);
    let mark = TapeScope::with_active(|t| t.len());
    for (t, q) in times.into_iter().zip(live) {
        assert_eq!(curve.discount_factor(t).idx, q.idx);
    }
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
}

#[test]
fn zero_curves_preserve_exact_terminal_and_interior_quotes() {
    use ql_ad::Dual2;
    let times = vec![1., 2., 3., 4.];
    let nodes: Vec<_> = [0.03, 1e-18, -0.01, -1e-19]
        .into_iter()
        .enumerate()
        .map(|(i, v)| Dual2::<4>::variable(v, i))
        .collect();
    let linear = ZeroCurve::new(Date::EPOCH, times.clone(), nodes.clone());
    let cubic = MonotoneCubicZeroCurve::new(Date::EPOCH, times.clone(), nodes.clone());
    let convex = MonotoneConvexZeroCurve::try_with_options(
        Date::EPOCH,
        times.clone(),
        nodes.clone(),
        false,
        false,
    )
    .unwrap();
    for (t, q) in times.into_iter().zip(nodes) {
        for v in [linear.zero_rate(t), cubic.zero_rate(t), convex.zero_rate(t)] {
            assert_eq!((v.val, v.d1, v.d2), (q.val, q.d1, q.d2));
        }
    }
}

#[test]
fn almost_flat_discount_slopes_survive_interpolation_and_extrapolation() {
    use ql_ad::Dual2;
    type D = Dual2<2>;
    for d0 in [1e-200, 0.1, 10., 1e200] {
        let d1 = d0 * (1. + 1e-10);
        let times = [1., 1. + 1e-8];
        let h = times[1] - times[0];
        let curve = DiscountCurve::new(
            Date::EPOCH,
            times.to_vec(),
            vec![D::variable(1., 0) * d0, D::variable(1., 1) * d1],
        );
        let delta = ((d1 - d0) / d0).ln_1p();
        for t in [1. + h * 0.25, 1. + h * 0.75, times[1], 2.] {
            let w = (t - 1.) / h;
            let f = curve.instantaneous_forward(t);
            assert!(
                (f.val / (-delta / h) - 1.).abs() < 1e-14,
                "{d0:e}, {t}: {f:?}"
            );
            let df = curve.discount_factor(t);
            let want = d0 * (w * delta).exp();
            for (v, expected) in [
                (df.val, want),
                (df.d1[0], (1. - w) * want),
                (df.d1[1], w * want),
                (df.d2[0][0], w * (w - 1.) * want),
                (df.d2[1][1], w * (w - 1.) * want),
                (df.d2[0][1], w * (1. - w) * want),
            ] {
                assert!(
                    (v - expected).abs() <= 2e-14 * expected.abs(),
                    "{d0:e}, {t}: {v:e} vs {expected:e}"
                );
            }
        }
    }
    let curve = DiscountCurve::new(Date::EPOCH, vec![1., 2., 3.], vec![0.9, 0.8, 0.7]);
    // The first knot keeps its incoming slope. Interior knots use the next interval.
    assert!((curve.instantaneous_forward(1.) + 0.9_f64.ln()).abs() < 1e-15);
    for t in [2., 3., 4.] {
        assert!((curve.instantaneous_forward(t) - (0.8_f64 / 0.7).ln()).abs() < 1e-15);
    }
}

#[test]
fn short_end_zero_rate_has_the_pillar_quote_jet() {
    use ql_ad::Dual2;
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let q = Dual2::<1>::variable(0.03, 0);
    let curve = DiscountCurve::new(date, vec![2.0], vec![(-q * 2.0).exp()]);
    for t in [0.0, f64::from_bits(1), 1e-14, 1e-10, 0.5] {
        let z = curve.zero_rate(t);
        assert!((z.val - 0.03).abs() < 2e-16);
        assert!((z.d1[0] - 1.0).abs() < 2e-15);
        assert!(z.d2[0][0].abs() < 1e-14);
    }
    assert_eq!(curve.discount_factor(-1.0).val, 1.0);
}

#[test]
fn log_linear_zero_rates_and_sensitivities_survive_discount_rounding() {
    use ql_ad::Dual2;
    for (unit, first, last, t) in [
        (1., 1_f64, 1_f64.next_down(), 1.5),
        (1e-16, 1., 1_f64.next_down(), 1.5e-16),
        (1., 0.9, 0.8, 10_000.),
        (1., 1.1, 1.3, 10_000.),
    ] {
        let curve = DiscountCurve::new(
            Date::EPOCH,
            vec![unit, 2. * unit],
            vec![Dual2::<1>::from_value(first), Dual2::variable(last, 0)],
        );
        // D(t) = first^(1-w) last^w can round to one, zero or infinity.
        let w = (t - unit) / unit;
        let z = curve.zero_rate(t);
        for (got, expected) in [
            (z.val, -((1. - w) * first.ln() + w * last.ln()) / t),
            (z.d1[0], -w / (last * t)),
            (z.d2[0][0], w / (last * last * t)),
        ] {
            assert!(
                (got - expected).abs() <= 1e-14 * expected.abs(),
                "{got} vs {expected}"
            );
        }
    }
}

#[test]
fn rkhs_short_end_keeps_rates_and_quote_jacobian_when_discount_rounds_to_one() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let spec = FilipovicRkhsYieldCurveSpec {
        cashflow_times: vec![c(1.)],
        instrument_cashflow_matrix: vec![vec![c(1.)]],
        instrument_dirty_prices: vec![Dual::variable(0.96, 0)],
        decay_alpha: c(0.1),
        ridge_penalty_lambda: c(0.),
        query_times: vec![c(1e-16)],
    };
    let out = try_calibrate_filipovic_rkhs_smooth_yield_curve(&spec).unwrap();
    let rate = out.query_zero_rates[0];
    let short = out.query_instantaneous_forwards[0];
    assert_eq!(out.query_discount_factors[0].val, 1.);
    assert!((rate.val - short.val).abs() < 1e-14 && short.val > 0.04);
    assert!((rate.d[0] - short.d[0]).abs() < 1e-14);
    assert!((out.quote_to_zero_rate_jacobian[0][0].val - short.d[0]).abs() < 1e-14);
}

#[test]
fn rkhs_rejects_nonfinite_diagnostics_even_with_finite_query_values() {
    let spec = FilipovicRkhsYieldCurveSpec {
        cashflow_times: vec![1.],
        instrument_cashflow_matrix: vec![vec![0.]],
        instrument_dirty_prices: vec![f64::MAX],
        decay_alpha: 0.1,
        ridge_penalty_lambda: 1.,
        query_times: vec![1.],
    };
    assert!(try_calibrate_filipovic_rkhs_smooth_yield_curve(&spec).is_err());
}

#[test]
fn rkhs_scaled_live_solve_reuses_quote_rhs_without_frozen_pivots() {
    use ql_ad::Dual2;
    for scale in [1.0, 1e-8, 1e8] {
        let q = Dual2::<2>::variable(0.04, 0);
        let alpha = Dual2::variable(0.1, 1);
        let c = Dual2::from_value;
        let spec = FilipovicRkhsYieldCurveSpec {
            cashflow_times: vec![c(1.0)],
            instrument_cashflow_matrix: vec![vec![c(scale)]],
            instrument_dirty_prices: vec![(-q).exp() * scale],
            decay_alpha: alpha,
            ridge_penalty_lambda: c(0.0),
            query_times: vec![c(1.0)],
        };
        let out = try_calibrate_filipovic_rkhs_smooth_yield_curve(&spec).unwrap();
        let rate = out.query_zero_rates[0];
        assert!((rate.val - 0.04).abs() < 2e-15);
        assert!((rate.d1[0] - 1.0).abs() < 2e-14);
        assert!(rate.d1[1].abs() < 2e-14);
        for row in rate.d2 {
            for x in row {
                assert!(x.abs() < 2e-12);
            }
        }
        let mut singular = spec;
        singular
            .instrument_cashflow_matrix
            .push(singular.instrument_cashflow_matrix[0].clone());
        singular
            .instrument_dirty_prices
            .push(singular.instrument_dirty_prices[0]);
        assert!(try_calibrate_filipovic_rkhs_smooth_yield_curve(&singular).is_err());
    }
}

#[test]
fn hagan_west_coupled_ift_dual_dual2_tape_and_convergence_guard() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    let ref_date = Date::from_ymd(2024, 1, 2).unwrap();
    fn fit<T: Real>(
        quotes: Vec<T>,
        enforce_positivity: bool,
        ameliorate_slopes: bool,
    ) -> HaganWestMonotoneConvexReport<T> {
        try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: Date::from_ymd(2024, 1, 2).unwrap(),
            pillar_times: vec![1.0, 5.0, 10.0, 20.0, 30.0],
            par_swap_quotes: quotes,
            payment_frequency_per_year: 4,
            enforce_positivity,
            ameliorate_slopes,
            query_time: 7.5,
        })
        .unwrap()
    }

    // The first quote set implies a negative 20–30Y forward.
    for (positive, quotes) in [
        (false, [0.020, 0.045, 0.025, 0.055, 0.030]),
        (true, [0.020, 0.045, 0.025, 0.041, 0.041]),
    ] {
        for ameliorate in [false, true] {
            let eval_f64 =
                |q: [f64; 5]| fit(q.to_vec(), positive, ameliorate).calibrated_zero_rates;
            let d1_quotes: Vec<Dual<5>> = (0..5).map(|i| Dual::variable(quotes[i], i)).collect();
            let d1_rep = fit(d1_quotes, positive, ameliorate);
            assert!(d1_rep.max_par_swap_residual.val() < 1e-12);
            assert_eq!(d1_rep.min_instantaneous_forward.val() > 0., positive);
            let d2_quotes: Vec<Dual2<5>> = (0..5).map(|i| Dual2::variable(quotes[i], i)).collect();
            let d2_rep = fit(d2_quotes, positive, ameliorate);

            let h = 1e-4_f64;
            let base = eval_f64(quotes);
            for j in 0..5 {
                let mut qp = quotes;
                let mut qm = quotes;
                let mut qp2 = quotes;
                let mut qm2 = quotes;
                qp[j] += h;
                qm[j] -= h;
                qp2[j] += 2.0 * h;
                qm2[j] -= 2.0 * h;
                let rp = eval_f64(qp);
                let rm = eval_f64(qm);
                let rp2 = eval_f64(qp2);
                let rm2 = eval_f64(qm2);
                for i in 0..5 {
                    let fd1 = (-rp2[i] + 8.0 * rp[i] - 8.0 * rm[i] + rm2[i]) / (12.0 * h);
                    let fd2 = (-rp2[i] + 16.0 * rp[i] - 30.0 * base[i] + 16.0 * rm[i] - rm2[i])
                        / (12.0 * h * h);
                    assert!(
                        (d1_rep.calibrated_zero_rates[i].d[j] - fd1).abs()
                            < 1e-7 * fd1.abs().max(1.0),
                        "ameliorate={ameliorate} dr[{i}]/dq[{j}]: ad={} fd={fd1}",
                        d1_rep.calibrated_zero_rates[i].d[j]
                    );
                    assert!(
                        (d2_rep.calibrated_zero_rates[i].d2[j][j] - fd2).abs()
                            < 1e-4 * fd2.abs().max(1e-2),
                        "ameliorate={ameliorate} d2r[{i}]/dq[{j}]^2: ad={} fd={fd2}",
                        d2_rep.calibrated_zero_rates[i].d2[j][j]
                    );
                }
            }
            assert!(
                d1_rep.calibrated_zero_rates[0].d[2].abs() > 1e-8,
                "super-diagonal coupling dr[0]/dq[2] must be nonzero"
            );

            // Reverse-mode TapeVar gradient matches Dual<5> exactly
            let guard = TapeScope::guard();
            let tv_quotes: Vec<TapeVar> = quotes
                .iter()
                .map(|&q| TapeScope::with_active(|t| t.input(q)))
                .collect();
            let tv_rep = fit(tv_quotes.clone(), positive, ameliorate);
            let adj = TapeScope::gradient_from(tv_rep.calibrated_zero_rates[0]);
            for j in 0..5 {
                assert!(
                    (adj.gradient(tv_quotes[j]) - d1_rep.calibrated_zero_rates[0].d[j]).abs()
                        < 1e-11
                );
            }
            if let Some(mut tape) = guard.stop() {
                tape.clear();
            }
        }
    }

    // Diverged / infeasible quotes are rejected and roll back TapeScope nodes cleanly.
    let guard = TapeScope::guard();
    let bad_quotes: Vec<TapeVar> = [0.05, 5.0, 0.05]
        .iter()
        .map(|&q| TapeScope::with_active(|t| t.input(q)))
        .collect();
    let len_before = TapeScope::with_active(|t| t.len());
    let err =
        try_bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: ref_date,
            pillar_times: vec![1.0, 2.0, 3.0],
            par_swap_quotes: bad_quotes,
            payment_frequency_per_year: 1,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: 1.5,
        });
    assert!(err.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn short_end_zero_rate_limits_hagan_west_4region_and_nss_small_u() {
    use ql_ad::Dual;
    let ref_date = Date::from_ymd(2024, 1, 2).unwrap();

    // MonotoneConvexZeroCurve & MeetingDateJumpOisCurve t -> 0 limit with AD derivatives
    let mc = MonotoneConvexZeroCurve::new(
        ref_date,
        vec![1.0, 2.0, 5.0],
        vec![
            Dual::<1>::variable(0.05, 0),
            Dual::from_value(0.052),
            Dual::from_value(0.055),
        ],
    );
    let mc_z0 = mc.zero_rate(0.0);
    let mc_zeps = mc.zero_rate(1e-11);
    assert!((mc_z0.val - mc.nodal_forwards[0].val).abs() < 1e-15);
    assert!((mc_z0.d[0] - mc.nodal_forwards[0].d[0]).abs() < 1e-15);
    assert!((mc_z0.val - mc_zeps.val).abs() < 1e-9);
    assert!((mc_z0.d[0] - mc_zeps.d[0]).abs() < 1e-9);

    let short = MonotoneConvexZeroCurve::new(
        ref_date,
        vec![1e-15, 2e-15],
        vec![Dual::<1>::variable(0.03, 0), Dual::from_value(0.04)],
    );
    for (&t, rate) in short.times.iter().zip(&short.zero_rates) {
        let actual = short.zero_rate(t);
        assert!((actual.val - rate.val).abs() < 1e-15);
        assert!((actual.d[0] - rate.d[0]).abs() < 1e-14);
    }

    let ois = MeetingDateJumpOisCurve {
        reference_date: ref_date,
        meeting_times: vec![0.25, 0.5],
        initial_rate: Dual::<1>::variable(0.045, 0),
        meeting_jumps: vec![Dual::from_value(0.0025), Dual::from_value(-0.0025)],
    };
    let ois_z0 = ois.zero_rate(0.0);
    assert!((ois_z0.val - 0.045).abs() < 1e-15);
    assert!((ois_z0.d[0] - 1.0).abs() < 1e-15);

    // Standalone Hagan-West 4-region monotonicity and positivity clamping + t=0 limit
    let rep =
        evaluate_hagan_west_monotone_convex_forward_curve(&HaganWestMonotoneConvexCurveSpec {
            knot_tenors: [0.0, 1.0, 2.0, 3.0],
            discrete_forwards: [0.01, 0.02, 0.10],
            eval_tenor: 10.0 / 9.0,
        });
    assert!(
        rep.eval_instantaneous_forward >= rep.knot_instantaneous_forward_1 - 1e-15,
        "non-monotone dip: {} < {}",
        rep.eval_instantaneous_forward,
        rep.knot_instantaneous_forward_1
    );
    assert!(rep.cell_average_conservation_error < 1e-14);

    let interp =
        evaluate_hagan_west_monotone_convex_forward_interpolation(&HaganWestMonotoneConvexSpec {
            interval_start_years_t0: 1.0,
            interval_end_years_t1: 2.0,
            target_maturity_years_t: 1.5,
            start_zero_rate_r0: 0.04,
            previous_discrete_forward_f_prev: 0.08,
            current_discrete_forward_f_curr: 0.01,
            next_discrete_forward_f_next: 0.08,
            node_blending_weight_w: 0.5,
        });
    assert!(
        interp.instantaneous_forward_rate >= 0.0,
        "negative forward: {}",
        interp.instantaneous_forward_rate
    );
    let interp_t0 =
        evaluate_hagan_west_monotone_convex_forward_interpolation(&HaganWestMonotoneConvexSpec {
            interval_start_years_t0: 0.0,
            interval_end_years_t1: 1.0,
            target_maturity_years_t: 0.0,
            start_zero_rate_r0: 0.0,
            previous_discrete_forward_f_prev: 0.03,
            current_discrete_forward_f_curr: 0.04,
            next_discrete_forward_f_next: 0.05,
            node_blending_weight_w: 0.5,
        });
    assert!(interp_t0.interpolated_zero_rate.is_finite());
    assert!(
        (interp_t0.interpolated_zero_rate - interp_t0.instantaneous_forward_rate).abs() < 1e-15
    );

    // NSS / Svensson small-u limit approaches exact beta0 + beta1 without clamp collapse
    let nss =
        evaluate_brigo_tuckman_nss_and_key_rate_durations(&BrigoTuckmanNssKeyRateDurationSpec {
            beta0_level: 0.04,
            beta1_slope: -0.015,
            beta2_hump1: 0.01,
            beta3_hump2: 0.005,
            tau1_decay: 200.0,
            tau2_decay: 5.0,
            eval_maturity: 1.5e-6,
            cashflow_weights_2y_5y_10y: [0.3, 0.4, 0.3],
        });
    assert!(
        (nss.nss_zero_yield_at_eval - 0.025).abs() < 1e-7,
        "small-u NSS zero yield={}",
        nss.nss_zero_yield_at_eval
    );
    assert!(
        nss.forward_zero_differential_error < 1e-7,
        "diff_err={}",
        nss.forward_zero_differential_error
    );

    // Monthly swap starting Jan 31 anchors coupon dates to start without EOM drift
    let start = Date::from_ymd(2024, 1, 31).unwrap();
    let end = Date::from_ymd(2024, 5, 31).unwrap();
    let flat = FlatForwardCurve::new(start, 0.04);
    let swap = OisSwapInstrument {
        start,
        end,
        fixed_rate: 0.04,
        frequency: ql_time::Frequency::Monthly,
        day_counter: DayCounter::Act365Fixed,
    };
    let par = swap.par_rate(&flat);
    let expected_dates = [
        Date::from_ymd(2024, 1, 31).unwrap(),
        Date::from_ymd(2024, 2, 29).unwrap(),
        Date::from_ymd(2024, 3, 31).unwrap(),
        Date::from_ymd(2024, 4, 30).unwrap(),
        Date::from_ymd(2024, 5, 31).unwrap(),
    ];
    let mut ann = 0.0;
    for w in expected_dates.windows(2) {
        let tau = DayCounter::Act365Fixed.year_fraction(w[0], w[1], None, None);
        let t = DayCounter::Act365Fixed.year_fraction(start, w[1], None, None);
        ann += flat.discount_factor(t) * tau;
    }
    let expected_par = (1.0
        - flat.discount_factor(DayCounter::Act365Fixed.year_fraction(start, end, None, None)))
        / ann;
    assert!(
        (par - expected_par).abs() < 1e-15,
        "par={par} expected={expected_par}"
    );
}

#[test]
fn hagan_west_flat_dual2_ameliorate_slopes_and_multicurve_eom_parity() {
    use ql_ad::Dual2;
    let ref_date = Date::from_ymd(2024, 1, 2).unwrap();

    // Near-zero opposite-sign endpoints in Hagan-West 4-region avoid 1/(g1 - g0) AD blow-up.
    let g0 = Dual2::<1> {
        val: 1e-16,
        d1: [1.0],
        d2: [[0.5]],
    };
    let g1 = Dual2::<1> {
        val: -3e-16,
        d1: [-2.0],
        d2: [[-1.0]],
    };
    let (g_val, g_int) = hagan_west_4region_g_and_int(g0, g1, Dual2::from_value(0.5));
    assert_eq!(g_val.into_parts(), Dual2::zero().into_parts());
    assert_eq!(g_int.into_parts(), Dual2::zero().into_parts());

    // Flat Hagan-West bootstrap Dual2 parallel shift matches central FD.
    let eval_flat_hw = |q: f64| {
        bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: ref_date,
            pillar_times: vec![1.0, 2.0, 3.0],
            par_swap_quotes: vec![q, q, q],
            payment_frequency_per_year: 2,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: 1.5,
        })
    };
    let q0 = 0.04;
    let q_ad = Dual2::<1>::variable(q0, 0);
    let rep_d2 =
        bootstrap_hagan_west_monotone_convex_curve(&HaganWestMonotoneConvexBootstrapSpec {
            reference_date: ref_date,
            pillar_times: vec![1.0, 2.0, 3.0],
            par_swap_quotes: vec![q_ad, q_ad, q_ad],
            payment_frequency_per_year: 2,
            enforce_positivity: true,
            ameliorate_slopes: false,
            query_time: 1.5,
        });
    assert!(rep_d2.query_discount_factor.all_lanes_finite());
    assert!(rep_d2.query_instantaneous_forward.all_lanes_finite());
    let h = 1e-5;
    let rp = eval_flat_hw(q0 + h);
    let r0 = eval_flat_hw(q0);
    let rm = eval_flat_hw(q0 - h);
    let fd_df1 = (rp.query_discount_factor - rm.query_discount_factor) / (2.0 * h);
    let fd_df2 = (rp.query_discount_factor - 2.0 * r0.query_discount_factor
        + rm.query_discount_factor)
        / (h * h);
    let fd_f1 = (rp.query_instantaneous_forward - rm.query_instantaneous_forward) / (2.0 * h);
    let fd_f2 = (rp.query_instantaneous_forward - 2.0 * r0.query_instantaneous_forward
        + rm.query_instantaneous_forward)
        / (h * h);
    assert!((rep_d2.query_discount_factor.d1[0] - fd_df1).abs() < 1e-9);
    assert!((rep_d2.query_discount_factor.d2[0][0] - fd_df2).abs() < 1e-6);
    assert!((rep_d2.query_instantaneous_forward.d1[0] - fd_f1).abs() < 1e-9);
    assert!((rep_d2.query_instantaneous_forward.d2[0][0] - fd_f2).abs() < 1e-6);

    // Constant 4% MonotoneConvexZeroCurve with ameliorate_slopes = true stays flat 0.04 everywhere.
    for enforce_positivity in [true, false] {
        let flat_mc = MonotoneConvexZeroCurve::with_options(
            ref_date,
            vec![1.0, 2.0, 5.0, 10.0],
            vec![0.04; 4],
            enforce_positivity,
            true,
        );
        for &nf in &flat_mc.nodal_forwards {
            assert!((nf - 0.04).abs() < 1e-15, "nodal_forward={nf}");
        }
        for &t in &[0.0, 0.25, 0.5, 1.0, 1.5, 3.5, 7.5, 10.0] {
            assert!(
                (flat_mc.instantaneous_forward(t) - 0.04).abs() < 1e-15,
                "fwd({t})={}",
                flat_mc.instantaneous_forward(t)
            );
            assert!(
                (flat_mc.zero_rate(t) - 0.04).abs() < 1e-15,
                "zero({t})={}",
                flat_mc.zero_rate(t)
            );
        }
    }

    // DiscountedIrsMultiHelper & TenorBasisMultiHelper EOM 2024-08-31 -> 2025-08-31 parity.
    let start = Date::from_ymd(2024, 8, 31).unwrap();
    let end = Date::from_ymd(2025, 8, 31).unwrap();
    let dc = DayCounter::Act365Fixed;
    let disc = DiscountCurve::new(
        start,
        vec![0.25, 0.5, 0.75, 1.0, 2.0],
        vec![
            (-0.030 * 0.25_f64).exp(),
            (-0.032 * 0.50_f64).exp(),
            (-0.034 * 0.75_f64).exp(),
            (-0.036 * 1.00_f64).exp(),
            (-0.040 * 2.00_f64).exp(),
        ],
    );
    let proj = DiscountCurve::new(
        start,
        vec![0.25, 0.5, 0.75, 1.0, 2.0],
        vec![
            (-0.035 * 0.25_f64).exp(),
            (-0.038 * 0.50_f64).exp(),
            (-0.041 * 0.75_f64).exp(),
            (-0.044 * 1.00_f64).exp(),
            (-0.048 * 2.00_f64).exp(),
        ],
    );
    let irs = IrsSwapInstrument {
        start,
        end,
        fixed_rate: 0.04,
        frequency: Frequency::Semiannual,
        day_counter: dc.clone(),
    };
    let irs_helper = DiscountedIrsMultiHelper::new(1, 0, irs.clone())
        .with_float_leg(Frequency::Semiannual, dc.clone());
    let helper_rate = irs_helper.par_rate(&proj, &disc);
    let base_rate = irs.par_rate_with_discount(&proj, &disc);
    assert!(
        (helper_rate - base_rate).abs() < 1e-15,
        "helper_rate={helper_rate} base_rate={base_rate}"
    );
    let semi_dates = [
        Date::from_ymd(2024, 8, 31).unwrap(),
        Date::from_ymd(2025, 2, 28).unwrap(),
        Date::from_ymd(2025, 8, 31).unwrap(),
    ];
    let qtr_dates = [
        Date::from_ymd(2024, 8, 31).unwrap(),
        Date::from_ymd(2024, 11, 30).unwrap(),
        Date::from_ymd(2025, 2, 28).unwrap(),
        Date::from_ymd(2025, 5, 31).unwrap(),
        Date::from_ymd(2025, 8, 31).unwrap(),
    ];
    let mut manual_flt = 0.0;
    let mut manual_ann = 0.0;
    for w in semi_dates.windows(2) {
        let t1 = dc.year_fraction(start, w[0], None, None);
        let t2 = dc.year_fraction(start, w[1], None, None);
        let tau = dc.year_fraction(w[0], w[1], None, None);
        let p_disc = disc.discount_factor(t2);
        manual_flt += (proj.discount_factor(t1) / proj.discount_factor(t2) - 1.0) * p_disc;
        manual_ann += p_disc * tau;
    }
    assert!((helper_rate - manual_flt / manual_ann).abs() < 1e-15);

    let basis = TenorBasisMultiHelper::new(
        1,
        0,
        1,
        0,
        start,
        end,
        Frequency::Quarterly,
        Frequency::Semiannual,
        0.0,
        dc.clone(),
    );
    let mut pv_a = 0.0;
    for w in qtr_dates.windows(2) {
        let t1 = dc.year_fraction(start, w[0], None, None);
        let t2 = dc.year_fraction(start, w[1], None, None);
        let p_disc = disc.discount_factor(t2);
        pv_a += (disc.discount_factor(t1) / disc.discount_factor(t2) - 1.0) * p_disc;
    }
    let expected_spread = (pv_a - manual_flt) / manual_ann;
    let actual_spread = basis.par_spread(&disc, &proj, &disc);
    assert!(
        (actual_spread - expected_spread).abs() < 1e-15,
        "actual_spread={actual_spread} expected_spread={expected_spread}"
    );
}

#[test]
fn brigo_mercurio_rebonato_hagan_convexity_uses_period_accrual_tau_and_ad() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};

    let build_spec =
        |n: usize, tau: f64, rate: f64, vol: f64| -> BrigoMercurioRebonatoCmsSpec<f64> {
            let mut fixing_tenors = Vec::with_capacity(n);
            let mut accrual_taus = Vec::with_capacity(n);
            let mut forward_rates = Vec::with_capacity(n);
            let mut discount_factors = Vec::with_capacity(n);
            let mut forward_vols = Vec::with_capacity(n);
            for i in 0..n {
                let t_start = 1.0 + i as f64 * tau;
                let t_end = t_start + tau;
                fixing_tenors.push(t_start);
                accrual_taus.push(tau);
                forward_rates.push(rate);
                discount_factors.push((-rate * t_end).exp());
                forward_vols.push(vol);
            }
            BrigoMercurioRebonatoCmsSpec {
                fixing_tenors,
                accrual_taus,
                forward_rates,
                discount_factors,
                forward_vols,
                corr_decay_beta: 0.1,
                option_expiry: 1.0,
                swaption_strike: rate,
            }
        };

    // Differentiate each cash payment directly to avoid subtracting nearly
    // equal annuities in the closed form, especially on the quarterly grid.
    let analytic_ratio = |n: usize, tau: f64, x: f64| -> f64 {
        let df = 1.0 / (1.0 + tau * x);
        let mut slope = 0.0;
        let mut curvature = 0.0;
        for i in 1..=n {
            let weighted = i as f64 * df.powi(i as i32 + 1);
            slope += weighted;
            curvature += (i + 1) as f64 * weighted * df;
        }
        tau * curvature / slope
    };

    // (a) Exact continuity at tau = 1.0 against the original annual formula (1 - (1+x)^(-n))/x.
    let annual_5y =
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(5, 1.0, 0.04, 0.22));
    let expected_annual_ratio = analytic_ratio(5, 1.0, annual_5y.forward_swap_rate);
    assert!(
        (annual_5y.hagan_annuity_convexity_ratio - expected_annual_ratio).abs() < 1e-13,
        "annual ratio={} vs expected={}",
        annual_5y.hagan_annuity_convexity_ratio,
        expected_annual_ratio
    );

    // (b) 5Y swap across quarterly (n=20, tau=0.25), semiannual (n=10, tau=0.5), annual (n=5, tau=1.0)
    // yields consistent ~5Y Hagan convexity ratios (3.5..4.6), NOT 4x inflated (~13-14 for 20Y).
    let semi_5y =
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(10, 0.5, 0.04, 0.22));
    let qtr_5y =
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(20, 0.25, 0.04, 0.22));
    let expected_semi_ratio = analytic_ratio(10, 0.5, semi_5y.forward_swap_rate);
    let expected_qtr_ratio = analytic_ratio(20, 0.25, qtr_5y.forward_swap_rate);
    assert!((semi_5y.hagan_annuity_convexity_ratio - expected_semi_ratio).abs() < 1e-13);
    assert!((qtr_5y.hagan_annuity_convexity_ratio - expected_qtr_ratio).abs() < 1e-13);
    assert!(
        qtr_5y.hagan_annuity_convexity_ratio > 3.0
            && qtr_5y.hagan_annuity_convexity_ratio < semi_5y.hagan_annuity_convexity_ratio
            && semi_5y.hagan_annuity_convexity_ratio < annual_5y.hagan_annuity_convexity_ratio
            && annual_5y.hagan_annuity_convexity_ratio < 5.0,
        "5Y ratios qtr={} semi={} annual={}",
        qtr_5y.hagan_annuity_convexity_ratio,
        semi_5y.hagan_annuity_convexity_ratio,
        annual_5y.hagan_annuity_convexity_ratio
    );
    // Sanity check that the old 20Y bug (~11-15) is gone and convexity adjustments match 5Y magnitude.
    assert!(
        (qtr_5y.cms_convexity_adjustment_bps / annual_5y.cms_convexity_adjustment_bps - 0.8).abs()
            < 0.15,
        "qtr_adj={} bps vs annual_adj={} bps",
        qtr_5y.cms_convexity_adjustment_bps,
        annual_5y.cms_convexity_adjustment_bps
    );

    // (c) Dual2 and ArenaTape AD parity vs central FD on quarterly 5Y swap (seeding rate & vol).
    let eval_generic = |rate: f64, vol: f64| {
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&build_spec(20, 0.25, rate, vol))
    };
    let eval_ad = |rate: Dual2<2>, vol: Dual2<2>| {
        let tau = Dual2::from_value(0.25);
        let n = 20usize;
        let fixing_tenors = (0..n)
            .map(|i| Dual2::from_value(1.0 + i as f64 * 0.25))
            .collect();
        let accrual_taus = vec![tau; n];
        let forward_rates = vec![rate; n];
        let discount_factors = (0..n)
            .map(|i| (-rate * Dual2::from_value(1.25 + i as f64 * 0.25)).exp())
            .collect();
        let forward_vols = vec![vol; n];
        evaluate_brigo_mercurio_rebonato_swaption_and_cms(&BrigoMercurioRebonatoCmsSpec {
            fixing_tenors,
            accrual_taus,
            forward_rates,
            discount_factors,
            forward_vols,
            corr_decay_beta: Dual2::from_value(0.1),
            option_expiry: Dual2::from_value(1.0),
            swaption_strike: Dual2::from_value(0.04),
        })
    };
    let (r0, v0) = (0.04, 0.22);
    let rep_d2 = eval_ad(Dual2::variable(r0, 0), Dual2::variable(v0, 1));
    let h1 = 1e-5;
    let h2 = 1e-3;
    let r_mid = eval_generic(r0, v0);
    let rp1_r = eval_generic(r0 + h1, v0);
    let rm1_r = eval_generic(r0 - h1, v0);
    let rp1_v = eval_generic(r0, v0 + h1);
    let rm1_v = eval_generic(r0, v0 - h1);
    let rp2_r = eval_generic(r0 + h2, v0);
    let rm2_r = eval_generic(r0 - h2, v0);
    let rp2_v = eval_generic(r0, v0 + h2);
    let rm2_v = eval_generic(r0, v0 - h2);

    let check_fd = |label: &str,
                    ad: Dual2<2>,
                    f0: f64,
                    fp1r: f64,
                    fm1r: f64,
                    fp1v: f64,
                    fm1v: f64,
                    fp2r: f64,
                    fm2r: f64,
                    fp2v: f64,
                    fm2v: f64| {
        let d1_r = (fp1r - fm1r) / (2.0 * h1);
        let d2_rr = (fp2r - 2.0 * f0 + fm2r) / (h2 * h2);
        let d1_v = (fp1v - fm1v) / (2.0 * h1);
        let d2_vv = (fp2v - 2.0 * f0 + fm2v) / (h2 * h2);
        assert!(
            (ad.d1[0] - d1_r).abs() < 1e-6 * (1.0 + d1_r.abs()),
            "{label} d1_r: ad={} fd={}",
            ad.d1[0],
            d1_r
        );
        assert!(
            (ad.d2[0][0] - d2_rr).abs() < 1e-4 * (1.0 + d2_rr.abs()),
            "{label} d2_rr: ad={} fd={}",
            ad.d2[0][0],
            d2_rr
        );
        assert!(
            (ad.d1[1] - d1_v).abs() < 1e-6 * (1.0 + d1_v.abs()),
            "{label} d1_v: ad={} fd={}",
            ad.d1[1],
            d1_v
        );
        assert!(
            (ad.d2[1][1] - d2_vv).abs() < 1e-4 * (1.0 + d2_vv.abs()),
            "{label} d2_vv: ad={} fd={}",
            ad.d2[1][1],
            d2_vv
        );
    };
    check_fd(
        "ratio",
        rep_d2.hagan_annuity_convexity_ratio,
        r_mid.hagan_annuity_convexity_ratio,
        rp1_r.hagan_annuity_convexity_ratio,
        rm1_r.hagan_annuity_convexity_ratio,
        rp1_v.hagan_annuity_convexity_ratio,
        rm1_v.hagan_annuity_convexity_ratio,
        rp2_r.hagan_annuity_convexity_ratio,
        rm2_r.hagan_annuity_convexity_ratio,
        rp2_v.hagan_annuity_convexity_ratio,
        rm2_v.hagan_annuity_convexity_ratio,
    );
    check_fd(
        "cms_rate",
        rep_d2.convexity_adjusted_cms_rate,
        r_mid.convexity_adjusted_cms_rate,
        rp1_r.convexity_adjusted_cms_rate,
        rm1_r.convexity_adjusted_cms_rate,
        rp1_v.convexity_adjusted_cms_rate,
        rm1_v.convexity_adjusted_cms_rate,
        rp2_r.convexity_adjusted_cms_rate,
        rm2_r.convexity_adjusted_cms_rate,
        rp2_v.convexity_adjusted_cms_rate,
        rm2_v.convexity_adjusted_cms_rate,
    );

    let guard = TapeScope::guard_with_hessian();
    let [r_tv, v_tv] = TapeScope::with_active(|t| [t.input(r0), t.input(v0)]);
    let tau_tv = TapeVar::from_f64(0.25);
    let rep_tv = evaluate_brigo_mercurio_rebonato_swaption_and_cms(&BrigoMercurioRebonatoCmsSpec {
        fixing_tenors: (0..20)
            .map(|i| TapeVar::from_f64(1.0 + i as f64 * 0.25))
            .collect(),
        accrual_taus: vec![tau_tv; 20],
        forward_rates: vec![r_tv; 20],
        discount_factors: (0..20)
            .map(|i| (-r_tv * TapeVar::from_f64(1.25 + i as f64 * 0.25)).exp())
            .collect(),
        forward_vols: vec![v_tv; 20],
        corr_decay_beta: TapeVar::from_f64(0.1),
        option_expiry: TapeVar::from_f64(1.0),
        swaption_strike: TapeVar::from_f64(0.04),
    });
    let tape = guard.stop().unwrap();
    let (val_tv, grad_tv, hess_tv) =
        tape.value_grad_and_hessian(&rep_tv.convexity_adjusted_cms_rate, &[r_tv, v_tv]);
    assert!((val_tv - rep_d2.convexity_adjusted_cms_rate.val).abs() < 1e-14);
    for i in 0..2 {
        assert!((grad_tv[i] - rep_d2.convexity_adjusted_cms_rate.d1[i]).abs() < 1e-11);
        for j in 0..2 {
            assert!((hess_tv[i][j] - rep_d2.convexity_adjusted_cms_rate.d2[i][j]).abs() < 1e-9);
        }
    }
}

#[test]
fn monotone_convex_try_with_options_and_singular_ad_and_ang_piazzesi_finite_lanes() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();

    // 1. Checked MonotoneConvexZeroCurve::try_with_options parity & validation + tape rollback.
    let ok_curve = MonotoneConvexZeroCurve::try_with_options(
        ref_date,
        vec![1.0, 2.0, 5.0],
        vec![0.03, 0.035, 0.04],
        true,
        true,
    )
    .unwrap();
    let legacy = MonotoneConvexZeroCurve::with_options(
        ref_date,
        vec![1.0, 2.0, 5.0],
        vec![0.03, 0.035, 0.04],
        true,
        true,
    );
    assert_eq!(ok_curve, legacy);

    assert_eq!(
        MonotoneConvexZeroCurve::try_with_options(ref_date, vec![], Vec::<f64>::new(), true, false),
        Err(CurveError::Empty)
    );
    assert_eq!(
        MonotoneConvexZeroCurve::try_with_options(
            ref_date,
            vec![1.0, 1.0],
            vec![0.03, 0.04],
            true,
            false
        ),
        Err(CurveError::NonIncreasingTimes)
    );
    assert_eq!(
        MonotoneConvexZeroCurve::try_with_options(
            ref_date,
            vec![1.0],
            vec![Dual::<1> {
                val: 0.03,
                d: [f64::NAN],
            }],
            true,
            false
        ),
        Err(CurveError::NonFiniteValue)
    );

    let guard = TapeScope::guard();
    let r_bad = TapeScope::with_active(|t| t.input(f64::NAN));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        MonotoneConvexZeroCurve::try_with_options(
            ref_date,
            vec![1.0, 2.0],
            vec![TapeVar::from_f64(0.03), r_bad],
            true,
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();

    // 2. Hagan-West bootstrap whose final Jacobian is non-invertible (non-finite entries -> j_inv
    // is None) must return an explicit singular Jacobian error when AD derivative lanes are active
    // instead of silently dropping AD derivatives to zero, and must roll back any active tape.
    let singular_spec = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: ref_date,
        pillar_times: vec![1.0, 2.0, 3.0],
        par_swap_quotes: vec![
            Dual::<1>::variable(0.0, 0),
            Dual::from_value(0.0),
            Dual::from_value(1e308),
        ],
        payment_frequency_per_year: 1,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: 1.5,
    };
    let err = try_bootstrap_hagan_west_monotone_convex_curve(&singular_spec).unwrap_err();
    assert!(err.contains("singular"), "unexpected error: {err}");

    let guard = TapeScope::guard();
    let q0_tv = TapeScope::with_active(|t| t.input(0.0));
    let before = TapeScope::with_active(|t| t.len());
    let singular_tv = HaganWestMonotoneConvexBootstrapSpec {
        reference_date: ref_date,
        pillar_times: vec![1.0, 2.0, 3.0],
        par_swap_quotes: vec![q0_tv, TapeVar::from_f64(0.0), TapeVar::from_f64(1e308)],
        payment_frequency_per_year: 1,
        enforce_positivity: true,
        ameliorate_slopes: false,
        query_time: 1.5,
    };
    assert!(try_bootstrap_hagan_west_monotone_convex_curve(&singular_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();

    // 3. AngPiazzesiMacroAffineYieldSpec::validate checks all AD derivative lanes.
    let ap_nan_lane = AngPiazzesiMacroAffineYieldSpec {
        short_rate: Dual::<1> {
            val: 0.03,
            d: [f64::NAN],
        },
        inflation: Dual::from_value(0.02),
        output_gap: Dual::from_value(0.01),
        risk_aversion: Dual::from_value(2.0),
        maturity: Dual::from_value(5.0),
        liquidity_premium: Dual::from_value(0.005),
    };
    assert!(ap_nan_lane.validate().is_err());
}

#[test]
fn log_linear_levels_keep_finite_discount_hessians_between_tiny_pillars() {
    use ql_ad::Dual2;
    let levels = [Dual2::<2>::variable(1e-200, 0), Dual2::variable(4e-200, 1)];
    let owned = DiscountCurve::new(Date::EPOCH, vec![1., 2.], levels.to_vec());
    let slice = DiscountCurveSlice::new(Date::EPOCH, &owned.times, &levels);
    for curve in [&owned as &dyn YieldTermStructure<_>, &slice] {
        let v = curve.discount_factor(1.5);
        assert!(v.all_lanes_finite(), "{v:?}");
        assert!((v.val / 2e-200 - 1.).abs() < 5e-14);
        assert!((v.d1[0] - 1.).abs() < 5e-14);
        assert!((v.d1[1] - 0.25).abs() < 5e-14);
        assert!((v.d2[0][0] / -5e199 - 1.).abs() < 5e-14);
        assert!((v.d2[0][1] / 1.25e199 - 1.).abs() < 5e-14);
        assert!((v.d2[1][1] / -3.125e198 - 1.).abs() < 5e-14);
    }
}

#[test]
fn narrow_discount_grid_extrapolates_the_integral_without_forming_the_slope() {
    let a = 1e-310;
    let curve = DiscountCurve::new(Date::EPOCH, vec![a, 2. * a], vec![0.9, 0.45]);
    let df = curve.discount_factor(3. * a);
    assert!((df - 0.225).abs() < 1e-15, "{df}");
}

#[test]
fn narrow_linear_zero_curve_keeps_the_time_weighted_slope() {
    use ql_ad::Dual2;
    let a = 1e-310;
    let z = ZeroCurve::new(
        Date::EPOCH,
        vec![a, 2. * a],
        vec![Dual2::<1>::from_value(0.02), Dual2::variable(0.12, 0)],
    );
    let t = 1.5 * a;
    let f = z.instantaneous_forward(t);
    assert!(
        (f.val - 0.22).abs() < 1e-13 && (f.d1[0] - 2.).abs() < 1e-13 && f.d2 == [[0.]],
        "{f:?}"
    );
    let z = ZeroCurve::new(Date::EPOCH, vec![1., 2.], vec![1e308, -1e308]);
    assert_eq!(z.zero_rate(1.5), 0.);
}

#[test]
fn zero_curve_quoted_pillars_need_no_interpolation_tape() {
    use ql_ad::TapeScope;
    let _guard = TapeScope::guard();
    let quotes = TapeScope::with_active(|t| vec![t.input(0.05), t.input(0.04)]);
    let z = ZeroCurve::new(Date::EPOCH, vec![1., 2.], quotes);
    let len = TapeScope::with_active(|t| t.len());
    assert_eq!(z.zero_rate(1.).val(), 0.05);
    assert_eq!(z.zero_rate(2.).val(), 0.04);
    assert_eq!(TapeScope::with_active(|t| t.len()), len);
}

#[test]
fn hagan_west_preserves_flat_carry_through_adjacent_pillars() {
    use ql_ad::Dual2;
    let rate = Dual2::<1>::variable(0.03, 0);
    for times in [vec![1., 1f64.next_up(), 2.], vec![1e-320, 2e-320, 5e-320]] {
        let c = MonotoneConvexZeroCurve::try_with_options(
            Date::EPOCH,
            times,
            vec![rate; 3],
            true,
            false,
        )
        .unwrap();
        for f in c.discrete_forwards.iter().chain(&c.nodal_forwards) {
            assert!(
                (f.val - rate.val).abs() < 2e-17 && (f.d1[0] - 1.).abs() < 1e-14,
                "{f:?}"
            );
        }
    }
}

#[test]
fn hagan_west_correction_conserves_area_on_unbalanced_and_large_inputs() {
    for (a, b) in [
        (1., 1e-18),
        (1e-18, 1.),
        (1., -1e-18),
        (-1e-18, 1.),
        (1e200, 1e200),
    ] {
        let (g, p) = hagan_west_4region_g_and_int(a, b, 1.);
        assert!(
            (g / b - 1.).abs() < 1e-14 && p == 0.,
            "g({a},{b},1)={g}, integral={p}"
        );
    }
}

#[test]
fn meeting_rate_netting_includes_small_announcements() {
    let bump = 2f64.powi(-61);
    let curve = MeetingDateJumpOisCurve {
        reference_date: Date::EPOCH,
        meeting_times: vec![0.25, 0.5],
        initial_rate: 0.125,
        meeting_jumps: vec![bump, -0.125],
    };
    assert_eq!(curve.overnight_rate_after_meeting(1), bump);
    assert_eq!(curve.instantaneous_forward(0.5), bump);
    assert_eq!(curve.instantaneous_forward(1.), bump);
    assert_eq!(curve.overnight_rate_after_meeting(usize::MAX), bump);
}

#[test]
fn frozen_and_lifted_curves_preserve_the_same_flat_and_dated_forwards() {
    use ql_ad::{Dual2, TapeScope};
    let date = Date::EPOCH;
    let c = FlatForwardCurve::new(date, 0.03);
    let ctx = MarketContext::new().with_forward("Desk", std::sync::Arc::new(c.clone()));
    let _guard = TapeScope::guard();
    let ad = ctx.to_ad();
    let f = ad.forward("Desk").unwrap();
    let frozen = FrozenDiscount(&c);
    let (a, b) = (10., 10f64.next_up());
    let expected = 0.03 * (b - a);
    let g = log_discount_ratio(f, a, f.discount_factor(a), b, f.discount_factor(b));
    assert_eq!(g.val(), expected);
    let g: Dual2<1> = log_discount_ratio(
        &frozen,
        a,
        frozen.discount_factor(a),
        b,
        frozen.discount_factor(b),
    );
    assert_eq!((g.val, g.d1, g.d2), (expected, [0.], [[0.]]));
    let start = date.add_days(365 * 40);
    let end = start.add_days(1);
    let dc = DayCounter::Act365Fixed;
    let forward: Dual2<1> = frozen.forward_rate(start, end, dc.clone());
    assert_eq!(forward.val, c.forward_rate(start, end, dc));
}

#[test]
fn subnormal_discounts_retain_the_independent_relative_quote_risk() {
    use ql_ad::Dual2;
    let curve = FlatForwardCurve::new(Date::EPOCH, Dual2::<2>::variable(720., 0));
    let (a, b) = (1., 1f64.next_up());
    let d0 = curve.discount_factor(a) * Dual2::variable(1., 1);
    let d1 = curve.discount_factor(b);
    let g = log_discount_ratio(&curve, a, d0, b, d1);
    assert_eq!(
        (g.val, g.d1, g.d2),
        (720. * (b - a), [b - a, 1.], [[0., 0.], [0., -1.]])
    );
}

#[test]
fn positive_subnormal_numeraire_rebases_at_the_original_flat_force() {
    use ql_ad::Dual2;
    let date = Date::EPOCH;
    let r = Dual2::<1>::variable(730., 0);
    let curve = FlatForwardCurve::new(date, r);
    let npv = date.add_days(365);
    let c = CashflowDiscount::new(&curve, &DayCounter::Act365Fixed, npv).unwrap();
    let value = c.at(npv.add_days(1)).unwrap();
    let expected = (-r / 365.).exp();
    for (a, b) in [
        (value.val, expected.val),
        (value.d1[0], expected.d1[0]),
        (value.d2[0][0], expected.d2[0][0]),
    ] {
        assert!(
            (a / b - 1.).abs() < 1e-12,
            "{value:?}, expected {expected:?}"
        );
    }
}

#[test]
fn a_zero_or_tiny_spot_retains_its_scaled_forward_risk() {
    use ql_ad::Dual2;
    for spot in [0., 1e-300, -1e-300] {
        let c = FlatForwardCurve::new(Date::EPOCH, Dual2::<2>::variable(800., 0));
        let ctx = MarketContext::new()
            .with_discount("rate", std::sync::Arc::new(c))
            .with_spot("stock", Dual2::variable(1., 1) * spot);
        let f = ctx.equity_forward_price("stock", "rate", 1.).unwrap();
        let half = 400f64.exp();
        let expected = (half * spot) * half;
        for v in [f.val, f.d1[0], f.d1[1], f.d2[0][0], f.d2[0][1]] {
            assert!((v - expected).abs() <= expected.abs() * 1e-13, "{f:?}");
        }
        assert_eq!(f.d2[1][1], 0.);
    }
}

#[test]
fn short_dividend_and_borrow_carry_does_not_overflow_before_applying_time() {
    let c = FlatForwardCurve::new(Date::EPOCH, 0.);
    let ctx = MarketContext::new()
        .with_discount("rate", std::sync::Arc::new(c))
        .with_spot("stock", 1.)
        .with_borrow_rate("stock", 1e308)
        .with_dividend_yield("stock", 1e308);
    let f = ctx.equity_forward_price("stock", "rate", 1e-308).unwrap();
    assert!((f - (-2f64).exp()).abs() < 1e-15);
}

#[test]
fn rkhs_forward_is_the_quoted_side_derivative_at_an_exact_query_knot() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let spec = FilipovicRkhsYieldCurveSpec {
        cashflow_times: vec![c(1.)],
        instrument_cashflow_matrix: vec![vec![c(1.)]],
        instrument_dirty_prices: vec![c(0.90)],
        decay_alpha: c(0.5),
        ridge_penalty_lambda: c(0.),
        query_times: vec![Dual2::variable(1., 0)],
    };
    let r = try_calibrate_filipovic_rkhs_smooth_yield_curve(&spec).unwrap();
    let p = r.query_discount_factors[0];
    let f = r.query_instantaneous_forwards[0];
    assert!((p.d1[0] + f.val * p.val).abs() < 2e-15, "{p:?} vs {f:?}");
    assert!((p.d2[0][0] + f.d1[0] * p.val + f.val * p.d1[0]).abs() < 2e-15);
}

#[test]
fn rkhs_signed_par_cashflows_reprice_at_the_unit_discount_curve() {
    let spec = FilipovicRkhsYieldCurveSpec {
        cashflow_times: vec![1., 2., 3.],
        instrument_cashflow_matrix: vec![vec![1e18, 1., -1e18]],
        instrument_dirty_prices: vec![1.],
        decay_alpha: 0.1,
        ridge_penalty_lambda: 0.,
        query_times: vec![1.5],
    };
    let r = try_calibrate_filipovic_rkhs_smooth_yield_curve(&spec).unwrap();
    assert_eq!(r.fitted_instrument_prices, [1.]);
    assert_eq!(r.query_discount_factors, [1.]);
    assert_eq!(r.query_zero_rates, [0.]);
    assert_eq!(r.pricing_rmse_bps, 0.);
}

#[test]
fn rkhs_mixed_cash_units_keep_quote_jacobians_and_calibrated_zero_risk() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    let (a, b) = (Dual2::variable(0.93, 0), Dual2::variable(0.89, 1));
    for (x, y) in [(1e-200, 1e200), (1e200, 1e-200)] {
        let s = FilipovicRkhsYieldCurveSpec {
            cashflow_times: vec![c(1.), c(2.)],
            instrument_cashflow_matrix: vec![vec![c(x), c(0.)], vec![c(0.), c(y)]],
            instrument_dirty_prices: vec![a * x, b * y],
            decay_alpha: c(0.5),
            ridge_penalty_lambda: c(0.),
            query_times: vec![c(1.), c(2.)],
        };
        let r = try_calibrate_filipovic_rkhs_smooth_yield_curve(&s).unwrap();
        for (i, (unit, price)) in [(x, a.val), (y, b.val)].into_iter().enumerate() {
            let time = (i + 1) as f64;
            let rate = r.query_zero_rates[i];
            assert!((rate.val + price.ln() / time).abs() < 1e-14);
            assert!((rate.d1[i] + 1. / (price * time)).abs() < 1e-14);
            assert!((rate.d2[i][i] - 1. / (price * price * time)).abs() < 1e-13);
            let d = r.quote_to_zero_rate_jacobian[i][i];
            assert!((d.val * unit - rate.d1[i]).abs() < 1e-14);
            assert!((d.d1[i] * unit - rate.d2[i][i]).abs() < 1e-13);
        }
    }
}

#[test]
fn rkhs_implied_short_rate_and_quote_risk_survive_the_smallest_positive_horizon() {
    let spec = FilipovicRkhsYieldCurveSpec {
        cashflow_times: vec![1.],
        instrument_cashflow_matrix: vec![vec![1.]],
        instrument_dirty_prices: vec![0.96],
        decay_alpha: 0.1,
        ridge_penalty_lambda: 0.,
        query_times: vec![f64::from_bits(1)],
    };
    let r = try_calibrate_filipovic_rkhs_smooth_yield_curve(&spec).unwrap();
    let expected = (0.1f64).exp() / (1. + 0.01 / 3.);
    assert!(
        (r.query_zero_rates[0] - 0.04 * expected).abs() < 1e-15,
        "{r:?}"
    );
    assert!((r.quote_to_zero_rate_jacobian[0][0] + expected).abs() < 1e-14);
}

#[test]
fn rkhs_constrained_pillars_have_no_cross_quote_risk_in_the_original_units() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    let mut s = FilipovicRkhsYieldCurveSpec {
        cashflow_times: vec![c(1.), c(2.)],
        instrument_cashflow_matrix: vec![vec![c(1e-200), c(0.)], vec![c(0.), c(1e200)]],
        instrument_dirty_prices: vec![
            Dual2::variable(0.93, 0) * 1e-200,
            Dual2::variable(0.89, 1) * 1e200,
        ],
        decay_alpha: c(0.5),
        ridge_penalty_lambda: c(0.),
        query_times: vec![c(2.), c(1.)],
    };
    let r = try_calibrate_filipovic_rkhs_smooth_yield_curve(&s).unwrap();
    for i in 0..2 {
        let q = r.quote_to_zero_rate_jacobian[i][i];
        assert_eq!((q.val, q.d1, q.d2), (0., [0.; 2], [[0.; 2]; 2]));
        assert_eq!(r.query_discount_factors[i].d1[i], 0.);
    }
    // Zero ridge with a live seed is still a penalized equation for risk.
    s.instrument_cashflow_matrix = vec![vec![c(1.), c(0.)], vec![c(0.), c(1.)]];
    s.instrument_dirty_prices = vec![c(0.93), c(0.89)];
    s.ridge_penalty_lambda = Dual2::variable(0., 0);
    let r = try_calibrate_filipovic_rkhs_smooth_yield_curve(&s).unwrap();
    let beta = r.dual_representer_weights_beta[1];
    let price = r.query_discount_factors[0];
    assert!((price.d1[0] + beta.val).abs() < 2e-14);
    assert!((price.d2[0][0] + 2. * beta.d1[0]).abs() < 2e-13);
}

#[test]
fn rkhs_pricing_error_and_its_risk_use_the_unscaled_ridge_residual() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let (a, b) = (2f64.powi(560), 2f64.powi(-560));
    let s = FilipovicRkhsYieldCurveSpec {
        cashflow_times: [0.25, 1., 2., 3.5].map(c).to_vec(),
        instrument_cashflow_matrix: [
            [a, 0., 0., 0.],
            [-0.01 * b, 0.93 * b, 0., 0.01 * b],
            [0.02, 0., 0.9, 0.],
        ]
        .map(|row| row.map(c).to_vec())
        .to_vec(),
        instrument_dirty_prices: vec![c(0.99 * a), c(0.89428 * b), Dual2::variable(0.846, 0)],
        decay_alpha: c(0.01),
        ridge_penalty_lambda: c(1e-4),
        query_times: vec![c(0.625)],
    };
    let r = try_calibrate_filipovic_rkhs_smooth_yield_curve(&s).unwrap();
    // The first and second rows have negligible residual in currency units.
    let rmse = r.pricing_rmse_bps;
    let want = r.dual_representer_weights_beta[2].abs() / 3f64.sqrt();
    assert!((rmse.val - want.val).abs() < 2e-15);
    assert!((rmse.d1[0] - want.d1[0]).abs() < 1e-14);
    assert!(rmse.d2[0][0].abs() < 1e-12);
}

#[test]
fn monotone_convex_zero_yields_survive_subnormal_clocks_and_remote_extrapolation() {
    use ql_ad::Dual2;
    let quote = Dual2::<1>::variable(0.03, 0);
    let curve = MonotoneConvexZeroCurve::new(
        Date::EPOCH,
        vec![1., 2.],
        vec![quote, Dual2::from_value(0.04)],
    );
    let at_zero = curve.instantaneous_forward(0.);
    let at_tick = curve.zero_rate(f64::from_bits(1));
    assert_eq!((at_tick.val, at_tick.d1), (at_zero.val, at_zero.d1));
    let u = 1e-310;
    let short = MonotoneConvexZeroCurve::new(
        Date::EPOCH,
        vec![u, 2. * u],
        vec![quote, Dual2::from_value(0.04)],
    );
    for t in [0.5, 1.5, 2.5] {
        let v = short.zero_rate(u * t);
        let expected = curve.zero_rate(t);
        assert!(
            (v.val - expected.val).abs() < 2e-14 && (v.d1[0] - expected.d1[0]).abs() < 2e-13,
            "{t}: {v:?} vs {expected:?}"
        );
    }
    let flat = MonotoneConvexZeroCurve::new(Date::EPOCH, vec![1.], vec![10.]);
    assert_eq!(flat.zero_rate(1e308), 10.);
}

#[test]
fn a_positive_subnormal_meeting_time_does_not_change_the_annual_quote() {
    let curve = |u| MeetingDateJumpOisCurve {
        reference_date: Date::EPOCH,
        meeting_times: vec![u, 2. * u],
        initial_rate: 0.03,
        meeting_jumps: vec![0.004, -0.001],
    };
    for t in [1.5, 2.5] {
        let u = f64::from_bits(1 << 32);
        let r = curve(u).zero_rate(t * u);
        assert!(
            (r - curve(1.).zero_rate(t)).abs() < 1e-11,
            "{r} vs {}",
            curve(1.).zero_rate(t)
        );
    }
}

#[test]
fn log_linear_zero_yield_preserves_the_last_tick_before_a_unit_discount() {
    use ql_ad::Dual2;
    for (a, b) in [(1., 2f64), (2., 2. + 1e-8), (1e-200, 1e-5)] {
        let t = b.next_down();
        let w = (b - t) / (b - a);
        let y = Dual2::<1>::variable(1., 0) * 0.75;
        let curve = DiscountCurve::new(Date::EPOCH, vec![a, b], vec![y, Dual2::from_value(1.)]);
        let z = curve.zero_rate(t);
        for (x, expected) in [
            (z.val, -w * y.val.ln() / t),
            (z.d1[0], -w / t),
            (z.d2[0][0], w / t),
        ] {
            assert!((x / expected - 1.).abs() < 2e-15, "{x} vs {expected}");
        }
    }
}

#[test]
fn log_linear_zero_yield_preserves_the_clock_offset_around_a_unit_crossing() {
    for (a, b) in [(1., 2.), (1e100, 2e100)] {
        let c = DiscountCurve::new(Date::EPOCH, vec![a, b], vec![0.5, 2.]);
        let middle = (a + b) * 0.5;
        for t in [middle.next_down(), middle, middle.next_up()] {
            let expected = ((b - t) - (t - a)) / (b - a) * 2f64.ln() / t;
            assert!(
                (c.zero_rate(t) - expected).abs() <= 2e-15 * expected.abs(),
                "{t}: {} vs {expected}",
                c.zero_rate(t)
            );
        }
    }
}

#[test]
fn log_linear_zero_yield_and_risk_can_outlive_the_log_discount() {
    use ql_ad::Dual2;
    let q = Dual2::<1>::variable(1., 0);
    let curve = DiscountCurve::new(
        Date::EPOCH,
        vec![1., 2.],
        vec![Dual2::from_value(0.90), q * 0.09],
    );
    let v = curve.zero_rate(1e308);
    assert!(
        (v.val - 10f64.ln()).abs() < 1e-14
            && (v.d1[0] + 1.).abs() < 1e-14
            && (v.d2[0][0] - 1.).abs() < 1e-14,
        "{v:?}"
    );
}

#[test]
fn meeting_shocks_net_their_risk_independently_of_the_rate_levels() {
    use ql_ad::Dual2;
    let bump = 2f64.powi(-61);
    let quote = |val, risk| Dual2::<1> {
        val,
        d1: [risk],
        d2: [[risk]],
    };
    for first_jump in [0., 1e-4, -0.125] {
        let mut curve = MeetingDateJumpOisCurve {
            reference_date: Date::EPOCH,
            meeting_times: vec![0.25, 0.5],
            initial_rate: quote(0.125, 0.125),
            meeting_jumps: vec![quote(first_jump, bump), quote(0., -0.125)],
        };
        let spot = curve.instantaneous_forward(0.5);
        assert_eq!((spot.d1[0], spot.d2[0][0]), (bump, bump));
        // A 0.25 offset loaded for six months cancels the initial annual shock.
        curve.meeting_jumps[1] = quote(0., -0.25);
        let zero = curve.zero_rate(1.);
        assert_eq!((zero.d1[0], zero.d2[0][0]), (0.75 * bump, 0.75 * bump));
        let (value, gradient) =
            ql_ad::TapeScope::value_and_gradient(&[0.125, first_jump, 0.], |x| {
                curve.to_ad_curve(x[0], &x[1..]).zero_rate(1.)
            });
        assert_eq!(value, zero.val);
        assert_eq!(gradient, [1., 0.75, 0.5]);
    }
}

#[test]
fn flat_forward_extrapolation_retains_the_last_clock_tick_at_unit_discount() {
    for (a, b) in [(0.25, 0.5_f64), (4., 2.)] {
        let c = DiscountCurve::new(Date::EPOCH, vec![1., 2.], vec![a, b]);
        // D(t) = b^(3-t), with the same forward on either side of t=3.
        for t in [3f64.next_down(), 3., 3f64.next_up()] {
            let expected = (t - 3.) * b.ln() / t;
            let y = c.zero_rate(t);
            assert!(
                (y - expected).abs() <= 2e-15 * expected.abs(),
                "{y} vs {expected}"
            );
        }
    }
}
