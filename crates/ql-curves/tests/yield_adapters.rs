use ql_ad::{Dual, Dual2, Real};
use ql_curves::{
    Compounding, DiscountCurve, FlatForwardCurve, ForwardSpreadInterpolation, ForwardSpreadedCurve,
    ImpliedYieldCurve, InterestRate, MarketContext, PiecewiseZeroSpreadedCurve, QuantoYieldCurve,
    SpreadExtrapolation, UltimateForwardCurve, YieldAdapterError, YieldTermStructure, ZeroCurve,
    ZeroSpreadedCurve,
};
use ql_time::{BitsetCalendar, Date, DayCounter, Frequency, Period};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn sample_zero_curve<T: Real>(ref_date: Date, shift: T) -> ZeroCurve<T> {
    let times = vec![90.0 / 365.0, 180.0 / 365.0, 1.0, 2.0, 5.0, 10.0, 20.0];
    let rates = [0.030, 0.032, 0.035, 0.038, 0.041, 0.043, 0.044]
        .into_iter()
        .map(|r| T::from_f64(r) + shift)
        .collect();
    ZeroCurve::new(ref_date, times, rates)
}

fn assert_fd_hessian<const N: usize>(
    x: [f64; N],
    h: f64,
    eval_f64: impl Fn([f64; N]) -> f64,
    eval_ad: impl Fn([Dual2<N>; N]) -> Dual2<N>,
    grad_tol: f64,
    hess_tol: f64,
) {
    let vars = std::array::from_fn(|i| Dual2::variable(x[i], i));
    let ad = eval_ad(vars);
    let f0 = eval_f64(x);
    assert!(
        (ad.val - f0).abs() < 1e-14,
        "primal mismatch: {} vs {}",
        ad.val,
        f0
    );

    for i in 0..N {
        let mut xp = x;
        let mut xm = x;
        xp[i] += h;
        xm[i] -= h;
        let fp = eval_f64(xp);
        let fm = eval_f64(xm);
        let fd_g = (fp - fm) / (2.0 * h);
        let fd_hii = (fp - 2.0 * f0 + fm) / (h * h);
        assert!(
            (ad.d1[i] - fd_g).abs() < grad_tol,
            "d1[{i}] mismatch: ad={} fd={}",
            ad.d1[i],
            fd_g
        );
        assert!(
            (ad.d2[i][i] - fd_hii).abs() < hess_tol,
            "d2[{i}][{i}] mismatch: ad={} fd={}",
            ad.d2[i][i],
            fd_hii
        );
        for j in (i + 1)..N {
            let mut xpp = x;
            let mut xpm = x;
            let mut xmp = x;
            let mut xmm = x;
            xpp[i] += h;
            xpp[j] += h;
            xpm[i] += h;
            xpm[j] -= h;
            xmp[i] -= h;
            xmp[j] += h;
            xmm[i] -= h;
            xmm[j] -= h;
            let fd_hij =
                (eval_f64(xpp) - eval_f64(xpm) - eval_f64(xmp) + eval_f64(xmm)) / (4.0 * h * h);
            assert!(
                (ad.d2[i][j] - fd_hij).abs() < hess_tol,
                "d2[{i}][{j}] mismatch: ad={} fd={}",
                ad.d2[i][j],
                fd_hij
            );
            assert!((ad.d2[i][j] - ad.d2[j][i]).abs() < 1e-13);
        }
    }
}

#[test]
fn implied_and_spliced_zero_rates_stay_finite_beyond_discount_range() {
    let start = Date::EPOCH;
    let switch = start.add_days(730);
    let front = FlatForwardCurve::new(start, Dual2::<1>::from_value(0.01));
    for (r, t) in [
        (-0.05, 14_000.),
        (0.05, 14_880.),
        (-0.05, 20_000.),
        (0.05, 20_000.),
    ] {
        let tail = FlatForwardCurve::new(start.add_days(365), Dual2::<1>::variable(r, 0));
        let implied = ImpliedYieldCurve::try_new(&tail, switch, DayCounter::Act365Fixed).unwrap();
        let spliced = ql_curves::SplicedYieldCurve::try_from_switch_date(
            &front,
            &tail,
            switch,
            &DayCounter::Act365Fixed,
        )
        .unwrap();
        for (rate, expected, slope) in [
            (implied.zero_rate(t), r, 1.),
            (
                spliced.zero_rate(t),
                (0.02 + (t - 2.) * r) / t,
                (t - 2.) / t,
            ),
        ] {
            assert!((rate.val - expected).abs() < 1e-14);
            assert!((rate.d1[0] - slope).abs() < 1e-14);
            assert!(rate.d2[0][0].abs() < 1e-14);
        }
    }
}

#[test]
fn implied_and_spliced_discounts_cancel_extreme_common_carry() {
    let start = Date::EPOCH;
    let flat = FlatForwardCurve::new(start, Dual2::from_value(0.));
    let tail = FlatForwardCurve::new(start, Dual2::<1>::variable(710., 0));
    let implied =
        ImpliedYieldCurve::try_new(&tail, start.add_days(365), DayCounter::Act365Fixed).unwrap();
    let spliced = ql_curves::SplicedYieldCurve::try_new(&flat, &tail, 1.).unwrap();
    // Both endpoints can have subnormal discounts even when the ratio is ordinary.
    for dt in [0.001_f64, 0.05] {
        let expected = (-710. * dt).exp();
        for df in [
            implied.discount_factor(dt),
            spliced.discount_factor(1. + dt),
        ] {
            assert!((df.val / expected - 1.).abs() < 5e-13);
            assert!((df.d1[0] / expected + dt).abs() < 5e-13);
            assert!((df.d2[0][0] / expected - dt * dt).abs() < 5e-13);
        }
    }
    // Both discounts are normal here but the reciprocal's Hessian overflows.
    let tail = FlatForwardCurve::new(start, Dual2::<1>::variable(0.05, 0));
    let spliced = ql_curves::SplicedYieldCurve::try_new(&flat, &tail, 14_100.).unwrap();
    let df = spliced.discount_factor(14_101.);
    let expected = (-0.05_f64).exp();
    assert!((df.val - expected).abs() < 1e-12);
    assert!((df.d1[0] + expected).abs() < 1e-10);
    assert!((df.d2[0][0] - expected).abs() < 1e-7);
}

#[test]
fn offsetting_spreads_preserve_discount_values_and_risk_at_extreme_carry() {
    let c = Dual2::<1>::from_value;
    for r in [-800., 800.] {
        let base = FlatForwardCurve::new(Date::EPOCH, Dual2::variable(r, 0));
        let other = FlatForwardCurve::new(Date::EPOCH, c(r));
        let flat = FlatForwardCurve::new(Date::EPOCH, c(0.));
        let zero = ZeroSpreadedCurve::try_continuous(&base, c(-r)).unwrap();
        let fwd = ForwardSpreadedCurve::try_new(&base, c(-r)).unwrap();
        let quanto =
            QuantoYieldCurve::try_with_rates(&flat, &base, &other, c(0.), c(0.2), c(0.1)).unwrap();
        for df in [
            zero.discount_factor(1.),
            fwd.discount_factor(1.),
            quanto.discount_factor(1.),
        ] {
            assert_eq!(df.val, 1.);
            assert_eq!(df.d1[0], -1.);
            assert_eq!(df.d2[0][0], 1.);
        }
    }
    let tail = FlatForwardCurve::new(Date::EPOCH, Dual2::variable(710., 0));
    let ufr = UltimateForwardCurve::try_with_llfr(tail, 1., c(-710.), c(-710.), c(0.1)).unwrap();
    let df = ufr.discount_factor(2.);
    assert_eq!(df.val, 1.);
    assert_eq!(df.d1, [-1.]);
    assert_eq!(df.d2, [[1.]]);
}

#[test]
fn adapter_validation_does_not_leave_trial_nodes_on_success() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_curves::{CompositeZeroCurve, ShiftedYieldCurve, SplicedYieldCurve};
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(0.04));
    let base = FlatForwardCurve::new(Date::EPOCH, rate);
    let n = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let comp = Compounding::Compounded(Frequency::Annual);
    let s = ZeroSpreadedCurve::try_new(&base, c(0.01), comp).unwrap();
    let p = PiecewiseZeroSpreadedCurve::try_new(
        &base,
        vec![1., 5.],
        vec![c(0.01), c(0.02)],
        comp,
        SpreadExtrapolation::Flat,
    )
    .unwrap();
    let u = UltimateForwardCurve::try_new(&base, 2., c(0.03), c(0.1)).unwrap();
    let splice = SplicedYieldCurve::try_new(&base, &base, 1.).unwrap();
    let shifted = ShiftedYieldCurve::try_new(&base, Date(1)).unwrap();
    let sum = CompositeZeroCurve::try_new(&base, &base, |a, b| a + b).unwrap();
    assert_eq!(TapeScope::with_active(|t| t.len()), n);
    for df in [
        s.discount_factor(1.),
        p.discount_factor(1.),
        u.discount_factor(1.),
        splice.discount_factor(2.),
        shifted.discount_factor(1.),
        sum.discount_factor(1.),
    ] {
        assert!(TapeScope::gradient_from(df).gradient(rate) < 0.);
    }
}

#[test]
fn switch_must_follow_both_reference_dates_even_if_clock_collapses() {
    let front = FlatForwardCurve::new(d(2025, 1, 1), 0.02);
    let tail = FlatForwardCurve::new(d(2025, 1, 31), 0.03);
    let splice = |day| {
        ql_curves::SplicedYieldCurve::try_from_switch_date(
            &front,
            &tail,
            d(2025, 1, day),
            &DayCounter::Thirty360Euro,
        )
    };
    assert_eq!(
        splice(30).unwrap_err(),
        YieldAdapterError::InvalidPillarTime
    );
    let curve = splice(31).unwrap();
    assert_eq!(curve.switch_time(), curve.offset());
}

#[test]
fn implied_yield_curve_matches_cpp_quantlib_and_dual2() {
    let ref_date = d(2024, 6, 9);
    let base = sample_zero_curve(ref_date, 0.0_f64);
    let implied_ref = ref_date.add_days(365);
    let implied = ImpliedYieldCurve::try_new(&base, implied_ref, DayCounter::Act365Fixed).unwrap();

    assert_eq!(implied.reference_date(), implied_ref);
    assert!((implied.discount_factor(0.0) - 1.0).abs() < 1e-16);
    assert!((implied.discount_factor(2.5) - 0.9019014699272649).abs() < 1e-15);
    assert!((implied.zero_rate(2.5) - 0.0413).abs() < 1e-15);
    assert!((implied.instantaneous_forward(2.5) - 0.043).abs() < 1e-15);
    assert!((implied.zero_rate(0.0) - base.instantaneous_forward(1.0)).abs() < 1e-15);

    // Identity: D_base(t_ref + t) == D_base(t_ref) * D_implied(t)
    for t in [0.1, 0.75, 2.5, 8.0, 15.0] {
        let lhs = base.discount_factor(1.0 + t);
        let rhs = base.discount_factor(1.0) * implied.discount_factor(t);
        assert!((lhs - rhs).abs() < 1e-15);
    }

    // Settlement-day constructor
    let cal = BitsetCalendar::target();
    let spot =
        ImpliedYieldCurve::try_from_settlement(&base, &cal, 2, DayCounter::Act365Fixed).unwrap();
    assert_eq!(spot.reference_date(), d(2024, 6, 11));

    // Dual2 sensitivities wrt base curve shift
    assert_fd_hessian(
        [0.0],
        2e-5,
        |[s]| {
            let b = sample_zero_curve(ref_date, s);
            ImpliedYieldCurve::try_new(b, implied_ref, DayCounter::Act365Fixed)
                .unwrap()
                .discount_factor(2.5)
        },
        |[s]| {
            let b = sample_zero_curve(ref_date, s);
            ImpliedYieldCurve::try_new(b, implied_ref, DayCounter::Act365Fixed)
                .unwrap()
                .discount_factor(2.5)
        },
        5e-8,
        1e-5,
    );
}

#[test]
fn zero_spreaded_curve_continuous_and_discrete_match_cpp_quantlib() {
    let ref_date = d(2024, 6, 9);
    let base = sample_zero_curve(ref_date, 0.0_f64);

    // 1. Continuous spread (s = 125 bps)
    let zs_cont = ZeroSpreadedCurve::try_continuous(&base, 0.0125).unwrap();
    assert!((zs_cont.discount_factor(3.2) - 0.8475207129221912).abs() < 1e-15);
    assert!((zs_cont.zero_rate(3.2) - 0.0517).abs() < 1e-15);
    assert!((zs_cont.instantaneous_forward(3.2) - 0.0549).abs() < 1e-15);

    // 2. Discrete quarterly compounding (QuantLib ZeroSpreadedTermStructure(h, 0.0125, Compounded, Quarterly))
    let ir_q = InterestRate::try_new(
        0.0125,
        DayCounter::Act365Fixed,
        Compounding::Compounded(Frequency::Quarterly),
    )
    .unwrap();
    let zs_quart = ZeroSpreadedCurve::try_from_interest_rate(&base, ir_q).unwrap();
    assert!((zs_quart.discount_factor(3.2) - 0.8479032397601741).abs() < 3e-15);
    assert!((zs_quart.zero_rate(3.2) - 0.05155898554906108).abs() < 2e-15);

    // 3. Simple compounding
    let zs_simple = ZeroSpreadedCurve::try_new(&base, 0.0125, Compounding::Simple).unwrap();
    assert!((zs_simple.discount_factor(3.2) - 0.8520448429722027).abs() < 2e-15);
    assert!((zs_simple.zero_rate(3.2) - 0.050036287794183024).abs() < 2e-15);

    // Verify analytic instantaneous_forward == -d/dt ln D(t) for Continuous, Quarterly, and Simple!
    let dt = 1e-5;
    for curve in [&zs_cont, &zs_quart, &zs_simple] {
        for t in [0.4, 1.5, 3.2, 7.5] {
            let num_fwd = -(curve.discount_factor(t + dt).ln()
                - curve.discount_factor(t - dt).ln())
                / (2.0 * dt);
            assert!(
                (curve.instantaneous_forward(t) - num_fwd).abs() < 1e-9,
                "fwd mismatch at t={t}: analytic={} num={num_fwd}",
                curve.instantaneous_forward(t)
            );
        }
    }

    // Dual2 joint sensitivities wrt (base_shift, discrete_spread)
    assert_fd_hessian(
        [0.0, 0.0125],
        2e-5,
        |[b_shift, sp]| {
            let b = sample_zero_curve(ref_date, b_shift);
            ZeroSpreadedCurve::try_new(b, sp, Compounding::Compounded(Frequency::Quarterly))
                .unwrap()
                .discount_factor(3.2)
        },
        |[b_shift, sp]| {
            let b = sample_zero_curve(ref_date, b_shift);
            ZeroSpreadedCurve::try_new(b, sp, Compounding::Compounded(Frequency::Quarterly))
                .unwrap()
                .discount_factor(3.2)
        },
        5e-8,
        1e-5,
    );
}

#[test]
fn piecewise_zero_spreaded_curve_matches_cpp_quantlib_and_pillar_ad() {
    let ref_date = d(2024, 6, 9);
    let base = sample_zero_curve(ref_date, 0.0_f64);
    let dates = [
        ref_date.add_days(180),
        ref_date.add_days(730),
        ref_date.add_days(1825),
    ];
    let spreads = vec![0.0050, 0.0110, 0.0080];

    let pzs_cont = PiecewiseZeroSpreadedCurve::try_from_dates(
        &base,
        &dates,
        spreads.clone(),
        &DayCounter::Act365Fixed,
        Compounding::Continuous,
        SpreadExtrapolation::Flat,
    )
    .unwrap();

    let pzs_semi = PiecewiseZeroSpreadedCurve::try_from_dates(
        &base,
        &dates,
        spreads.clone(),
        &DayCounter::Act365Fixed,
        Compounding::Compounded(Frequency::Semiannual),
        SpreadExtrapolation::Flat,
    )
    .unwrap();

    // Exact parity against C++ QuantLib PiecewiseZeroSpreadedTermStructure (left-flat, interior, right-flat)
    for (t, df_c, zr_c, df_s, zr_s) in [
        (
            0.25,
            0.9912812859184483,
            0.035027777777777755,
            0.9913012514882913,
            0.03494721388914519,
        ),
        (
            1.25,
            0.9467648326076684,
            0.04376363636363652,
            0.9469511521924341,
            0.0436062150084915,
        ),
        (
            3.5,
            0.8424002680200243,
            0.049,
            0.8430120057526161,
            0.0487925941092193,
        ),
        (
            7.0,
            0.7056753439610376,
            0.0498,
            0.7065688631864803,
            0.049619230101959844,
        ),
    ] {
        assert!((pzs_cont.discount_factor(t) - df_c).abs() < 1e-14);
        assert!((pzs_cont.zero_rate(t) - zr_c).abs() < 1e-14);
        assert!((pzs_semi.discount_factor(t) - df_s).abs() < 1e-14);
        assert!((pzs_semi.zero_rate(t) - zr_s).abs() < 1e-14);
    }

    // Linear extrapolation option vs Flat extrapolation option
    let times = pzs_cont.times().to_vec();
    let pzs_lin =
        PiecewiseZeroSpreadedCurve::try_continuous(&base, times.clone(), spreads, false).unwrap();
    let slope_right = (0.0080 - 0.0110) / (times[2] - times[1]);
    assert!(
        (pzs_lin.zero_rate(7.0) - (base.zero_rate(7.0) + 0.0080 + slope_right * (7.0 - times[2])))
            .abs()
            < 1e-15
    );

    // Analytic instantaneous_forward == -d/dt ln D(t) in interior & extrapolated regions
    let dt = 1e-5;
    for curve in [&pzs_cont, &pzs_semi, &pzs_lin] {
        for t in [0.35, 1.25, 3.5, 7.0] {
            let num_fwd = -(curve.discount_factor(t + dt).ln()
                - curve.discount_factor(t - dt).ln())
                / (2.0 * dt);
            assert!((curve.instantaneous_forward(t) - num_fwd).abs() < 1e-9);
        }
    }

    // Exact Dual & Dual2 sensitivities wrt EVERY spread pillar (portfolio of DFs across buckets)
    let eval_dual = |s: [Dual<3>; 3]| {
        let b = sample_zero_curve(ref_date, Dual::<3>::from_f64(0.0));
        let c = PiecewiseZeroSpreadedCurve::try_new(
            b,
            times.clone(),
            s.to_vec(),
            Compounding::Compounded(Frequency::Semiannual),
            SpreadExtrapolation::Flat,
        )
        .unwrap();
        c.discount_factor(0.25) + c.discount_factor(1.25) + c.discount_factor(4.0)
    };
    let d1 = eval_dual([
        Dual::variable(0.0050, 0),
        Dual::variable(0.0110, 1),
        Dual::variable(0.0080, 2),
    ]);
    assert!(d1.d.iter().all(|g| g.abs() > 1e-3));

    assert_fd_hessian(
        [0.0050, 0.0110, 0.0080],
        2e-5,
        |s| {
            let b = sample_zero_curve(ref_date, 0.0);
            let c = PiecewiseZeroSpreadedCurve::try_new(
                b,
                times.clone(),
                s.to_vec(),
                Compounding::Compounded(Frequency::Semiannual),
                SpreadExtrapolation::Flat,
            )
            .unwrap();
            c.discount_factor(0.25) + c.discount_factor(1.25) + c.discount_factor(4.0)
        },
        |s| {
            let b = sample_zero_curve(ref_date, Dual2::from_f64(0.0));
            let c = PiecewiseZeroSpreadedCurve::try_new(
                b,
                times.clone(),
                s.to_vec(),
                Compounding::Compounded(Frequency::Semiannual),
                SpreadExtrapolation::Flat,
            )
            .unwrap();
            c.discount_factor(0.25) + c.discount_factor(1.25) + c.discount_factor(4.0)
        },
        5e-8,
        1e-5,
    );
}

#[test]
fn forward_spreaded_curve_constant_and_piecewise_integral_identities() {
    let ref_date = d(2024, 6, 9);
    let base = sample_zero_curve(ref_date, 0.0_f64);

    // Constant instantaneous forward spread matches QuantLib::ForwardSpreadedTermStructure
    let fs_const = ForwardSpreadedCurve::try_new(&base, 0.0125).unwrap();
    assert!((fs_const.discount_factor(4.0) - 0.8105842459701871).abs() < 1e-15);
    assert!((fs_const.zero_rate(4.0) - 0.0525).abs() < 1e-15);
    assert!((fs_const.instantaneous_forward(4.0) - 0.0565).abs() < 1e-15);

    // Piecewise-constant forward spread: D(t) == D_base(t) * exp(-int_0^t s(u) du)
    let knots = vec![1.0, 3.0, 5.0];
    let spreads = vec![0.004, 0.009, 0.006];
    let fs_pw = ForwardSpreadedCurve::try_piecewise_constant(&base, knots.clone(), spreads.clone())
        .unwrap();

    // At t = 4.2: integral = 1.0 * 0.004 + 2.0 * 0.009 + 1.2 * 0.006 = 0.0292
    let expected_int = 1.0 * 0.004 + 2.0 * 0.009 + 1.2 * 0.006;
    assert!((fs_pw.integrated_spread(4.2) - expected_int).abs() < 1e-16);
    assert!(
        (fs_pw.discount_factor(4.2) - base.discount_factor(4.2) * (-expected_int).exp()).abs()
            < 1e-15
    );
    assert!(
        (fs_pw.instantaneous_forward(4.2) - (base.instantaneous_forward(4.2) + 0.006)).abs()
            < 1e-15
    );

    // Check ForwardFlat and Linear modes satisfy -d/dt ln D(t) == instantaneous_forward(t) away from knots
    let dt = 1e-5;
    for mode in [
        ForwardSpreadInterpolation::BackwardFlat,
        ForwardSpreadInterpolation::ForwardFlat,
        ForwardSpreadInterpolation::Linear,
    ] {
        let curve =
            ForwardSpreadedCurve::try_piecewise(&base, knots.clone(), spreads.clone(), mode)
                .unwrap();
        for t in [0.6, 2.3, 4.2, 6.5] {
            let num_fwd = -(curve.discount_factor(t + dt).ln()
                - curve.discount_factor(t - dt).ln())
                / (2.0 * dt);
            assert!((curve.instantaneous_forward(t) - num_fwd).abs() < 1e-9);
            assert!(((-curve.zero_rate(t) * t).exp() - curve.discount_factor(t)).abs() < 1e-15);
        }
    }

    // Dual2 sensitivities wrt piecewise-constant forward spread buckets
    assert_fd_hessian(
        [0.004, 0.009, 0.006],
        2e-5,
        |s| {
            let b = sample_zero_curve(ref_date, 0.0);
            ForwardSpreadedCurve::try_piecewise_constant(b, knots.clone(), s.to_vec())
                .unwrap()
                .discount_factor(4.2)
        },
        |s| {
            let b = sample_zero_curve(ref_date, Dual2::from_f64(0.0));
            ForwardSpreadedCurve::try_piecewise_constant(b, knots.clone(), s.to_vec())
                .unwrap()
                .discount_factor(4.2)
        },
        5e-8,
        1e-5,
    );
}

#[test]
fn zero_quanto_shift_retains_the_dividend_pillar_and_tiny_yields() {
    let c = Dual2::<1>::from_value;
    let quote = Dual2::variable(1e-200, 0);
    let dividend = DiscountCurve::new(Date(0), vec![1.], vec![quote]);
    let equal = FlatForwardCurve::new(Date(0), c(0.03));
    let quanto =
        QuantoYieldCurve::try_with_rates(&dividend, &equal, &equal, c(0.), c(0.2), c(0.12))
            .unwrap();
    let df = quanto.discount_factor(1.);
    assert_eq!((df.val, df.d1, df.d2), (quote.val, quote.d1, quote.d2));
    let tiny = FlatForwardCurve::new(Date(0), 1e-20);
    let rate = FlatForwardCurve::new(Date(0), 0.03);
    let quanto = QuantoYieldCurve::try_with_rates(tiny, &rate, &rate, 0., 0.2, 0.12).unwrap();
    assert_eq!(quanto.zero_rate(1.), 1e-20);
    assert_eq!(quanto.instantaneous_forward(1.), 1e-20);
}

#[test]
fn short_positive_rate_and_spread_knots_remain_distinct() {
    let base = ZeroCurve::new(Date(0), vec![1e-15, 2e-15], vec![0.01, 0.02]);
    let adapter = PiecewiseZeroSpreadedCurve::try_continuous(
        &base,
        vec![1e-15, 1.5e-15, 2e-15],
        vec![0.; 3],
        true,
    )
    .unwrap();
    assert_eq!(adapter.integration_knots(), &[1e-15, 1.5e-15, 2e-15]);
    assert_eq!(adapter.zero_rate(2e-15), 0.02);
    let implied = ImpliedYieldCurve::try_new(&base, Date(0), DayCounter::Act365Fixed).unwrap();
    assert_eq!(implied.zero_rate(2e-15), 0.02);

    // Not all short simple rates have a small integrated spread.
    let spread = ZeroSpreadedCurve::try_new(
        FlatForwardCurve::new(Date(0), 0.),
        1e15,
        Compounding::Simple,
    )
    .unwrap();
    assert!((spread.zero_rate(1e-15) * 1e-15 - 2_f64.ln()).abs() < 2e-16);
}

#[test]
fn short_forward_spread_buckets_integrate_only_their_own_quotes() {
    let base = FlatForwardCurve::new(Date(0), Dual2::<3>::from_value(0.));
    for (mode, weight) in [
        (ForwardSpreadInterpolation::ForwardFlat, [2., 0.5, 0.]),
        (ForwardSpreadInterpolation::BackwardFlat, [1., 1., 0.5]),
        (ForwardSpreadInterpolation::Linear, [1.5, 0.875, 0.125]),
    ] {
        let t = 2_f64.powi(-50);
        let curve = ForwardSpreadedCurve::try_piecewise(
            &base,
            vec![t, 2. * t, 3. * t],
            (0..3).map(|i| Dual2::variable((i + 1) as f64, i)).collect(),
            mode,
        )
        .unwrap();
        let integrated = curve.integrated_spread(2.5 * t);
        assert_eq!(integrated.d1, weight.map(|w| w * t));
        let z = curve.zero_rate(2.5 * t);
        assert!((z.val - integrated.val / (2.5 * t)).abs() < 1e-15);
        for (dz, w) in z.d1.into_iter().zip(weight) {
            assert!((dz - w / 2.5).abs() <= f64::EPSILON * dz.abs());
        }
    }
}

#[test]
fn last_liquid_point_must_be_a_representable_date() {
    let curve = FlatForwardCurve::new(Date::MAX.add_days(-1), 0.);
    let ufr = UltimateForwardCurve::try_from_period(
        &curve,
        Period::Days(2),
        None,
        0.04,
        0.12,
        &DayCounter::Act365Fixed,
    );
    assert!(matches!(
        ufr,
        Err(YieldAdapterError::Time(ql_time::TimeError::OutOfRange))
    ));
}

#[test]
fn quanto_yield_curve_pure_and_three_curve_match_cpp_quantlib() {
    let ref_date = d(2024, 6, 9);
    let div = sample_zero_curve(ref_date, 0.0_f64);
    let rf_dom = FlatForwardCurve::new(ref_date, 0.045);
    let rf_for = FlatForwardCurve::new(ref_date, 0.020);

    // 1. Pure quanto dividend shift: r_q(t) = r_div(t) + rho * sigma_s * sigma_fx
    let quanto_pure = QuantoYieldCurve::try_new(&div, -0.35, 0.22, 0.12).unwrap();
    assert!((quanto_pure.discount_factor(2.5) - 0.9294614003587753).abs() < 1e-15);
    assert!((quanto_pure.zero_rate(2.5) - 0.029259999999999963).abs() < 1e-15);

    // 2. Full 3-curve QuantLib QuantoTermStructure
    let quanto_full =
        QuantoYieldCurve::try_with_rates(&div, &rf_dom, &rf_for, -0.35, 0.22, 0.12).unwrap();
    assert!((quanto_full.discount_factor(2.5) - 0.8731481808779396).abs() < 1e-15);
    assert!((quanto_full.zero_rate(2.5) - 0.05425999999999994).abs() < 1e-15);

    // Dual2 joint sensitivities wrt (rho, sigma_s, sigma_fx) including mixed partials!
    assert_fd_hessian(
        [-0.35, 0.22, 0.12],
        2e-5,
        |[rho, ss, sfx]| {
            let q = sample_zero_curve(ref_date, 0.0);
            QuantoYieldCurve::try_new(q, rho, ss, sfx)
                .unwrap()
                .discount_factor(2.5)
        },
        |[rho, ss, sfx]| {
            let q = sample_zero_curve(ref_date, Dual2::from_f64(0.0));
            QuantoYieldCurve::try_new(q, rho, ss, sfx)
                .unwrap()
                .discount_factor(2.5)
        },
        5e-8,
        1e-5,
    );
}

#[test]
fn ultimate_forward_curve_continuity_convergence_and_cpp_parity() {
    let ref_date = d(2024, 6, 9);
    let base = sample_zero_curve(ref_date, 0.0_f64);

    // 1. Smooth Smith-Wilson / EIOPA UFR curve (llp = 15Y, ufr = 3.8%, alpha = 0.12)
    let ufr = UltimateForwardCurve::try_new(&base, 15.0, 0.038, 0.12).unwrap();
    for (t, df_want, zr_want) in [
        (10.0, 0.6505090947233166, 0.043),
        (15.0, 0.520742292353521, 0.0435),
        (30.0, 0.28049737897320925, 0.04237302993956913),
        (50.0, 0.13003409530300664, 0.04079917182704278),
        (100.0, 0.01943205678461386, 0.03940831165064743),
    ] {
        assert!((ufr.discount_factor(t) - df_want).abs() < 1e-14);
        assert!((ufr.zero_rate(t) - zr_want).abs() < 1e-14);
    }

    // 2. Explicit LLFR / Period constructor matching QuantLib DNB UltimateForwardTermStructure
    let ufr_dnb = UltimateForwardCurve::try_from_period(
        &base,
        Period::Days(7300),
        Some(0.029),
        0.038,
        0.10,
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    for (t, df_want, zr_want) in [
        (20.0, 0.4147829116815814, 0.044),
        (30.0, 0.30025920830326436, 0.04010363832351432),
        (60.0, 0.09909776335272981, 0.03852747345833309),
    ] {
        assert!((ufr_dnb.discount_factor(t) - df_want).abs() < 1e-14);
        assert!((ufr_dnb.zero_rate(t) - zr_want).abs() < 1e-14);
    }

    // 3. Continuity of DF, zero rate, AND instantaneous forward rate across LLP (including Horner region!)
    let smooth_base = DiscountCurve::new(
        ref_date,
        vec![5.0, 10.0, 20.0, 25.0],
        vec![
            (-0.035_f64 * 5.0).exp(),
            (-0.039_f64 * 10.0).exp(),
            (-0.042_f64 * 20.0).exp(),
            (-0.043_f64 * 25.0).exp(),
        ],
    );
    let sw = UltimateForwardCurve::try_new(&smooth_base, 15.0, 0.036, 0.15).unwrap();
    let eps = 1e-9;
    assert!((sw.discount_factor(15.0 - eps) - sw.discount_factor(15.0 + eps)).abs() < 1e-10);
    assert!((sw.zero_rate(15.0 - eps) - sw.zero_rate(15.0 + eps)).abs() < 1e-10);
    assert!((sw.instantaneous_forward(15.0 - eps) - sw.instantaneous_forward(15.0)).abs() < 1e-14);
    assert!((sw.instantaneous_forward(15.0 + eps) - sw.instantaneous_forward(15.0)).abs() < 1e-9);

    // 4. Asymptotic convergence to UFR as t -> infinity:
    // t * (z(t) - ufr) -> llp * (z(llp) - ufr) + (llfr - ufr) / alpha
    assert!((sw.instantaneous_forward(250.0) - 0.036).abs() < 1e-15);
    assert!((sw.zero_rate(20_000.0) - 0.036).abs() < 1e-5);
    let asymp_const = 15.0 * (smooth_base.zero_rate(15.0) - 0.036) + (sw.llfr() - 0.036) / 0.15;
    assert!(((sw.zero_rate(1_000.0) - 0.036) * 1_000.0 - asymp_const).abs() < 1e-12);

    // 5. Dual2 sensitivities wrt (base_shift, ufr, alpha) both far from LLP and inside tiny-x Horner branch
    for eval_t in [15.0001, 45.0] {
        assert_fd_hessian(
            [0.0, 0.038, 0.12],
            2e-5,
            |[b_shift, u, a]| {
                let b = sample_zero_curve(ref_date, b_shift);
                UltimateForwardCurve::try_new(b, 15.0, u, a)
                    .unwrap()
                    .discount_factor(eval_t)
            },
            |[b_shift, u, a]| {
                let b = sample_zero_curve(ref_date, b_shift);
                UltimateForwardCurve::try_new(b, 15.0, u, a)
                    .unwrap()
                    .discount_factor(eval_t)
            },
            5e-7,
            1e-5,
        );
    }
}

#[test]
fn market_context_cancels_opposing_carry_without_poisoning_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let c = TapeVar::from_f64;
    for r in [-800., -710., 0.03, 710., 800.] {
        let _guard = TapeScope::guard();
        let (rate, dividend, spread) =
            TapeScope::with_active(|t| (t.input(r), t.input(r), t.input(-r)));
        let ctx = MarketContext::new()
            .with_discount("rate", Arc::new(FlatForwardCurve::new(Date(0), rate)))
            .with_spot("stock", c(100.))
            .with_dividend_yield("stock", dividend)
            .with_credit_spread("stock", spread);
        let fwd = ctx.equity_forward_price("stock", "rate", 1.).unwrap();
        let risky = ctx.risky_discount_factor("rate", "stock", 1.).unwrap();
        assert!((fwd.val() - 100.).abs() < 1e-12);
        assert!((risky.val() - 1.).abs() < 1e-13);
        let df = TapeScope::gradient_from(fwd);
        assert!((df.gradient(rate) - 100.).abs() < 1e-12);
        assert!((df.gradient(dividend) + 100.).abs() < 1e-12);
        let dr = TapeScope::gradient_from(risky);
        assert!((dr.gradient(rate) + 1.).abs() < 1e-12);
        assert!((dr.gradient(spread) + 1.).abs() < 1e-12);
        assert!(TapeScope::with_active(|t| t
            .ops
            .iter()
            .all(|op| op.w_lhs.is_finite() && op.w_rhs.is_finite())));
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            ctx.equity_forward_price("stock", "rate", f64::NAN)
                .is_none()
        );
        assert!(
            ctx.risky_discount_factor("rate", "stock", f64::INFINITY)
                .is_none()
        );
        let invalid = ctx
            .with_credit_spread("stock", c(f64::INFINITY))
            .with_dividend_yield("stock", c(f64::INFINITY));
        assert!(invalid.equity_forward_price("stock", "rate", 1.).is_none());
        assert!(invalid.risky_discount_factor("rate", "stock", 1.).is_none());
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
    }

    for r in [-800_f64, 800.] {
        let ctx = MarketContext::new()
            .with_discount("rate", Arc::new(FlatForwardCurve::new(Date(0), r)))
            .with_spot("stock", (-r / 2.).exp());
        let fwd = ctx.equity_forward_price("stock", "rate", 1.).unwrap();
        assert!((fwd / (r / 2.).exp() - 1.).abs() < 1e-12);
    }
}

#[test]
fn market_context_ad_preserves_overrides_order_and_node_ownership() {
    use ql_ad::TapeScope;
    use ql_curves::{DiscountCurveId, ForwardIndexId};

    let date = d(2025, 1, 2);
    let typed = DiscountCurve::new(date, vec![1., 2.], vec![0.96, 0.92]);
    let replacement = DiscountCurve::new(date, vec![1., 2.], vec![0.95, 0.92]);
    let boxed: Box<dyn YieldTermStructure> = Box::new(typed.clone());
    let shared: Arc<dyn YieldTermStructure> = Arc::new(typed.clone());
    for curve in [&typed as &dyn YieldTermStructure, &&typed, &boxed, &shared] {
        assert_eq!(curve.as_discount_curve(), Some(&typed));
    }
    let context = MarketContext::new()
        .with_discount("Desk", shared)
        .with_forward("First", Arc::new(replacement.clone()))
        .with_forward_curve(ForwardIndexId::UsdSofr, typed.clone())
        .with_discount_curve(DiscountCurveId::UsdSofr, typed.clone())
        .with_discount("UsdSofr", Arc::new(replacement))
        .with_forward("UsdSofr", Arc::new(typed));
    let _guard = TapeScope::guard();
    let ad = context.to_ad();

    let priced = ad.discount("UsdSofr").unwrap().discount_factor(1.);
    assert_eq!(
        priced.val(),
        context.discount("UsdSofr").unwrap().discount_factor(1.)
    );
    assert_eq!(
        ad.curve_store
            .get("discount:UsdSofr")
            .unwrap()
            .discount_factor(1.)
            .val(),
        priced.val()
    );
    assert!(
        ad.named_discount_curves
            .keys()
            .eq(context.named_discount_curves.keys())
    );
    assert!(
        ad.named_forward_curves
            .keys()
            .eq(context.named_forward_curves.keys())
    );
    assert!(ad.curve_store.keys().eq(context.curve_store.keys()));

    let discount_node = ad
        .discount_curve(DiscountCurveId::UsdSofr)
        .unwrap()
        .discounts[0];
    assert_eq!(TapeScope::gradient_from(priced).gradient(discount_node), 0.);
    let before = TapeScope::with_active(|t| t.len());
    let desk = ad.discount("Desk").unwrap().discount_factor(1.);
    assert_eq!(TapeScope::with_active(|t| t.len()), before + 1);
    assert_eq!(TapeScope::gradient_from(desk).gradient(discount_node), 0.);

    let forward_node = ad.forward_curve(ForwardIndexId::UsdSofr).unwrap().discounts[0];
    for curve in [
        ad.forward("UsdSofr").unwrap(),
        ad.curve_store.get("forward:UsdSofr").unwrap().as_ref(),
    ] {
        let gradient = TapeScope::gradient_from(curve.discount_factor(1.)).gradient(forward_node);
        assert!((gradient - 1.).abs() < 1e-14);
    }
}

#[test]
fn market_context_ad_forwards_custom_knots_and_forward_quotes() {
    struct Quoted;
    impl YieldTermStructure for Quoted {
        fn reference_date(&self) -> Date {
            Date::EPOCH
        }
        fn discount_factor(&self, _: f64) -> f64 {
            1.
        }
        fn zero_rate(&self, _: f64) -> f64 {
            0.
        }
        fn instantaneous_forward(&self, _: f64) -> f64 {
            0.
        }
        fn integration_knots(&self) -> &[f64] {
            &[0.25, 0.75]
        }
        fn forward_rate(&self, _: Date, _: Date, _: DayCounter) -> f64 {
            0.041
        }
    }
    let context = MarketContext::new().with_forward("Desk", Arc::new(Quoted));
    let ad = context.to_ad();
    let curve = ad.forward("Desk").unwrap();
    assert_eq!(curve.integration_knots(), Quoted.integration_knots());
    assert_eq!(
        curve
            .forward_rate(Date::EPOCH, Date::EPOCH.add_days(30), DayCounter::Act360)
            .val(),
        0.041
    );
}

#[test]
fn adapter_composability_and_checked_input_validation() {
    let ref_date = d(2024, 6, 9);
    let base: Arc<dyn YieldTermStructure<f64>> = Arc::new(sample_zero_curve(ref_date, 0.0));

    // Compose Arc<dyn YieldTermStructure> -> ZeroSpreaded -> Implied -> UltimateForward -> MarketContext
    let spreaded = ZeroSpreadedCurve::try_continuous(Arc::clone(&base), 0.005).unwrap();
    let implied =
        ImpliedYieldCurve::try_new(spreaded, ref_date.add_days(365), DayCounter::Act365Fixed)
            .unwrap();
    let ufr = UltimateForwardCurve::try_new(implied, 19.0, 0.037, 0.10).unwrap();
    let ctx = MarketContext::new()
        .with_reference_date(ref_date.add_days(365))
        .with_discount("EUR-UFR", Arc::new(ufr));
    let df_40 = ctx.discount("EUR-UFR").unwrap().discount_factor(40.0);
    assert!(df_40.is_finite() && df_40 > 0.0 && df_40 < 1.0);

    // Strict input validation checks across all 6 adapters
    assert_eq!(
        ImpliedYieldCurve::try_new(&base, ref_date.add_days(-1), DayCounter::Act365Fixed)
            .unwrap_err(),
        YieldAdapterError::ReferenceDateBeforeBase {
            base: ref_date,
            implied: ref_date.add_days(-1),
        }
    );
    assert_eq!(
        ZeroSpreadedCurve::try_continuous(&base, f64::NAN).unwrap_err(),
        YieldAdapterError::NonFiniteInput
    );
    assert_eq!(
        ZeroSpreadedCurve::try_new(&base, 0.01, Compounding::Compounded(Frequency::NoFrequency))
            .unwrap_err(),
        YieldAdapterError::InvalidCompounding
    );
    assert_eq!(
        ZeroSpreadedCurve::try_new(&base, -2.5, Compounding::Compounded(Frequency::Annual))
            .unwrap_err(),
        YieldAdapterError::NonPositiveCompoundingBase
    );
    assert_eq!(
        PiecewiseZeroSpreadedCurve::try_continuous(&base, vec![], vec![], true).unwrap_err(),
        YieldAdapterError::EmptyPillars
    );
    assert_eq!(
        PiecewiseZeroSpreadedCurve::try_continuous(&base, vec![1.0, 1.0], vec![0.01, 0.02], true)
            .unwrap_err(),
        YieldAdapterError::NonIncreasingTimes
    );
    assert_eq!(
        ForwardSpreadedCurve::try_piecewise_constant(&base, vec![-0.1], vec![0.01]).unwrap_err(),
        YieldAdapterError::InvalidPillarTime
    );
    assert_eq!(
        QuantoYieldCurve::try_new(&base, 1.2, 0.2, 0.1).unwrap_err(),
        YieldAdapterError::InvalidCorrelation
    );
    assert_eq!(
        QuantoYieldCurve::try_new(&base, -0.3, -0.01, 0.1).unwrap_err(),
        YieldAdapterError::NegativeVolatility
    );
    let other_ref = FlatForwardCurve::new(ref_date.add_days(1), 0.03);
    assert!(matches!(
        QuantoYieldCurve::try_with_rates(&base, &other_ref, &other_ref, 0.0, 0.2, 0.1),
        Err(YieldAdapterError::ReferenceDateMismatch { .. })
    ));
    assert_eq!(
        UltimateForwardCurve::try_new(&base, 0.0, 0.038, 0.1).unwrap_err(),
        YieldAdapterError::InvalidLastLiquidPoint
    );
    assert_eq!(
        UltimateForwardCurve::try_new(&base, 20.0, 0.038, 0.0).unwrap_err(),
        YieldAdapterError::NonPositiveAlpha
    );
    assert_eq!(
        UltimateForwardCurve::try_from_period(
            &base,
            Period::Years(0),
            None,
            0.038,
            0.1,
            &DayCounter::Act365Fixed
        )
        .unwrap_err(),
        YieldAdapterError::InvalidLastLiquidPoint
    );
}

#[test]
fn spliced_shifted_and_composite_zero_curves_match_cpp_quantlib_and_dual2() {
    use ql_ad::TapeScope;
    use ql_curves::{CompositeZeroCurve, ShiftedYieldCurve, SplicedYieldCurve};

    let ref_date = d(2024, 6, 9);
    let curve1 = sample_zero_curve(ref_date, 0.0_f64);
    let times2 = vec![90.0 / 365.0, 180.0 / 365.0, 1.0, 2.0, 5.0, 10.0, 20.0];
    let rates2 = vec![0.010, 0.012, 0.014, 0.016, 0.019, 0.021, 0.022];
    let curve2 = ZeroCurve::new(ref_date, times2.clone(), rates2.clone());

    // 1. SplicedYieldCurve (same reference date, switch_time = 2.0) against C++ QuantLib 156c70ecb
    let spliced = SplicedYieldCurve::try_new(&curve1, &curve2, 2.0).unwrap();
    assert!((spliced.zero_rate(0.0) - curve1.zero_rate(0.0)).abs() < 1e-15);
    for (t, exp_df, exp_zr) in [
        (0.5, 0.9841073717307068, 0.032040540540540834),
        (1.5, 0.946721798820598, 0.0365),
        (2.0, 0.9268162065593822, 0.038),
        (3.5, 0.9000994695884159, 0.030071428571428582),
        (7.5, 0.8236579042685769, 0.025866666666666652),
        (15.0, 0.6931561364825549, 0.024433333333333324),
    ] {
        assert!((spliced.discount_factor(t) - exp_df).abs() < 1e-14);
        assert!((spliced.zero_rate(t) - exp_zr).abs() < 1e-14);
    }
    // Continuity right across switch_time = 2.0
    assert!(
        (spliced.discount_factor(2.0 - 1e-12) - spliced.discount_factor(2.0 + 1e-12)).abs() < 1e-13
    );

    // SplicedYieldCurve with offset reference date on curve2 (QuantLib testSpliced)
    let flat1 = FlatForwardCurve::new(ref_date, 0.03);
    let flat2 = FlatForwardCurve::new(ref_date.add_days(365), 0.05);
    let spliced_off = SplicedYieldCurve::try_from_switch_date(
        &flat1,
        &flat2,
        ref_date.add_days(730),
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    for (t, exp_df, exp_zr) in [
        (0.5, 0.9851119396030628, 0.03),
        (2.0, 0.9417645335842487, 0.03),
        (3.5, 0.8737159116880345, 0.038571428571428534),
    ] {
        assert!((spliced_off.discount_factor(t) - exp_df).abs() < 1e-14);
        assert!((spliced_off.zero_rate(t) - exp_zr).abs() < 1e-14);
    }
    assert!((spliced_off.instantaneous_forward(1.5) - 0.03).abs() < 1e-15);
    assert!((spliced_off.instantaneous_forward(2.5) - 0.05).abs() < 1e-15);

    // 2. ShiftedYieldCurve against C++ QuantLib ShiftedYieldTermStructure (distinct from ImpliedYieldCurve)
    let shifted_ref = ref_date.add_days(365);
    let shifted = ShiftedYieldCurve::try_new(&curve1, shifted_ref).unwrap();
    let implied =
        ImpliedYieldCurve::try_new(&curve1, shifted_ref, DayCounter::Act365Fixed).unwrap();
    assert_eq!(shifted.reference_date(), shifted_ref);
    assert!((shifted.discount_factor(0.0) - 1.0).abs() < 1e-16);
    assert!((shifted.zero_rate(0.0) - curve1.zero_rate(0.0)).abs() < 1e-15);
    for (t, exp_df, exp_zr) in [
        (0.5, 0.9841073717307068, 0.032040540540540834),
        (2.5, 0.9082369284518238, 0.0385),
        (8.0, 0.7134806230766728, 0.0422),
    ] {
        assert!((shifted.discount_factor(t) - exp_df).abs() < 1e-14);
        assert!((shifted.zero_rate(t) - exp_zr).abs() < 1e-14);
    }
    // Distinct from ImpliedYieldCurve on non-flat curves
    assert!((shifted.discount_factor(2.5) - implied.discount_factor(2.5)).abs() > 1e-3);

    // 3. CompositeZeroCurve against C++ QuantLib CompositeZeroYieldStructure
    let comp_add = CompositeZeroCurve::try_new(&curve1, &curve2, |z1, z2| z1 + z2).unwrap();
    let comp_sub_semi = CompositeZeroCurve::try_with_compounding(
        &curve1,
        &curve2,
        |r1, r2| r1 - r2,
        Compounding::Compounded(Frequency::Semiannual),
    )
    .unwrap();
    assert!((comp_add.discount_factor(0.0) - 1.0).abs() < 1e-16);
    assert!(
        (comp_add.zero_rate(0.0) - (curve1.zero_rate(0.0) + curve2.zero_rate(0.0))).abs() < 1e-15
    );
    assert!((comp_sub_semi.discount_factor(0.0) - 1.0).abs() < 1e-16);
    for (t, df_add, zr_add, df_sub, zr_sub) in [
        (
            0.5,
            0.9782071869528684,
            0.044067567567567904,
            0.9899836897065206,
            0.020133622066270025,
        ),
        (
            2.5,
            0.8715343499971578,
            0.055,
            0.9460563836299188,
            0.02218124382424182,
        ),
        (
            7.5,
            0.6281351051896409,
            0.062,
            0.8464965951052146,
            0.02221987996508083,
        ),
    ] {
        assert!((comp_add.discount_factor(t) - df_add).abs() < 1e-14);
        assert!((comp_add.zero_rate(t) - zr_add).abs() < 1e-14);
        assert!((comp_sub_semi.discount_factor(t) - df_sub).abs() < 1e-14);
        assert!((comp_sub_semi.zero_rate(t) - zr_sub).abs() < 1e-14);
    }

    let dt = 1e-5;
    for t in [0.35, 1.5, 2.5, 7.5] {
        let num_f = -(comp_sub_semi.discount_factor(t + dt).ln()
            - comp_sub_semi.discount_factor(t - dt).ln())
            / (2.0 * dt);
        assert!((comp_sub_semi.instantaneous_forward(t) - num_f).abs() < 1e-9);
    }

    // Dual2 joint Hessian across Spliced + CompositeZero + Shifted adapters
    assert_fd_hessian(
        [0.0, 0.0],
        2e-5,
        |[s1, s2]| {
            let c1 = sample_zero_curve(ref_date, s1);
            let c2 = ZeroCurve::new(
                ref_date,
                times2.clone(),
                rates2.iter().map(|&r| r + s2).collect(),
            );
            let sp = SplicedYieldCurve::try_new(&c1, &c2, 2.0).unwrap();
            let cz = CompositeZeroCurve::try_new(&c1, &c2, |a, b| a * 0.7 + b * 0.3).unwrap();
            let sh = ShiftedYieldCurve::try_new(&sp, shifted_ref).unwrap();
            sh.discount_factor(4.2) + cz.discount_factor(3.1)
        },
        |[s1, s2]| {
            let c1 = sample_zero_curve(ref_date, s1);
            let c2 = ZeroCurve::new(
                ref_date,
                times2.clone(),
                rates2.iter().map(|&r| Dual2::from_f64(r) + s2).collect(),
            );
            let sp = SplicedYieldCurve::try_new(&c1, &c2, 2.0).unwrap();
            let cz = CompositeZeroCurve::try_new(&c1, &c2, |a, b| a * 0.7 + b * 0.3).unwrap();
            let sh = ShiftedYieldCurve::try_new(&sp, shifted_ref).unwrap();
            sh.discount_factor(4.2) + cz.discount_factor(3.1)
        },
        5e-8,
        1e-5,
    );

    // Tape rollback on validation error
    let guard = TapeScope::guard();
    let v = TapeScope::with_active(|t| t.input(0.03));
    let f1 = FlatForwardCurve::new(ref_date, v);
    let f2 = FlatForwardCurve::new(ref_date.add_days(1), v);
    let len0 = TapeScope::with_active(|t| t.len());
    assert!(SplicedYieldCurve::try_new(&f1, &f2, 1.0).is_err());
    assert!(CompositeZeroCurve::try_new(&f1, &f2, |a, b| a + b).is_err());
    assert_eq!(len0, TapeScope::with_active(|t| t.len()));
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn simple_spreads_fit_short_negative_and_long_positive_quotes() {
    use ql_curves::{DepositInstrument, bootstrap_piecewise_spread_curve_with_conventions};
    let base = FlatForwardCurve::new(Date(0), 0.);
    let short = DepositInstrument::new(Date(0), Date(365), -0.04, DayCounter::Act365Fixed);
    let long = DepositInstrument::new(Date(0), Date(30 * 365), 0.01, DayCounter::Act365Fixed);
    let sys = bootstrap_piecewise_spread_curve_with_conventions(
        &base,
        &[&short, &long],
        Compounding::Simple,
        SpreadExtrapolation::Flat,
    )
    .unwrap();
    // Applying the first spread at 30Y would make the simple growth factor negative.
    for (i, q) in [-0.04, 0.01].into_iter().enumerate() {
        assert!((sys.spreads[i] - q).abs() < 1e-14);
    }
    let (price, delta, gamma) = sys
        .try_value_par_dv01_and_gamma(|vars| sys.to_ad_spread_curve(vars).discount_factor(1.))
        .unwrap();
    assert!((price - 1. / 0.96).abs() < 1e-14);
    assert!((delta[0] + price * price).abs() < 1e-13);
    assert!((gamma[(0, 0)] - 2. * price.powi(3)).abs() < 1e-12);
    assert_eq!(delta[1], 0.);

    // At 20Y the valid 1Y/40Y interpolation differs from either a flat or zero trial tail.
    let base = DiscountCurve::new(Date(0), vec![20., 40.], vec![1., 1.]);
    let short = DepositInstrument::new(Date(0), Date(365), -0.06, DayCounter::Act365Fixed);
    let long = DepositInstrument::new(Date(0), Date(40 * 365), 0.01, DayCounter::Act365Fixed);
    let sys = bootstrap_piecewise_spread_curve_with_conventions(
        &base,
        &[&short, &long],
        Compounding::Simple,
        SpreadExtrapolation::Flat,
    )
    .unwrap();
    assert!((short.par_rate(&sys) - short.quote).abs() < 1e-13);
    assert!((long.par_rate(&sys) - long.quote).abs() < 1e-13);
    assert!(sys.discount_factor(20.) > 0.);
}

#[test]
fn simple_spreads_cannot_cross_a_pole_between_valid_pillars() {
    for (r, times, spreads) in [
        (0., vec![1., 30.], vec![-0.2, 0.1]),
        (0.03, vec![100.], vec![-0.09]),
        (0.03, vec![0., 150.], vec![0., -0.3]),
    ] {
        let base = FlatForwardCurve::new(Date(0), r);
        for (&t, &s) in times.iter().zip(&spreads) {
            assert!(1. + s * t * base.discount_factor(t) > 0.);
        }
        assert!(matches!(
            PiecewiseZeroSpreadedCurve::try_new(
                base,
                times,
                spreads,
                Compounding::Simple,
                SpreadExtrapolation::Flat
            ),
            Err(YieldAdapterError::NonPositiveCompoundingBase)
        ));
    }
}

#[test]
fn nominal_spreads_keep_the_distance_from_the_compounding_pole() {
    use ql_curves::CompositeZeroCurve;
    let m = 12.;
    let comp = Compounding::Compounded(Frequency::Monthly);
    let y = (-12_f64).next_up();
    let s = Dual2::<1>::variable(y, 0);
    let flat = FlatForwardCurve::new(Date::EPOCH, Dual2::from_value(0.));
    let fixed = ZeroSpreadedCurve::try_new(&flat, s, comp).unwrap();
    let composite = CompositeZeroCurve::try_with_compounding(&flat, &flat, |_, _| s, comp).unwrap();
    let piecewise = PiecewiseZeroSpreadedCurve::try_new(
        &flat,
        vec![0., 0.1, 0.2],
        vec![s, s, s + 0.01],
        comp,
        SpreadExtrapolation::Flat,
    )
    .unwrap();
    let z = m * ((m + y) / m).ln();
    for r in [
        fixed.zero_rate(0.1),
        fixed.instantaneous_forward(0.1),
        composite.zero_rate(0.1),
        piecewise.zero_rate(0.1),
    ] {
        assert!((r.val - z).abs() < 1e-12);
        assert!((r.d1[0] * (m + y) - m).abs() < 1e-12);
        assert!((r.d2[0][0] * (m + y).powi(2) + m).abs() < 1e-12);
    }
    let forward = piecewise.instantaneous_forward(0.1);
    let slope = piecewise.spread_at(0.2).val - y;
    assert!(((forward.val - z) * (m + y) - slope * m).abs() < 1e-12);
    // At nominal spread −m the whole factor comes from the tiny base zero.
    let base = FlatForwardCurve::new(Date::EPOCH, 1e-18);
    let curve = ZeroSpreadedCurve::try_new(&base, -m, comp).unwrap();
    assert!((curve.zero_rate(1.) - m * (1e-18 / m).exp_m1().ln()).abs() < 1e-12);
    assert_eq!(
        ZeroSpreadedCurve::try_new(&base, (-m).next_down(), comp).unwrap_err(),
        YieldAdapterError::NonPositiveCompoundingBase,
    );
}

#[test]
fn constant_and_periodic_spreads_check_interior_compounding_factors() {
    // At t = 1/r the simple factor reaches 1+s/(er), below zero.
    let base = DiscountCurve::new(Date(0), vec![100.], vec![(-3_f64).exp()]);
    assert_eq!(
        ZeroSpreadedCurve::try_new(base, -0.09, Compounding::Simple).unwrap_err(),
        YieldAdapterError::NonPositiveCompoundingBase
    );
    // exp(z(t)) + s(t) is positive at both ends but negative at t=1.5.
    let base = ZeroCurve::new(Date(0), vec![1., 2.], vec![0., 2.]);
    assert_eq!(
        PiecewiseZeroSpreadedCurve::try_new(
            base,
            vec![0., 1., 2.],
            vec![0., -0.99, -7.3],
            Compounding::Compounded(Frequency::Annual),
            SpreadExtrapolation::Flat,
        )
        .unwrap_err(),
        YieldAdapterError::NonPositiveCompoundingBase
    );
}

#[test]
fn spread_jacobian_uses_direct_quote_derivative_without_retained_evaluator() {
    use ql_curves::{SingleCurveHelper, bootstrap_piecewise_spread_curve};
    struct Scaled(bool);
    impl SingleCurveHelper for Scaled {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            1.
        }
        fn quote_value(&self) -> f64 {
            0.05
        }
        fn residual_curve(&self, c: &DiscountCurve) -> f64 {
            self.residual_yts(c).unwrap()
        }
        fn residual_yts(&self, c: &dyn YieldTermStructure) -> Option<f64> {
            Some(2. * (c.zero_rate(1.) - self.quote_value()))
        }
        fn residual_yts_dual(&self, c: &dyn YieldTermStructure<Dual<1>>) -> Option<Dual<1>> {
            Some((c.zero_rate(1.) - self.quote_value()) * 2.)
        }
        fn residual_yts_jet2(
            &self,
            c: &dyn YieldTermStructure<Dual2<2>>,
            q: Dual2<2>,
        ) -> Option<Dual2<2>> {
            let mut r = (c.zero_rate(1.) - q) * 2.;
            if self.0 {
                r.d1[0] = f64::NAN;
            }
            Some(r)
        }
    }
    let base = FlatForwardCurve::new(Date(0), 0.03);
    let sys = bootstrap_piecewise_spread_curve(&base, &[&Scaled(false)]).unwrap();
    let (_, delta) = sys.try_value_and_par_dv01(|v| v[0]).unwrap();
    assert_eq!(delta, [1.]);
    assert!(sys.try_value_par_dv01_and_gamma(|v| v[0]).is_err());
    assert!(bootstrap_piecewise_spread_curve(&base, &[&Scaled(true)]).is_err());
}

#[test]
fn spread_snapshot_rejects_replaced_base_and_conventions_before_pricing() {
    use ql_curves::{
        DepositInstrument, PiecewiseSpreadYieldCurve, bootstrap_piecewise_spread_curve,
    };
    let dep = DepositInstrument::new(Date(0), Date(365), 0.06, DayCounter::Act365Fixed);
    let base = FlatForwardCurve::new(Date(0), 0.03);
    let original = bootstrap_piecewise_spread_curve(base.clone(), &[&dep]).unwrap();
    let mut sys = original.clone();
    assert!(sys.matches_snapshot());
    for (market, comp, extrapolation) in [
        (
            FlatForwardCurve::new(Date(0), 0.09),
            sys.compounding,
            sys.extrapolation,
        ),
        (
            FlatForwardCurve::new(Date(7), 0.03),
            sys.compounding,
            sys.extrapolation,
        ),
        (base.clone(), Compounding::Simple, sys.extrapolation),
        (base, sys.compounding, SpreadExtrapolation::Linear),
    ] {
        sys.curve = PiecewiseSpreadYieldCurve::try_new(
            market,
            sys.times.clone(),
            sys.spreads.clone(),
            comp,
            extrapolation,
        )
        .unwrap();
        assert!(!sys.matches_snapshot());
        assert!(
            sys.try_value_and_par_dv01(|_| panic!("stale pricer called"))
                .is_err()
        );
        assert!(
            sys.try_value_par_dv01_and_gamma(|_| panic!("stale pricer called"))
                .is_err()
        );
    }
    sys.curve = original.curve.clone();
    assert!(sys.matches_snapshot());
}

#[test]
fn spread_snapshot_checks_live_base_pillars_and_reference_date() {
    use ql_curves::{DepositInstrument, bootstrap_piecewise_spread_curve};
    use std::sync::RwLock;
    struct Live(RwLock<FlatForwardCurve>);
    impl YieldTermStructure for Live {
        fn reference_date(&self) -> Date {
            self.0.read().unwrap().reference_date
        }
        fn discount_factor(&self, t: f64) -> f64 {
            self.0.read().unwrap().discount_factor(t)
        }
        fn zero_rate(&self, _: f64) -> f64 {
            self.0.read().unwrap().rate
        }
        fn instantaneous_forward(&self, t: f64) -> f64 {
            self.zero_rate(t)
        }
    }
    let dep = DepositInstrument::new(Date(0), Date(365), 0.06, DayCounter::Act365Fixed);
    let market = Live(RwLock::new(FlatForwardCurve::new(Date(0), 0.03)));
    let sys = bootstrap_piecewise_spread_curve(&market, &[&dep]).unwrap();
    for (date, rate, expected) in [(0, 0.09, false), (1, 0.03, false), (0, 0.03, true)] {
        *market.0.write().unwrap() = FlatForwardCurve::new(Date(date), rate);
        assert_eq!(sys.matches_snapshot(), expected);
        assert_eq!(sys.try_value_and_par_dv01(|v| v[0]).is_ok(), expected);
    }
}

#[test]
fn piecewise_spread_yield_curve_bootstrap_and_par_quote_sensitivities_match_rebuilds() {
    use ql_curves::{
        CalibrationHelper, DepositInstrument, OisSwapInstrument, PiecewiseSpreadYieldCurve,
        SingleCurveHelper, bootstrap_piecewise_spread_curve,
        bootstrap_piecewise_spread_curve_with_conventions,
    };

    let ref_date = d(2024, 6, 9);
    // Rich 7-pillar base curve so intermediate coupon dates exercise base-curve shape between spread pillars!
    let base = Arc::new(sample_zero_curve(ref_date, 0.0_f64));

    let q_init = [0.0385, 0.0445, 0.0490, 0.0525];
    let build_sys = |qs: [f64; 4]| {
        let dep6m = DepositInstrument::new(
            ref_date,
            ref_date.add_days(180),
            qs[0],
            DayCounter::Act365Fixed,
        );
        let sw2y = OisSwapInstrument {
            start: ref_date,
            end: ref_date.add_days(730),
            fixed_rate: qs[1],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        };
        let sw5y = OisSwapInstrument {
            start: ref_date,
            end: ref_date.add_days(1825),
            fixed_rate: qs[2],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        };
        let sw10y = OisSwapInstrument {
            start: ref_date,
            end: ref_date.add_days(3650),
            fixed_rate: qs[3],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        };
        let helpers: [&dyn SingleCurveHelper; 4] = [&dep6m, &sw2y, &sw5y, &sw10y];
        let sys = bootstrap_piecewise_spread_curve(Arc::clone(&base), &helpers).unwrap();
        // Exact repricing of every instrument on the calibrated PiecewiseSpreadYieldCurve!
        assert!(dep6m.residual(&sys.curve).abs() < 1e-13);
        assert!(sw2y.residual(&sys.curve).abs() < 1e-13);
        assert!(sw5y.residual(&sys.curve).abs() < 1e-13);
        assert!(sw10y.residual(&sys.curve).abs() < 1e-13);
        sys
    };

    let sys = build_sys(q_init);
    // Rebuilding from calibrated spread pillars reproduces discount factors identically
    let rebuilt =
        PiecewiseSpreadYieldCurve::try_continuous(&base, sys.times.clone(), sys.spreads.clone())
            .unwrap();
    for t in [0.25, 0.5, 1.3, 3.7, 7.5, 14.0] {
        assert!((sys.discount_factor(t) - rebuilt.discount_factor(t)).abs() < 1e-15);
    }

    // Off-pillar portfolio holding valued on the calibrated spread curve: compare DV01 and Gamma
    // against full recalibration finite differences!
    let notional = 1_000_000.0;
    let eval_holding_f64 = |qs: [f64; 4]| {
        let s = build_sys(qs);
        notional
            * (s.discount_factor(1.25) - 0.6 * s.discount_factor(3.75)
                + 0.4 * s.discount_factor(7.25))
    };
    let (val, dv01, gamma) = sys
        .try_value_par_dv01_and_gamma(|sp_vars| {
            let ad_sc = sys.to_ad_spread_curve(sp_vars);
            (ad_sc.discount_factor(1.25) - ad_sc.discount_factor(3.75) * 0.6
                + ad_sc.discount_factor(7.25) * 0.4)
                * notional
        })
        .unwrap();
    let f0 = eval_holding_f64(q_init);
    assert!((val - f0).abs() < 1e-9);

    let h = 2e-5;
    for i in 0..4 {
        let mut qp = q_init;
        let mut qm = q_init;
        qp[i] += h;
        qm[i] -= h;
        let fp = eval_holding_f64(qp);
        let fm = eval_holding_f64(qm);
        let fd_g = (fp - fm) / (2.0 * h);
        let fd_hii = (fp - 2.0 * f0 + fm) / (h * h);
        assert!(
            (dv01[i] - fd_g).abs() < 1e-7 * dv01[i].abs().max(1.0),
            "dv01[{i}] mismatch: ad={} fd={}",
            dv01[i],
            fd_g
        );
        assert!(
            (gamma[(i, i)] - fd_hii).abs() < 1e-5 * gamma[(i, i)].abs().max(100.0),
            "gamma[({i},{i})] mismatch: ad={} fd={}",
            gamma[(i, i)],
            fd_hii
        );
        for j in (i + 1)..4 {
            let mut qpp = q_init;
            let mut qpm = q_init;
            let mut qmp = q_init;
            let mut qmm = q_init;
            qpp[i] += h;
            qpp[j] += h;
            qpm[i] += h;
            qpm[j] -= h;
            qmp[i] -= h;
            qmp[j] += h;
            qmm[i] -= h;
            qmm[j] -= h;
            let fd_hij = (eval_holding_f64(qpp) - eval_holding_f64(qpm) - eval_holding_f64(qmp)
                + eval_holding_f64(qmm))
                / (4.0 * h * h);
            assert!(
                (gamma[(i, j)] - fd_hij).abs() < 1e-5 * gamma[(i, j)].abs().max(100.0),
                "gamma[({i},{j})] mismatch: ad={} fd={}",
                gamma[(i, j)],
                fd_hij
            );
        }
    }

    // Periodic & Linear extrapolation spread calibration also reprices to < 1e-13
    let dep6m = DepositInstrument::new(
        ref_date,
        ref_date.add_days(180),
        0.0385,
        DayCounter::Act365Fixed,
    );
    let sw2y = OisSwapInstrument {
        start: ref_date,
        end: ref_date.add_days(730),
        fixed_rate: 0.0445,
        frequency: Frequency::Annual,
        day_counter: DayCounter::Act365Fixed,
    };
    let sys_semi = bootstrap_piecewise_spread_curve_with_conventions(
        &*base,
        &[&dep6m, &sw2y],
        Compounding::Compounded(Frequency::Semiannual),
        SpreadExtrapolation::Linear,
    )
    .unwrap();
    assert!(dep6m.residual(&sys_semi.curve).abs() < 1e-13);
    assert!(sw2y.residual(&sys_semi.curve).abs() < 1e-13);

    // SplicedYieldCurve::zero_rate(0.0) when switch_time == 0.0 and offset < 0.0
    // equals lim_{t -> 0^+} z(t) == curve2.instantaneous_forward(-offset)
    let ref1 = Date::from_ymd(2025, 7, 2).unwrap();
    let ref2 = Date::from_ymd(2025, 1, 2).unwrap();
    let c1 = FlatForwardCurve::new(ref1, 0.03);
    let c2 = ZeroCurve::new(ref2, vec![0.5, 1.5], vec![0.02, 0.06]);
    let spliced = ql_curves::SplicedYieldCurve::try_from_switch_date(
        &c1,
        &c2,
        ref1,
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    let z0 = spliced.zero_rate(0.0);
    let f0 = spliced.instantaneous_forward(0.0);
    let z_eps = spliced.zero_rate(1e-7);
    assert!((z0 - f0).abs() < 1e-13, "z0={z0} vs f0={f0}");
    assert!((z0 - z_eps).abs() < 1e-5, "z0={z0} vs z_eps={z_eps}");

    // PiecewiseZeroSpreadedCurve rejects Linear left-wing compounding violation at t = 0
    let flat_base = FlatForwardCurve::new(ref_date, 0.03);
    assert_eq!(
        PiecewiseZeroSpreadedCurve::try_new(
            &flat_base,
            vec![1.0, 2.0],
            vec![-0.6, 0.6],
            Compounding::Compounded(Frequency::Annual),
            SpreadExtrapolation::Linear,
        )
        .unwrap_err(),
        YieldAdapterError::NonPositiveCompoundingBase
    );

    // Fallible yield-adapter constructors roll back TapeScope nodes on Err
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let tv_base = FlatForwardCurve::new(ref_date, r_tv);
    let bad_ufr = TapeScope::with_active(|t| t.input(f64::NAN));
    let len_after_input = TapeScope::with_active(|t| t.len());
    assert!(
        UltimateForwardCurve::try_new(&tv_base, 20.0, TapeVar::from_f64(0.04), bad_ufr,).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_after_input);
    let s0 = TapeScope::with_active(|t| t.input(-0.6));
    let s1 = TapeScope::with_active(|t| t.input(0.6));
    let len_before_pzs = TapeScope::with_active(|t| t.len());
    assert!(
        PiecewiseZeroSpreadedCurve::try_new(
            &tv_base,
            vec![1.0, 2.0],
            vec![s0, s1],
            Compounding::Compounded(Frequency::Annual),
            SpreadExtrapolation::Linear,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_pzs);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn spread_snapshot_observes_off_pillar_base_cash_and_restores_quote_risk() {
    use ql_curves::{OisSwapInstrument, bootstrap_piecewise_spread_curve};
    use std::sync::RwLock;
    struct Live(RwLock<f64>);
    impl YieldTermStructure for Live {
        fn reference_date(&self) -> Date {
            Date::EPOCH
        }
        fn discount_factor(&self, t: f64) -> f64 {
            (-self.zero_rate(t) * t).exp()
        }
        fn zero_rate(&self, t: f64) -> f64 {
            0.03 + t * (2. - t) * *self.0.read().unwrap()
        }
        fn instantaneous_forward(&self, t: f64) -> f64 {
            0.03 + t * (4. - 3. * t) * *self.0.read().unwrap()
        }
    }
    let h = OisSwapInstrument {
        start: Date::EPOCH,
        end: Date::EPOCH.add_days(730),
        fixed_rate: 0.067,
        frequency: Frequency::Annual,
        day_counter: DayCounter::Act365Fixed,
    };
    let market = Live(RwLock::new(0.));
    let sys = bootstrap_piecewise_spread_curve(&market, &[&h]).unwrap();
    let delta = sys.jacobian_ds_dq();
    assert!(delta[(0, 0)].is_finite());
    *market.0.write().unwrap() = 0.1;
    // The two-year discount is unchanged. The earlier coupon uses a new base rate.
    assert!(!sys.matches_snapshot());
    assert!(
        sys.try_value_and_par_dv01(|_| panic!("stale pricer"))
            .is_err()
    );
    assert!(
        sys.try_value_par_dv01_and_gamma(|_| panic!("stale pricer"))
            .is_err()
    );
    assert!(sys.vjp(&[1.])[0].is_nan());
    assert!(sys.jvp(&[1.])[0].is_nan());
    assert!(sys.jacobian_ds_dq()[(0, 0)].is_nan());
    *market.0.write().unwrap() = 0.;
    assert!(sys.matches_snapshot());
    assert_eq!(sys.jacobian_ds_dq(), delta);
}

#[test]
fn a_zero_base_keeps_small_signed_spreads_even_when_the_discount_is_one() {
    use ql_curves::{DepositInstrument, bootstrap_piecewise_spread_curve};
    for quote in [-1e-20, 1e-20] {
        let dep = DepositInstrument::new(Date(0), Date(365), quote, DayCounter::Act365Fixed);
        let s =
            bootstrap_piecewise_spread_curve(FlatForwardCurve::new(Date(0), 0.), &[&dep]).unwrap();
        assert_eq!(s.spreads[0], quote.ln_1p());
        assert_eq!(s.zero_rate(1.), quote.ln_1p());
        let (_, g, h) = s.try_value_par_dv01_and_gamma(|x| x[0]).unwrap();
        assert_eq!(g, [1.]);
        assert_eq!(h[(0, 0)], -1.);
    }
}

#[test]
fn splice_keeps_tiny_front_carry_across_a_zero_tail() {
    use ql_curves::SplicedYieldCurve;
    let flat = FlatForwardCurve::new(Date(0), Dual2::<1>::from_value(0.));
    for r in [-1e-20, 1e-20] {
        let start = FlatForwardCurve::new(Date(0), Dual2::<1>::variable(r, 0));
        let curve = SplicedYieldCurve::try_new(start, &flat, 1.).unwrap();
        let zero = curve.zero_rate(2.);
        assert_eq!(zero.val, 0.5 * r);
        assert_eq!(zero.d1, [0.5]);
        assert_eq!(zero.d2, [[0.]]);
    }
}

#[test]
fn composite_simple_rate_uses_integrated_carry_at_short_positive_times() {
    use ql_curves::CompositeZeroCurve;
    let t = 1e-15;
    let flat = FlatForwardCurve::new(Date(0), 1e15);
    let curve =
        CompositeZeroCurve::try_with_compounding(&flat, &flat, |x, y| x + y, Compounding::Simple)
            .unwrap();
    let expected = (2. * 1_f64.exp_m1()).ln_1p();
    assert!((curve.zero_rate(t) * t - expected).abs() < 2e-15);
    assert!(
        (curve.instantaneous_forward(t) * t - 2. * 1_f64.exp() / (2. * 1_f64.exp() - 1.)).abs()
            < 1e-9
    );
}

#[test]
fn short_composite_forwards_follow_the_underlying_knot_side() {
    use ql_curves::CompositeZeroCurve;
    let flat = FlatForwardCurve::new(Date(0), Dual2::<1>::from_value(0.));
    for (a, b) in [(1e-15, 2e-15), (1., 1_f64.next_up())] {
        let rates = vec![
            Dual2::variable(0.02, 0),
            Dual2::from_value(0.03),
            Dual2::from_value(0.01),
        ];
        let base = ZeroCurve::new(Date(0), vec![a, b, b * 2.], rates);
        let curve = CompositeZeroCurve::try_new(&base, &flat, |x, y| x + y).unwrap();
        for t in [a, a.midpoint(b), b] {
            let f = curve.instantaneous_forward(t);
            let want = base.instantaneous_forward(t);
            assert!(
                (f.val - want.val).abs() < 1e-10 * want.val.abs().max(1.),
                "t={t} {f:?} {want:?}"
            );
            assert!((f.d1[0] - want.d1[0]).abs() < 1e-10 * want.d1[0].abs().max(1.));
        }
    }
}

#[test]
fn forward_spreads_integrate_signed_buckets_before_rounding() {
    let base = FlatForwardCurve::new(Date(0), 0.);
    let signed = ForwardSpreadedCurve::try_piecewise(
        &base,
        vec![1., 2., 3.],
        vec![0.125, -1e-20, -0.125],
        ForwardSpreadInterpolation::BackwardFlat,
    )
    .unwrap();
    assert_eq!(signed.integrated_spread(3.), -1e-20);
    let curve = ForwardSpreadedCurve::try_piecewise(
        &base,
        vec![0., 1e-305],
        vec![1e15, 3e15],
        ForwardSpreadInterpolation::Linear,
    )
    .unwrap();
    for t in [0.5e-305, 1e-305] {
        let expected = 1e15 * (1. + t / 1e-305);
        assert!((curve.zero_rate(t) / expected - 1.).abs() < 1e-14);
    }
}
