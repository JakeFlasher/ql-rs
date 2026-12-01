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
