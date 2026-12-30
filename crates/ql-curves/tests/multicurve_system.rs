use ql_ad::{Dual2, Real, TapeVar};
use ql_curves::{
    BootstrapError, CalibratedMeetingJumpOisCurve, DepositInstrument, DiscountCurve,
    DiscountedIrsMultiHelper, FraInstrument, GenericMultiCurveResidual, GlobalBootstrap,
    GlobalBootstrapOptions, IrsSwapInstrument, MultiCurveHelper, MultiCurveJet2Evaluator,
    MultiCurveSystem, OisSwapInstrument, SingleCurveMultiAdapter, TenorBasisMultiHelper,
    YieldTermStructure, ZeroSpreadedCurve, fn_multicurve_helper,
};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::sync::Arc;

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

#[test]
fn aligned_floating_coupons_telescope_across_day_counts() {
    let start = ymd(2023, 1, 1);
    let end = ymd(2024, 1, 1);
    let df = Dual2::<1>::variable(0.95, 0);
    let curve = DiscountCurve::new(start, vec![1.], vec![df]);
    let swap = IrsSwapInstrument {
        start,
        end,
        fixed_rate: 0.,
        frequency: Frequency::Annual,
        day_counter: DayCounter::Thirty360Euro,
    };
    let helper = DiscountedIrsMultiHelper::new(0, 0, swap)
        .with_float_leg(Frequency::Semiannual, DayCounter::Act360)
        .with_curve_day_counter(DayCounter::Act365Fixed);
    let basis = TenorBasisMultiHelper::new(
        0,
        0,
        0,
        0,
        start,
        end,
        Frequency::Quarterly,
        Frequency::Semiannual,
        0.,
        DayCounter::Act365Fixed,
    )
    .with_leg_day_counters(DayCounter::Act360, DayCounter::Act365Fixed);

    // Each aligned floating payment discounts to D(start) - D(end).
    for difference in [
        helper.par_rate(&curve, &curve) - (1. - df) / df,
        basis.par_spread(&curve, &curve, &curve),
    ] {
        assert!(difference.val.abs() < 1e-14, "{difference:?}");
        assert!(difference.d1[0].abs() < 1e-14);
        assert!(difference.d2[0][0].abs() < 1e-14);
    }

    // A quoted spread still accrues on the second leg's own day count.
    let leg_a = DiscountCurve::new(start, vec![1.], vec![0.94]);
    let leg_b = DiscountCurve::new(start, vec![1.], vec![0.97]);
    let bullet = TenorBasisMultiHelper {
        freq_a: Frequency::Once,
        freq_b: Frequency::Once,
        day_counter_b: DayCounter::Act360,
        ..basis
    };
    let expected = (1. / 0.94 - 1. / 0.97) * 360. / 365.;
    assert!((bullet.par_spread(&leg_a, &leg_b, &leg_a) - expected).abs() < 1e-14);

    // Missing bond reference periods still invalidate a floating accrual.
    let invalid = helper.with_float_leg(Frequency::Semiannual, DayCounter::Act365FixedCanadian);
    assert!(invalid.par_rate(&curve, &curve).val.is_nan());
}

#[test]
fn meeting_jump_at_previous_maturity_preserves_its_discount() {
    let r = 0.03_f64;
    let (a, b) = (0.006, -0.002);
    let p1 = (-r - 0.5 * a).exp();
    let p2 = p1 * (-0.5 * (r + a + b)).exp();
    let annuity = p1 + 0.5 * p2;
    let quotes = [1. / p1 - 1., (1. - p2) / annuity];
    let fit = |second| {
        CalibratedMeetingJumpOisCurve::bootstrap_from_ois_swaps(
            Date::EPOCH,
            r,
            &[0.5, second],
            &[1., 1.5],
            &quotes,
        )
    };
    assert!(matches!(fit(0.99), Err(BootstrapError::InvalidInput)));
    let calibrated = fit(1.).unwrap();
    assert!((calibrated.curve.meeting_jumps[0] - a).abs() < 1e-14);
    assert!((calibrated.curve.meeting_jumps[1] - b).abs() < 1e-14);
    let risk = calibrated.sensitivity.jvp(&[0., 1.]);
    assert!(risk[0].abs() < 1e-14);
    assert!((risk[1] - annuity / (0.5 * p2 * (1. + 0.5 * quotes[1]))).abs() < 1e-13);
}

#[test]
fn meeting_jump_short_coupon_retains_the_quote_and_its_sensitivity() {
    let (r, q) = (0.03_f64, 0.04_f64);
    for maturity in [1e-15, 1e-8, 0.25] {
        let calibrated = CalibratedMeetingJumpOisCurve::bootstrap_from_ois_swaps(
            Date::EPOCH,
            r,
            &[0.5 * maturity],
            &[maturity],
            &[q],
        )
        .unwrap();
        let zero = (q * maturity).ln_1p() / maturity;
        assert!((calibrated.curve.meeting_jumps[0] - 2. * (zero - r)).abs() < 1e-14);
        assert!((calibrated.curve.zero_rate(maturity) - zero).abs() < 1e-14);
        let risk = calibrated.sensitivity.jvp(&[1.])[0];
        assert!((risk - 2. / (1. + q * maturity)).abs() < 1e-13);
    }
}

#[test]
fn meeting_jump_can_bracket_a_long_annual_swap_without_overflow() {
    let r = 0.03_f64;
    let calibrated = CalibratedMeetingJumpOisCurve::bootstrap_from_ois_swaps(
        Date::EPOCH,
        r,
        &[1.],
        &[400.],
        &[r.exp_m1()],
    )
    .unwrap();
    assert!(calibrated.curve.meeting_jumps[0].abs() < 1e-14);
}

#[test]
fn cyclic_three_curve_ois_3m_6m_matches_cpp_quantlib_nodes_and_cross_jacobians() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;

    // Quotes matching ref_multicurve.cpp (C++ QuantLib 156c70ecb)
    let q_init = [
        0.0200, // 0: OIS 6M deposit
        0.0210, // 1: OIS 1Y swap
        0.0225, // 2: OIS 2Y swap
        0.0240, // 3: 3M 3x6 FRA
        0.0020, // 4: 3M 2Y 3M/6M basis swap (bootstrapping 3M)
        0.0015, // 5: 6M 1Y 3M/6M basis swap (bootstrapping 6M)
        0.0265, // 6: 6M 2Y IRS discounted on OIS
    ];

    let build = |qs: [f64; 7]| -> MultiCurveSystem {
        let ois_6m = DepositInstrument::new(
            today,
            today.add_period(Period::Months(6), false),
            qs[0],
            dc.clone(),
        );
        let ois_1y = OisSwapInstrument {
            start: today,
            end: today.add_period(Period::Years(1), false),
            fixed_rate: qs[1],
            frequency: Frequency::Annual,
            day_counter: dc.clone(),
        };
        let ois_2y = OisSwapInstrument {
            start: today,
            end: today.add_period(Period::Years(2), false),
            fixed_rate: qs[2],
            frequency: Frequency::Annual,
            day_counter: dc.clone(),
        };

        let fra_3x6 = FraInstrument {
            fixing_start: today.add_period(Period::Months(3), false),
            fixing_end: today.add_period(Period::Months(6), false),
            quote: qs[3],
            day_counter: dc.clone(),
        };

        // Curve 0 = OIS, Curve 1 = IBOR3M, Curve 2 = IBOR6M
        // Spread is on 3M (curve_b = 1) vs 6M flat (curve_a = 2), discounted on OIS (disc = 0)
        let bas_2y_on_3m = TenorBasisMultiHelper::new(
            1,
            2,
            1,
            0,
            today,
            today.add_period(Period::Years(2), false),
            Frequency::Semiannual,
            Frequency::Quarterly,
            qs[4],
            dc.clone(),
        );
        let bas_1y_on_6m = TenorBasisMultiHelper::new(
            2,
            2,
            1,
            0,
            today,
            today.add_period(Period::Years(1), false),
            Frequency::Semiannual,
            Frequency::Quarterly,
            qs[5],
            dc.clone(),
        );
        let irs_2y_6m = DiscountedIrsMultiHelper::new(
            2,
            0,
            IrsSwapInstrument {
                start: today,
                end: today.add_period(Period::Years(2), false),
                fixed_rate: qs[6],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        )
        .with_float_leg(Frequency::Semiannual, dc.clone());

        let a0 = SingleCurveMultiAdapter::from_ref(0, &ois_6m);
        let a1 = SingleCurveMultiAdapter::from_ref(0, &ois_1y);
        let a2 = SingleCurveMultiAdapter::from_ref(0, &ois_2y);
        let a3 = SingleCurveMultiAdapter::from_ref(1, &fra_3x6);

        let helpers: [&dyn MultiCurveHelper; 7] =
            [&a0, &a1, &a2, &a3, &bas_2y_on_3m, &bas_1y_on_6m, &irs_2y_6m];
        let sys = MultiCurveSystem::from_helpers(today, 3, &helpers).unwrap();
        assert!(sys.max_abs_residual < 1e-13);
        sys
    };

    let sys = build(q_init);
    assert_eq!(sys.curve_pillar_offsets, vec![0, 3, 5, 7]);

    let nodes: Vec<_> = sys
        .parameters
        .iter()
        .copied()
        .map(|x| Dual2::<1>::variable(x, 0))
        .collect();
    let split = sys.split_ad_curves(&nodes).unwrap();
    let direct = sys.to_ad_curves(&nodes);
    assert_eq!(split, direct);
    for (a, b) in split.iter().zip(&direct) {
        for (x, y) in a.discounts.iter().zip(&b.discounts) {
            assert_eq!(x.into_parts(), y.into_parts());
        }
    }

    // The last two cases preserve individual curve widths but skip a node.
    for (len, offsets) in [
        (7, vec![0, usize::MAX, 5, 7]),
        (7, vec![0, 3, 2, 7]),
        (7, vec![0, 3, 5]),
        (7, vec![0, 2, 5, 7]),
        (8, vec![1, 4, 6, 8]),
        (8, vec![0, 3, 5, 7]),
    ] {
        let mut bad = sys.clone();
        bad.parameters.resize(len, 1.);
        bad.curve_pillar_offsets = offsets;
        assert_eq!(
            bad.split_ad_curves(&bad.parameters),
            Err(ql_curves::BootstrapError::InvalidInput)
        );
    }

    // 1. Verify all 7 calibrated discount factors against C++ QuantLib 156c70ecb MultiCurve
    let expected_ois = [0.9901795887363681, 0.979431929480901, 0.956442818177682];
    let expected_3m = [0.9882042172483539, 0.9527439259299965];
    let expected_6m = [0.9747366774967877, 0.9489787014325573];

    for (k, &exp) in expected_ois.iter().enumerate() {
        assert!((sys.curves[0].discounts[k] - exp).abs() < 1e-13);
    }
    for (k, &exp) in expected_3m.iter().enumerate() {
        assert!((sys.curves[1].discounts[k] - exp).abs() < 1e-13);
    }
    for (k, &exp) in expected_6m.iter().enumerate() {
        assert!((sys.curves[2].discounts[k] - exp).abs() < 1e-13);
    }

    // 2. Verify full cross-curve inverse Jacobian blocks against C++ CurveJacobianGraph
    let j_3m = sys.try_curve_cross_jacobian(1).unwrap();
    let j_6m = sys.try_curve_cross_jacobian(2).unwrap();

    let exp_3m_ois = [
        [0.0, 0.0, 0.0],
        [
            -0.006161408158175235,
            0.00608464374789815,
            0.01832200368841746,
        ],
    ];
    let exp_6m_ois = [
        [
            -0.0021061103489177137,
            -0.0009177269832734934,
            0.006223896049588605,
        ],
        [
            -0.005995178669711191,
            0.006294367011089704,
            0.01128206387252041,
        ],
    ];
    let exp_3m_mc = [
        [-0.48712624548442196, 0.0, 0.0, 0.0],
        [
            0.010509508471338209,
            1.9045009345481283,
            0.0,
            -1.888431559051222,
        ],
    ];
    let exp_6m_mc = [
        [
            -0.3179077023401847,
            0.6469497574910558,
            -0.9648519351055114,
            -0.6414910683446401,
        ],
        [
            0.007082920779647461,
            -0.014413912739421053,
            0.02149671042927119,
            -1.8696723960282557,
        ],
    ];

    for r in 0..2 {
        for c in 0..3 {
            assert!((j_3m[(r, c)] - exp_3m_ois[r][c]).abs() < 1e-11);
            assert!((j_6m[(r, c)] - exp_6m_ois[r][c]).abs() < 1e-11);
        }
        for c in 0..4 {
            assert!((j_3m[(r, 3 + c)] - exp_3m_mc[r][c]).abs() < 1e-11);
            assert!((j_6m[(r, 3 + c)] - exp_6m_mc[r][c]).abs() < 1e-11);
        }
    }

    // 3. Verify Dual2<2> full 7x7 cross-curve quote Hessian & directional Hessian vs recalibration FD!
    let notional = 1_000_000.0;
    let pricer_tape = |nodes: &[TapeVar<f64>]| {
        let cs = sys.to_ad_curves(nodes);
        // Nonlinear cross-curve portfolio coupling OIS, 3M, and 6M off-pillar discounts
        let f_3m = cs[1].discount_factor(0.75) / cs[1].discount_factor(1.5) - TapeVar::one();
        let f_6m = cs[2].discount_factor(0.5) / cs[2].discount_factor(1.5) - TapeVar::one();
        (f_6m * 1.3 - f_3m) * cs[0].discount_factor(1.5) * notional
    };
    let eval_f64 = |qs: [f64; 7]| {
        let s = build(qs);
        let f_3m = s.curves[1].discount_factor(0.75) / s.curves[1].discount_factor(1.5) - 1.0;
        let f_6m = s.curves[2].discount_factor(0.5) / s.curves[2].discount_factor(1.5) - 1.0;
        (f_6m * 1.3 - f_3m) * s.curves[0].discount_factor(1.5) * notional
    };

    let (val, dv01, gamma) = sys.try_value_par_dv01_and_gamma(pricer_tape).unwrap();
    let (val_1, dv01_1) = sys.try_value_and_par_dv01(pricer_tape).unwrap();
    let f0 = eval_f64(q_init);
    assert!((val - f0).abs() < 1e-9);
    assert!((val_1 - val).abs() < 1e-12);

    let h = 1e-4;
    for a in 0..7 {
        assert!((dv01[a] - dv01_1[a]).abs() < 1e-9);
        let mut qp = q_init;
        let mut qm = q_init;
        qp[a] += h;
        qm[a] -= h;
        let fp = eval_f64(qp);
        let fm = eval_f64(qm);
        let fd_g = (fp - fm) / (2.0 * h);
        let fd_haa = (fp - 2.0 * f0 + fm) / (h * h);
        assert!(
            (dv01[a] - fd_g).abs() < 5e-3,
            "dv01[{a}] mismatch: ad={} fd={}",
            dv01[a],
            fd_g
        );
        assert!(
            (gamma[(a, a)] - fd_haa).abs() < 1e-4 * gamma[(a, a)].abs().max(100.0),
            "gamma[({a},{a})] mismatch: ad={} fd={}",
            gamma[(a, a)],
            fd_haa
        );
        for b in (a + 1)..7 {
            let mut qpp = q_init;
            let mut qpm = q_init;
            let mut qmp = q_init;
            let mut qmm = q_init;
            qpp[a] += h;
            qpp[b] += h;
            qpm[a] += h;
            qpm[b] -= h;
            qmp[a] -= h;
            qmp[b] += h;
            qmm[a] -= h;
            qmm[b] -= h;
            let fd_hab =
                (eval_f64(qpp) - eval_f64(qpm) - eval_f64(qmp) + eval_f64(qmm)) / (4.0 * h * h);
            assert!(
                (gamma[(a, b)] - fd_hab).abs() < 1e-4 * gamma[(a, b)].abs().max(100.0),
                "gamma[({a},{b})] mismatch: ad={} fd={}",
                gamma[(a, b)],
                fd_hab
            );
            assert!((gamma[(a, b)] - gamma[(b, a)]).abs() < 1e-10);
        }
    }

    // Directional quote Hessian matches u^T Gamma v identically
    let u = [0.3, -0.5, 0.8, -1.1, 0.7, -0.4, 0.9];
    let v = [-0.6, 0.4, -0.2, 0.5, -0.9, 1.2, -0.3];
    let dir_h = sys
        .try_directional_quote_hessian(pricer_tape, &u, &v)
        .unwrap();
    let mut expected_dir = 0.0;
    for a in 0..7 {
        for b in 0..7 {
            expected_dir += u[a] * gamma[(a, b)] * v[b];
        }
    }
    assert!((dir_h - expected_dir).abs() < 1e-7);
}

#[test]
fn cyclic_self_referential_spreaded_discount_curve_matches_cpp_quantlib() {
    // Matches C++ QuantLib testMultiCurvePiecewiseYieldCurveAndSpreadedCurve (ref_multicurve.cpp):
    // Swaps project 6M forwards on curve 0 AND discount on ZeroSpreadedCurve(curve 0, -0.01)!
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;

    #[derive(Clone)]
    struct SelfSpreadedSwapOp {
        end: Date,
        spread: f64,
    }
    impl GenericMultiCurveResidual for SelfSpreadedSwapOp {
        fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T {
            let proj = &curves[0];
            let disc = ZeroSpreadedCurve::try_continuous(proj, T::from_f64(self.spread)).unwrap();
            let dc = DayCounter::Act365Fixed;

            let mut fixed_ann = T::zero();
            let mut prev = proj.reference_date();
            while prev < self.end {
                let next = prev.add_period(Period::Years(1), false).min(self.end);
                let tau = dc.year_fraction(prev, next, None, None);
                let t = dc.year_fraction(proj.reference_date(), next, None, None);
                fixed_ann += disc.discount_factor(t) * tau;
                prev = next;
            }

            let mut flt_pv = T::zero();
            let mut fp = proj.reference_date();
            while fp < self.end {
                let fnx = fp.add_period(Period::Months(6), false).min(self.end);
                let t1 = dc.year_fraction(proj.reference_date(), fp, None, None);
                let t2 = dc.year_fraction(proj.reference_date(), fnx, None, None);
                flt_pv += (proj.discount_factor(t1) / proj.discount_factor(t2) - T::one())
                    * disc.discount_factor(t2);
                fp = fnx;
            }
            flt_pv / fixed_ann - quote
        }
    }

    let helpers = [
        ql_curves::FnMultiCurveHelper::from_generic(
            0,
            dc.year_fraction(today, today.add_period(Period::Years(1), false), None, None),
            0.030,
            SelfSpreadedSwapOp {
                end: today.add_period(Period::Years(1), false),
                spread: -0.01,
            },
        ),
        ql_curves::FnMultiCurveHelper::from_generic(
            0,
            dc.year_fraction(today, today.add_period(Period::Years(2), false), None, None),
            0.032,
            SelfSpreadedSwapOp {
                end: today.add_period(Period::Years(2), false),
                spread: -0.01,
            },
        ),
        ql_curves::FnMultiCurveHelper::from_generic(
            0,
            dc.year_fraction(today, today.add_period(Period::Years(5), false), None, None),
            0.035,
            SelfSpreadedSwapOp {
                end: today.add_period(Period::Years(5), false),
                spread: -0.01,
            },
        ),
    ];

    let sys = GlobalBootstrap::with_accuracy(1e-13)
        .bootstrap(today, 1, &helpers)
        .unwrap();

    // Exact C++ QuantLib 156c70ecb MultiCurve + ZeroSpreadedTermStructure nodes!
    let expected = [0.9708025740209973, 0.9387594101355029, 0.8411857050459034];
    for (i, &exp) in expected.iter().enumerate() {
        assert!(
            (sys.curves[0].discounts[i] - exp).abs() < 1e-13,
            "node[{i}]: {} vs {exp}",
            sys.curves[0].discounts[i]
        );
    }
}

#[test]
fn closed_three_curve_xccy_loop_and_live_quote_hessian_match_recalibration_fd() {
    // Closed 3-curve dependency cycle (0 -> 2 -> 1 -> 0):
    // - Curve 0 (USD-OIS): 1Y OIS swap + 2Y XCCY-coupled financing row referencing Curve 2
    // - Curve 1 (EUR-ESTR-under-USD): 1Y & 2Y FX/XCCY basis rows referencing Curve 0 & Curve 1
    // - Curve 2 (EURIBOR-6M): 1Y & 2Y EUR swaps projecting on Curve 2 and discounting on Curve 1!
    // Every curve depends on another curve in the cycle; no topological ordering exists!
    let today = ymd(2025, 3, 17);
    let q0 = [0.0410, 0.0435, -0.0018, -0.0022, 0.0275, 0.0290];

    let build_cycle = |qs: [f64; 6]| -> MultiCurveSystem {
        // Row 0 (Curve 0, t=1): USD 1Y simple OIS + mild cross-collateral feedback from Curve 2
        let h0 = fn_multicurve_helper!(0, 1.0, qs[0], <T> |cs, q| {
            let one = <T as ql_ad::Real>::one();
            let r_usd = one / cs[0].discount_factor(1.0) - one;
            let adj = (one / cs[2].discount_factor(1.0) - one) * 0.05;
            r_usd + adj - q
        });
        // Row 1 (Curve 0, t=2): USD 2Y par swap + cross-collateral feedback from Curve 2
        let h1 = fn_multicurve_helper!(0, 2.0, qs[1], <T> |cs, q| {
            let one = <T as ql_ad::Real>::one();
            let d1 = cs[0].discount_factor(1.0);
            let d2 = cs[0].discount_factor(2.0);
            let swap_usd = (one - d2) / (d1 + d2);
            let adj = (one - cs[2].discount_factor(2.0)) * 0.02;
            swap_usd + adj - q
        });
        // Row 2 (Curve 1, t=1): 1Y EUR-USD XCCY basis coupling Curve 1 and Curve 0
        let h2 = fn_multicurve_helper!(1, 1.0, qs[2], |cs, q| {
            let z_eur = -cs[1].discount_factor(1.0).ln();
            let z_usd = -cs[0].discount_factor(1.0).ln();
            (z_eur - z_usd + 0.015) - q
        });
        // Row 3 (Curve 1, t=2): 2Y EUR-USD XCCY basis coupling Curve 1 and Curve 0
        let h3 = fn_multicurve_helper!(1, 2.0, qs[3], |cs, q| {
            let d1_e = cs[1].discount_factor(1.0);
            let d2_e = cs[1].discount_factor(2.0);
            let d2_u = cs[0].discount_factor(2.0);
            let par_diff = (d2_u - d2_e) / (d1_e + d2_e) + 0.014;
            par_diff - q
        });
        // Row 4 & 5 (Curve 2, t=1, 2): EURIBOR swaps projecting on Curve 2, discounting on Curve 1
        let h4 = DiscountedIrsMultiHelper::new(
            2,
            1,
            IrsSwapInstrument {
                start: today,
                end: today.add_days(365),
                fixed_rate: qs[4],
                frequency: Frequency::Semiannual,
                day_counter: DayCounter::Act365Fixed,
            },
        );
        let h5 = DiscountedIrsMultiHelper::new(
            2,
            1,
            IrsSwapInstrument {
                start: today,
                end: today.add_days(730),
                fixed_rate: qs[5],
                frequency: Frequency::Semiannual,
                day_counter: DayCounter::Act365Fixed,
            },
        );

        let helpers: [&dyn MultiCurveHelper; 6] = [&h0, &h1, &h2, &h3, &h4, &h5];
        MultiCurveSystem::from_helpers(today, 3, &helpers).unwrap()
    };

    let sys = build_cycle(q0);
    assert!(sys.max_abs_residual < 1e-13);
    sys.verify_well_conditioned().unwrap();

    // Holding that reads ALL 3 calibrated curves AND live quotes q[0], q[4] directly!
    let eval_live_f64 = |qs: [f64; 6]| {
        let s = build_cycle(qs);
        let base_pv = s.curves[0].discount_factor(1.5) * s.curves[1].discount_factor(1.25)
            + s.curves[2].discount_factor(1.75) * (1.0 + qs[4] * 2.0);
        base_pv * (1.0 + qs[0]).exp() * 100_000.0
    };

    let (val, dv01, gamma) = sys
        .try_value_par_dv01_and_gamma_with_quotes(|nodes, qs| {
            let cs = sys.to_ad_curves(nodes);
            let base_pv = cs[0].discount_factor(1.5) * cs[1].discount_factor(1.25)
                + cs[2].discount_factor(1.75) * (TapeVar::one() + qs[4] * 2.0);
            base_pv * (TapeVar::one() + qs[0]).exp() * 100_000.0
        })
        .unwrap();

    let f0 = eval_live_f64(q0);
    assert!((val - f0).abs() < 1e-9);

    let h = 2e-5;
    for i in 0..6 {
        let mut qp = q0;
        let mut qm = q0;
        qp[i] += h;
        qm[i] -= h;
        let fp = eval_live_f64(qp);
        let fm = eval_live_f64(qm);
        let fd_g = (fp - fm) / (2.0 * h);
        let fd_hii = (fp - 2.0 * f0 + fm) / (h * h);
        assert!(
            (dv01[i] - fd_g).abs() < 2e-3,
            "dv01[{i}]: ad={} fd={}",
            dv01[i],
            fd_g
        );
        assert!(
            (gamma[(i, i)] - fd_hii).abs() < 2.0,
            "gamma[({i},{i})]: ad={} fd={}",
            gamma[(i, i)],
            fd_hii
        );
        for j in (i + 1)..6 {
            let mut qpp = q0;
            let mut qpm = q0;
            let mut qmp = q0;
            let mut qmm = q0;
            qpp[i] += h;
            qpp[j] += h;
            qpm[i] += h;
            qpm[j] -= h;
            qmp[i] -= h;
            qmp[j] += h;
            qmm[i] -= h;
            qmm[j] -= h;
            let fd_hij = (eval_live_f64(qpp) - eval_live_f64(qpm) - eval_live_f64(qmp)
                + eval_live_f64(qmm))
                / (4.0 * h * h);
            assert!(
                (gamma[(i, j)] - fd_hij).abs() < 2.0,
                "gamma[({i},{j})]: ad={} fd={}",
                gamma[(i, j)],
                fd_hij
            );
        }
    }
}

#[test]
fn deposit_and_fra_helpers_require_a_live_ordered_accrual() {
    use ql_curves::{SingleCurveHelper, bootstrap_piecewise_curve_helpers};
    let reference = ymd(2025, 1, 31);
    let end = reference.add_days(180);
    for (start, maturity) in [
        (reference.add_days(-1), end),
        (end.add_days(1), end),
        (end, end),
        (reference, end),
        (reference.add_days(10), end),
    ] {
        let dc = DayCounter::Act360IncludeLast;
        let deposit = DepositInstrument::new(start, maturity, 0.05, dc.clone());
        let fra = FraInstrument {
            fixing_start: start,
            fixing_end: maturity,
            quote: 0.05,
            day_counter: dc,
        };
        for helper in [&deposit as &dyn SingleCurveHelper, &fra] {
            let single = bootstrap_piecewise_curve_helpers(reference, &[helper]);
            let multi = MultiCurveSystem::from_helpers(
                reference,
                1,
                &[SingleCurveMultiAdapter::from_ref(0, helper)],
            );
            if start < reference || start >= maturity {
                assert!(single.is_err());
                assert!(multi.is_err());
            } else {
                for curve in [&single.unwrap(), &multi.unwrap().curves[0]] {
                    assert!((deposit.par_rate(curve) - deposit.quote).abs() < 1e-12);
                    assert!((fra.par_rate(curve) - fra.quote).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn global_bootstrap_options_smoothness_weights_and_red_team_guards() {
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;

    // 1. Overdetermined weighted instruments (M = 2 > N = 1) matching QuantLib testGlobalBootstrapInstrumentWeights
    let d1 = DepositInstrument::new(today, today.add_days(180), 0.01, dc.clone());
    let d2 = DepositInstrument::new(today, today.add_days(180), 0.02, dc.clone());
    let a1 = SingleCurveMultiAdapter::from_ref(0, &d1);
    let a2 = SingleCurveMultiAdapter::from_ref(0, &d2);
    assert!(MultiCurveSystem::from_helpers(today, usize::MAX, &[&a1]).is_err());
    for armijo_c1 in [0., 0.5, f64::NAN] {
        let options = GlobalBootstrapOptions {
            armijo_c1,
            ..Default::default()
        };
        assert!(MultiCurveSystem::from_helpers_with_options(today, 1, &[&a1], &options).is_err());
    }
    let opts_ls = GlobalBootstrapOptions {
        instrument_weights: vec![0.1, 0.9],
        allow_least_squares: true,
        ..GlobalBootstrapOptions::default()
    };
    let sys_ls =
        MultiCurveSystem::from_helpers_with_options(today, 1, &[&a1, &a2], &opts_ls).unwrap();
    assert!(!sys_ls.is_exact_square);
    // Weighted residual: 0.01 * r1 + 0.81 * r2 == 0 => implied rate = (0.01*0.01 + 0.81*0.02)/0.82
    let expected_rate = (0.01 * 0.01 + 0.81 * 0.02) / 0.82;
    let implied_rate = d1.par_rate(&sys_ls.curves[0]);
    assert!((implied_rate - expected_rate).abs() < 1e-12);
    for scale in [1e-6, 1e8] {
        let scaled = GlobalBootstrapOptions {
            instrument_weights: vec![0.1 * scale, 0.9 * scale],
            ..opts_ls.clone()
        };
        let sys =
            MultiCurveSystem::from_helpers_with_options(today, 1, &[&a1, &a2], &scaled).unwrap();
        assert!((d1.par_rate(&sys.curves[0]) - expected_rate).abs() < 1e-12);
        assert!((sys.jacobian_dtheta_dq() - sys_ls.jacobian_dtheta_dq()).amax() < 1e-12);
    }
    // Checked square IFT quote Hessian declines non-square fit cleanly
    assert!(sys_ls.try_value_par_dv01_and_gamma(|n| n[0]).is_err());

    // 2. Underdetermined pillars (N = 4 > M = 2) stabilized via forward_smoothness_weight > 0
    let sw1 = OisSwapInstrument {
        start: today,
        end: today.add_days(365),
        fixed_rate: 0.030,
        frequency: Frequency::Annual,
        day_counter: dc.clone(),
    };
    let sw3 = OisSwapInstrument {
        start: today,
        end: today.add_days(1095),
        fixed_rate: 0.036,
        frequency: Frequency::Annual,
        day_counter: dc,
    };
    let s1 = SingleCurveMultiAdapter::from_ref(0, &sw1);
    let s3 = SingleCurveMultiAdapter::from_ref(0, &sw3);
    let opts_pen = GlobalBootstrapOptions {
        additional_pillar_times: vec![vec![0.5, 2.0]],
        forward_smoothness_weight: 1e-4,
        allow_least_squares: true,
        ..GlobalBootstrapOptions::default()
    };
    let sys_pen =
        MultiCurveSystem::from_helpers_with_options(today, 1, &[&s1, &s3], &opts_pen).unwrap();
    assert_eq!(sys_pen.curves[0].times.len(), 4);
    assert!(sys_pen.max_abs_residual < 1e-3);

    // 3. Cubic inflection singularity rejected by physical log-DF rank verification
    struct CubicMulti;
    impl MultiCurveHelper for CubicMulti {
        fn curve_index(&self) -> usize {
            0
        }
        fn pillar_time(&self, _: Date) -> f64 {
            0.5
        }
        fn quote_value(&self) -> f64 {
            0.0
        }
        fn residual_curves(&self, cs: &[DiscountCurve<f64>]) -> f64 {
            (cs[0].discounts[0] - 0.96).powi(3)
        }
        fn residual_curves_jet2(
            &self,
            cs: &[DiscountCurve<Dual2<2>>],
            q: Dual2<2>,
        ) -> Option<Dual2<2>> {
            let z = cs[0].discounts[0] - 0.96;
            Some(z * z * z - q)
        }
        fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
            Some(Arc::new(|cs, q| {
                let z = cs[0].discounts[0] - 0.96;
                z * z * z - q
            }))
        }
    }
    let sys_cubic = MultiCurveSystem::from_helpers(today, 1, &[CubicMulti]).unwrap();
    assert!(sys_cubic.verify_well_conditioned().is_err());
    assert!(sys_cubic.try_value_and_par_dv01(|n| n[0]).is_err());
    assert!(sys_cubic.try_value_par_dv01_and_gamma(|n| n[0]).is_err());

    // 4. Snapshot mutation is caught
    let f_only = ql_curves::FnMultiCurveHelper::from_f64(0, 1.0, 0.04, |cs, q| {
        (1.0 / cs[0].discounts[0] - 1.0) - q
    });
    let mut sys_f = MultiCurveSystem::from_helpers(today, 1, &[f_only]).unwrap();
    // First-order DV01 works via numerical Dual fallback, while second-order declines without jet2
    let (_, dv_f) = sys_f.try_value_and_par_dv01(|n| n[0] * 100.0).unwrap();
    assert!((dv_f[0] - (-100.0 / (1.04 * 1.04))).abs() < 1e-5);
    assert!(sys_f.try_value_par_dv01_and_gamma(|n| n[0]).is_err());

    sys_f.parameters[0] += 1e-4;
    assert!(!sys_f.matches_snapshot());
    assert!(sys_f.try_value_and_par_dv01(|n| n[0]).is_err());
}

#[test]
fn overnight_rows_do_not_mask_a_long_ois_correction() {
    let start = ymd(2026, 1, 2);
    let end = start.add_months(360, false);
    let dc = DayCounter::Act365Fixed;
    let tau = dc.year_fraction(start, end, None, None);
    let fit = |weight, rate, max_iterations| {
        let deposit = |q| {
            SingleCurveMultiAdapter::from_owned(
                0,
                DepositInstrument::new(start, start.add_days(1), q, dc.clone()),
            )
        };
        let swap = OisSwapInstrument {
            start,
            end,
            fixed_rate: rate,
            frequency: Frequency::Once,
            day_counter: dc.clone(),
        };
        let options = GlobalBootstrapOptions {
            allow_least_squares: true,
            instrument_weights: vec![1., 1., weight],
            max_iterations,
            ..Default::default()
        };
        MultiCurveSystem::from_helpers_with_options(
            start,
            1,
            &[
                deposit(0.0399),
                deposit(0.0401),
                SingleCurveMultiAdapter::from_owned(0, swap),
            ],
            &options,
        )
    };
    // The first discount fits the two conflicting overnight observations.
    // The independent bullet OIS must reprice exactly at any positive weight.
    let q = 0.045;
    let df = 1. / (1. + q * tau);
    for w in [1., 0.01, 1e-8, 1e-156, 1e-240] {
        let s = fit(w, q, 200).unwrap();
        assert!((s.parameters[0] - 1. / (1. + 0.04 / 365.)).abs() < 1e-13);
        assert!((s.parameters[1] - df).abs() < 1e-12);
        let change = s.jvp(&[0., 0., 1.])[1];
        assert!((change + tau * df * df).abs() < 1e-10);
        let bump = |h| fit(w, q + h, 200).unwrap().parameters[1];
        assert!((change - (bump(1e-6) - bump(-1e-6)) / 2e-6).abs() < 1e-7);
    }
    assert!(matches!(fit(0.01, q, 2), Err(BootstrapError::Solver(_))));
}

#[test]
fn least_squares_checks_the_coupled_step_and_loss_curvature() {
    let options = GlobalBootstrapOptions {
        allow_least_squares: true,
        ..Default::default()
    };
    // A flat gradient can hide a 3% movement in the nearly offsetting direction.
    let rows = [(0, 0.), (1, 1e-5), (1, -1e-5)].map(|(i, f)| {
        fn_multicurve_helper!(i, 1., -f * 0.03, |c, q| c[0].discounts[0] - 1.
            + (c[1].discounts[0] - 1.) * (1. + f)
            - q)
    });
    let s = MultiCurveSystem::from_helpers_with_options(Date::EPOCH, 2, &rows, &options).unwrap();
    assert!((s.parameters[0] - 1.03).abs() < 1e-11);
    assert!((s.parameters[1] - 0.97).abs() < 1e-11);
}

#[test]
fn weighted_residual_curvature_survives_independent_curve_units() {
    // The second curve minimizes (D−0.84375)² + (D²−0.5)² at D=0.75.
    // Half the curvature is 3.375, including the nonzero pricing residual.
    let rows = [
        fn_multicurve_helper!(0, 1., 1., |c, q| c[0].discounts[0] - q),
        fn_multicurve_helper!(1, 1., 0.84375, |c, q| c[1].discounts[0] - q),
        fn_multicurve_helper!(1, 1., 0.5, |c, q| {
            let d = c[1].discounts[0];
            d * d - q
        }),
    ];
    for w in [1., 1e-156, 1e-300] {
        let options = GlobalBootstrapOptions {
            allow_least_squares: true,
            instrument_weights: vec![1., w, w],
            ..Default::default()
        };
        let s =
            MultiCurveSystem::from_helpers_with_options(Date::EPOCH, 2, &rows, &options).unwrap();
        assert!((s.parameters[1] - 0.75).abs() < 1e-12);
        let j = s.jacobian_dtheta_dq();
        assert!((j[(1, 1)] - 1. / 3.375).abs() < 1e-12);
        assert!((j[(1, 2)] - 1.5 / 3.375).abs() < 1e-12);
    }
}

#[test]
fn a_stationary_loss_maximum_is_rejected_without_recording_trial_nodes() {
    use ql_ad::TapeScope;
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tx| tx.input(1.));
    let mark = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let before = mark();
    for q in [-0.0004, 0.0004] {
        let rows = [
            fn_multicurve_helper!(0, 1., q, |c, z| {
                let _ = TapeScope::with_active(|tx| tx.input(2.));
                let d = c[0].discounts[0] - 1.;
                d * d - z
            }),
            fn_multicurve_helper!(0, 1., 1., |c, z| c[0].discounts[0] - z),
        ];
        let options = GlobalBootstrapOptions {
            allow_least_squares: true,
            instrument_weights: vec![1., 0.01],
            ..Default::default()
        };
        let fit = MultiCurveSystem::from_helpers_with_options(Date::EPOCH, 1, &rows, &options);
        // At D=1 the gradient is zero and the second derivative is 0.01² − 2q.
        if q > 0. {
            assert!(matches!(fit, Err(BootstrapError::Solver(_))));
        } else {
            assert!((fit.unwrap().jvp(&[0., 1.])[0] - 1. / 9.).abs() < 1e-14);
        }
        assert_eq!(mark(), before);
    }
    let y = x * x;
    assert_eq!(guard.stop().unwrap().gradient_from(y).gradient(x), 2.);
}

#[test]
fn supplied_dual_residual_also_differentiates_the_market_quote() {
    let helper = ql_curves::FnMultiCurveHelper::from_dual(
        0,
        1.,
        0.01,
        |cs, q| cs[0].discounts[0] - (1. - q * 1e-12),
        |cs, q| cs[0].discounts[0] - (ql_ad::Dual::from_value(1.) - q * 1e-12),
    );
    let curve = DiscountCurve::new(Date(0), vec![1.], vec![1. - 1e-14]);
    // Both numerical bumps of the quote round to the same discount.
    assert_eq!(helper.quote_derivative(&[curve]), 1e-12);
    let sys = MultiCurveSystem::from_helpers(Date(0), 1, &[helper]).unwrap();
    let (_, dv) = sys.try_value_and_par_dv01(|n| n[0] * 1e12).unwrap();
    assert!((dv[0] + 1.).abs() < 1e-14);
    assert!(sys.try_value_par_dv01_and_gamma(|n| n[0]).is_err());
}

#[test]
fn penalized_least_squares_jacobian_includes_penalty_and_residual_curvature() {
    let today = Date::from_ymd(2024, 1, 2).unwrap();
    let dc = DayCounter::Act365Fixed;
    let quotes = [0.030, 0.045, 0.035, 0.050];
    let build_scaled = |q: [f64; 4], scale: f64| {
        let d1a = DepositInstrument::new(today, today.add_days(365), q[0], dc.clone());
        let d1b = DepositInstrument::new(today, today.add_days(365), q[1], dc.clone());
        let s2 = OisSwapInstrument {
            start: today,
            end: today.add_days(730),
            fixed_rate: q[2],
            frequency: Frequency::Annual,
            day_counter: dc.clone(),
        };
        let s3 = OisSwapInstrument {
            start: today,
            end: today.add_days(1095),
            fixed_rate: q[3],
            frequency: Frequency::Annual,
            day_counter: dc.clone(),
        };
        let h0 = SingleCurveMultiAdapter::from_ref(0, &d1a);
        let h1 = SingleCurveMultiAdapter::from_ref(0, &d1b);
        let h2 = SingleCurveMultiAdapter::from_ref(0, &s2);
        let h3 = SingleCurveMultiAdapter::from_ref(0, &s3);
        let opts = GlobalBootstrapOptions {
            allow_least_squares: true,
            instrument_weights: vec![scale; 4],
            forward_smoothness_weight: 0.2 * scale * scale,
            ..GlobalBootstrapOptions::default()
        };
        MultiCurveSystem::from_helpers_with_options(today, 1, &[&h0, &h1, &h2, &h3], &opts).unwrap()
    };

    let build = |q| build_scaled(q, 1.);
    let sys = build(quotes);
    let jac = sys.jacobian_dtheta_dq();
    for scale in [1e-8, 1e8] {
        let other = build_scaled(quotes, scale);
        assert!(
            other
                .parameters
                .iter()
                .zip(&sys.parameters)
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
        assert!((other.jacobian_dtheta_dq() - &jac).amax() < 1e-12);
    }
    let h = 1e-5_f64;
    for col in 0..4 {
        let mut qp = quotes;
        let mut qm = quotes;
        qp[col] += h;
        qm[col] -= h;
        let sp = build(qp);
        let sm = build(qm);
        for row in 0..3 {
            let fd = (sp.parameters[row] - sm.parameters[row]) / (2.0 * h);
            assert!(
                (jac[(row, col)] - fd).abs() < 1e-6,
                "penalized IFT jac[({row},{col})]={} vs fd={fd}",
                jac[(row, col)]
            );
        }
    }
}

#[test]
fn scaled_residual_units_and_row_permutations_preserve_discount_and_live_quote_risk() {
    // D0 + D1 = b0, D1 + D2 = b1, D2 + D0 = b2, with b_i = 2 - q_i².
    for q in [[0.25, 0.5, -0.375], [-0.125, 0.25, 0.625]] {
        let b = q.map(|x| 2. - x * x);
        let x = std::array::from_fn::<_, 3, _>(|i| (b[i] - b[(i + 1) % 3] + b[(i + 2) % 3]) * 0.5);
        let sign = |i: usize, j: usize| if j == (i + 1) % 3 { 1. } else { -1. };
        for units in [
            [1., 1., 1.],
            [1e-210, -1e-210, 1e-210],
            [-1e190, 1e-120, 1e-225],
        ] {
            for p in [
                [0, 1, 2],
                [1, 2, 0],
                [2, 0, 1],
                [1, 0, 2],
                [0, 2, 1],
                [2, 1, 0],
            ] {
                let helpers = p.map(|i| {
                    let k = units[i];
                    fn_multicurve_helper!(i, 1., q[i], |c, z| {
                        (c[i].discounts[0] + c[(i + 1) % 3].discounts[0] - 2. + z * z) * k
                    })
                });
                let system = MultiCurveSystem::from_helpers(Date::EPOCH, 3, &helpers).unwrap();
                for (d, v) in system.parameters.iter().zip(x) {
                    assert!((d - v).abs() < 3e-14, "{units:?} {p:?} {d} vs {v}");
                }
                let jac = system.try_jacobian_dtheta_dq().unwrap();
                let (value, gradient, hessian) = system
                    .try_value_par_dv01_and_gamma_with_quotes(|d, v| {
                        d[0] * d[1] + d[2] * v[0] + v[1] * v[2]
                    })
                    .unwrap();
                assert!((value - (x[0] * x[1] + x[2] * q[p[0]] + q[p[1]] * q[p[2]])).abs() < 3e-14);
                let j = |i, a| sign(i, p[a]) * q[p[a]];
                for a in 0..3 {
                    for i in 0..3 {
                        assert!((jac[(i, a)] - j(i, a)).abs() < 3e-14);
                    }
                    let direct = [x[2], q[p[2]], q[p[1]]];
                    let g = x[0] * j(1, a) + x[1] * j(0, a) + q[p[0]] * j(2, a) + direct[a];
                    assert!((gradient[a] - g).abs() < 3e-14);
                    for k in 0..3 {
                        let mut h = j(0, a) * j(1, k) + j(0, k) * j(1, a);
                        if a == k {
                            h += x[0] * sign(1, p[a])
                                + x[1] * sign(0, p[a])
                                + q[p[0]] * sign(2, p[a]);
                        }
                        if a == 0 {
                            h += j(2, k);
                        }
                        if k == 0 {
                            h += j(2, a);
                        }
                        if a + k == 3 {
                            h += 1.;
                        }
                        assert!((hessian[(a, k)] - h).abs() < 3e-14);
                    }
                }
            }
        }
    }
}

#[test]
fn distinct_adjacent_pillars_are_preserved_in_quote_order() {
    for lo in [1e-15_f64, 1.] {
        let hi = lo.next_up();
        let helpers = [(hi, 0.875), (lo, 0.9375)]
            .map(|(t, q)| fn_multicurve_helper!(0, t, q, |c, z| c[0].discount_factor(t) - z));
        let sys = MultiCurveSystem::from_helpers(Date::EPOCH, 1, &helpers).unwrap();
        assert_eq!(sys.curves[0].times, [lo, hi]);
        assert_eq!(sys.jvp(&[1., 2.]), [2., 1.]);
    }
}

#[test]
fn multicurve_trials_and_retained_rows_discard_tape_work() {
    use ql_ad::TapeScope;
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1.));
    let length = || TapeScope::with_active(|t| t.len());
    let before = length();
    for q in [0.94, -1.] {
        let h = fn_multicurve_helper!(0, 1., q, |c, z| {
            let _trial = TapeScope::with_active(|t| t.input(2.));
            if z.val() < 0. {
                return z * f64::NAN;
            }
            c[0].discounts[0] - z
        });
        let fit = MultiCurveSystem::from_helpers(Date::EPOCH, 1, &[h]);
        assert_eq!(fit.is_ok(), q > 0.);
        assert_eq!(length(), before);
        if let Ok(sys) = fit {
            sys.try_value_par_dv01_and_gamma(|d| d[0] * d[0]).unwrap();
            assert_eq!(length(), before);
        }
    }
    let y = x * x;
    assert_eq!(guard.stop().unwrap().gradient_from(y).gradient(x), 2.);
}

#[test]
fn finite_cross_gamma_survives_symmetrization() {
    let helpers = [0, 1].map(|i| fn_multicurve_helper!(i, 1., 0.875, |c, z| c[i].discounts[0] - z));
    let sys = MultiCurveSystem::from_helpers(Date::EPOCH, 2, &helpers).unwrap();
    let pv = |d: &[TapeVar]| (d[0] - 0.875) * (d[1] - 0.875) * 1.25e308;
    let cross = sys
        .try_directional_quote_hessian(pv, &[1., 0.], &[0., 1.])
        .unwrap();
    assert_eq!(cross, 1.25e308);
    let (_, _, h) = sys.try_value_par_dv01_and_gamma(pv).unwrap();
    assert_eq!(h[(0, 1)], cross);
    assert_eq!(h[(1, 0)], cross);
}

#[test]
fn signed_contracted_residual_curvature_keeps_the_small_cash() {
    // At q_0 = 0.5, d0=q0 and d_i=q_i + d0². The other quotes are held fixed.
    let helpers = [0, 1, 2, 3].map(|i| {
        fn_multicurve_helper!(i, 1., 0.5, |c, q| {
            if i == 0 {
                c[i].discounts[0] - q
            } else {
                c[i].discounts[0] - c[0].discounts[0] * c[0].discounts[0] - q
            }
        })
    });
    let sys = MultiCurveSystem::from_helpers(Date::EPOCH, 4, &helpers).unwrap();
    let pv = |d: &[TapeVar]| (d[1] - 0.75) * 1e16 + (d[2] - 0.75) - (d[3] - 0.75) * 1e16;
    let u = [1., 0., 0., 0.];
    let cross = sys.try_directional_quote_hessian(pv, &u, &u).unwrap();
    let (_, dv, h) = sys.try_value_par_dv01_and_gamma(pv).unwrap();
    assert_eq!(cross, 2.);
    assert_eq!(h[(0, 0)], cross);
    assert_eq!(dv[0], 1.);
}

#[test]
fn stale_global_curve_risk_never_uses_last_finite_quotes() {
    let helpers = [0, 1].map(|i| fn_multicurve_helper!(i, 1., 0.875, |c, z| c[i].discounts[0] - z));
    let mut sys = MultiCurveSystem::from_helpers(Date::EPOCH, 2, &helpers).unwrap();
    sys.quotes[0] = 0.5;
    let v = [1., 2.];
    assert!(sys.try_value_and_par_dv01(|d| d[0]).is_err());
    assert!(sys.jvp(&v).iter().all(|v| v.is_nan()));
    assert!(sys.vjp(&v).iter().all(|v| v.is_nan()));
    assert!(sys.jacobian_dtheta_dq().iter().all(|v| v.is_nan()));
    assert!(
        sys.value_and_par_dv01(|d| d[0])
            .1
            .iter()
            .all(|v| v.is_nan())
    );
    sys.quotes[0] = 0.875;
    assert!(sys.matches_snapshot());
    assert_eq!(sys.jvp(&v), v);
    assert_eq!(sys.vjp(&v), v);
    let independent = sys.clone();
    let jac = std::thread::scope(|scope| {
        let first = scope.spawn(|| independent.try_jacobian_dtheta_dq().unwrap());
        let block = sys.try_curve_cross_jacobian(1).unwrap();
        let jac = first.join().unwrap();
        assert_eq!(block, jac.rows(1, 1));
        jac
    });
    assert_eq!(jac, sys.jacobian_dtheta_dq());
    for x in [1., f64::NAN] {
        sys.sensitivity.j_q[(0, 1)] = x;
        assert!(sys.try_jacobian_dtheta_dq().is_err());
        assert!(sys.jacobian_dtheta_dq().iter().all(|v| v.is_nan()));
        assert!(sys.try_curve_cross_jacobian(1).is_err());
        assert_eq!(jac, independent.try_jacobian_dtheta_dq().unwrap());
        sys.sensitivity.j_q[(0, 1)] = 0.;
        assert_eq!(jac, sys.try_jacobian_dtheta_dq().unwrap());
    }
}

#[test]
fn aligned_basis_keeps_small_gross_deposits_before_netting() {
    use ql_curves::BasisSwapInstrument;
    let start = ymd(2023, 1, 1);
    let end = ymd(2023, 4, 1);
    let dc = DayCounter::Act360;
    let ca = DiscountCurve::new(start, vec![0.25], vec![1e80]);
    let cb = DiscountCurve::new(start, vec![0.25], vec![2e80]);
    let disc = DiscountCurve::new(start, vec![0.25], vec![0.25]);
    let h = TenorBasisMultiHelper::new(
        1,
        0,
        1,
        2,
        start,
        end,
        Frequency::Quarterly,
        Frequency::Quarterly,
        0.,
        dc.clone(),
    );
    let direct = BasisSwapInstrument {
        start,
        end,
        spread: 0.,
        day_counter: dc,
    }
    .residual_two_curves(&ca, &cb, &disc);
    assert_eq!(direct, 2e-80);
    assert_eq!(h.par_spread(&ca, &cb, &disc), direct);
}

#[test]
fn floating_swap_rows_keep_signed_cash_between_opposite_coupons() {
    let start = ymd(2024, 12, 31);
    let end = ymd(2027, 12, 31);
    let dc = DayCounter::Act365Fixed;
    let curve = |values| DiscountCurve::new(start, vec![1., 2., 3.], values);
    let proj = curve(vec![0.5, 0.25, 0.5]);
    let flat = curve(vec![1.; 3]);
    let disc = curve(vec![0.25, 1e-18, 0.5]);
    let swap = IrsSwapInstrument {
        start,
        end,
        fixed_rate: 0.,
        frequency: Frequency::Annual,
        day_counter: dc.clone(),
    };
    let rate = swap.par_rate_with_discount(&proj, &disc);
    let irs = DiscountedIrsMultiHelper::new(0, 2, swap)
        .with_float_leg(Frequency::Annual, DayCounter::Act360);
    let h = TenorBasisMultiHelper::new(
        1,
        0,
        1,
        2,
        start,
        end,
        Frequency::Annual,
        Frequency::Annual,
        0.,
        dc,
    );
    // Net coupons 1/4 + 1e-18 - 1/4, annuity 3/4 + 1e-18.
    for value in [
        rate,
        irs.par_rate(&proj, &disc),
        h.par_spread(&proj, &flat, &disc),
    ] {
        assert_eq!(value, 1e-18 / 0.75);
    }
}

#[test]
fn common_small_residual_units_preserve_weighted_fit_and_jacobian() {
    for units in [1., 1e-25, 1e-210, 1e190] {
        let helpers = [0.625, 0.875]
            .map(|q| fn_multicurve_helper!(0, 1., q, |c, z| (c[0].discounts[0] - z) * units));
        let options = GlobalBootstrapOptions {
            allow_least_squares: true,
            instrument_weights: vec![0.5, 1.],
            ..Default::default()
        };
        let sys = MultiCurveSystem::from_helpers_with_options(Date::EPOCH, 1, &helpers, &options)
            .unwrap();
        let jac = sys.jacobian_dtheta_dq();
        assert!(
            (sys.parameters[0] - 0.825).abs() < 2e-12,
            "{units} {:?}",
            sys.parameters
        );
        assert!(
            (jac[(0, 0)] - 0.2).abs() < 1e-13 && (jac[(0, 1)] - 0.8).abs() < 1e-13,
            "{units} {jac:?}"
        );
    }
}

#[test]
fn first_order_residual_curvature_respects_tight_positive_domains() {
    use ql_curves::FnMultiCurveHelper;
    // The stationary point of (x−0.9375)² + (x²−0.5x)² is x=0.75.
    // Half the second derivative there is 2.375, including the residual term.
    for scale in [1e-100_f64, 1., 1e100] {
        let center = (0.75 * scale).ln().exp();
        for width in [1e-2 * scale, 1e-7 * scale, 0.] {
            let valid = move |d: f64| {
                assert!(d > 0.);
                (d - center).abs() <= width
            };
            let helpers = [
                FnMultiCurveHelper::from_dual(
                    0,
                    1.,
                    0.9375,
                    move |c, q| c[0].discounts[0] / scale - q,
                    move |c, q| c[0].discounts[0] / scale - q,
                ),
                FnMultiCurveHelper::from_dual(
                    0,
                    1.,
                    0.5,
                    move |c, q| {
                        let d = c[0].discounts[0];
                        if !valid(d) {
                            return f64::NAN;
                        }
                        let x = d / scale;
                        x * (x - q)
                    },
                    move |c, q| {
                        let d = c[0].discounts[0];
                        if !valid(d.val) {
                            return q * f64::NAN;
                        }
                        let x = d / scale;
                        x * (x - q)
                    },
                ),
            ];
            let opts = GlobalBootstrapOptions {
                allow_least_squares: true,
                initial_log_discounts: Some(vec![(0.75 * scale).ln()]),
                ..Default::default()
            };
            let result =
                MultiCurveSystem::from_helpers_with_options(Date::EPOCH, 1, &helpers, &opts);
            if width == 0. {
                assert!(matches!(result, Err(BootstrapError::Solver(_))));
            } else {
                let j = result.unwrap().jacobian_dtheta_dq();
                assert!((j[(0, 0)] / scale - 1. / 2.375).abs() < 2e-8, "{j:?}");
                assert!((j[(0, 1)] / scale - 0.9375 / 2.375).abs() < 2e-8);
            }
        }
    }
}

#[test]
fn quote_scaling_waits_for_the_holding_or_direction_before_rounding() {
    let h = fn_multicurve_helper!(0, 1., 0., |c, q| (c[0].discounts[0] - 0.875) * 1e200
        - q * 1e-200);
    let s = MultiCurveSystem::from_helpers(Date::EPOCH, 1, &[h]).unwrap();
    let expected = 1e-200;
    let price = |x: &[TapeVar]| (x[0] - 0.875) * 1e200;
    for v in [
        s.vjp(&[1e200])[0],
        s.jvp(&[1e200])[0],
        s.try_value_and_par_dv01(price).unwrap().1[0],
    ] {
        assert!((v / expected - 1.).abs() < 1e-14, "{v}");
    }
}

#[test]
fn tiny_cross_curve_coupling_survives_an_extreme_hedge_and_quote_curvature() {
    // At x=y=1, dx/dq1 is -1e-400. A 1e200 holding and both
    // derivatives of y(q1) keep cash sensitivity within binary64.
    let first = fn_multicurve_helper!(0, 1., 0., |c, q| (c[0].discounts[0] - 1. - q) * 1e100
        + (c[1].discounts[0] - 1.) * 1e-300);
    let second = fn_multicurve_helper!(1, 1., 0., |c, q| (c[1].discounts[0] - 1. - q - q * q)
        * 1e100);
    let sys = MultiCurveSystem::from_helpers(Date::EPOCH, 2, &[first, second]).unwrap();
    let price = |x: &[TapeVar]| (x[0] - 1.) * 1e200;
    let v = sys.vjp(&[1e200, 0.])[1];
    let g = sys.try_value_and_par_dv01(price).unwrap().1[1];
    let (_, dv, h) = sys.try_value_par_dv01_and_gamma(price).unwrap();
    let d = sys
        .try_directional_quote_hessian(price, &[0., 1.], &[0., 1.])
        .unwrap();
    for a in [v, g, dv[1], h[(1, 1)] / 2., d / 2.] {
        assert!((a / 1e-200 + 1.).abs() < 1e-14, "{a}");
    }
}

#[test]
fn seasoned_irs_uses_the_remaining_index_period_without_settled_cash() {
    use ql_curves::CalibrationHelper;
    type J = Dual2<1>;
    let start = ymd(2025, 8, 2);
    let reset = ymd(2026, 2, 2);
    let spot = reset.add_days(2);
    let end = ymd(2026, 8, 2);
    let dc = DayCounter::Act365Fixed;
    let full = f64::from(end - reset);
    let remaining = f64::from(end - spot);
    let df = J::variable(0.96, 0);
    let proj = DiscountCurve::new(spot, vec![remaining / 365.], vec![df]);
    let disc = DiscountCurve::new(reset, vec![full / 365.], vec![J::from_value(0.97)]);
    let swap = IrsSwapInstrument {
        start,
        end,
        fixed_rate: 0.,
        frequency: Frequency::Semiannual,
        day_counter: dc.clone(),
    };
    let forward = (1. / df - 1.) * (365. / remaining);
    // The first payment falls on the discount reference and is settled.
    let helper = DiscountedIrsMultiHelper::new(0, 1, swap.clone());
    let check = |actual: J, expected: J| {
        let diff = actual - expected;
        assert!(
            diff.val.abs() < 1e-14 && diff.d1[0].abs() < 1e-13 && diff.d2[0][0].abs() < 1e-12,
            "{actual:?} vs {expected:?}"
        );
    };
    check(swap.par_rate_with_discount(&proj, &disc), forward);
    check(swap.residual(&proj), forward);
    check(helper.par_rate(&proj, &disc), forward);
    // Inclusive ACT/360 distinguishes remaining index days from elapsed curve time.
    let inclusive = helper.with_float_leg(Frequency::Semiannual, DayCounter::Act360IncludeLast);
    let expected = (1. / df - 1.) * ((full + 1.) / (remaining + 1.)) / (full / 365.);
    check(inclusive.par_rate(&proj, &disc), expected);

    let implicit = DiscountedIrsMultiHelper::new(
        0,
        1,
        IrsSwapInstrument {
            day_counter: DayCounter::Act360IncludeLast,
            ..swap
        },
    )
    .with_curve_day_counter(dc.clone());
    check(
        implicit.par_rate(&proj, &disc),
        (1. / df - 1.) * (360. / (remaining + 1.)),
    );
    let basis = ql_curves::BasisSwapInstrument {
        start: reset,
        end,
        spread: 0.,
        day_counter: dc,
    };
    check(basis.par_spread(&proj), forward);
}

#[test]
fn delayed_tenor_basis_uses_each_legs_own_index_accrual() {
    use ql_curves::BasisSwapInstrument;
    let start = ymd(2023, 1, 1);
    let end = ymd(2023, 4, 1);
    let disc = DiscountCurve::new(start, vec![90. / 365.], vec![0.96]);
    let first = DiscountCurve::new(start.add_days(2), vec![88. / 365.], vec![0.98]);
    let second = DiscountCurve::new(start.add_days(5), vec![85. / 365.], vec![0.99]);
    let expected = ((1. / 0.98 - 1.) * 91. / 89. - (1. / 0.99 - 1.) * 90. / 85.) * 4.;
    for f in [Frequency::Quarterly, Frequency::Semiannual] {
        let helper = TenorBasisMultiHelper::new(
            0,
            0,
            1,
            2,
            start,
            end,
            Frequency::Quarterly,
            f,
            0.,
            DayCounter::Act365Fixed,
        )
        .with_leg_day_counters(DayCounter::Act360IncludeLast, DayCounter::Act360);
        let got = helper.par_spread(&first, &second, &disc);
        assert!((got - expected).abs() < 2e-15, "{got} vs {expected}");
    }
    // A common clipping factor must preserve tiny differences in gross returns.
    let a = DiscountCurve::new(start.add_days(2), vec![88. / 360.], vec![1e80]);
    let b = DiscountCurve::new(start.add_days(2), vec![88. / 360.], vec![2e80]);
    let swap = BasisSwapInstrument {
        start,
        end,
        spread: 0.,
        day_counter: DayCounter::Act360,
    };
    let got = swap.residual_two_curves(&a, &b, &disc);
    assert!((got / (5e-81 * 360. / 88.) - 1.).abs() < 1e-14, "{got:e}");
}

#[test]
fn unpaid_reset_must_extend_beyond_projection_and_settled_swaps_have_no_quote() {
    let start = ymd(2026, 2, 2);
    let end = start.add_days(2);
    let curve = |reference| DiscountCurve::new(reference, vec![1.], vec![0.96]);
    let swap = IrsSwapInstrument {
        start,
        end,
        fixed_rate: 0.,
        frequency: Frequency::Once,
        day_counter: DayCounter::Act360,
    };
    let irs = DiscountedIrsMultiHelper::new(0, 1, swap.clone())
        .with_curve_day_counter(DayCounter::Act365Fixed);
    let basis = TenorBasisMultiHelper::new(
        0,
        0,
        1,
        1,
        start,
        end,
        Frequency::Once,
        Frequency::Once,
        0.,
        DayCounter::Act360,
    );
    for (p, d) in [(end, start), (end.add_days(1), start), (start, end)] {
        let (p, d) = (curve(p), curve(d));
        assert!(swap.par_rate_with_discount(&p, &d).is_nan());
        assert!(irs.par_rate(&p, &d).is_nan());
        assert!(basis.par_spread(&p, &d, &d).is_nan());
        let direct = ql_curves::BasisSwapInstrument {
            start,
            end,
            spread: 0.,
            day_counter: DayCounter::Act360,
        };
        assert!(direct.residual_two_curves(&p, &d, &d).is_nan());
        if p.reference_date() >= end {
            assert!(direct.par_spread(&p).is_nan());
        }
    }
}
