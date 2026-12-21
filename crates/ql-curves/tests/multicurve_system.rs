use ql_ad::{Dual2, Real, TapeVar};
use ql_curves::{
    DepositInstrument, DiscountCurve, DiscountedIrsMultiHelper, FraInstrument,
    GenericMultiCurveResidual, GlobalBootstrap, GlobalBootstrapOptions, IrsSwapInstrument,
    MultiCurveHelper, MultiCurveJet2Evaluator, MultiCurveSystem, OisSwapInstrument,
    SingleCurveMultiAdapter, TenorBasisMultiHelper, YieldTermStructure, ZeroSpreadedCurve,
    fn_multicurve_helper,
};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::sync::Arc;

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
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
    assert_eq!(
        sys.split_ad_curves(&nodes).unwrap(),
        sys.to_ad_curves(&nodes)
    );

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
fn penalized_least_squares_jacobian_includes_penalty_and_residual_curvature() {
    let today = Date::from_ymd(2024, 1, 2).unwrap();
    let dc = DayCounter::Act365Fixed;
    let quotes = [0.030, 0.045, 0.035, 0.050];
    let build = |q: [f64; 4]| {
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
            forward_smoothness_weight: 0.2,
            ..GlobalBootstrapOptions::default()
        };
        MultiCurveSystem::from_helpers_with_options(today, 1, &[&h0, &h1, &h2, &h3], &opts).unwrap()
    };

    let sys = build(quotes);
    let jac = sys.jacobian_dtheta_dq();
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
