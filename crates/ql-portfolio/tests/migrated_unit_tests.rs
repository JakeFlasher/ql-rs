//! Migrated white-box unit tests formerly inside `crates/ql-portfolio/src/`,
//! consolidated into `tests/` so every single one runs under `cargo test -p ql-portfolio`.

mod quadratic_importance_sampling_unit_tests {
    use ql_ad::ScaledJetCoeff as Wide;
    use ql_portfolio::{
        QuadraticTiltError, optimize_pilot_mixture_masses, project_lower_bounded_simplex,
        solve_lugannani_rice_quantile,
    };

    #[test]
    fn project_lower_bounded_simplex_shift_invariance_and_residual() {
        let p1 = project_lower_bounded_simplex(&[1e17, 1e17, -2e17], 0.1);
        assert!((p1[0] - 0.45).abs() <= 1e-15, "p1={p1:?}");
        assert!((p1[1] - 0.45).abs() <= 1e-15, "p1={p1:?}");
        assert!((p1[2] - 0.1).abs() <= 1e-15, "p1={p1:?}");
        assert!((p1.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON);

        let p2 = project_lower_bounded_simplex(&[1e17; 3], 0.1);
        for &x in &p2 {
            assert!((x - 1.0 / 3.0).abs() <= 4.0 * f64::EPSILON, "p2={p2:?}");
            assert!(x >= 0.1);
        }
        assert!((p2.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON);

        let floor = 0.1 - 1e-16;
        let p3 = project_lower_bounded_simplex(&[-1e5; 10], floor);
        assert!(p3.iter().all(|&x| x >= floor), "p3={p3:?}");
        assert!(
            (p3.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON,
            "sum={} p3={p3:?}",
            p3.iter().sum::<f64>()
        );
    }

    #[test]
    fn optimize_pilot_mixture_masses_strict_floor_and_extreme_scales() {
        let invalid_floor_2 = 0.5_f64.next_up();
        assert!(2.0 * invalid_floor_2 > 1.0 && 2.0 * invalid_floor_2 <= 1.0 + 4.0 * f64::EPSILON);
        assert_eq!(
            optimize_pilot_mixture_masses(2, invalid_floor_2, &[]),
            Err(QuadraticTiltError::InvalidLoss)
        );
        let invalid_floor_3 = (1.0_f64 / 3.0).next_up().next_up();
        assert!(3.0 * invalid_floor_3 > 1.0 && 3.0 * invalid_floor_3 <= 1.0 + 4.0 * f64::EPSILON);
        assert_eq!(
            optimize_pilot_mixture_masses(3, invalid_floor_3, &[]),
            Err(QuadraticTiltError::InvalidLoss)
        );

        let samples_60 = vec![
            (Wide::from_f64(1.0), vec![1.0, 0.0]),
            (Wide::from_f64(1e-65), vec![0.0, 1.0]),
        ];
        let m60 = optimize_pilot_mixture_masses(2, 1e-60, &samples_60).unwrap();
        let target_60 = 1e-65_f64.sqrt();
        assert!(m60[0] >= 1e-60 && m60[1] >= 1e-60);
        assert!((m60[0] + m60[1] - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!(
            ((m60[1] - target_60) / target_60).abs() < 1e-10,
            "m60={m60:?}, target={target_60}"
        );

        let samples_160 = vec![
            (Wide::from_f64(1.0), vec![1.0, 0.0]),
            (Wide::from_f64(1e-165), vec![0.0, 1.0]),
        ];
        let m160 = optimize_pilot_mixture_masses(2, 1e-160, &samples_160).unwrap();
        let target_160 = 1e-165_f64.sqrt();
        assert!(m160[0] >= 1e-160 && m160[1] >= 1e-160);
        assert!((m160[0] + m160[1] - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!(
            ((m160[1] - target_160) / target_160).abs() < 1e-10,
            "m160={m160:?}, target={target_160}"
        );
    }

    #[test]
    fn solve_lugannani_rice_quantile_zero_left_endpoint_uses_ordered_midpoint() {
        let root_true = 1e-100_f64;
        let p_target = 0.01_f64;
        let q = solve_lugannani_rice_quantile(
            1.0 - p_target,
            Wide::from_f64(-f64::from_bits(1)),
            Wide::from_f64(1e-300),
            Wide::from_f64(0.0),
            Some(Wide::from_f64(1e10)),
            |x| {
                if x <= 0.0 {
                    Ok(0.4)
                } else {
                    let ratio = x / root_true;
                    Ok(0.4 / (1.0 + 39.0 * ratio))
                }
            },
        )
        .unwrap();
        assert!(
            ((q - root_true) / root_true).abs() < 1e-12,
            "got q={q:e}, expected {root_true:e}"
        );
    }
}

mod cb_ascot_xva_unit_tests {
    use ql_portfolio::cb_ascot_xva::__test_support::{
        AscotBasis, cluster_times, hybrid_continuation, polynomial_ascot_jet,
    };

    #[test]
    fn ascot_regression_uses_the_actual_rate_basis_and_all_mixed_entries() {
        let coefficients =
            AscotBasis::from_row_slice(&[10.0, 2.0, 3.0, 4.0, 0.5, 0.7, 0.9, 1.1, 1.3, 1.7]);
        let basis = |q: [f64; 3]| {
            let [x, z, y] = [q[0], 10.0 * q[1], q[2]];
            AscotBasis::from_row_slice(&[1.0, x, z, y, x * x, z * z, y * y, x * z, x * y, z * y])
        };
        let q = [0.2, 0.03, -0.1];
        let jet = polynomial_ascot_jet(&coefficients, &basis(q));
        for (a, b) in jet
            .hessian_upper
            .into_iter()
            .zip([1.0, 11.0, 1.3, 140.0, 17.0, 1.8])
        {
            assert!((a - b).abs() < 1e-13);
        }
        for i in 0..3 {
            for h in [1e-4, 5e-5, 2e-4] {
                let mut up = q;
                let mut dn = q;
                up[i] += h;
                dn[i] -= h;
                let fd = (hybrid_continuation(&coefficients, &basis(up)).unwrap()
                    - hybrid_continuation(&coefficients, &basis(dn)).unwrap())
                    / (2.0 * h);
                assert!((fd - jet.gradient[i]).abs() < 1e-9);
            }
        }
        assert_eq!(
            polynomial_ascot_jet(&(-coefficients), &basis(q)),
            ccb::ChebyshevJet3D::default()
        );
    }

    #[test]
    fn clusters_use_native_representatives_and_keep_nontransitive_aliases() {
        let call = 219.0 / 365.0;
        let expiry = 73.0 / 365.0 + 146.0 / 365.0;
        let future = expiry + 1e-9;
        for order in [[call, expiry, future], [future, expiry, call]] {
            let (times, aliases) = cluster_times(order.to_vec(), &[call]);
            assert_eq!(times, [call, future]);
            assert_eq!(aliases[&expiry.to_bits()], aliases[&call.to_bits()]);
            assert_ne!(aliases[&future.to_bits()], aliases[&call.to_bits()]);
        }
        let a = 0.6;
        let b = a + 4.0 * f64::EPSILON;
        let c = a + 8.0 * f64::EPSILON;
        let (times, aliases) = cluster_times(vec![c, b, a], &[b]);
        assert_eq!(times, [b, c]);
        assert_eq!(aliases[&a.to_bits()], 0);
        assert_eq!(aliases[&c.to_bits()], 1);
        let (times, aliases) = cluster_times(vec![-0.0, 0.0], &[0.0]);
        assert_eq!(times[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(aliases[&(-0.0_f64).to_bits()], aliases[&0.0_f64.to_bits()]);
    }
}

mod cross_factor_unit_tests {
    use ql_ad::{Dual2, Real};
    use ql_portfolio::cb_ascot_xva::__test_support::contract_dual2;

    fn power<T: Real>(x: T, n: usize) -> T {
        (0..n).fold(T::one(), |v, _| v * x)
    }

    fn monomial<T: Real>(q: [T; 3], e: [usize; 3], d: [usize; 3]) -> T {
        let mut out = T::one();
        for a in 0..3 {
            if d[a] > e[a] {
                return T::zero();
            }
            for j in 0..d[a] {
                out = out * (e[a] - j) as f64;
            }
            out *= power(q[a], e[a] - d[a]);
        }
        out
    }

    #[test]
    fn w12_all_twenty_cubic_coefficients_full_pullback_and_mapping() {
        let theta = [
            Dual2::<3>::variable(90.0, 0),
            Dual2::variable(0.02, 1),
            Dual2::variable(0.1, 2),
        ];
        let q = [
            (theta[0] * (theta[1] * 0.7 + theta[2].exp() * 0.03).exp() - 4.0).ln(),
            theta[1] * 0.8,
            theta[2] * 0.6,
        ];
        let base = q.map(|x| x.val);
        let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        let triples = [
            (0, 0, 0),
            (0, 0, 1),
            (0, 0, 2),
            (0, 1, 1),
            (0, 1, 2),
            (0, 2, 2),
            (1, 1, 1),
            (1, 1, 2),
            (1, 2, 2),
            (2, 2, 2),
        ];
        let mut residual = 0.0_f64;
        let mut count = 0;
        let mut compare = |a: Dual2<3>, b: Dual2<3>| {
            residual = residual.max((a.val - b.val).abs());
            for i in 0..3 {
                residual = residual.max((a.d1[i] - b.d1[i]).abs());
                for j in 0..3 {
                    residual = residual.max((a.d2[i][j] - b.d2[i][j]).abs());
                }
            }
        };
        for x in 0..=3 {
            for z in 0..=3 - x {
                for y in 0..=3 - x - z {
                    let e = [x, z, y];
                    count += 1;
                    let jet = ccb::ChebyshevJet3DOrder3 {
                        value: monomial(base, e, [0; 3]),
                        gradient: std::array::from_fn(|a| {
                            let mut d = [0; 3];
                            d[a] += 1;
                            monomial(base, e, d)
                        }),
                        hessian_upper: pairs.map(|(a, b)| {
                            let mut d = [0; 3];
                            d[a] += 1;
                            d[b] += 1;
                            monomial(base, e, d)
                        }),
                        third_upper: triples.map(|(a, b, c)| {
                            let mut d = [0; 3];
                            d[a] += 1;
                            d[b] += 1;
                            d[c] += 1;
                            monomial(base, e, d)
                        }),
                    };
                    let (v, g) = contract_dual2(jet, q);
                    compare(v, monomial(q, e, [0; 3]));
                    for a in 0..3 {
                        let mut d = [0; 3];
                        d[a] = 1;
                        let expected = monomial(q, e, d);
                        compare(g[a], expected);
                        let b = match a {
                            0 => q[0].exp(),
                            2 => q[2].exp() * 0.02,
                            _ => Dual2::one(),
                        };
                        compare(g[a] / b, expected / b);
                    }
                }
            }
        }
        assert_eq!(count, 20);
        assert!(residual < 3e-12);
    }

    #[test]
    fn w12_stopped_default_score_second_order_and_bump_ladder() {
        let masses = [0.03, 0.04, 0.05];
        let decay = [0.9, 0.8, 0.7];
        for stop in [None, Some(1)] {
            let f = |theta: f64| {
                let mut likelihood = 1.0;
                for (k, (&h, &b)) in masses.iter().zip(&decay).enumerate() {
                    if stop.is_some_and(|s| k > s) {
                        break;
                    }
                    let mass = h * (b * theta).exp();
                    likelihood *= if stop == Some(k) {
                        -(-mass).exp_m1() / -(-h).exp_m1()
                    } else {
                        (h - mass).exp()
                    };
                }
                (2.0 + theta + theta * theta) * likelihood
            };
            let (mut s, mut ss) = (0.0, 0.0);
            for (k, (&h, &b)) in masses.iter().zip(&decay).enumerate() {
                if stop.is_some_and(|s| k > s) {
                    break;
                }
                let first = h * b;
                let second = h * b * b;
                if stop == Some(k) {
                    let r = (-h).exp() / -(-h).exp_m1();
                    s += r * first;
                    ss += r * second - r * (1.0 + r) * first * first;
                } else {
                    s -= first;
                    ss -= second;
                }
            }
            let expected = 2.0 + 2.0 * s + 2.0 * (ss + s * s);
            let mut errors = Vec::new();
            for bump in [0.01, 0.003, 0.001] {
                errors.push(((f(bump) - 2.0 * f(0.0) + f(-bump)) / (bump * bump) - expected).abs());
            }
            assert!(errors[2] < errors[0] && errors[2] < 1e-5);
        }
    }
}

mod quote_novation_unit_tests {
    use ql_portfolio::cb_ascot_xva::__test_support::{QuoteBest, quote_improves};

    #[test]
    fn numeric_ties_preserve_winner_zero_bits_and_legal_gross_order() {
        let mut b = QuoteBest {
            rank: 0,
            indices: vec![],
            objective: -0.0,
            compressed: 1.0,
            novated: 2.0,
            fees: 0.0,
            limits: vec![],
        };
        assert!(!quote_improves(0.0, 1.0, 2.0, 1, &b));
        assert_eq!(b.objective.to_bits(), (-0.0_f64).to_bits());
        assert!(quote_improves(0.0, 2.0, 3.0, 1, &b));
        b.compressed = 2.0;
        b.rank = 1;
        b.objective = 0.0;
        assert!(quote_improves(-0.0, 2.0, 1.0, 3, &b));
        assert!(!quote_improves(-0.0, 2.0, 3.0, 0, &b));
        assert!(quote_improves(-0.0, 2.0, 2.0, 0, &b));
        assert!(!quote_improves(1.0, 100.0, 0.0, 0, &b));
    }
}

mod sa_cva_collateral_bnb_unit_tests {
    use ql_portfolio::cb_ascot_xva::__test_support::{
        SaInterval as I, SaIntervalWorkspace, sa_cva_tie_cmp as tie_cmp, sa_interval,
    };
    use ql_portfolio::cb_ascot_xva::capital_margin_bnb::CapitalCertifiedIntervalV15 as Interval;
    use ql_portfolio::cb_ascot_xva::sa_cva_collateral_bnb::SaCvaDecisionV16;
    use ql_xva::{
        PreparedSaCvaV16, SaCvaComponentV16, SaCvaFactorV16, SaCvaHedgeKindV16,
        SaCvaHedgeRecognitionV16, SaCvaHedgeV16, SaCvaInputV16, SaCvaRiskClassV16,
        SaCvaRiskTypeV16, SaCvaSpecV16, SaCvaTenorV16, SaCvaUnitV16, SaCvaWorkspaceV16,
        prepare_sa_cva_v16, try_evaluate_sa_cva_v16,
    };

    #[test]
    fn outward_adapter_preserves_nonnegative_zero_and_fails_open() {
        for x in [
            I::raw(-1.0, 0.0).abs(),
            I::raw(-2.0, 1.0).sqr(),
            I::point(0.0).sqrt(),
            I::raw(-2.0, 0.0).positive(),
        ] {
            assert_eq!(x.ends().unwrap().0.to_bits(), 0.0f64.to_bits());
        }
        let eta = f64::from_bits(1);
        assert_eq!((I::point(eta) * I::point(0.5)).ends(), Some((0.0, eta)));
        assert!((I::point(f64::MAX) + I::point(f64::MAX)).ends().is_none());
        assert!((I::point(-f64::MAX) - I::point(f64::MAX)).ends().is_none());
        assert!((I::point(1.0) / I::raw(-1.0, 1.0)).ends().is_none());
        for raw in [
            Interval::Finite {
                lo: f64::NAN,
                hi: 1.0,
            },
            Interval::Finite { lo: 2.0, hi: 1.0 },
            Interval::Finite {
                lo: 0.0,
                hi: f64::INFINITY,
            },
        ] {
            assert!(I(raw).hull(I::point(0.0)).ends().is_none());
        }
    }

    #[test]
    fn tie_order_uses_every_declared_gross_measure_then_rank() {
        let base = SaCvaDecisionV16 {
            rank: 0,
            indices: [0; 6],
            hedge_lots: [0; 3],
            upgrade_units: 0,
            novation_lots: 0,
            transformed_gross_units: 0.0,
            novated_gross_face: 0.0,
            hedge_gross_turnover: 0.0,
        };
        for field in 0..4 {
            let mut worse = base.clone();
            match field {
                0 => worse.transformed_gross_units = 1.0,
                1 => worse.novated_gross_face = 1.0,
                2 => worse.hedge_gross_turnover = 1.0,
                _ => worse.rank = 1,
            };
            assert!(tie_cmp(&base, 1.0, &worse, 1.0).is_lt());
            assert!(tie_cmp(&base, 2.0, &worse, 1.0).is_gt());
        }
    }

    fn ir_norm(factors: &[(&str, SaCvaTenorV16)]) -> PreparedSaCvaV16 {
        prepare_sa_cva_v16(&SaCvaSpecV16::new(
            "USD",
            factors
                .iter()
                .enumerate()
                .map(|(i, &(currency, tenor))| SaCvaFactorV16 {
                    factor_id: format!("ir{i}"),
                    risk_class: SaCvaRiskClassV16::InterestRate,
                    risk_type: SaCvaRiskTypeV16::Delta,
                    unit: SaCvaUnitV16::CashPerAbsoluteMove,
                    component: SaCvaComponentV16::Yield,
                    currency: Some(currency.into()),
                    bucket: 0,
                    sector: None,
                    quality: None,
                    tenor,
                    name_id: None,
                    legal_group_id: None,
                    index_series: None,
                    qualified_index: false,
                })
                .collect(),
            vec![SaCvaHedgeV16 {
                trade_id: "hedge".into(),
                kind: SaCvaHedgeKindV16::MarketRisk,
                recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
                credit_designation: None,
            }],
        ))
        .unwrap()
    }

    #[test]
    fn signed_cross_terms_disallowance_and_capped_sums_enclose_every_choice() {
        let p = ir_norm(&[("USD", SaCvaTenorV16::Y1), ("USD", SaCvaTenorV16::Y2)]);
        let cva = [1000.0, -900.0];
        let boxes = [I::raw(-300.0, 300.0), I::raw(-200.0, 200.0)];
        let mut scratch = SaIntervalWorkspace::new(&p);
        let b = sa_interval(&p, &cva.map(I::point), &boxes, &mut scratch);
        assert!(b.ends().is_some());
        let mut w = SaCvaWorkspaceV16::new(&p);
        for a in [-300.0, -100.0, 0.0, 100.0, 300.0] {
            for h in [-200.0, -100.0, 0.0, 100.0, 200.0] {
                let hedge = [a, h];
                let r = try_evaluate_sa_cva_v16(
                    &p,
                    SaCvaInputV16 {
                        cva: &cva,
                        hedges: &hedge,
                    },
                    &mut w,
                )
                .unwrap();
                assert!(b.0.contains(r.total));
                let point = sa_interval(&p, &cva.map(I::point), &hedge.map(I::point), &mut scratch);
                assert!(point.0.contains(r.total));
            }
        }
        let perfect = try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &cva,
                hedges: &cva,
            },
            &mut w,
        )
        .unwrap();
        assert!(perfect.total > 0.0);
    }

    #[test]
    fn single_factor_completion_keeps_positive_floor_and_zero_scale_boxes_certified() {
        let p = ir_norm(&[("USD", SaCvaTenorV16::Y1)]);
        let mut scratch = SaIntervalWorkspace::new(&p);
        let mut w = SaCvaWorkspaceV16::new(&p);
        for sign in [-1.0, 1.0] {
            let cva = [sign * 1000.0];
            let hedge_box = [I::raw(-2000.0, 2000.0)];
            let b = sa_interval(&p, &cva.map(I::point), &hedge_box, &mut scratch);
            let floor = p.spec().m_cva * p.risk_weights()[0] * 1000.0 * (0.01_f64 / 1.01).sqrt();
            assert!(b.ends().unwrap().0 >= floor * (1.0 - 1e-9));
            for h in [-2000.0, -1000.0, 0.0, 1000.0 / 1.01, 1000.0, 2000.0] {
                let hedges = [sign * h];
                let r = try_evaluate_sa_cva_v16(
                    &p,
                    SaCvaInputV16 {
                        cva: &cva,
                        hedges: &hedges,
                    },
                    &mut w,
                )
                .unwrap();
                assert!(b.0.contains(r.total));
                let point =
                    sa_interval(&p, &cva.map(I::point), &hedges.map(I::point), &mut scratch);
                assert!(point.0.contains(r.total));
            }
        }
        let z = [I::point(0.0)];
        assert_eq!(
            sa_interval(&p, &z, &z, &mut scratch).ends(),
            Some((0.0, 0.0))
        );
        let b = sa_interval(&p, &z, &[I::raw(0.0, 1000.0)], &mut scratch);
        assert_eq!(b.ends().unwrap().0, 0.0);
        for h in [0.0, 1e-310, 1e-105, 1e-90, 1.0, 1000.0] {
            let r = try_evaluate_sa_cva_v16(
                &p,
                SaCvaInputV16 {
                    cva: &[0.0],
                    hedges: &[h],
                },
                &mut w,
            )
            .unwrap();
            assert!(b.0.contains(r.total));
        }
        for extreme in [1e-140, 1e140] {
            assert!(
                sa_interval(&p, &[I::point(extreme)], &z, &mut scratch)
                    .ends()
                    .is_none()
            );
        }
    }

    #[test]
    fn multi_bucket_point_scale_is_tight_and_encloses_signed_wide_leaves() {
        let p = ir_norm(&[("USD", SaCvaTenorV16::Y1), ("EUR", SaCvaTenorV16::Y1)]);
        let mut scratch = SaIntervalWorkspace::new(&p);
        let mut w = SaCvaWorkspaceV16::new(&p);
        let b = sa_interval(
            &p,
            &[I::raw(100.0, 1000.0), I::raw(200.0, 2000.0)],
            &[I::point(0.0); 2],
            &mut scratch,
        );
        let minimum = try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &[100.0, 200.0],
                hedges: &[0.0; 2],
            },
            &mut w,
        )
        .unwrap()
        .total;
        assert!(b.ends().unwrap().0 >= minimum * (1.0 - 1e-9));
        for a in [100.0, 500.0, 1000.0] {
            for c in [200.0, 1000.0, 2000.0] {
                let r = try_evaluate_sa_cva_v16(
                    &p,
                    SaCvaInputV16 {
                        cva: &[a, c],
                        hedges: &[0.0; 2],
                    },
                    &mut w,
                )
                .unwrap();
                assert!(b.0.contains(r.total));
            }
        }
        let p = ir_norm(&[
            ("USD", SaCvaTenorV16::Y1),
            ("USD", SaCvaTenorV16::Y2),
            ("EUR", SaCvaTenorV16::Y1),
            ("JPY", SaCvaTenorV16::Y1),
        ]);
        let mut scratch = SaIntervalWorkspace::new(&p);
        let mut w = SaCvaWorkspaceV16::new(&p);
        for exponent in [-280, 0, 280] {
            let scale = 2.0_f64.powi(exponent);
            for cva in [[0.0; 4], [1000.0, -900.0, 700.0, -700.0].map(|x| x * scale)] {
                let b = sa_interval(
                    &p,
                    &cva.map(I::point),
                    &[I::raw(-2000.0 * scale, 2000.0 * scale); 4],
                    &mut scratch,
                );
                assert!(b.ends().is_some());
                for a in [-2000.0, -900.0, 0.0, 1000.0, 2000.0] {
                    for h in [-2000.0, 0.0, 2000.0] {
                        let hedges = [a, h, -a, -h].map(|x| x * scale);
                        let r = try_evaluate_sa_cva_v16(
                            &p,
                            SaCvaInputV16 {
                                cva: &cva,
                                hedges: &hedges,
                            },
                            &mut w,
                        )
                        .unwrap();
                        assert!(b.0.contains(r.total));
                        let point = sa_interval(
                            &p,
                            &cva.map(I::point),
                            &hedges.map(I::point),
                            &mut scratch,
                        );
                        assert!(point.0.contains(r.total));
                    }
                }
                if cva == [0.0; 4] {
                    let r = try_evaluate_sa_cva_v16(
                        &p,
                        SaCvaInputV16 {
                            cva: &cva,
                            hedges: &[1e-310, -1e-310, 2e-310, -2e-310],
                        },
                        &mut w,
                    )
                    .unwrap();
                    assert!(b.0.contains(r.total));
                }
            }
        }
    }
}

mod frtb_drc_clearing_bnb_unit_tests {
    use ql_portfolio::cb_ascot_xva::__test_support::{
        DrcBlockCoords, DrcIvScratch, drc_eval_leaf_scalar, drc_iv_eval_subtree, drc_prepared_axes,
    };
    use ql_portfolio::cb_ascot_xva::frtb_drc_clearing_bnb::{
        FrtbDrcClearingAxes, FrtbDrcClearingBnbSpec, FrtbDrcHedgeLegSpec, FrtbDrcHedgeOverlay,
        prepare_frtb_drc_clearing_bnb,
    };
    use ql_portfolio::cb_ascot_xva::qccp_clearing_frtb_bnb::{
        QccpClearingFrtbBook, QccpClearingFrtbContext, QccpClearingFrtbRoute,
        QccpClearingQuoteCoordinate,
    };
    use ql_time::Date;
    use ql_xva::{
        FrtbDrcBucket, FrtbDrcCreditQuality, FrtbDrcInstrumentKind, FrtbDrcPosition,
        FrtbDrcRegulatoryProfile, FrtbDrcSeniority, FrtbDrcSpec, FrtbSbmBucket,
        FrtbSbmRegulatoryProfile, FrtbSbmRiskClass, FrtbSbmSpec, QccpAccountEad,
        QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile, QccpSpec,
        QccpSubAccountIdentity,
    };

    #[test]
    fn subtree_interval_enclosures_contain_every_leaf_across_sub_boxes() {
        let spec = FrtbDrcClearingBnbSpec::<2> {
            context: QccpClearingFrtbContext {
                as_of: Date::from_ymd(2026, 3, 2).unwrap(),
                scenario_tag: "Medium".into(),
                reporting_currency: "USD".into(),
                parameter_version: "mar22".into(),
                quotes: vec![
                    QccpClearingQuoteCoordinate {
                        id: "q0".into(),
                        raw_value: 0.01,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                    QccpClearingQuoteCoordinate {
                        id: "q1".into(),
                        raw_value: 0.015,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                ],
            },
            sbm: FrtbSbmSpec {
                profile: FrtbSbmRegulatoryProfile::BaselMar21,
                buckets: vec![FrtbSbmBucket {
                    risk_class: FrtbSbmRiskClass::CsrNonSec,
                    bucket_id: 1,
                    delta_sensitivities: vec![8.0, -3.0],
                    delta_risk_weights: vec![0.03, 0.04],
                    vega_sensitivities: vec![1.2, 0.7],
                    vega_risk_weights: vec![0.25, 0.25],
                    curvature_up_pnl: vec![-0.05, -0.02],
                    curvature_down_pnl: vec![-0.08, -0.04],
                    curvature_shock_weights: vec![0.03, 0.04],
                    intra_bucket_corr: vec![1.0, 0.5, 0.5, 1.0],
                }],
                inter_bucket_corr: vec![],
                exotic_residual_notionals: vec![20.0],
                other_residual_notionals: vec![40.0],
            },
            drc: FrtbDrcSpec {
                profile: FrtbDrcRegulatoryProfile::BaselMar22,
                positions: vec![
                    FrtbDrcPosition {
                        position_id: "cb-long".into(),
                        obligor_id: "corp-a".into(),
                        bucket: FrtbDrcBucket::Corporates,
                        credit_quality: FrtbDrcCreditQuality::Bb,
                        sovereign_zero_rw_exempt: false,
                        maturity_years: 0.8,
                        instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                            is_long: true,
                            debt_seniority: FrtbDrcSeniority::SeniorDebt,
                            face_notional: 100.0,
                            dirty_market_value: 118.0,
                            embedded_conversion_option_value: 22.0,
                        },
                    },
                    FrtbDrcPosition {
                        position_id: "eq-long".into(),
                        obligor_id: "corp-b".into(),
                        bucket: FrtbDrcBucket::Corporates,
                        credit_quality: FrtbDrcCreditQuality::Bbb,
                        sovereign_zero_rw_exempt: false,
                        maturity_years: 1.0,
                        instrument: FrtbDrcInstrumentKind::CashEquity {
                            is_long: true,
                            market_value: 50.0,
                            quarter_year_horizon: false,
                        },
                    },
                ],
            },
            drc_overlays: vec![
                FrtbDrcHedgeOverlay {
                    overlay_id: "unhedged".into(),
                    legs: vec![],
                    execution_carry_cost: 0.0,
                },
                FrtbDrcHedgeOverlay {
                    overlay_id: "partial-eq-put".into(),
                    legs: vec![FrtbDrcHedgeLegSpec {
                        leg_id: "put-a".into(),
                        obligor_id: "corp-a".into(),
                        bucket: FrtbDrcBucket::Corporates,
                        credit_quality: FrtbDrcCreditQuality::Bb,
                        sovereign_zero_rw_exempt: false,
                        seniority: FrtbDrcSeniority::Equity,
                        maturity_years: 0.8,
                        protection_notional: 30.0,
                    }],
                    execution_carry_cost: 0.25,
                },
            ],
            qccp: QccpSpec {
                profile: QccpRegulatoryProfile::BaselCre54,
                accounts: vec![
                    QccpAccountEad {
                        account_id: "house".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::House,
                        ead: 80.0,
                        client_protection: None,
                    },
                    QccpAccountEad {
                        account_id: "client".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::Client,
                        ead: 60.0,
                        client_protection: Some(QccpClientProtection::Unprotected),
                    },
                ],
                default_funds: vec![QccpDefaultFund {
                    member_id: "cm-1".into(),
                    member_prefunded: 12.0,
                    ccp_own_prefunded: 20.0,
                }],
                non_qccp_cap: None,
            },
            axes: FrtbDrcClearingAxes {
                routes: vec![
                    QccpClearingFrtbRoute::Bilateral,
                    QccpClearingFrtbRoute::Qccp,
                ],
                books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
                compression_lots: vec![0, 1],
                drc_hedge_overlays: vec![0, 1],
                quote_hedges: vec![vec![0.0, 0.0], vec![0.01, 0.01], vec![0.03, 0.02]],
                client_account_routes: vec![None, Some(1)],
                default_fund_routes: vec![0],
            },
            capital_cap: None,
        };

        let p = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
        let axes = drc_prepared_axes(&p);
        let mut scratch = DrcIvScratch::new(2);
        let mut certified_boxes = 0usize;

        for r_idx in 0..axes.routes.len() {
            for b_idx in 0..axes.books.len() {
                for l_idx in 0..axes.compression_lots.len() {
                    for o_idx in 0..axes.drc_hedge_overlays.len() {
                        let block = DrcBlockCoords {
                            route_idx: r_idx,
                            book_idx: b_idx,
                            lot_idx: l_idx,
                            overlay_idx: o_idx,
                        };
                        for h0 in 0..axes.quote_hedges.len() {
                            for h1 in (h0 + 1)..=axes.quote_hedges.len() {
                                for a0 in 0..axes.client_account_routes.len() {
                                    for a1 in (a0 + 1)..=axes.client_account_routes.len() {
                                        if let Some(bounds) = drc_iv_eval_subtree(
                                            &p,
                                            block,
                                            h0..h1,
                                            a0..a1,
                                            0..1,
                                            &mut scratch,
                                        ) {
                                            certified_boxes += 1;
                                            for h in h0..h1 {
                                                for a in a0..a1 {
                                                    let (route_capital, objective) =
                                                        drc_eval_leaf_scalar(&p, block, h, a, 0)
                                                            .unwrap();
                                                    assert!(
                                                        bounds.route_cap_lo <= route_capital
                                                            && route_capital <= bounds.route_cap_hi,
                                                        "route_capital={route_capital} outside [{}, {}]",
                                                        bounds.route_cap_lo,
                                                        bounds.route_cap_hi
                                                    );
                                                    assert!(
                                                        bounds.obj_lo <= objective
                                                            && objective <= bounds.obj_hi,
                                                        "objective={objective} outside [{}, {}]",
                                                        bounds.obj_lo,
                                                        bounds.obj_hi
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(certified_boxes > 100);
    }
}

mod frtb_ctp_ima_bnb_unit_tests {
    use ql_portfolio::cb_ascot_xva::__test_support::{
        CtpImaBnbScratch, CtpImaBoxRange, CtpImaGridIndices, ctp_ima_check_leaf_scalar_totals,
        ctp_ima_iv_eval_box, ctp_ima_prepared_axes,
    };
    use ql_portfolio::cb_ascot_xva::frtb_ctp_ima_bnb::{
        FrtbCtpImaBnbAxes, FrtbCtpImaBnbSpec, FrtbImaDeskSpec, FrtbNmrfVendorOption,
        prepare_frtb_ctp_ima_bnb,
    };
    use ql_portfolio::cb_ascot_xva::qccp_clearing_frtb_bnb::{
        QccpClearingFrtbContext, QccpClearingFrtbRoute, QccpClearingQuoteCoordinate,
    };
    use ql_time::Date;
    use ql_xva::{
        FrtbCtpBucketSensitivityDelta, FrtbCtpDrcSpec, FrtbCtpHedgeLotSpec, FrtbCtpInstrumentKind,
        FrtbCtpPosition, FrtbSecSbmBucket, FrtbSecSbmFactorMeta, FrtbSecSbmRiskClass,
        FrtbSecSbmSpec, PlatZone, QccpAccountEad, QccpClientProtection, QccpDefaultFund,
        QccpRegulatoryProfile, QccpSpec, QccpSubAccountIdentity, SecTrancheCapitalApproach,
        TradeNmrfContribution, build_csr_sec_intra_corr_matrix, csr_sec_ctp_default_risk_weight,
    };

    #[test]
    fn subtree_interval_bounds_enclose_every_leaf_across_sub_boxes() {
        let num_trades = 4;
        let s_count = 24;
        let risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5] = std::array::from_fn(|rc| {
            std::array::from_fn(|lh| {
                std::array::from_fn(|pr| {
                    (0..s_count)
                        .map(|s| {
                            (0..num_trades)
                                .map(|m| {
                                    let phase =
                                        (s as f64) * 0.29 + (rc + lh + pr + m) as f64 * 0.41;
                                    (1.5 + 0.3 * (m as f64)) * phase.sin()
                                        + if s < 3 { 2.2 + 0.2 * (rc as f64) } else { -0.1 }
                                })
                                .collect()
                        })
                        .collect()
                })
            })
        });

        let factors = vec![
            FrtbSecSbmFactorMeta {
                tranche_attachment: 0.0,
                tranche_detachment: 0.03,
                name_id: "CDX.IG".into(),
                tenor_years: 5.0,
                curve_id: "CDX.IG.5Y".into(),
            },
            FrtbSecSbmFactorMeta {
                tranche_attachment: 0.0,
                tranche_detachment: 1.0,
                name_id: "CDX.IG".into(),
                tenor_years: 5.0,
                curve_id: "CDX.IG.5Y".into(),
            },
        ];
        let rw1 = csr_sec_ctp_default_risk_weight(1).unwrap();
        let corr = build_csr_sec_intra_corr_matrix(FrtbSecSbmRiskClass::CsrSecCtp, &factors);

        let spec = FrtbCtpImaBnbSpec::<2> {
            context: QccpClearingFrtbContext {
                as_of: Date::from_ymd(2026, 4, 10).unwrap(),
                scenario_tag: "Medium".into(),
                reporting_currency: "USD".into(),
                parameter_version: "mar21-mar22-mar33-cre54".into(),
                quotes: vec![
                    QccpClearingQuoteCoordinate {
                        id: "ctp-ig-spread".into(),
                        raw_value: 0.008,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                    QccpClearingQuoteCoordinate {
                        id: "ima-eq-vol".into(),
                        raw_value: 0.015,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                ],
            },
            ctp_drc: FrtbCtpDrcSpec {
                positions: vec![FrtbCtpPosition {
                    position_id: "tr-eq-0-3".into(),
                    bucket_id: 1,
                    pool_id: "CDX.IG".into(),
                    maturity_years: 1.0,
                    instrument: FrtbCtpInstrumentKind::Tranche {
                        is_long: true,
                        attachment: 0.0,
                        detachment: 0.03,
                        pool_notional: 100.0,
                        market_value: 18.0,
                        approach: SecTrancheCapitalApproach::SecSa {
                            k_sa: 0.04,
                            delinquent_ratio_w: 0.0,
                            is_senior: false,
                            is_stc: false,
                            is_resecuritization: false,
                        },
                    },
                }],
            },
            ctp_sbm: FrtbSecSbmSpec {
                risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
                buckets: vec![FrtbSecSbmBucket {
                    bucket_id: 1,
                    delta_sensitivities: vec![60.0, 20.0],
                    delta_risk_weights: vec![rw1, rw1],
                    vega_sensitivities: vec![4.0, 2.0],
                    vega_risk_weights: vec![0.35, 0.35],
                    curvature_up_pnl: vec![-1.8, -0.6],
                    curvature_down_pnl: vec![-2.6, -0.9],
                    curvature_shock_weights: vec![rw1, rw1],
                    intra_bucket_corr: corr,
                    vega_intra_bucket_corr: None,
                }],
                custom_inter_bucket_corr: None,
            },
            ctp_hedges: vec![FrtbCtpHedgeLotSpec {
                hedge_id: "idx-short".into(),
                unit_drc_positions: vec![FrtbCtpPosition {
                    position_id: "idx-h".into(),
                    bucket_id: 1,
                    pool_id: "CDX.IG".into(),
                    maturity_years: 1.0,
                    instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                        is_long: false,
                        index_notional: 50.0,
                        mtm_pnl: 0.0,
                        lgd: 0.60,
                        default_risk_weight: 0.02,
                    },
                }],
                unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                    bucket_id: 1,
                    delta_per_lot: vec![-15.0, -25.0],
                    vega_per_lot: vec![-1.0, -0.5],
                    curvature_up_pnl_per_lot: vec![0.4, 0.2],
                    curvature_down_pnl_per_lot: vec![0.6, 0.3],
                }],
            }],
            ctp_hedge_unit_costs: vec![0.35],
            num_trades,
            risk_class_blocks,
            desks: vec![
                FrtbImaDeskSpec {
                    desk_id: "rates-green".into(),
                    plat_zone: PlatZone::Green,
                    standalone_sa_capital: 42.0,
                    drc_ima_contribution: 3.5,
                    trade_indices: vec![0, 1],
                },
                FrtbImaDeskSpec {
                    desk_id: "credit-amber".into(),
                    plat_zone: PlatZone::Amber,
                    standalone_sa_capital: 35.0,
                    drc_ima_contribution: 2.5,
                    trade_indices: vec![2],
                },
                FrtbImaDeskSpec {
                    desk_id: "exotics-red".into(),
                    plat_zone: PlatZone::Red,
                    standalone_sa_capital: 12.0,
                    drc_ima_contribution: 1.5,
                    trade_indices: vec![3],
                },
            ],
            nmrf_options: vec![FrtbNmrfVendorOption {
                bucket_id: "nmrf-cms-basis".into(),
                contribution: TradeNmrfContribution::NonIdiosyncratic(vec![4.0, 2.0, 3.0, 1.0]),
                modellable_imcc_impact_scale: 0.20,
                vendor_subscription_cost: 1.25,
            }],
            bank_wide_var_99_exceptions: 5,
            prior_59_days_imcc_ses: None,
            qccp: QccpSpec {
                profile: QccpRegulatoryProfile::BaselCre54,
                accounts: vec![
                    QccpAccountEad {
                        account_id: "house".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::House,
                        ead: 90.0,
                        client_protection: None,
                    },
                    QccpAccountEad {
                        account_id: "client".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::Client,
                        ead: 70.0,
                        client_protection: Some(QccpClientProtection::Protected),
                    },
                ],
                default_funds: vec![QccpDefaultFund {
                    member_id: "cm-1".into(),
                    member_prefunded: 15.0,
                    ccp_own_prefunded: 25.0,
                }],
                non_qccp_cap: None,
            },
            axes: FrtbCtpImaBnbAxes {
                routes: vec![
                    QccpClearingFrtbRoute::Bilateral,
                    QccpClearingFrtbRoute::Qccp,
                ],
                ctp_hedge_lots: vec![vec![0.0], vec![1.0]],
                desk_ima_masks: vec![0b000, 0b001, 0b011],
                nmrf_subscription_masks: vec![0b0, 0b1],
                quote_hedges: vec![vec![0.0, 0.0], vec![0.01, -0.005]],
                client_account_routes: vec![None, Some(1)],
                default_fund_routes: vec![0],
            },
            capital_cap: None,
        };

        let p = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
        let axes = ctp_ima_prepared_axes(&p);
        let mut scratch = CtpImaBnbScratch::new(2);
        let mut checked = 0usize;

        for r0 in 0..axes.routes.len() {
            for r1 in (r0 + 1)..=axes.routes.len() {
                for c0 in 0..axes.ctp_hedge_lots.len() {
                    for c1 in (c0 + 1)..=axes.ctp_hedge_lots.len() {
                        for d0 in 0..axes.desk_ima_masks.len() {
                            for d1 in (d0 + 1)..=axes.desk_ima_masks.len() {
                                for n0 in 0..axes.nmrf_subscription_masks.len() {
                                    for n1 in (n0 + 1)..=axes.nmrf_subscription_masks.len() {
                                        let bx = CtpImaBoxRange {
                                            r: r0..r1,
                                            c: c0..c1,
                                            d: d0..d1,
                                            n: n0..n1,
                                            h: 0..axes.quote_hedges.len(),
                                            a: 0..axes.client_account_routes.len(),
                                            f: 0..1,
                                        };
                                        let bounds = ctp_ima_iv_eval_box(&p, &bx, &mut scratch)
                                            .unwrap()
                                            .unwrap();
                                        checked += 1;
                                        for r in r0..r1 {
                                            for c in c0..c1 {
                                                for d in d0..d1 {
                                                    for n in n0..n1 {
                                                        for h in 0..axes.quote_hedges.len() {
                                                            for a in
                                                                0..axes.client_account_routes.len()
                                                            {
                                                                let idx = CtpImaGridIndices {
                                                                    r,
                                                                    c,
                                                                    d,
                                                                    n,
                                                                    h,
                                                                    a,
                                                                    f: 0,
                                                                };
                                                                if let Some((reg_cap, obj)) =
                                                                    ctp_ima_check_leaf_scalar_totals(
                                                                        &p,
                                                                        idx,
                                                                        &mut scratch,
                                                                    )
                                                                    .unwrap()
                                                                {
                                                                    assert!(
                                                                        bounds.reg_cap_lo <= reg_cap
                                                                            && reg_cap
                                                                                <= bounds.reg_cap_hi,
                                                                        "reg_cap={reg_cap} outside [{}, {}]",
                                                                        bounds.reg_cap_lo,
                                                                        bounds.reg_cap_hi
                                                                    );
                                                                    assert!(
                                                                        bounds.obj_lo <= obj
                                                                            && obj <= bounds.obj_hi,
                                                                        "obj={obj} outside [{}, {}]",
                                                                        bounds.obj_lo,
                                                                        bounds.obj_hi
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 100);
    }
}

mod capital_margin_bnb_unit_tests {
    use ql_portfolio::cb_ascot_xva::__test_support::{
        CapCompiledGrid, cap_decode_option_kind_v15 as decode_option_kind_v15,
        cap_div_outward_down as div_outward_down, cap_div_outward_up as div_outward_up,
        cap_endpoint_bounds as endpoint_bounds, cap_equal_bits as equal_bits,
        cap_hull_f64 as hull_f64, cap_mul_outward_down as mul_outward_down,
        cap_mul_outward_up as mul_outward_up, cap_prepared_all_grids_singleton,
        cap_prepared_box_bounds, cap_prepared_check_binding, cap_prepared_grid_eval_at,
        cap_prepared_grid0_eval, cap_prepared_grids_len, cap_prepared_source_byte_flipped_matches,
        cap_prepared_source_bytes_len, cap_prepared_source_word_flipped_matches,
        cap_prepared_source_words_len, cap_prepared_subrange_bounds,
        cap_scalar_option_delta as scalar_option_delta, cap_set_financials as set_financials,
        cap_source_binding_reader_bytes_match,
    };
    use ql_portfolio::cb_ascot_xva::capital_margin_bnb::{
        CapitalCertifiedIntervalV15, CapitalMarginBnbSpecV15, CapitalMarginDecisionV15,
        CapitalMarginSearchStatusV15, pfe_multiplier_interval_v15, prepare_capital_margin_grid_v15,
        sa_ccr_pfe_interval_v15, solve_capital_margin_bnb_prepared_v15,
        solve_capital_margin_exhaustive_prepared_v15,
    };
    use ql_xva::sa_ccr_capital::{
        RegulatoryProfileV15, SaCcrAssetClassV15, SaCcrCapitalCapsV15, SaCcrCapitalV15Report,
        SaCcrCapitalV15Spec, SaCcrNettingSetSpecV15, SaCcrOptionKindV15, SaCcrTradeV15,
        resolved_supervisory_vol_v15, try_evaluate_sa_ccr_capital_v15, weighted_proxy_drc_v15,
        zero_vol_option_delta_v15,
    };
    use ql_xva::sa_ccr_capital_v15::{FrtbJumpToDefaultPositionV15, SaCcrMarginAgreementV15};

    #[test]
    fn exponential_enclosures_reject_underflow_and_overflow() {
        type Iv = CapitalCertifiedIntervalV15;
        for interval in [
            Iv::point(-1000.0),
            Iv::point(-730.0),
            Iv::raw(-730.0, 0.0),
            Iv::point(710.0),
            Iv::point(f64::MAX.ln()),
            Iv::Uncertified,
            Iv::Finite { lo: 1.0, hi: 0.0 },
            Iv::Finite {
                lo: f64::NEG_INFINITY,
                hi: 0.0,
            },
            Iv::Finite {
                lo: 0.0,
                hi: f64::INFINITY,
            },
            Iv::Finite {
                lo: f64::NAN,
                hi: 0.0,
            },
            Iv::Finite {
                lo: 0.0,
                hi: f64::NAN,
            },
        ] {
            assert!(interval.exp().is_uncertified(), "{interval:?}");
        }
        for (lo, hi) in [(-50.0_f64, 2.5_f64), (-708.0, 709.0)] {
            assert!(Iv::raw(lo, hi).exp().is_uncertified());
        }
        for zero in [0.0, -0.0] {
            assert_eq!(Iv::point(zero).exp(), Iv::point(1.0));
        }
    }

    #[test]
    fn hulls_and_monotone_endpoint_fast_paths_preserve_bits() {
        let zero = CapitalCertifiedIntervalV15::point(0.0);
        assert_eq!(hull_f64::<false>(&[0.0; 8]), zero);
        assert!(hull_f64::<false>(&[0.0, f64::NAN, 0.0]).is_uncertified());
        let intervals = [
            zero,
            CapitalCertifiedIntervalV15::point(-0.0),
            CapitalCertifiedIntervalV15::raw(f64::from_bits(1), f64::MIN_POSITIVE),
            CapitalCertifiedIntervalV15::raw(0.5, 2.0),
            CapitalCertifiedIntervalV15::raw(f64::MAX / 2.0, f64::MAX),
            CapitalCertifiedIntervalV15::raw(-f64::MIN_POSITIVE, -f64::from_bits(1)),
            CapitalCertifiedIntervalV15::raw(-2.0, -0.5),
            CapitalCertifiedIntervalV15::raw(-2.0, 2.0),
            CapitalCertifiedIntervalV15::raw(-f64::MAX, -f64::MAX / 2.0),
        ];
        let bits = |interval: CapitalCertifiedIntervalV15| {
            (
                interval.lo().map(f64::to_bits),
                interval.hi().map(f64::to_bits),
            )
        };
        for left in intervals {
            for right in intervals {
                let (a, b) = (left.lo().unwrap(), left.hi().unwrap());
                let (c, d) = (right.lo().unwrap(), right.hi().unwrap());
                let expected = endpoint_bounds(
                    [
                        mul_outward_down(a, c),
                        mul_outward_down(a, d),
                        mul_outward_down(b, c),
                        mul_outward_down(b, d),
                    ],
                    [
                        mul_outward_up(a, c),
                        mul_outward_up(a, d),
                        mul_outward_up(b, c),
                        mul_outward_up(b, d),
                    ],
                );
                assert_eq!(bits(left.mul_interval(right)), bits(expected));
                if c > 0.0 {
                    let expected = endpoint_bounds(
                        [
                            div_outward_down(a, c),
                            div_outward_down(a, d),
                            div_outward_down(b, c),
                            div_outward_down(b, d),
                        ],
                        [
                            div_outward_up(a, c),
                            div_outward_up(a, d),
                            div_outward_up(b, c),
                            div_outward_up(b, d),
                        ],
                    );
                    assert_eq!(bits(left.div_interval(right)), bits(expected));
                }
            }
        }
    }

    #[test]
    fn zero_interval_addition_and_subtraction_are_exact_and_validate_operands() {
        type Iv = CapitalCertifiedIntervalV15;
        for zero in [Iv::point(0.0), Iv::point(-0.0)] {
            for interval in [
                zero,
                Iv::raw(-2.0, 3.0),
                Iv::raw(f64::from_bits(1), f64::MIN_POSITIVE),
                Iv::raw(-f64::MAX, f64::MAX),
            ] {
                assert_eq!(zero.add_interval(interval), interval);
                assert_eq!(interval.add_interval(zero), interval);
                assert_eq!(interval.sub_interval(zero), interval);
                assert_eq!(
                    zero.sub_interval(interval),
                    Iv::raw(-interval.hi().unwrap(), -interval.lo().unwrap())
                );
            }
            for invalid in [
                Iv::Uncertified,
                Iv::Finite { lo: 1.0, hi: 0.0 },
                Iv::Finite {
                    lo: f64::NAN,
                    hi: 1.0,
                },
                Iv::Finite {
                    lo: 0.0,
                    hi: f64::NAN,
                },
                Iv::Finite {
                    lo: f64::NEG_INFINITY,
                    hi: 1.0,
                },
                Iv::Finite {
                    lo: 0.0,
                    hi: f64::INFINITY,
                },
            ] {
                assert!(zero.add_interval(invalid).is_uncertified());
                assert!(invalid.add_interval(zero).is_uncertified());
                assert!(zero.sub_interval(invalid).is_uncertified());
                assert!(invalid.sub_interval(zero).is_uncertified());
            }
        }
        assert_eq!(
            Iv::point(1.0).add_interval(Iv::point(2.0)),
            Iv::raw(3.0_f64.next_down(), 3.0_f64.next_up())
        );
        assert_eq!(
            Iv::point(1.0).sub_interval(Iv::point(1.0)),
            Iv::raw(-f64::from_bits(1), f64::from_bits(1))
        );
    }

    #[test]
    fn frozen_option_helpers_cover_defaults_signed_zeros_and_subnormal_prices() {
        for (class, bucket, expected) in [
            (SaCcrAssetClassV15::InterestRate, 0, 0.5),
            (SaCcrAssetClassV15::ForeignExchange, 0, 0.15),
            (SaCcrAssetClassV15::CreditSingleName, 0, 1.0),
            (SaCcrAssetClassV15::CreditIndex, 0, 0.8),
            (SaCcrAssetClassV15::EquitySingleName, 0, 1.2),
            (SaCcrAssetClassV15::EquityIndex, 0, 0.75),
            (SaCcrAssetClassV15::Commodity, 1, 1.5),
            (SaCcrAssetClassV15::Commodity, 0, 0.7),
        ] {
            assert_eq!(
                resolved_supervisory_vol_v15(class, bucket, None),
                Some(expected)
            );
            assert_eq!(
                resolved_supervisory_vol_v15(class, bucket, Some(0.0)),
                Some(0.0)
            );
            assert_eq!(
                resolved_supervisory_vol_v15(class, bucket, Some(f64::NAN)),
                None
            );
        }
        for call in [false, true] {
            for bought in [false, true] {
                for forward in [0.5, 1.0, 2.0] {
                    let (value, kink) = zero_vol_option_delta_v15(forward, 1.0, call, bought);
                    let p = if forward == 1.0 {
                        0.5
                    } else if (forward > 1.0) == call {
                        1.0
                    } else {
                        0.0
                    };
                    let expected = p * if call { 1.0 } else { -1.0 };
                    let expected: f64 = if bought { expected } else { -expected };
                    assert_eq!(value.to_bits(), expected.to_bits());
                    assert_eq!(kink, forward == 1.0);
                }
            }
        }
        assert!(decode_option_kind_v15(3).is_none());
        for (f, k) in [(1e-310, 2e-310), (1e-302, 2e-302), (1e-300, 1e300)] {
            let delta = scalar_option_delta(
                1 << SaCcrOptionKindV15::BoughtCall as u8,
                1.0,
                0.2,
                1.0,
                f,
                k,
            );
            assert!(delta.is_finite() && (0.0..=1.0).contains(&delta));
            if k < 1.0 {
                assert!((delta - 0.000381698798582).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn frozen_drc_helper_covers_overflow_and_cancellation_without_false_zero() {
        assert_eq!(weighted_proxy_drc_v15(1.0, 1e100), Some(1e-100));
        assert_eq!(weighted_proxy_drc_v15(1.0, 1.0), Some(0.5));
        assert_eq!(
            weighted_proxy_drc_v15(f64::from_bits(1), 0.0),
            Some(f64::from_bits(1))
        );
        let value = weighted_proxy_drc_v15(1e307, 1.7e308).unwrap();
        assert!((value / 1e307 - 1.0 / 18.0).abs() < 1e-16);
        assert!(weighted_proxy_drc_v15(-1.0, 1.0).is_none());
    }

    fn capital_spec(counterparties: usize, obligors: usize) -> SaCcrCapitalV15Spec<f64> {
        SaCcrCapitalV15Spec {
            profile: RegulatoryProfileV15::BaselIII2023,
            capital_ratio_requirement: 0.08,
            kva_hurdle_rate: 0.05,
            kva_horizon_years: 1.0,
            kva_discount_factor: 1.0,
            netting_sets: (0..counterparties)
                .map(|cp| SaCcrNettingSetSpecV15 {
                    netting_set_id: format!("csa-{cp}"),
                    counterparty_id: format!("cp-{cp}"),
                    cva_bucket_risk_weight: 0.02,
                    counterparty_rw_ccr: 0.65,
                    effective_maturity_years: 1.0,
                    margin: None,
                    trades: (0..counterparties)
                        .map(|rf| SaCcrTradeV15 {
                            trade_id: format!("trade-{cp}-{rf}"),
                            netting_set_id: format!("csa-{cp}"),
                            asset_class: SaCcrAssetClassV15::CreditSingleName,
                            hedging_set: "credit".into(),
                            risk_factor_id: format!("rf-{rf}"),
                            credit_or_equity_rating_bucket: 0,
                            adjusted_notional_reporting: 1_000_000.0 + 10_000.0 * rf as f64,
                            supervisory_delta_sign: if rf % 2 == 0 { 1.0 } else { -1.0 },
                            option_kind: SaCcrOptionKindV15::Linear,
                            option_underlying_price: 1.0,
                            option_strike: 1.0,
                            option_volatility_override: None,
                            start_years: 0.0,
                            end_years: 1.0,
                            mtm_reporting: 20_000.0,
                        })
                        .collect(),
                })
                .collect(),
            frtb_positions: (0..2 * obligors)
                .map(|position| FrtbJumpToDefaultPositionV15 {
                    position_id: format!("position-{position}"),
                    obligor_id: format!("obligor-{}", position / 2),
                    bucket_risk_weight: 0.35,
                    lgd: 0.6,
                    notional_or_face: 1_500_000.0,
                    market_value: 75_000.0,
                    is_long_credit_exposure: position % 2 == 0,
                    rrao_notional: 100_000.0,
                    rrao_exotic_weight: 0.001,
                })
                .collect(),
            caps: SaCcrCapitalCapsV15 {
                max_total_ead: None,
                max_total_rwa: None,
                max_leverage_exposure: None,
            },
        }
    }

    fn assert_report_fast_checked_parity(
        report: &SaCcrCapitalV15Report<f64>,
        fast: (f64, bool),
        spec: &SaCcrCapitalV15Spec<f64>,
    ) {
        let checked = try_evaluate_sa_ccr_capital_v15(spec).unwrap();
        let (capital, feasible) = fast;
        assert_eq!(capital.to_bits(), checked.required_capital.to_bits());
        assert_eq!(capital.to_bits(), report.required_capital.to_bits());
        assert_eq!(feasible, checked.cap_status.is_feasible());
        assert_eq!(report.cap_status, checked.cap_status);
        assert_eq!(report.non_differentiable, checked.non_differentiable);
        let totals = |r: &SaCcrCapitalV15Report<f64>| {
            [
                r.total_rc,
                r.total_pfe,
                r.total_ead,
                r.ccr_rwa,
                r.ba_cva_capital,
                r.cva_rwa,
                r.frtb_drc_capital,
                r.frtb_rrao_capital,
                r.market_rwa,
                r.total_rwa,
                r.leverage_exposure,
                r.required_capital,
                r.kva_charge,
            ]
            .map(f64::to_bits)
        };
        assert_eq!(totals(report), totals(&checked));
        for (a, b) in report.netting_sets.iter().zip(&checked.netting_sets) {
            assert_eq!(a.netting_set_id, b.netting_set_id);
            assert_eq!(a.non_differentiable, b.non_differentiable);
            assert!(equal_bits(&set_financials(a), &set_financials(b)));
        }
    }

    #[test]
    fn exponential_underflow_uses_enforced_range_and_preserves_exact_winner() {
        type Iv = CapitalCertifiedIntervalV15;
        let count = 8;
        let specs = (0..count)
            .map(|rank| {
                let mut spec = capital_spec(1, 0);
                let set = &mut spec.netting_sets[0];
                set.margin = Some(SaCcrMarginAgreementV15 {
                    margined: true,
                    collateral_held_reporting: 10_000_000.0,
                    threshold_reporting: 0.0,
                    mta_reporting: 0.0,
                    nica_reporting: 0.0,
                    mpor_business_days: 10,
                });
                set.trades[0].adjusted_notional_reporting -= 50_000.0 * rank as f64;
                let checked = try_evaluate_sa_ccr_capital_v15(&spec).unwrap();
                let set = &checked.netting_sets[0];
                assert!(
                    (set.net_mtm_v - set.net_collateral_c)
                        / (2.0 * spec.profile.pfe_gamma() * set.addon_aggregate)
                        < -800.0
                );
                assert_eq!(set.multiplier.to_bits(), spec.profile.pfe_floor().to_bits());
                let v = Iv::point(set.net_mtm_v);
                let c = Iv::point(set.net_collateral_c);
                let addon = Iv::point(set.addon_aggregate);
                assert!(
                    pfe_multiplier_interval_v15(spec.profile, v, c, addon).contains(set.multiplier)
                );
                assert!(sa_ccr_pfe_interval_v15(spec.profile, v, c, addon).contains(set.pfe));
                spec
            })
            .collect();
        let decisions = (0..count)
            .map(|rank| CapitalMarginDecisionV15 {
                mixed_radix_rank: rank,
                ..CapitalMarginDecisionV15::default()
            })
            .collect();
        let problem = CapitalMarginBnbSpecV15::new(specs, decisions, count);
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        assert_eq!(prepared.compiled_grid_count(), 1);
        assert!(
            cap_prepared_subrange_bounds(&prepared, 0, count)
                .objective
                .is_certified()
        );
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        exhaustive.validate_against(&bnb).unwrap();
        assert!(exhaustive.financial_bits_equal(&bnb));
        assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
        assert_eq!(bnb.status, CapitalMarginSearchStatusV15::GlobalGridOptimum);
        assert_eq!(bnb.winning_rank, Some(count - 1));
        assert_eq!(bnb.uncertified_nodes, 0);
        assert_eq!(bnb.priced_leaves + bnb.pruned_points, count);
    }

    #[test]
    fn source_binding_is_exact_for_every_field_word_and_utf8_byte() {
        for len in 0..80 {
            let original: Vec<_> = (0..len).map(|i| i as u8).collect();
            let matches = |bytes: &[u8]| cap_source_binding_reader_bytes_match(&original, bytes);
            assert!(matches(&original));
            for offset in 0..len {
                let mut changed = original.clone();
                changed[offset] ^= 1;
                assert!(!matches(&changed));
            }
        }
        let mut capital = capital_spec(1, 1);
        capital.netting_sets[0].margin = Some(SaCcrMarginAgreementV15 {
            margined: true,
            collateral_held_reporting: 100.0,
            threshold_reporting: 2.0,
            mta_reporting: 1.0,
            nica_reporting: -0.0,
            mpor_business_days: 10,
        });
        capital.netting_sets[0].trades[0].option_strike = f64::from_bits(0x7ff8_0000_0000_1234);
        capital.netting_sets[0].trades[0].option_volatility_override = Some(-0.0);
        capital.caps = SaCcrCapitalCapsV15 {
            max_total_ead: Some(1e12),
            max_total_rwa: Some(1e12),
            max_leverage_exposure: Some(1e12),
        };
        let decision = CapitalMarginDecisionV15 {
            csa_id: "abcdefgh-人民币-\0-tail".into(),
            compression_lots: vec![0, 1, u32::MAX],
            novation_lots: vec![2, 3],
            objective_total: -0.0,
            ..CapitalMarginDecisionV15::default()
        };
        let problem = CapitalMarginBnbSpecV15::new(vec![capital; 2], vec![decision; 2], 1);
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        assert!(cap_prepared_check_binding(&prepared, &problem.clone()).is_ok());
        for index in 0..cap_prepared_source_words_len(&prepared) {
            assert!(
                !cap_prepared_source_word_flipped_matches(&prepared, index, &problem),
                "word {index}"
            );
        }
        for index in 0..cap_prepared_source_bytes_len(&prepared) {
            assert!(
                !cap_prepared_source_byte_flipped_matches(&prepared, index, &problem),
                "byte {index}"
            );
        }
        macro_rules! changed {
            ($edit:expr) => {{
                let mut changed = problem.clone();
                let edit: fn(&mut CapitalMarginBnbSpecV15) = $edit;
                edit(&mut changed);
                assert!(
                    cap_prepared_check_binding(&prepared, &changed).is_err(),
                    "{}",
                    stringify!($edit)
                );
            }};
        }
        macro_rules! flipped {
            ($($field:tt)+) => {
                changed!(|p| { let value = &mut p.$($field)+; *value = f64::from_bits(value.to_bits() ^ 1); });
            };
        }
        changed!(|p| p.max_evaluations += 1);
        changed!(|p| {
            p.decisions.pop();
        });
        changed!(|p| {
            p.capital_specs.pop();
        });
        changed!(|p| p.decisions[0].csa_id.replace_range(..1, "z"));
        changed!(|p| p.decisions[0].csa_id.push('x'));
        changed!(|p| p.decisions[0].compression_lots[2] ^= 1);
        changed!(|p| p.decisions[0].compression_lots.push(0));
        changed!(|p| p.decisions[0].novation_lots[1] ^= 1);
        changed!(|p| p.decisions[0].novation_lots.clear());
        changed!(|p| p.decisions[0].fx_hedge_index += 1);
        changed!(|p| p.decisions[0].forward_hedge_index += 1);
        changed!(|p| p.decisions[0].basis_hedge_index += 1);
        changed!(|p| p.decisions[0].cds_hedge_index += 1);
        changed!(|p| p.decisions[0].irs_hedge_index += 1);
        changed!(|p| p.decisions[0].option_hedge_index += 1);
        changed!(|p| p.decisions[0].mixed_radix_rank += 1);
        changed!(|p| p.decisions[0].objective_total = 0.0);
        flipped!(decisions[1].objective_total);
        changed!(|p| p.capital_specs[0].profile = RegulatoryProfileV15::NfraOrder4_2023);
        flipped!(capital_specs[0].capital_ratio_requirement);
        flipped!(capital_specs[0].kva_hurdle_rate);
        flipped!(capital_specs[0].kva_horizon_years);
        flipped!(capital_specs[0].kva_discount_factor);
        changed!(|p| p.capital_specs[0].caps.max_total_ead = None);
        changed!(|p| p.capital_specs[0].caps.max_total_ead = Some(1e12 + 1.0));
        changed!(|p| p.capital_specs[0].caps.max_total_rwa = Some(1e12 + 1.0));
        changed!(|p| p.capital_specs[0].caps.max_leverage_exposure = Some(1e12 + 1.0));
        changed!(|p| p.capital_specs[0].netting_sets.clear());
        changed!(|p| p.capital_specs[0].frtb_positions.clear());
        changed!(|p| p.capital_specs[0].netting_sets[0].netting_set_id.push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].counterparty_id.push('x'));
        flipped!(capital_specs[0].netting_sets[0].counterparty_rw_ccr);
        flipped!(capital_specs[0].netting_sets[0].cva_bucket_risk_weight);
        flipped!(capital_specs[0].netting_sets[0].effective_maturity_years);
        changed!(|p| p.capital_specs[0].netting_sets[0].margin = None);
        changed!(|p| p.capital_specs[0].netting_sets[0]
            .margin
            .as_mut()
            .unwrap()
            .margined = false);
        changed!(|p| p.capital_specs[0].netting_sets[0]
            .margin
            .as_mut()
            .unwrap()
            .mpor_business_days += 1);
        flipped!(
            capital_specs[0].netting_sets[0]
                .margin
                .as_mut()
                .unwrap()
                .collateral_held_reporting
        );
        flipped!(
            capital_specs[0].netting_sets[0]
                .margin
                .as_mut()
                .unwrap()
                .threshold_reporting
        );
        flipped!(
            capital_specs[0].netting_sets[0]
                .margin
                .as_mut()
                .unwrap()
                .mta_reporting
        );
        changed!(|p| p.capital_specs[0].netting_sets[0]
            .margin
            .as_mut()
            .unwrap()
            .nica_reporting = 0.0);
        changed!(|p| p.capital_specs[0].netting_sets[0].trades.clear());
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .trade_id
            .push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .netting_set_id
            .push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .hedging_set
            .push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .risk_factor_id
            .push('x'));
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].asset_class =
                SaCcrAssetClassV15::Commodity
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].credit_or_equity_rating_bucket += 1
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].option_kind =
                SaCcrOptionKindV15::BoughtPut
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].option_volatility_override = None
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].option_volatility_override = Some(0.0)
        );
        flipped!(capital_specs[0].netting_sets[0].trades[0].adjusted_notional_reporting);
        flipped!(capital_specs[0].netting_sets[0].trades[0].supervisory_delta_sign);
        flipped!(capital_specs[0].netting_sets[0].trades[0].option_underlying_price);
        flipped!(capital_specs[0].netting_sets[0].trades[0].option_strike);
        flipped!(capital_specs[0].netting_sets[0].trades[0].start_years);
        flipped!(capital_specs[0].netting_sets[0].trades[0].end_years);
        flipped!(capital_specs[0].netting_sets[0].trades[0].mtm_reporting);
        changed!(|p| p.capital_specs[0].frtb_positions[0].position_id.push('x'));
        changed!(|p| p.capital_specs[0].frtb_positions[0].obligor_id.push('x'));
        changed!(|p| p.capital_specs[0].frtb_positions[0].is_long_credit_exposure = false);
        flipped!(capital_specs[0].frtb_positions[0].bucket_risk_weight);
        flipped!(capital_specs[0].frtb_positions[0].lgd);
        flipped!(capital_specs[0].frtb_positions[0].notional_or_face);
        flipped!(capital_specs[0].frtb_positions[0].market_value);
        flipped!(capital_specs[0].frtb_positions[0].rrao_notional);
        flipped!(capital_specs[0].frtb_positions[0].rrao_exotic_weight);
        flipped!(capital_specs[1].frtb_positions[1].rrao_exotic_weight);
    }

    #[test]
    fn raw_columns_and_stack_heap_evaluations_preserve_checked_bits() {
        let kinds = [
            SaCcrOptionKindV15::Linear,
            SaCcrOptionKindV15::BoughtCall,
            SaCcrOptionKindV15::SoldCall,
            SaCcrOptionKindV15::BoughtPut,
            SaCcrOptionKindV15::SoldPut,
        ];
        let classes = [
            SaCcrAssetClassV15::InterestRate,
            SaCcrAssetClassV15::ForeignExchange,
            SaCcrAssetClassV15::CreditSingleName,
            SaCcrAssetClassV15::CreditIndex,
            SaCcrAssetClassV15::EquitySingleName,
            SaCcrAssetClassV15::EquityIndex,
            SaCcrAssetClassV15::Commodity,
        ];
        for profile in [
            RegulatoryProfileV15::BaselIII2023,
            RegulatoryProfileV15::NfraOrder4_2023,
        ] {
            for (counterparties, obligors) in [(0, 1), (1, 0), (4, 4), (8, 8), (9, 9)] {
                for margin_mode in 0..3 {
                    let specs: Vec<_> = (0..5)
                        .map(|rank| {
                            let mut spec = capital_spec(counterparties, obligors);
                            spec.profile = profile;
                            for set in &mut spec.netting_sets {
                                if rank == 0 {
                                    set.counterparty_rw_ccr = -0.0;
                                    set.cva_bucket_risk_weight = -0.0;
                                }
                                set.effective_maturity_years =
                                    [0.0, 1e-4, 1e-4_f64.next_up(), 1.0, 5.0][rank];
                                if margin_mode > 0 {
                                    set.margin = Some(SaCcrMarginAgreementV15 {
                                        margined: margin_mode == 2,
                                        collateral_held_reporting: 150_000.0 * rank as f64,
                                        threshold_reporting: 100.0,
                                        mta_reporting: 50.0,
                                        nica_reporting: 25.0,
                                        mpor_business_days: 10 + rank,
                                    });
                                }
                                for (slot, trade) in set.trades.iter_mut().enumerate() {
                                    trade.asset_class = classes[slot % classes.len()];
                                    trade.option_kind = kinds[(slot + rank) % kinds.len()];
                                    trade.option_volatility_override =
                                        [None, Some(0.0), Some(1e-15), Some(0.2), Some(4.0)][rank];
                                    trade.start_years = 0.1 * rank as f64;
                                    trade.end_years = [0.5, 1.0, 5.0, 6.0, 12.0][(slot + rank) % 5];
                                    trade.option_underlying_price = 0.5 + 0.3 * rank as f64;
                                    trade.option_strike = 0.8 + 0.02 * slot as f64;
                                    trade.adjusted_notional_reporting += rank as f64 * 100_000.0;
                                    trade.mtm_reporting *= rank as f64 - 2.0;
                                }
                            }
                            for (slot, position) in spec.frtb_positions.iter_mut().enumerate() {
                                position.market_value = if rank < 2 {
                                    -position.notional_or_face * position.lgd - rank as f64
                                } else {
                                    1000.0 * rank as f64
                                };
                                position.rrao_exotic_weight =
                                    if slot % 2 == 0 { 0.0 } else { 0.001 };
                            }
                            let checked = try_evaluate_sa_ccr_capital_v15(&spec).unwrap();
                            spec.caps.max_total_ead = Some(checked.total_ead);
                            spec.caps.max_total_rwa = Some(if rank % 2 == 0 {
                                checked.total_rwa
                            } else {
                                checked.total_rwa.next_down().max(0.0)
                            });
                            spec.caps.max_leverage_exposure = Some(checked.leverage_exposure);
                            spec
                        })
                        .collect();
                    let grid = CapCompiledGrid::compile(&specs).unwrap();
                    for (rank, spec) in specs.iter().enumerate() {
                        let report = grid.evaluate(rank).unwrap();
                        let fast = grid.evaluate_candidate_fast(rank).unwrap();
                        assert_report_fast_checked_parity(&report, fast, spec);
                        for (set_idx, set) in spec.netting_sets.iter().enumerate() {
                            for (trade_idx, trade) in set.trades.iter().enumerate() {
                                assert_eq!(
                                    grid.trade_notional_at(set_idx, trade_idx, rank).to_bits(),
                                    trade.adjusted_notional_reporting.to_bits()
                                );
                            }
                        }
                    }
                    let bounds = grid.box_bounds_range(0, specs.len(), true).unwrap();
                    for spec in &specs {
                        let checked = try_evaluate_sa_ccr_capital_v15(spec).unwrap();
                        assert!(
                            bounds.required_capital.contains(checked.required_capital),
                            "{:?}, {checked:?}",
                            bounds.required_capital
                        );
                        for (bound, set) in bounds.per_csa_capital.iter().zip(&checked.netting_sets)
                        {
                            assert!(bound.contains(set.ccr_rwa * spec.capital_ratio_requirement));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn frtb_enclosures_preserve_extreme_scales_and_cancellation() {
        for (long, short) in [
            (f64::from_bits(1), 0.0),
            (1e-180, 0.0),
            (1.0, 1e100),
            (1e160, 0.0),
        ] {
            let mut spec = capital_spec(0, 1);
            for (position, notional) in spec.frtb_positions.iter_mut().zip([long, short]) {
                position.notional_or_face = notional;
                position.market_value = 0.0;
                position.lgd = 1.0;
                position.bucket_risk_weight = 1.0;
                position.rrao_notional = 0.0;
            }
            let grid = CapCompiledGrid::compile(std::slice::from_ref(&spec)).unwrap();
            let checked = grid.evaluate(0).unwrap();
            assert_eq!(
                checked.frtb_drc_capital.to_bits(),
                weighted_proxy_drc_v15(long, short).unwrap().to_bits()
            );
            let Some(bounds) = grid.box_bounds_range(0, 1, false) else {
                continue;
            };
            assert!(
                bounds.required_capital.contains(checked.required_capital),
                "{:?}, {checked:?}",
                bounds.required_capital
            );
        }
    }

    #[test]
    fn option_enclosures_cover_convex_stationary_points_and_saturation() {
        type Iv = CapitalCertifiedIntervalV15;
        let kinds = [
            SaCcrOptionKindV15::Linear,
            SaCcrOptionKindV15::BoughtCall,
            SaCcrOptionKindV15::SoldCall,
            SaCcrOptionKindV15::BoughtPut,
            SaCcrOptionKindV15::SoldPut,
        ];
        let specs: Vec<_> = (0..50)
            .map(|rank| {
                let mut spec = capital_spec(1, 0);
                let trade = &mut spec.netting_sets[0].trades[0];
                trade.option_kind = kinds[rank % 5];
                if trade.option_kind == SaCcrOptionKindV15::Linear {
                    trade.option_strike = if rank % 2 == 0 {
                        f64::NAN
                    } else {
                        f64::INFINITY
                    };
                }
                trade.option_volatility_override = Some(
                    [
                        0.0,
                        1e-14_f64.next_down(),
                        1e-14,
                        1e-14_f64.next_up(),
                        0.01,
                        0.2,
                        1.0,
                        2.0,
                        4.0,
                        8.0,
                    ][rank / 5],
                );
                trade.option_underlying_price = [0.01, 0.8, 1.0, 2.0, 10.0][rank % 5];
                trade.supervisory_delta_sign = if rank % 2 == 0 { -1.0 } else { 1.0 };
                spec
            })
            .collect();
        let grid = CapCompiledGrid::compile(&specs).unwrap();
        for start in 0..specs.len() {
            for end in start + 1..=specs.len() {
                let interval = grid.trade0_delta_interval(start, end, Iv::point(1.0));
                for spec in &specs[start..end] {
                    let trade = &spec.netting_sets[0].trades[0];
                    let delta = scalar_option_delta(
                        1 << trade.option_kind as u8,
                        trade.supervisory_delta_sign,
                        trade.option_volatility_override.unwrap_or(0.0),
                        1.0,
                        trade.option_underlying_price,
                        trade.option_strike,
                    );
                    assert!(interval.contains(delta), "{interval:?}, {trade:?}, {delta}");
                }
            }
        }
    }

    #[test]
    fn broadcast_and_heterogeneous_grids_keep_decision_ranges_and_exact_winners() {
        let decisions: Vec<_> = (0..7)
            .map(|rank| CapitalMarginDecisionV15 {
                objective_total: 1e9 * (rank as f64 - 3.0).powi(2),
                mixed_radix_rank: rank,
                ..CapitalMarginDecisionV15::default()
            })
            .collect();
        let capital = capital_spec(1, 1);
        let heterogeneous: Vec<_> = (0..decisions.len())
            .map(|rank| {
                let mut spec = capital_spec(1 + rank % 2, 1);
                spec.profile = if rank % 2 == 0 {
                    RegulatoryProfileV15::BaselIII2023
                } else {
                    RegulatoryProfileV15::NfraOrder4_2023
                };
                spec
            })
            .collect();
        for specs in [vec![capital], heterogeneous] {
            for budget in [0, 1, 3, 7] {
                let problem =
                    CapitalMarginBnbSpecV15::new(specs.clone(), decisions.clone(), budget);
                let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
                if budget > 0 {
                    assert_eq!(
                        cap_prepared_grids_len(&prepared),
                        if specs.len() == 1 { 1 } else { budget }
                    );
                    assert!(cap_prepared_all_grids_singleton(&prepared));
                    for rank in 0..budget {
                        let (report, fast) = cap_prepared_grid_eval_at(&prepared, rank).unwrap();
                        let spec = &specs[if specs.len() == 1 { 0 } else { rank }];
                        assert_report_fast_checked_parity(&report, fast, spec);
                        let bound = cap_prepared_subrange_bounds(&prepared, rank, budget);
                        let objective = try_evaluate_sa_ccr_capital_v15(spec)
                            .unwrap()
                            .required_capital
                            + decisions[rank].objective_total;
                        assert!(bound.objective.contains(objective));
                    }
                }
                let exhaustive =
                    solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
                let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
                exhaustive.validate_against(&bnb).unwrap();
                assert_eq!(bnb.priced_leaves + bnb.pruned_points, budget);
            }
        }
    }

    #[test]
    fn varying_option_kinds_share_one_grid_and_remain_bound_to_the_source() {
        let kinds = [
            SaCcrOptionKindV15::Linear,
            SaCcrOptionKindV15::BoughtCall,
            SaCcrOptionKindV15::BoughtPut,
            SaCcrOptionKindV15::SoldCall,
            SaCcrOptionKindV15::SoldPut,
        ];
        let specs = kinds.map(|kind| {
            let mut capital = capital_spec(1, 1);
            capital.netting_sets[0].trades[0].option_kind = kind;
            capital.netting_sets[0].trades[0].option_volatility_override = Some(0.2);
            capital
        });
        let mut problem = CapitalMarginBnbSpecV15::new(
            specs.to_vec(),
            vec![CapitalMarginDecisionV15::default(); kinds.len()],
            kinds.len(),
        );
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        assert_eq!(cap_prepared_grids_len(&prepared), 1);
        for (index, capital) in specs.iter().enumerate() {
            let checked = try_evaluate_sa_ccr_capital_v15(capital).unwrap();
            let compiled = cap_prepared_grid0_eval(&prepared, index).unwrap();
            assert_eq!(
                compiled.required_capital.to_bits(),
                checked.required_capital.to_bits()
            );
            assert!(equal_bits(
                &set_financials(&compiled.netting_sets[0]),
                &set_financials(&checked.netting_sets[0]),
            ));
        }
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        exhaustive.validate_against(&bnb).unwrap();
        problem.capital_specs[1].netting_sets[0].trades[0].option_kind =
            SaCcrOptionKindV15::SoldCall;
        assert!(cap_prepared_check_binding(&prepared, &problem).is_err());
    }

    #[test]
    fn bucket_box_encloses_joint_extrema_beyond_candidate_addons() {
        let mut first = capital_spec(1, 0);
        let trade = first.netting_sets[0].trades[0].clone();
        first.netting_sets[0].trades = [
            (SaCcrAssetClassV15::InterestRate, 0.5),
            (SaCcrAssetClassV15::InterestRate, 2.0),
            (SaCcrAssetClassV15::InterestRate, 6.0),
            (SaCcrAssetClassV15::ForeignExchange, 1.0),
            (SaCcrAssetClassV15::CreditSingleName, 1.0),
            (SaCcrAssetClassV15::CreditSingleName, 1.0),
            (SaCcrAssetClassV15::EquityIndex, 1.0),
            (SaCcrAssetClassV15::EquityIndex, 1.0),
            (SaCcrAssetClassV15::Commodity, 1.0),
            (SaCcrAssetClassV15::Commodity, 1.0),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (asset_class, end_years))| SaCcrTradeV15 {
            trade_id: format!("trade-{index}"),
            risk_factor_id: format!("rf-{index}"),
            asset_class,
            end_years,
            adjusted_notional_reporting: if index % 2 == 0 { 1e6 } else { 2e6 },
            ..trade.clone()
        })
        .collect();
        let mut second = first.clone();
        let mut joint_extrema = first.clone();
        for (second, joint) in second.netting_sets[0]
            .trades
            .iter_mut()
            .zip(&mut joint_extrema.netting_sets[0].trades)
        {
            second.adjusted_notional_reporting = 3e6 - second.adjusted_notional_reporting;
            joint.adjusted_notional_reporting = 2e6;
        }
        let specs = [first, second];
        let grid = CapCompiledGrid::compile(&specs).unwrap();
        let bounds = grid.box_bounds_range(0, specs.len(), false).unwrap();
        let joint = try_evaluate_sa_ccr_capital_v15(&joint_extrema).unwrap();
        for capital in &specs {
            let checked = try_evaluate_sa_ccr_capital_v15(capital).unwrap();
            assert!(bounds.required_capital.contains(checked.required_capital));
            assert!(joint.required_capital > checked.required_capital);
        }
        assert!(bounds.required_capital.contains(joint.required_capital));
    }

    #[test]
    fn lazy_bounds_preserve_proofs_across_stack_and_heap_topologies() {
        for (counterparties, obligors) in [(0, 1), (1, 0), (8, 8), (9, 9)] {
            let capital = capital_spec(counterparties, obligors);
            let checked = try_evaluate_sa_ccr_capital_v15(&capital).unwrap();
            let decisions = (0..7)
                .map(|rank| CapitalMarginDecisionV15 {
                    objective_total: 1e9 * (rank as f64 - 2.0).powi(2),
                    mixed_radix_rank: rank,
                    ..CapitalMarginDecisionV15::default()
                })
                .collect::<Vec<_>>();
            for budget in [0, 1, 3, 7] {
                let problem = CapitalMarginBnbSpecV15::new(
                    vec![capital.clone(); decisions.len()],
                    decisions.clone(),
                    budget,
                );
                let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
                let exhaustive =
                    solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
                let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
                exhaustive.validate_against(&bnb).unwrap();
                if budget == 0 {
                    assert_eq!((bnb.priced_leaves, bnb.pruned_points), (0, 0));
                    continue;
                }
                assert_eq!((bnb.priced_leaves, bnb.pruned_points), (1, budget - 1));
                assert_eq!(
                    bnb.required_capital.to_bits(),
                    checked.required_capital.to_bits()
                );
                let bounds = cap_prepared_box_bounds(&prepared, 0, budget, false).unwrap();
                let proof = cap_prepared_box_bounds(&prepared, 0, budget, true).unwrap();
                let bits = |interval: CapitalCertifiedIntervalV15| {
                    (
                        interval.lo().map(f64::to_bits),
                        interval.hi().map(f64::to_bits),
                    )
                };
                assert_eq!(bits(bounds.required_capital), bits(proof.required_capital));
                assert_eq!(bounds.cap_infeasible, proof.cap_infeasible);
                assert_eq!(bounds.per_csa_capital.capacity(), 0);
                assert!(bounds.required_capital.contains(checked.required_capital));
                assert_eq!(proof.per_csa_capital.len(), counterparties);
                for (bound, set) in proof.per_csa_capital.iter().zip(&checked.netting_sets) {
                    assert!(bound.contains(set.ccr_rwa * capital.capital_ratio_requirement));
                }
            }
        }
    }
}
