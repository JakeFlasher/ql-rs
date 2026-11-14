use ql_credit::*;
use ql_curves::DiscountCurve;
use ql_time::Date;

mod credit_suite {
    use ql_ad::Real;
    use ql_credit::*;
    use ql_curves::DiscountCurve;
    use ql_time::Date;

    fn strip() -> (Date, DiscountCurve<f64>, Vec<CdsQuote>) {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let maturities = vec![1.0, 3.0, 5.0, 7.0, 10.0];
        let discount = DiscountCurve::new(
            d,
            maturities.clone(),
            maturities.iter().map(|t| (-0.02 * t).exp()).collect(),
        );
        let quotes = maturities
            .iter()
            .enumerate()
            .map(|(i, &maturity_years)| CdsQuote {
                maturity_years,
                par_spread: 0.01 + 0.001 * i as f64,
            })
            .collect();
        (d, discount, quotes)
    }

    fn benchmark(q: CdsQuote) -> CreditDefaultSwap {
        let n = (q.maturity_years * 4.0) as usize;
        CreditDefaultSwap {
            side: ProtectionSide::Buyer,
            notional: 1.0,
            running_spread: q.par_spread,
            recovery_rate: 0.4,
            payment_times: (1..=n).map(|i| i as f64 / 4.0).collect(),
            accrual_fractions: vec![0.25; n],
        }
    }

    #[test]
    fn isda_cds_bootstrap_reprices_benchmarks_and_hazard_intervals() {
        let (d, discount, quotes) = strip();
        let calibrated =
            CalibratedCreditCurve::bootstrap(d, discount.clone(), 0.4, &quotes).unwrap();
        for q in &quotes {
            let v = IsdaCdsEngine::price(&benchmark(*q), &discount, &calibrated.curve);
            assert!(v.npv.abs() < 1e-12, "{}", v.npv);
            assert!((v.fair_spread - q.par_spread).abs() < 1e-12);
        }
        let h = &calibrated.curve.hazard_rates;
        assert_eq!(calibrated.curve.hazard_rate(0.5), h[0]);
        assert_eq!(calibrated.curve.hazard_rate(1.0), h[0]);
        assert_eq!(calibrated.curve.hazard_rate(1.000001), h[1]);
        assert_eq!(calibrated.curve.hazard_rate(2.9), h[1]);
        assert_eq!(calibrated.curve.hazard_rate(3.000001), h[2]);
    }

    #[test]
    fn ift_par_cs01_matches_rebootstrap_central_fd() {
        let (d, discount, quotes) = strip();
        let calibrated =
            CalibratedCreditCurve::bootstrap(d, discount.clone(), 0.4, &quotes).unwrap();
        let portfolio: Vec<CreditDefaultSwap> = (1..=8)
            .map(|i| CreditDefaultSwap {
                side: if i % 2 == 0 {
                    ProtectionSide::Buyer
                } else {
                    ProtectionSide::Seller
                },
                notional: 1_000_000.0,
                running_spread: 0.009 + 0.0007 * i as f64,
                recovery_rate: 0.4,
                payment_times: (1..=(i * 4)).map(|j| j as f64 / 4.0).collect(),
                accrual_fractions: vec![0.25; i * 4],
            })
            .collect();
        let (value, cs01) = calibrated.value_and_par_cs01(|curve| {
            let discount_ad = discount.to_ad_curve(
                &discount
                    .discounts
                    .iter()
                    .map(|&x| ql_ad::TapeVar::from_f64(x))
                    .collect::<Vec<_>>(),
            );
            portfolio
                .iter()
                .map(|cds| IsdaCdsEngine::price(cds, &discount_ad, curve).npv)
                .fold(ql_ad::TapeVar::from_f64(0.0), |a, x| a + x)
        });
        let direct: f64 = portfolio
            .iter()
            .map(|cds| IsdaCdsEngine::price(cds, &discount, &calibrated.curve).npv)
            .sum();
        assert!((value - direct).abs() < 1e-8);
        let h = 1e-6;
        for j in 0..quotes.len() {
            let mut up = quotes.clone();
            let mut dn = quotes.clone();
            up[j].par_spread += h;
            dn[j].par_spread -= h;
            let cp =
                SurvivalProbabilityCurve::bootstrap_quotes(d, discount.clone(), 0.4, &up).unwrap();
            let cm =
                SurvivalProbabilityCurve::bootstrap_quotes(d, discount.clone(), 0.4, &dn).unwrap();
            let vp: f64 = portfolio
                .iter()
                .map(|x| IsdaCdsEngine::price(x, &discount, &cp).npv)
                .sum();
            let vm: f64 = portfolio
                .iter()
                .map(|x| IsdaCdsEngine::price(x, &discount, &cm).npv)
                .sum();
            let fd = (vp - vm) / (2.0 * h);
            assert!(
                (cs01[j] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                "j={j} ad={} fd={fd}",
                cs01[j]
            );
        }
    }

    #[test]
    fn kth_to_default_rejects_impossible_rank_without_sizing_an_unbounded_dp() {
        let survival = kth_to_default_survival_probability(usize::MAX, &[0.1, 0.2], 0.2);
        assert_eq!(survival, 1.0);
    }
}

#[test]
fn bootstrap_quotes_rejects_non_finite_quotes() {
    let date = ql_time::Date::from_ymd(2024, 1, 1).unwrap();
    let discount = ql_curves::DiscountCurve::new(date, vec![1.0], vec![0.98]);
    let bad = [ql_credit::CdsQuote {
        maturity_years: f64::NAN,
        par_spread: 0.01,
    }];
    assert!(
        ql_credit::SurvivalProbabilityCurve::bootstrap_quotes(date, discount, 0.4, &bad).is_err()
    );
}

#[test]
fn isda_cds_try_price_rejects_invalid_contract_terms() {
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let discount = DiscountCurve::new(date, vec![1.0], vec![0.98]);
    let credit = SurvivalProbabilityCurve::new(date, vec![1.0], vec![0.02]);
    let valid = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: 0.01,
        recovery_rate: 0.4,
        payment_times: vec![0.5, 1.0],
        accrual_fractions: vec![0.5, 0.5],
    };
    let assert_invalid = |cds: CreditDefaultSwap| {
        assert_eq!(
            IsdaCdsEngine::try_price(&cds, &discount, &credit),
            Err(CreditError::InvalidInput)
        );
    };

    for notional in [0.0, -1.0] {
        let mut cds = valid.clone();
        cds.notional = notional;
        assert_invalid(cds);
    }
    for recovery_rate in [-0.01, 1.0] {
        let mut cds = valid.clone();
        cds.recovery_rate = recovery_rate;
        assert_invalid(cds);
    }
    let mut cds = valid;
    cds.accrual_fractions.push(0.5);
    assert_invalid(cds);
}

mod structured_credit_suite {
    use ql_ad::Dual;
    use ql_credit::*;

    #[test]
    fn asb_conservation_and_dual_sensitivity() {
        let probs = vec![0.02; 20];
        let units = vec![1usize; 20];
        let tranches = [(0.0, 0.03), (0.03, 0.07), (0.07, 0.15), (0.15, 1.0)];
        let total: f64 = tranches
            .iter()
            .map(|&(a, d)| {
                asb_recursive_expected_tranche_loss(&probs, &units, 1.0 / 20.0, 0.2, a, d)
            })
            .sum();
        assert!((total - 0.02).abs() < 1e-12, "{total}");
        let total_high_corr: f64 = tranches
            .iter()
            .map(|&(a, d)| {
                asb_recursive_expected_tranche_loss(&probs, &units, 1.0 / 20.0, 0.95, a, d)
            })
            .sum();
        assert!((total_high_corr - 0.02).abs() < 1e-12);

        let p: Vec<Dual<5>> = probs
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                if i < 4 {
                    Dual::variable(q, i)
                } else {
                    Dual::from_value(q)
                }
            })
            .collect();
        let d = asb_recursive_expected_tranche_loss(
            &p,
            &units,
            Dual::from_value(1.0 / 20.0),
            Dual::variable(0.2, 4),
            Dual::from_value(0.03),
            Dual::from_value(0.07),
        );
        let h = 1e-5;
        for j in 0..4 {
            let mut up = probs.clone();
            let mut dn = probs.clone();
            up[j] += h;
            dn[j] -= h;
            let fd =
                (asb_recursive_expected_tranche_loss(&up, &units, 1.0 / 20.0, 0.2, 0.03, 0.07)
                    - asb_recursive_expected_tranche_loss(
                        &dn,
                        &units,
                        1.0 / 20.0,
                        0.2,
                        0.03,
                        0.07,
                    ))
                    / (2.0 * h);
            assert!((d.d[j] - fd).abs() < 1e-6);
        }
    }

    #[test]
    fn lhp_and_cds_option_front_end_protection() {
        let l = gaussian_lhp_expected_tranche_loss(0.02, 0.4, 0.2, 0.03, 0.07);
        assert!((0.0..=0.04).contains(&l));
        let no_fep = black_cds_option_price(
            0.02,
            0.015,
            4.0,
            0.3,
            1.0,
            0.02,
            0.97,
            0.4,
            1_000_000.0,
            true,
            true,
        );
        let with_fep = black_cds_option_price(
            0.02,
            0.015,
            4.0,
            0.3,
            1.0,
            0.02,
            0.97,
            0.4,
            1_000_000.0,
            true,
            false,
        );
        assert!(with_fep > no_fep);
        let receiver = black_cds_option_price(
            0.02,
            0.015,
            4.0,
            0.3,
            1.0,
            0.02,
            0.97,
            0.4,
            1_000_000.0,
            false,
            true,
        );
        assert!(receiver >= 0.0);
    }

    #[test]
    fn cdo_tranche_spread_seniority_and_lhp_convergence() {
        let probs = vec![0.02; 20];
        let units = vec![1usize; 20];
        let make = |attachment, detachment| SyntheticCdoTranche {
            attachment,
            detachment,
            running_spread: 0.01,
            payment_times: vec![1.0],
            accruals: vec![1.0],
        };
        let fair = |a, d| price_cdo_tranche(&make(a, d), &probs, &units, 0.006, 0.2, &[1.0]).2;
        let fair_eq = fair(0.0, 0.03);
        let fair_mezz = fair(0.03, 0.07);
        let fair_sen = fair(0.07, 0.15);
        assert!(fair_eq > fair_mezz && fair_mezz > fair_sen && fair_sen > 0.0);

        let homogeneous_probs = vec![0.02; 100];
        let homogeneous_units = vec![1usize; 100];
        let asb = asb_recursive_expected_tranche_loss(
            &homogeneous_probs,
            &homogeneous_units,
            0.006,
            0.2,
            0.03,
            0.07,
        );
        let lhp = gaussian_lhp_expected_tranche_loss(0.02, 0.4, 0.2, 0.03, 0.07);
        assert!((asb - lhp).abs() < 2e-3);
    }
}

mod w11_foundation_regressions {
    use ql_ad::{Dual, Dual2, Real};
    use ql_credit::*;

    fn close<const N: usize>(got: Dual2<N>, expected: Dual2<N>, tol: f64) {
        assert!(
            (got.val - expected.val).abs() < tol,
            "{got:?} vs {expected:?}"
        );
        for i in 0..N {
            assert!(
                (got.d1[i] - expected.d1[i]).abs() < tol,
                "{got:?} vs {expected:?}"
            );
            for j in 0..N {
                assert!(
                    (got.d2[i][j] - expected.d2[i][j]).abs() < tol,
                    "{got:?} vs {expected:?}"
                );
            }
        }
    }

    fn migration<T: Real>(time: T, ig_default: T) -> LandoJltMarkovMigrationSpec<T> {
        LandoJltMarkovMigrationSpec {
            ig_to_hy_rate: T::from_f64(0.12),
            ig_to_default_rate: ig_default,
            hy_to_ig_rate: T::from_f64(0.07),
            hy_to_ccc_rate: T::from_f64(0.16),
            hy_to_default_rate: T::from_f64(0.22),
            ccc_to_hy_rate: T::from_f64(0.08),
            ccc_to_default_rate: T::from_f64(0.4),
            risk_premium_multiplier_pi: T::from_f64(1.3),
            recovery_rate: T::from_f64(0.4),
            risk_free_rate: T::from_f64(-0.02),
            horizon_years: time,
        }
    }

    fn matmul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
    }

    fn transition(time: f64) -> [[f64; 4]; 4] {
        let r = evaluate_lando_jlt_markov_rating_migration(&migration(time, 0.05));
        [
            r.ig_transition_probs_q,
            r.hy_transition_probs_q,
            r.ccc_transition_probs_q,
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    #[test]
    fn migration_exact_default_stress_semigroup_and_unfloored_bonds() {
        for (lambda, time, recovery) in [
            (1.0, 0.0, 0.4),
            (1.0, 5.0, 0.4),
            (4.0, 5.0, 0.4),
            (4.0, 25.0, 0.0),
        ] {
            let mut s = migration(time, lambda);
            s.ig_to_hy_rate = 0.0;
            s.risk_premium_multiplier_pi = 1.0;
            s.risk_free_rate = 0.0;
            s.recovery_rate = recovery;
            let r = evaluate_lando_jlt_markov_rating_migration(&s);
            let surv = (-lambda * time).exp();
            assert!((r.ig_transition_probs_q[0] / surv - 1.0).abs() < 2e-13);
            assert!((r.ig_transition_probs_q[3] - (1.0 - surv)).abs() < 2e-13);
            let exact = recovery + (1.0 - recovery) * surv;
            assert!((r.ig_risky_zero_bond_price / exact - 1.0).abs() < 2e-13);
            if recovery == 0.0 {
                assert!((r.ig_credit_spread_bps - 1e4 * lambda).abs() < 1e-10);
            }
        }
        for time in [0.0, 0.1, 1.0, 5.0, 30.0] {
            let p = transition(time);
            for (i, row) in p.iter().enumerate() {
                assert!(row.iter().all(|p| *p >= 0.0 && *p <= 1.0 + 2e-14));
                assert!((row.iter().sum::<f64>() - 1.0).abs() < 3e-14);
                if time == 0.0 {
                    for (j, value) in row.iter().enumerate() {
                        assert_eq!(*value, if i == j { 1.0 } else { 0.0 });
                    }
                }
            }
            let product = matmul(transition(time * 0.3), transition(time * 0.7));
            for i in 0..4 {
                for j in 0..4 {
                    assert!((p[i][j] - product[i][j]).abs() < 3e-14);
                }
            }
        }
    }

    #[test]
    fn migration_zero_time_transition_bond_and_spread_jets_are_generator_powers() {
        type D = Dual2<2>;
        let s = migration(D::variable(0.0, 0), D::variable(0.05, 1));
        let r = evaluate_lando_jlt_markov_rating_migration(&s);
        let q = [
            [-0.17, 0.12, 0.0, 0.05],
            [0.07, -0.45, 0.16, 0.22],
            [0.0, 0.08, -0.48, 0.4],
            [0.0; 4],
        ]
        .map(|row| row.map(|v| v * 1.3));
        let dq = [[-1.3, 0.0, 0.0, 1.3], [0.0; 4], [0.0; 4], [0.0; 4]];
        let q2 = matmul(q, q);
        let q3 = matmul(q2, q);
        let dqq = matmul(dq, q);
        let qdq = matmul(q, dq);
        let rows = [
            r.ig_transition_probs_q,
            r.hy_transition_probs_q,
            r.ccc_transition_probs_q,
        ];
        let bonds = [
            r.ig_risky_zero_bond_price,
            r.hy_risky_zero_bond_price,
            r.ccc_risky_zero_bond_price,
        ];
        for i in 0..3 {
            for j in 0..4 {
                let expected = D {
                    val: if i == j { 1.0 } else { 0.0 },
                    d1: [q[i][j], 0.0],
                    d2: [[q2[i][j], dq[i][j]], [dq[i][j], 0.0]],
                };
                close(rows[i][j], expected, 2e-15);
            }
            let expected_bond = D {
                val: 1.0,
                d1: [0.02 - 0.6 * q[i][3], 0.0],
                d2: [
                    [0.0004 - 0.024 * q[i][3] - 0.6 * q2[i][3], -0.6 * dq[i][3]],
                    [-0.6 * dq[i][3], 0.0],
                ],
            };
            close(bonds[i], expected_bond, 2e-15);
            if i < 2 {
                let (a, b, c) = (0.6 * q[i][3], 0.3 * q2[i][3], 0.1 * q3[i][3]);
                let da = 0.6 * dq[i][3];
                let mixed = 0.3 * (dqq[i][3] + qdq[i][3]) + a * da;
                let expected_spread = D {
                    val: a * 1e4,
                    d1: [(b + a * a / 2.0) * 1e4, da * 1e4],
                    d2: [
                        [2e4 * (c + a * b + a * a * a / 3.0), mixed * 1e4],
                        [mixed * 1e4, 0.0],
                    ],
                };
                close(
                    [r.ig_credit_spread_bps, r.hy_credit_spread_bps][i],
                    expected_spread,
                    3e-12,
                );
            }
        }
        let first = evaluate_lando_jlt_markov_rating_migration(&migration(
            Dual::<1>::variable(0.0, 0),
            Dual::from_value(0.05),
        ));
        assert!((first.ig_credit_spread_bps.d[0] - r.ig_credit_spread_bps.d1[0]).abs() < 1e-13);
        assert!(
            (first.hy_risky_zero_bond_price.d[0] - r.hy_risky_zero_bond_price.d1[0]).abs() < 1e-15
        );
        for t in [1e-8, 0.999e-4, 1e-4, 1.001e-4] {
            let got = evaluate_lando_jlt_markov_rating_migration(&migration(t, 0.05));
            let limit = r.ig_credit_spread_bps;
            let series = limit.val + limit.d1[0] * t + 0.5 * limit.d2[0][0] * t * t;
            assert!((got.ig_credit_spread_bps - series).abs() < 4e-8);
        }
    }

    fn recovery<T: Real>(rate: T, lambda: T, time: T) -> SchonbucherLandoRecoveryConventionSpec<T> {
        SchonbucherLandoRecoveryConventionSpec {
            par_amount: T::from_f64(100.0),
            risk_free_rate: rate,
            hazard_rate_lambda: lambda,
            recovery_rate: T::from_f64(0.4),
            coupon_rate: T::from_f64(0.03),
            maturity_years: time,
        }
    }

    #[test]
    fn recovery_signed_discount_rate_and_phi1_crossover_jets() {
        type D = Dual2<3>;
        let neg =
            evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(&recovery(-0.05, 0.02, 5.0));
        assert!((neg.rfv_zero_bond_price - 120.49900407891586).abs() < 3e-14);
        for z in [
            0.0, -0.0001001, -0.0001, -0.0000999, 0.0000999, 0.0001, 0.0001001, -1.000001, -1.0,
            -0.999999, 0.999999, 1.0, 1.000001,
        ] {
            let time = D::variable(2.0, 2);
            let lambda = D::variable(0.02, 1);
            let rate = D::variable(-z / 2.0 - 0.02, 0);
            let k = rate + lambda;
            let got = evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(&recovery(
                rate, lambda, time,
            ));
            // Independent integration of the discount ODE using Simpson's rule.
            let mut annuity = D::zero();
            for n in 0..=2048 {
                let weight = if n == 0 || n == 2048 {
                    1.0
                } else if n % 2 == 0 {
                    2.0
                } else {
                    4.0
                };
                annuity += (-k * time * (n as f64 / 2048.0)).exp() * weight;
            }
            annuity *= time / (3.0 * 2048.0);
            let exact = (-k * time).exp() * 100.0 + lambda * annuity * 40.0;
            close(got.rfv_zero_bond_price, exact, 4e-11);
            close(got.rfv_coupon_bond_fair_value, exact + annuity * 3.0, 4e-11);
        }
        for lambda in [0.0, 0.02] {
            for rec in [0.0, 1.0] {
                let mut s = recovery(-lambda, lambda, 5.0);
                s.recovery_rate = rec;
                s.coupon_rate = 0.0;
                let got = evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(&s);
                assert!(
                    (got.rfv_zero_bond_price - (100.0 + rec * 100.0 * lambda * 5.0)).abs() < 3e-14
                );
                assert_eq!(got.rfv_coupon_bond_fair_value, got.rfv_zero_bond_price);
            }
        }
        let first = evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(&recovery(
            Dual::<1>::variable(-0.02, 0),
            Dual::from_value(0.02),
            Dual::from_value(2.0),
        ));
        assert!((first.rfv_zero_bond_price.d[0] + 201.6).abs() < 3e-14);
    }

    #[test]
    fn migration_and_recovery_reject_invalid_financial_inputs() {
        for value in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(
                std::panic::catch_unwind(|| evaluate_lando_jlt_markov_rating_migration(
                    &migration(value, 0.05)
                ))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| evaluate_lando_jlt_markov_rating_migration(
                    &migration(1.0, value)
                ))
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| {
                    evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(&recovery(
                        0.02, value, 1.0,
                    ))
                })
                .is_err()
            );
        }
        let mut s = migration(1.0, 0.05);
        s.recovery_rate = 1.1;
        assert!(
            std::panic::catch_unwind(|| evaluate_lando_jlt_markov_rating_migration(&s)).is_err()
        );
    }
}

#[test]
fn default_probability_integrates_tiny_hazards_and_preserves_antisymmetry() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_credit::SurvivalProbabilityCurve;
    use ql_time::Date;
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let h = 1e-18_f64;
    let curve = SurvivalProbabilityCurve::new(date, vec![1.0, 2.0], vec![0.2, h]);
    let expected = (-0.2_f64).exp() * (-(-h).exp_m1());
    assert!((curve.default_probability(1.0, 2.0) / expected - 1.0).abs() < 3e-16);
    for (lo, hi) in [
        (-1.0, 0.0),
        (-1.0, 1.0),
        (0.5, 1.5),
        (1.0, 2.0),
        (2.0, 3.0),
        (3.0, 3.0),
    ] {
        let forward = curve.default_probability(lo, hi);
        let reverse = curve.default_probability(hi, lo);
        assert_eq!(forward, -reverse);
        if forward > 1e-10 {
            assert!(
                (forward - (curve.survival_probability(lo) - curve.survival_probability(hi))).abs()
                    < 1e-15
            );
        }
    }
    assert!(curve.default_probability(f64::NAN, 1.0).is_nan());
    let c = Dual2::<2>::from_value;
    let dual = SurvivalProbabilityCurve::new(
        date,
        vec![1.0, 2.0],
        vec![Dual2::<2>::variable(0.2, 0), Dual2::variable(h, 1)],
    );
    let got = dual.default_probability(1.0, 2.0);
    let survival = (-0.2_f64).exp();
    assert!((got.val / expected - 1.0).abs() < 3e-16);
    assert!((got.d1[1] - survival).abs() < 2e-16);
    assert!((got.d2[1][1] + survival).abs() < 2e-16);
    assert!((got.d2[0][1] + survival).abs() < 2e-16);
    let reverse = dual.default_probability(2.0, 1.0);
    assert_eq!(reverse.d1, got.d1.map(|x| -x));
    assert_eq!(reverse.d2, got.d2.map(|r| r.map(|x| -x)));
    let tiny =
        SurvivalProbabilityCurve::new(date, vec![1.0], vec![c(h)]).default_probability(0.0, 1.0);
    assert_eq!(tiny.val, h);
    let first = SurvivalProbabilityCurve::new(date, vec![1.0], vec![Dual::<1>::variable(h, 0)])
        .default_probability(0.0, 1.0);
    assert_eq!(first.d[0], 1.0);
    TapeScope::start_recording();
    let hazard = TapeScope::with_active(|t| t.input(h));
    let curve =
        SurvivalProbabilityCurve::new(date, vec![1.0, 2.0], vec![TapeVar::from_f64(0.2), hazard]);
    let probability = curve.default_probability(1.0, 2.0);
    assert!((TapeScope::gradient_from(probability).gradient(hazard) - survival).abs() < 2e-16);
    TapeScope::stop_recording();
}

#[test]
fn cds_risky_annuity_is_coupon_independent_at_zero_and_tiny_spreads() {
    let d = Date::from_ymd(2024, 1, 1).unwrap();
    let discount = DiscountCurve::new(d, vec![1.0, 2.0], vec![0.98, 0.94]);
    let curve = SurvivalProbabilityCurve::new(d, vec![1.0, 2.0], vec![0.02, 0.025]);
    let mut cds = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: 0.01,
        recovery_rate: 0.4,
        payment_times: vec![1.0, 2.0],
        accrual_fractions: vec![1.0, 1.0],
    };
    let normal = IsdaCdsEngine::price(&cds, &discount, &curve);
    cds.running_spread = 0.0;
    let zero = IsdaCdsEngine::price(&cds, &discount, &curve);
    cds.running_spread = 1e-20;
    let tiny = IsdaCdsEngine::price(&cds, &discount, &curve);
    assert!((normal.risky_annuity - zero.risky_annuity).abs() < 1e-14);
    assert!((normal.risky_annuity - tiny.risky_annuity).abs() < 1e-14);
    assert!((normal.fair_spread - zero.fair_spread).abs() < 1e-14);
    assert!((normal.fair_spread - tiny.fair_spread).abs() < 1e-14);
    assert_eq!(zero.premium_leg_npv, 0.0);
    assert_eq!(zero.accrual_on_default_npv, 0.0);
}

#[test]
fn cds_option_fixed_atm_zero_vol_vega_preserves_fep_and_knockout() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_credit::black_cds_option_price;
    let expected = 31915.382432114617;
    let c = Dual2::<2>::from_value;
    for payer in [true, false] {
        for knockout in [true, false] {
            let got = black_cds_option_price(
                c(0.02),
                c(0.02),
                Dual2::variable(4.0, 1),
                Dual2::variable(0.0, 0),
                c(1.0),
                c(0.02),
                c(0.97),
                c(0.4),
                c(1e6),
                payer,
                knockout,
            );
            let fep = if payer && !knockout { 11640.0 } else { 0.0 };
            assert!((got.val - fep).abs() < 1e-10);
            assert!((got.d1[0] - expected).abs() < 1e-10);
            assert_eq!(got.d2[0][0], 0.0);
            assert!((got.d2[0][1] - expected / 4.0).abs() < 1e-10);
            for curvature_only in [true, false] {
                let mut forward = c(0.02);
                if curvature_only {
                    forward.d2[1][1] = 1.0;
                } else {
                    forward.d1[1] = 1.0;
                }
                let moving = black_cds_option_price(
                    forward,
                    c(0.02),
                    c(4.0),
                    Dual2::variable(0.0, 0),
                    c(1.0),
                    c(0.02),
                    c(0.97),
                    c(0.4),
                    c(1e6),
                    payer,
                    knockout,
                );
                assert_eq!((moving.d1[0], moving.d2[0][1]), (0.0, 0.0));
            }
        }
    }
    for vol in [0.0, 1e-15] {
        let c = Dual::<1>::from_value;
        let first = black_cds_option_price(
            c(0.02),
            c(0.02),
            c(4.0),
            Dual::variable(vol, 0),
            c(1.0),
            c(0.0),
            c(1.0),
            c(0.4),
            c(1e6),
            true,
            true,
        );
        assert!((first.d[0] - expected).abs() < 1e-10);
    }
    for (forward, time) in [(0.03, 1.0), (0.01, 1.0), (0.02, 0.0)] {
        let price = black_cds_option_price(
            c(forward),
            c(0.02),
            c(4.0),
            Dual2::variable(0.0, 0),
            c(time),
            c(0.0),
            c(1.0),
            c(0.4),
            c(1e6),
            true,
            true,
        );
        assert_eq!(price.d1[0], 0.0);
    }
    TapeScope::start_recording();
    let v = TapeScope::with_active(|t| t.input(0.0));
    let c = TapeVar::from_f64;
    let price = black_cds_option_price(
        c(0.02),
        c(0.02),
        c(4.0),
        v,
        c(1.0),
        c(0.0),
        c(1.0),
        c(0.4),
        c(1e6),
        true,
        true,
    );
    assert!((TapeScope::gradient_from(price).gradient(v) - expected).abs() < 1e-10);
    TapeScope::stop_recording();
}

#[test]
fn w14_r3_f08_cds_splits_discount_slope_knot_inside_coupon() {
    use ql_curves::YieldTermStructure;
    let as_of = Date::from_ymd(2024, 1, 1).unwrap();
    let d1 = (-0.01_f64).exp();
    let d2 = d1 * (-0.40_f64).exp();
    let discount = DiscountCurve::new(as_of, vec![1.0, 2.0], vec![d1, d2]);
    let credit = SurvivalProbabilityCurve::new(as_of, vec![2.0], vec![0.20]);
    let cds = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: 0.0,
        recovery_rate: 0.4,
        payment_times: vec![2.0],
        accrual_fractions: vec![2.0],
    };
    let split = IsdaCdsEngine::price(&cds, &discount, &credit);
    let n = 200_000usize;
    let dt = 2.0 / n as f64;
    let mut fine_protection = 0.0;
    for i in 0..n {
        let t = (i as f64 + 0.5) * dt;
        fine_protection += 0.6 * 0.20 * (-0.20 * t).exp() * discount.discount_factor(t) * dt;
    }
    assert!((split.protection_leg_npv - fine_protection).abs() < 2e-8);

    let endpoint_only = DiscountCurve::new(as_of, vec![2.0], vec![d2]);
    let naive = IsdaCdsEngine::price(&cds, &endpoint_only, &credit);
    assert!((split.protection_leg_npv - naive.protection_leg_npv).abs() > 1e-4);
}
