use ql_credit::*;
use ql_curves::DiscountCurve;
use ql_time::Date;

#[test]
fn cds_swaption_non_knockout_fep_is_additive_to_an_otm_payer() {
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let discount = DiscountCurve::new(date, vec![1.0, 2.0], vec![1.0, 1.0]);
    let credit = SurvivalProbabilityCurve::new(date, vec![1.0, 2.0], vec![0.1, 0.1]);
    let spec = CdsSwaptionSpec {
        notional: 1.0,
        strike_spread: 1.0,
        option_expiry: 0.5,
        maturity: 2.0,
        recovery: 0.0,
        running_spread: 0.0,
        vol: 0.0,
        payment_times: vec![1.0, 2.0],
        knocks_out_on_default: false,
        is_payer: true,
    };
    let value = price_cds_swaption_from_curves(&spec, &discount, &credit);
    assert!(value.fep > 0.0);
    assert!((value.npv - value.fep).abs() < 1e-14);
}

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
    fn cds_bootstrap_stops_at_each_quoted_maturity_including_short_stubs() {
        let (d, discount, _) = strip();
        let quotes = [0.1, 0.9, 1.1].map(|maturity_years| CdsQuote {
            maturity_years,
            par_spread: 0.01 + 0.002 * maturity_years,
        });
        let calibrated =
            CalibratedCreditCurve::bootstrap(d, discount.clone(), 0.4, &quotes).unwrap();
        for (i, times) in [
            vec![0.1],
            vec![0.25, 0.5, 0.75, 0.9],
            vec![0.25, 0.5, 0.75, 1.0, 1.1],
        ]
        .into_iter()
        .enumerate()
        {
            let mut cds = benchmark(quotes[i]);
            cds.payment_times = times;
            cds.accrual_fractions
                .push(quotes[i].maturity_years - cds.accrual_fractions.len() as f64 * 0.25);
            let v = IsdaCdsEngine::try_price(&cds, &discount, &calibrated.curve).unwrap();
            assert!((v.fair_spread - quotes[i].par_spread).abs() < 1e-12);
            let (_, risk) = calibrated.value_and_par_cs01_portfolio(&[cds], &discount);
            for (j, value) in risk.into_iter().enumerate() {
                let expected = if i == j { v.risky_annuity } else { 0.0 };
                assert!((value - expected).abs() < 1e-12);
            }
        }
    }

    fn direct_portfolio_risk(
        calibrated: &CalibratedCreditCurve,
        discount: &DiscountCurve,
        portfolio: &[CreditDefaultSwap],
    ) -> (f64, Vec<f64>) {
        calibrated.value_and_par_cs01(|curve| {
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
        })
    }

    #[test]
    fn cached_cds_portfolio_matches_direct_at_discount_knots_and_exact_coupon_times() {
        let (d, discount, quotes) = strip();
        let calibrated = CalibratedCreditCurve::bootstrap(d, discount, 0.4, &quotes).unwrap();
        let discount = DiscountCurve::new(
            d,
            vec![0.7, 2.0],
            vec![(-0.01_f64).exp(), (-0.41_f64).exp()],
        );
        let compare = |portfolio: &[CreditDefaultSwap]| {
            let (pv, risk) = calibrated.value_and_par_cs01_portfolio(portfolio, &discount);
            let (expected, direct) = direct_portfolio_risk(&calibrated, &discount, portfolio);
            assert!((pv - expected).abs() < 1e-13, "{pv} vs {expected}");
            for (x, y) in risk.into_iter().zip(direct) {
                assert!((x - y).abs() < 1e-12, "{x} vs {y}");
            }
        };
        let mut trade = benchmark(quotes[0]);
        trade.payment_times = vec![2.0];
        trade.accrual_fractions.clear();
        compare(std::slice::from_ref(&trade));
        trade.payment_times = vec![0.1, 0.2, 0.3];
        compare(std::slice::from_ref(&trade));
        let mut other = trade.clone();
        other.side = ProtectionSide::Seller;
        other.accrual_fractions = vec![0.1, 0.12, 0.1];
        other.payment_times.extend([1.0_f64.next_up(), 2.0]);
        let mut shifted = other.clone();
        shifted.payment_times[1] = 0.18;
        // The schedules meet again at 0.3. Earlier exposure still differs.
        compare(&[other.clone(), shifted, other, trade.clone()]);
        trade.accrual_fractions = vec![0.0; 3];
        compare(std::slice::from_ref(&trade));

        let mut truncated = calibrated.clone();
        truncated.curve.hazard_rates.pop();
        truncated.curve.pillar_times.pop();
        let (pv_trunc, risk_trunc) = truncated.value_and_par_cs01(|c| c.survival_probability(1.0));
        assert!(pv_trunc.is_nan());
        assert_eq!(risk_trunc.len(), truncated.sensitivity.ncols());
        assert!(risk_trunc.iter().all(|v| v.is_nan()));

        let mut malformed = calibrated;
        malformed.curve.hazard_rates.clear();
        malformed.curve.pillar_times.clear();
        let (pv, risk) = malformed.value_and_par_cs01_portfolio(&[trade], &discount);
        assert!(pv.is_nan() && risk.iter().all(|v| v.is_nan()));
        let (pv_direct, risk_direct) =
            malformed.value_and_par_cs01(|c| c.survival_probability(1.0));
        assert!(pv_direct.is_nan());
        assert_eq!(risk_direct.len(), malformed.sensitivity.ncols());
        assert!(risk_direct.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn cds_invalid_discounts_and_unrepresentable_legs_rewind_the_tape() {
        use ql_ad::{TapeScope, TapeVar};
        use ql_curves::FlatForwardCurve;
        let (d, discount, quotes) = strip();
        let calibrated = CalibratedCreditCurve::bootstrap(d, discount, 0.4, &quotes).unwrap();
        for (rate, notional, spread, alpha) in [
            (1000.0, 1.0, 0.01, 1.0),            // discount underflows to zero
            (0.0, f64::MAX, 2.0, 1.0),           // coupon coefficient
            (0.0, f64::MAX, 1.0, 2.0),           // premium leg
            (-1.0, 1.0, 0.01, f64::MAX),         // risky annuity
            (0.0, 1.0, 0.01, f64::from_bits(1)), // fair spread
            (0.0, f64::MAX, 2.0, 0.0),           // legitimate zero annuity
        ] {
            let trade = CreditDefaultSwap {
                notional,
                running_spread: spread,
                payment_times: vec![1.0],
                accrual_fractions: vec![alpha],
                ..benchmark(quotes[0])
            };
            {
                let _guard = TapeScope::guard();
                let hazard = TapeScope::with_active(|t| t.input(0.02));
                let curve = SurvivalProbabilityCurve::new(d, vec![1.0], vec![hazard]);
                let discount = FlatForwardCurve::new(d, TapeVar::from_f64(rate));
                let before = TapeScope::with_active(|t| t.len());
                let error = IsdaCdsEngine::try_price(&trade, &discount, &curve).unwrap_err();
                assert_eq!(
                    error,
                    if alpha == 0.0 {
                        CreditError::ZeroRiskyAnnuity
                    } else {
                        CreditError::InvalidInput
                    }
                );
                assert_eq!(TapeScope::with_active(|t| t.len()), before);
            }
            let discount = FlatForwardCurve::new(d, rate);
            let (pv, risk) = calibrated.value_and_par_cs01_portfolio(&[trade], &discount);
            if alpha == 0.0 {
                assert_eq!(pv, 0.0);
                assert!(risk.iter().all(|v| *v == 0.0));
            } else {
                assert!(pv.is_nan() && risk.iter().all(|v| v.is_nan()));
            }
        }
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
        let (value, cs01) = direct_portfolio_risk(&calibrated, &discount, &portfolio);
        let (cached, cached_risk) = calibrated.value_and_par_cs01_portfolio(&portfolio, &discount);
        assert!((cached - value).abs() < 1e-8);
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
            assert!((cached_risk[j] - fd).abs() < 1e-5 * fd.abs().max(1.0));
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
fn bootstrap_quotes_rejects_invalid_or_unrepresentable_maturities() {
    let date = ql_time::Date::from_ymd(2024, 1, 1).unwrap();
    let discount = ql_curves::DiscountCurve::new(date, vec![1.0], vec![0.98]);
    for maturity_years in [f64::NAN, f64::MAX] {
        let bad = [CdsQuote {
            maturity_years,
            par_spread: 0.01,
        }];
        assert_eq!(
            SurvivalProbabilityCurve::bootstrap_quotes(date, discount.clone(), 0.4, &bad),
            Err(CreditError::InvalidInput)
        );
    }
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

mod foundation_regressions {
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
fn cds_splits_discount_slope_knot_inside_coupon() {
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

    // One unit of cumulative hazard between adjacent representable pillars.
    let jump = SurvivalProbabilityCurve::new(
        as_of,
        vec![1.0, 1.0_f64.next_up(), 2.0],
        vec![0.0, 1.0 / f64::EPSILON, 0.0],
    );
    let flat = DiscountCurve::new(as_of, vec![2.0], vec![1.0]);
    let value = IsdaCdsEngine::try_price(&cds, &flat, &jump).unwrap();
    assert!((value.protection_leg_npv - 0.6 * (1.0 - (-1.0_f64).exp())).abs() < 1e-15);

    let dt = f64::EPSILON;
    let mut stub = CreditDefaultSwap {
        running_spread: 1.0,
        recovery_rate: 0.0,
        payment_times: vec![1.0, 1.0 + dt],
        accrual_fractions: vec![0.0, dt],
        ..cds
    };
    let value = IsdaCdsEngine::try_price(&stub, &flat, &jump).unwrap();
    let survival = (-1.0_f64).exp();
    assert!((value.accrual_on_default_npv / dt - (1.0 - 2.0 * survival)).abs() < 1e-15);

    // At the par rate, the hazard derivative is the final period's risky annuity.
    stub.running_spread = dt.recip();
    let calibrated = CalibratedCreditCurve {
        curve: jump,
        quotes: vec![],
        sensitivity: nalgebra::DMatrix::identity(3, 3),
        discount: flat.clone(),
        recovery_rate: 0.0,
    };
    let (pv, risk) = calibrated.value_and_par_cs01_portfolio(&[stub], &flat);
    assert!(pv.abs() < 1e-15);
    assert!((risk[1] / dt - (1.0 - survival)).abs() < 1e-15);
}

mod credit_repairs {
    use ql_ad::{Dual2, Real};
    use ql_credit::*;
    use ql_curves::DiscountCurve;
    use ql_time::Date;
    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a:e} != {b:e}");
    }
    #[test]
    fn two_state_jordan_boundary_and_high_switching_are_analytic() {
        let c = Dual2::<2>::from_value;
        let eps = Dual2::variable(0.0, 0);
        let t = Dual2::variable(1.0, 1);
        let p = try_markov_transition_2x2([[c(-2.0), c(1.0)], [eps, c(-2.0)]], t).unwrap();
        let e = (-2.0_f64).exp();
        close(p[0][0].val, e, 1e-15);
        close(p[0][0].d1[0], e / 2.0, 1e-15);
        close(p[0][0].d2[0][0], e / 12.0, 1e-15);
        close(p[0][1].d1[0], e / 6.0, 1e-15);
        close(p[0][1].d2[0][0], e / 60.0, 1e-15);
        close(p[0][0].d2[0][1], 0.0, 1e-15);
        close(p[0][1].d2[0][1], e / 6.0, 1e-15);
        let lambda = Dual2::<1>::variable(1000.0, 0);
        let p = try_markov_transition_2x2(
            [[-lambda, lambda], [lambda, -lambda]],
            Dual2::from_value(1.0),
        )
        .unwrap();
        for row in p {
            for x in row {
                close(x.val, 0.5, 1e-15);
                close(x.d1[0], 0.0, 1e-15);
                close(x.d2[0][0], 0.0, 1e-15);
            }
        }
    }
    #[test]
    fn two_state_series_cutoff_matches_closed_oracle() {
        for x in [0.25_f64.next_down(), 0.25, 0.25_f64.next_up()] {
            let c = Dual2::<1>::from_value;
            let x = Dual2::variable(x, 0);
            let p = try_markov_transition_2x2([[c(-2.0), c(1.0)], [x, c(-2.0)]], c(1.0)).unwrap();
            let root = x.sqrt();
            let e = (-2.0_f64).exp();
            let a = root.cosh() * e;
            let b = root.sinh() / root * e;
            for (actual, expected) in [(p[0][0], a), (p[0][1], b)] {
                close(actual.val, expected.val, 2e-15);
                close(actual.d1[0], expected.d1[0], 2e-15);
                close(actual.d2[0][0], expected.d2[0][0], 1e-14);
            }
        }
    }
    fn jlt<T: Real>(lambda: T, t: T) -> JarrowLandoTurnbullRatingMigrationSpec<T> {
        let z = T::zero();
        JarrowLandoTurnbullRatingMigrationSpec {
            initial_rating_index: 0,
            physical_generator_4x4: [
                [-lambda, z, z, lambda],
                [z, z, z, z],
                [z, z, z, z],
                [z, z, z, z],
            ],
            risk_premium_multipliers: [T::one(); 3],
            recovery_rate: T::from_f64(0.4),
            risk_free_rate: z,
            maturity: t,
            base_coupon_rate: z,
            hy_downgrade_stepup_spread: z,
            counterparty_epe_notional: T::one(),
        }
    }
    #[test]
    fn pade_scaling_covers_intense_absorbing_generators_and_joins() {
        for lambda in [
            4.0_f64.next_down(),
            4.0,
            4.0_f64.next_up(),
            100.0,
            1000.0,
            1e6,
        ] {
            let l = Dual2::<1>::variable(lambda, 0);
            let p = try_evaluate_jlt_rating_migration_and_crcva(&jlt(l, Dual2::from_value(1.0)))
                .unwrap()
                .transition_matrix_at_maturity;
            let survival = (-lambda).exp();
            close(p[0][0].val, survival, 2e-14);
            close(p[0][0].d1[0], -survival, 2e-14);
            close(p[0][0].d2[0][0], survival, 2e-14);
            close(p[0].iter().map(|x| x.val).sum(), 1.0, 3e-13);
            close(p[0][3].val, 1.0 - survival, 3e-13);
        }
        let p = try_evaluate_jlt_rating_migration_and_crcva(&jlt(2.0, 0.5))
            .unwrap()
            .transition_matrix_at_maturity;
        let q = try_evaluate_jlt_rating_migration_and_crcva(&jlt(2.0, 1.0))
            .unwrap()
            .transition_matrix_at_maturity;
        close(p[0][0] * p[0][0], q[0][0], 2e-14);
        assert!(try_evaluate_jlt_rating_migration_and_crcva(&jlt(-1.0, 1.0)).is_err());
    }
    #[test]
    fn heterogeneous_loss_independence_uses_the_even_correlation_jet() {
        let c = Dual2::<1>::from_value;
        let rho = Dual2::variable(0.0, 0);
        let out = asb_recursive_expected_tranche_loss(
            &[c(0.2), c(0.7)],
            &[1, 1],
            c(1.0),
            rho,
            c(1.0),
            c(2.0),
        );
        let a = ql_math::inv_norm_cdf_f64(0.2);
        let b = ql_math::inv_norm_cdf_f64(0.7);
        let density = a.norm_pdf() * b.norm_pdf();
        close(out.val, 0.14, 2e-15);
        close(out.d1[0], density, 2e-15);
        close(out.d2[0][0], a * b * density, 3e-15);
        for rho in [1e-12, 1e-8] {
            let out = asb_recursive_expected_tranche_loss(&[0.2, 0.7], &[1, 1], 1.0, rho, 1.0, 2.0);
            close(out, ql_math::bivariate_normal_cdf(a, b, rho), 3e-15);
        }
    }
    #[test]
    fn debt_modification_zero_and_negative_yields_retain_mixed_jets() {
        for rate in [0.0, -0.02, 0.03125_f64.next_down(), 0.03125_f64.next_up()] {
            let r = Dual2::<2>::variable(rate, 0);
            let coupon = Dual2::variable(0.04, 1);
            let c = Dual2::from_value;
            // Independent finite cashflow sum, not the production annuity continuation.
            let mut target = c(0.0);
            for year in 1..=4 {
                target += coupon * 100.0 * (r + 1.0).powf(-(year as f64));
            }
            target += c(100.0) * (r + 1.0).powf(-4.0);
            let s = RsmAsc470DebtModificationSpec {
                carrying_amount: target,
                original_par: c(100.0),
                original_coupon_rate: coupon,
                original_effective_rate: r,
                modified_par: c(100.0),
                modified_coupon_rate: coupon,
                remaining_years: c(4.0),
                lender_fee_paid: c(0.0),
                conversion_option_fv_change: c(0.0),
                market_exit_yield: c(0.02),
            };
            let out = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&s).unwrap();
            close(out.pv_original_cashflows_at_orig_eir.val, target.val, 3e-13);
            close(out.prospective_modified_eir.val, rate, 1e-13);
            close(out.prospective_modified_eir.d1[0], 1.0, 2e-12);
            close(out.prospective_modified_eir.d1[1], 0.0, 2e-12);
            for row in out.prospective_modified_eir.d2 {
                for x in row {
                    close(x, 0.0, 2e-10);
                }
            }
        }
    }
    #[test]
    fn armageddon_independence_includes_correlation_risk() {
        let c = Dual2::<1>::from_value;
        let date = Date::from_ymd(2024, 1, 1).unwrap();
        let curve = SurvivalProbabilityCurve::new(date, vec![1.0, 3.0], vec![c(0.2), c(0.2)]);
        let discount = DiscountCurve::new(date, vec![3.0], vec![c(1.0)]);
        let spec = MoriniBrigoIndexOptionSpec {
            notional: c(1.0),
            strike_spread: c(0.02),
            option_expiry: 1.0,
            payment_times: vec![2.0, 3.0],
            recovery_rate: c(0.4),
            spread_vol: c(0.3),
            num_constituents: 3,
            systemic_copula_corr: Dual2::variable(0.0, 0),
            is_payer: true,
        };
        let out =
            price_morini_brigo_credit_index_option(&spec, &discount, &curve).armageddon_probability;
        let p = 1.0 - (-0.2_f64).exp();
        let a = ql_math::inv_norm_cdf_f64(p);
        let phi = a.norm_pdf();
        close(out.val, p.powi(3), 1e-15);
        close(out.d1[0], 3.0 * p * phi * phi, 2e-15);
        close(
            out.d2[0][0],
            3.0 * p * a * a * phi * phi - 6.0 * a * phi.powi(3),
            3e-15,
        );
    }
}

#[test]
fn rare_default_cavities_keep_actual_heterogeneous_recoveries() {
    use ql_ad::{Dual2, Real};
    let c = Dual2::<2>::from_value;
    let date = Date::from_ymd(2024, 1, 1).unwrap();
    let curves = [
        SurvivalProbabilityCurve::new(date, vec![1.0], vec![c(1e-15)]),
        SurvivalProbabilityCurve::new(date, vec![1.0], vec![c(2e-15)]),
    ];
    let discount = DiscountCurve::new(date, vec![1.0], vec![c(1.0)]);
    let recovery = Dual2::variable(0.1, 0);
    let rho = Dual2::variable(0.0, 1);
    let mut sum = c(0.0);
    for k in [1, 2] {
        let spec = KthToDefaultBasketSpec {
            k,
            notional: c(1.0),
            running_spread: c(0.0),
            recovery_rates: vec![recovery, c(0.8)],
            correlation: rho,
            payment_times: vec![1.0],
            accruals: vec![1.0],
        };
        sum += price_kth_to_default_basket(&spec, &curves, &discount).protection_leg_npv;
    }
    let p1 = 1.0 - curves[0].survival_probability(1.0).val;
    let p2 = 1.0 - curves[1].survival_probability(1.0).val;
    assert!((sum.val - (0.9 * p1 + 0.2 * p2)).abs() < 1e-28);
    assert!((sum.d1[0] + p1).abs() < 1e-28);
    assert!(sum.d1[1].abs() < 1e-28);
    for row in sum.d2 {
        for x in row {
            assert!(x.abs() < 1e-28);
        }
    }
    let zero = Dual2::<1> {
        val: 0.0,
        d1: [1.0],
        d2: [[2.0]],
    };
    let loss = asb_recursive_expected_tranche_loss(
        &[zero],
        &[1],
        Dual2::one(),
        Dual2::zero(),
        Dual2::zero(),
        Dual2::one(),
    );
    assert_eq!(loss.d1, [1.0]);
    assert_eq!(loss.d2, [[2.0]]);
}

#[test]
fn base_correlation_two_pillar_ift_keeps_market_slope_dependence() {
    use ql_ad::{Dual2, Real};
    fn legs<T: Real>(d: f64, rho: T, h: T, recovery: T) -> (T, T) {
        let mut protection = T::zero();
        let mut annuity = T::zero();
        let mut prev = T::zero();
        let mut prev_time = 0.0;
        for t in [0.5, 1.0, 2.0] {
            let pd = -(-h * t).exp_m1();
            let el =
                gaussian_lhp_expected_tranche_loss(pd, recovery, rho, T::zero(), T::from_f64(d));
            let df = (-0.02_f64 * t).exp();
            protection += (el - prev).max_val(T::zero()) * df;
            annuity +=
                (T::from_f64(d) - (el + prev) * 0.5).max_val(T::zero()) * ((t - prev_time) * df);
            prev = el;
            prev_time = t;
        }
        (protection, annuity)
    }
    let c = Dual2::<3>::from_value;
    let rho = Dual2::variable(0.25, 0);
    let h = Dual2::variable(0.04, 1);
    let rec = Dual2::variable(0.4, 2);
    let rho2 = c(0.4) + (rho - 0.25) * 0.5;
    let (p1, a1) = legs(0.03, rho, h, rec);
    let (p2, a2) = legs(0.07, rho2, h, rec);
    let quotes = [
        BaseCorrelationTrancheQuote {
            attachment: 0.0,
            detachment: 0.03,
            running_spread: c(0.005),
            upfront: (p1 - a1 * 0.005) / 0.03,
        },
        BaseCorrelationTrancheQuote {
            attachment: 0.03,
            detachment: 0.07,
            running_spread: c(0.005),
            upfront: (p2 - p1 - (a2 - a1) * 0.005) / 0.04,
        },
    ];
    let curve =
        try_bootstrap_base_correlation_curve(&quotes, h, rec, c(0.02), &[0.5, 1.0, 2.0]).unwrap();
    assert_eq!(
        bootstrap_base_correlation_curve(&quotes, h, rec, c(0.02), &[0.5, 1.0, 2.0]),
        curve
    );
    for (actual, expected) in curve.base_correlations.iter().zip([rho, rho2]) {
        assert!((actual.val - expected.val).abs() < 1e-10);
        for i in 0..3 {
            assert!((actual.d1[i] - expected.d1[i]).abs() < 1e-8);
            for (j, entry) in actual.d2[i].iter().enumerate() {
                assert!(entry.abs() < 2e-6, "{i},{j}: {entry}");
            }
        }
    }
    let bad = [BaseCorrelationTrancheQuote {
        attachment: 0.0,
        detachment: 0.03,
        running_spread: 0.005,
        upfront: 10.0,
    }];
    assert!(try_bootstrap_base_correlation_curve(&bad, 0.04, 0.4, 0.02, &[0.5, 1.0, 2.0]).is_err());
}

#[test]
fn base_correlation_expands_valid_brackets_but_rejects_unfittable_quotes() {
    let mut quote = BaseCorrelationTrancheQuote {
        attachment: 0.0,
        detachment: 0.03,
        running_spread: 0.03,
        upfront: 0.0,
    };
    let times = [1.0, 2.0, 3.0, 4.0, 5.0];
    let curve = try_bootstrap_base_correlation_curve(&[quote], 0.02, 0.4, 0.03, &times).unwrap();
    assert!(curve.base_correlations[0] > 0.95 && curve.base_correlations[0] < 1.0);
    let (npv, fair, _) = price_mezzanine_tranche_base_correlation(&curve, 0.0, 0.03, 0.03, 1.0);
    assert!(npv.abs() < 1e-10);
    assert!((fair - 0.03).abs() < 1e-10);
    // This zero-upfront equity quote is below its rho=1 limiting fair spread.
    quote.running_spread = 0.015;
    assert!(try_bootstrap_base_correlation_curve(&[quote], 0.02, 0.4, 0.03, &times).is_err());
}

#[test]
fn legacy_base_correlation_clamps_unfittable_quotes_with_finite_pricing_parity() {
    use ql_ad::{Dual, Real};
    let quotes = [
        BaseCorrelationTrancheQuote {
            attachment: 0.0,
            detachment: 0.03,
            running_spread: 0.015,
            upfront: 0.0,
        },
        BaseCorrelationTrancheQuote {
            attachment: 0.03,
            detachment: 0.07,
            running_spread: 0.02,
            upfront: 0.0,
        },
    ];
    let times = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert!(try_bootstrap_base_correlation_curve(&quotes, 0.02, 0.4, 0.03, &times).is_err());
    let curve = bootstrap_base_correlation_curve(&quotes, 0.02, 0.4, 0.03, &times);
    assert_eq!(curve.base_correlations.len(), 2);
    assert_eq!(curve.base_correlations[0], 0.999);
    let c = Dual::<4>::from_value;
    let dual_quotes = core::array::from_fn::<_, 2, _>(|i| BaseCorrelationTrancheQuote {
        attachment: quotes[i].attachment,
        detachment: quotes[i].detachment,
        running_spread: Dual::variable(quotes[i].running_spread, i),
        upfront: c(quotes[i].upfront),
    });
    let dual_curve = bootstrap_base_correlation_curve(
        &dual_quotes,
        Dual::variable(0.02, 2),
        c(0.4),
        Dual::variable(0.03, 3),
        &times,
    );
    assert_eq!(dual_curve.base_correlations[0], c(0.999));
    for (rho, dual_rho) in curve
        .base_correlations
        .iter()
        .zip(&dual_curve.base_correlations)
    {
        assert!(dual_rho.all_lanes_finite());
        assert_eq!(*rho, dual_rho.val);
    }
    let (npv, fair, annuity) =
        price_mezzanine_tranche_base_correlation(&curve, 0.02, 0.05, 0.02, 100.0);
    let (dual_npv, dual_fair, dual_annuity) = price_mezzanine_tranche_base_correlation(
        &dual_curve,
        0.02,
        0.05,
        dual_quotes[1].running_spread,
        c(100.0),
    );
    for (scalar, dual) in [npv, fair, annuity]
        .into_iter()
        .zip([dual_npv, dual_fair, dual_annuity])
    {
        assert!(scalar.is_finite() && dual.all_lanes_finite());
        assert!((scalar - dual.val).abs() < 1e-12);
    }
}

fn flat_annuity(rate: f64, t: f64) -> f64 {
    if rate == 0.0 {
        t
    } else {
        -(-rate * t).exp_m1() / rate
    }
}

#[test]
fn discounted_credit_annuities_have_the_correct_sign_and_zero_rate_limit() {
    for rate in [-0.03_f64, 0.0, 1e-9, 0.05] {
        let t = 5.0;
        let expected = flat_annuity(rate, t);
        let clean =
            evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
                notional_amount: 1.0,
                market_par_spread_s: 0.0,
                standard_running_coupon_c: 0.01,
                recovery_rate_r: 0.4,
                ois_zero_rate_r: rate,
                maturity_years_t: t,
                accrued_fraction_alpha: 0.0,
            })
            .clean_risky_pv01;
        assert!((clean - expected).abs() < 1e-13);
        let spec = SchonbucherCdsSwaptionFepSpec {
            hazard_rate_lambda: 0.02,
            recovery_rate: 0.4,
            risk_free_rate: rate - 0.02,
            option_expiry_te: 1.0,
            swap_tenor_tm: t,
            strike_spread_k: 0.01,
            spread_lognormal_vol_sigma: 0.4,
        };
        let report = evaluate_schonbucher_cds_swaption_and_fep(&spec);
        let fep_kernel = flat_annuity(rate, 1.0);
        assert!((report.forward_risky_annuity_rpv01 - (-rate).exp() * expected).abs() < 1e-13);
        assert!((report.front_end_protection_pv - 0.012 * fep_kernel).abs() < 1e-14);
        assert!(report.knockout_payer_swaption_bps.is_finite());
        assert!(report.non_knockout_payer_swaption_bps.is_finite());
        assert!(report.risky_put_call_parity_error < 1e-14);
        let payer = evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(
            &SchonbucherJamshidianCdsSwaptionSpec {
                notional_n: 1.0,
                short_term_hazard_rate_lambda0: spec.hazard_rate_lambda,
                forward_hazard_rate_lambda_fwd: spec.hazard_rate_lambda,
                strike_spread_k: spec.strike_spread_k,
                spread_volatility_sigma_s: spec.spread_lognormal_vol_sigma,
                recovery_rate_rec: spec.recovery_rate,
                risk_free_rate_r: spec.risk_free_rate,
                option_expiry_years_ta: 1.0,
                cds_maturity_years_tb: 1.0 + t,
            },
        );
        assert!(
            (payer.forward_risky_annuity_rpv01 - report.forward_risky_annuity_rpv01).abs() < 1e-13
        );
        assert!((payer.front_end_protection_pv - report.front_end_protection_pv).abs() < 1e-14);

        let lock = evaluate_okane_brigo_recovery_lock_and_digital_default_swap(
            &OkaneBrigoRecoveryLockCdsSpec {
                market_cds_spread_s_mkt: 0.012,
                conventional_quoting_recovery_r_conv: 0.4,
                expected_physical_recovery_r_bar: 0.4,
                recovery_lock_strike_r_lock: 0.5,
                hazard_recovery_correlation_rho: -0.45,
                recovery_volatility_sigma_r: 0.0,
                risk_free_rate_r: rate - 0.02,
                maturity_years_t: t,
            },
        );
        assert!((lock.digital_default_swap_par_spread - 0.02).abs() < 1e-15);
        assert!((lock.recovery_lock_swap_present_value - 0.002 * expected).abs() < 1e-15);
    }
}

#[test]
fn at1_coupon_and_clayton_tranche_preserve_signed_rate_sensitivities() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let t = 5.0;
    for rate in [-0.03_f64, 0.0, 1e-9, 0.05] {
        let r = Dual2::variable(rate, 0);
        let annuity = flat_annuity(rate, t);
        let coco = evaluate_feds_despiegeleer_at1_coco_dual_trigger(
            &FedsDeSpiegeleerAt1CocoDualTriggerSpec {
                notional: c(100.0),
                coupon_rate: c(0.08),
                maturity: c(t),
                risk_free_rate: r,
                initial_cet1_ratio: c(0.20),
                mechanical_cet1_trigger: c(0.07),
                ponv_cet1_trigger: c(0.05),
                supervisory_ponv_hazard_lambda: c(0.0),
                asset_volatility: c(0.1),
                cet1_asset_elasticity: c(0.025),
                initial_stock_price: c(20.0),
                conversion_price: c(15.0),
                floor_stock_price: c(5.0),
                existing_common_shares: c(100.0),
                write_down_fraction: c(0.5),
                is_equity_conversion: true,
            },
        );
        assert!(coco.total_dual_trigger_prob.val < 1e-100);
        let a = coco.coupon_leg_pv / 8.0;
        assert!((a.val - annuity).abs() < 1e-13);
        // Differentiate r A(r) = 1 - exp(-rt) without dividing by the rate.
        let df = (-rate * t).exp();
        assert!((a.val + rate * a.d1[0] - t * df).abs() < 1e-13);
        assert!((2.0 * a.d1[0] + rate * a.d2[0][0] + t * t * df).abs() < 1e-12);

        let tranche = evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss(
            &SchonbucherClaytonCopulaCdoSpec {
                pool_hazard_rate_lambda: c(0.022),
                recovery_rate_r: c(0.40),
                clayton_dependence_theta: c(0.65),
                attachment_point_ka: c(0.03),
                detachment_point_kb: c(0.07),
                risk_free_rate_r: r,
                maturity_years_t: c(t),
            },
        );
        let loss = tranche.expected_tranche_loss_fraction.val;
        let spread = tranche.fair_tranche_par_spread;
        let expected = df.sqrt() * loss / (annuity * (1.0 - 0.5 * loss));
        assert!((spread.val - expected).abs() < 1e-14);
        if rate == 0.0 {
            assert!((a.d2[0][0] - t.powi(3) / 3.0).abs() < 1e-12);
            assert!(spread.d1[0].abs() < 1e-14);
            assert!((spread.d2[0][0] + spread.val * t * t / 12.0).abs() < 1e-13);
        }
    }
}

#[test]
fn zero_spread_black_limits_keep_finite_second_order_jets() {
    use ql_ad::{Dual2, Real};
    let c = Dual2::<2>::from_value;
    for (hazard, recovery) in [(0.0, 0.4), (0.02, 1.0)] {
        let report = evaluate_schonbucher_cds_swaption_and_fep(&SchonbucherCdsSwaptionFepSpec {
            hazard_rate_lambda: Dual2::variable(hazard, 0),
            recovery_rate: c(recovery),
            risk_free_rate: Dual2::variable(0.03, 1),
            option_expiry_te: c(1.0),
            swap_tenor_tm: c(5.0),
            strike_spread_k: c(0.01),
            spread_lognormal_vol_sigma: c(0.4),
        });
        for payer in [
            report.knockout_payer_swaption_bps,
            report.non_knockout_payer_swaption_bps,
        ] {
            assert_eq!(payer.val, 0.0);
            assert_eq!(payer.d1, [0.0; 2]);
            assert_eq!(payer.d2, [[0.0; 2]; 2]);
        }
        let expected = report.forward_risky_annuity_rpv01 * c(0.01) * c(1e4);
        let receiver = report.receiver_swaption_bps;
        assert!(receiver.all_lanes_finite());
        assert_eq!(receiver.val, expected.val);
        assert_eq!(receiver.d1, expected.d1);
        assert_eq!(receiver.d2, expected.d2);
        assert_eq!(report.risky_put_call_parity_error.val, 0.0);
    }
}

#[test]
fn jlt_rating_migration_credit_large_norm_stochasticity_and_ad_parity() {
    use ql_ad::{Dual, Real, TapeScope};

    fn make_credit_spec<T: Real>(
        scale: T,
        recovery: T,
        horizon: f64,
        payment_times: Vec<f64>,
    ) -> JltRatingMigrationSpec<T> {
        let z = T::zero();
        let row0 = [
            T::from_f64(-0.60),
            T::from_f64(0.40),
            T::from_f64(0.15),
            T::from_f64(0.05),
        ];
        let row1 = [
            T::from_f64(0.05),
            T::from_f64(-1.00),
            T::from_f64(0.75),
            T::from_f64(0.20),
        ];
        let row2 = [z, T::from_f64(0.10), T::from_f64(-2.00), T::from_f64(1.90)];
        let row3 = [z; 4];
        JltRatingMigrationSpec {
            generator_matrix: vec![row0.to_vec(), row1.to_vec(), row2.to_vec(), row3.to_vec()],
            risk_premium_multipliers: vec![scale, T::one(), T::one(), T::one()],
            initial_rating_index: 0,
            horizon_years: horizon,
            payment_times,
            base_coupon_rate: T::from_f64(0.05),
            downgrade_step_up_spreads: vec![z, T::from_f64(0.005), T::from_f64(0.02), z],
            recovery_rate: recovery,
            risk_free_rate: T::from_f64(0.03),
        }
    }

    // 1. Standard and large-norm horizons (||Q * t||_inf = 4.0, 40.0, 100.0):
    // row 2 has ||row||_1 = 4.0, so horizon = 10.0 gives ||Q * t||_inf = 40.0.
    for horizon in [1.0, 10.0, 25.0] {
        let spec = make_credit_spec(1.2, 0.4, horizon, vec![horizon * 0.5, horizon]);
        let val = evaluate_jlt_rating_migration_credit(&spec);
        let row_sum: f64 = val.transition_probabilities.iter().sum();
        assert!(
            (row_sum - 1.0).abs() < 1e-13,
            "horizon={horizon}: row_sum={row_sum}"
        );
        assert!(
            val.transition_probabilities
                .iter()
                .all(|&p| p.is_finite() && (-1e-14..=1.0 + 1e-14).contains(&p)),
            "horizon={horizon}: probs={:?}",
            val.transition_probabilities
        );
        assert!(val.step_up_bond_price.is_finite() && val.step_up_bond_price > 0.0);

        // Must match the 4x4 Padé engine row-for-row on identical generators.
        let crcva =
            try_evaluate_jlt_rating_migration_and_crcva(&JarrowLandoTurnbullRatingMigrationSpec {
                initial_rating_index: 0,
                physical_generator_4x4: [
                    [-0.60, 0.40, 0.15, 0.05],
                    [0.05, -1.00, 0.75, 0.20],
                    [0.0, 0.10, -2.00, 1.90],
                    [0.0; 4],
                ],
                risk_premium_multipliers: [1.2, 1.0, 1.0],
                recovery_rate: 0.4,
                risk_free_rate: 0.03,
                maturity: horizon,
                base_coupon_rate: 0.05,
                hy_downgrade_stepup_spread: 0.02,
                counterparty_epe_notional: 1.0,
            })
            .unwrap();
        for j in 0..4 {
            assert!(
                (val.transition_probabilities[j] - crcva.transition_matrix_at_maturity[0][j]).abs()
                    < 1e-13,
                "horizon={horizon} col={j}: credit={} vs crcva={}",
                val.transition_probabilities[j],
                crcva.transition_matrix_at_maturity[0][j]
            );
        }
    }

    // 2. Dual and TapeVar AD parity vs central FD at both standard and ||Q*t|| = 40.0.
    let eps = 1e-6;
    for horizon in [1.0, 10.0] {
        let payments = vec![horizon * 0.5, horizon];
        let d_spec = make_credit_spec(
            Dual::<2>::variable(1.2, 0),
            Dual::<2>::variable(0.4, 1),
            horizon,
            payments.clone(),
        );
        let d_val = evaluate_jlt_rating_migration_credit(&d_spec);
        let p_s_up = evaluate_jlt_rating_migration_credit(&make_credit_spec(
            1.2 + eps,
            0.4,
            horizon,
            payments.clone(),
        ))
        .step_up_bond_price;
        let p_s_dn = evaluate_jlt_rating_migration_credit(&make_credit_spec(
            1.2 - eps,
            0.4,
            horizon,
            payments.clone(),
        ))
        .step_up_bond_price;
        let p_r_up = evaluate_jlt_rating_migration_credit(&make_credit_spec(
            1.2,
            0.4 + eps,
            horizon,
            payments.clone(),
        ))
        .step_up_bond_price;
        let p_r_dn = evaluate_jlt_rating_migration_credit(&make_credit_spec(
            1.2,
            0.4 - eps,
            horizon,
            payments.clone(),
        ))
        .step_up_bond_price;
        let fd_scale = (p_s_up - p_s_dn) / (2.0 * eps);
        let fd_rec = (p_r_up - p_r_dn) / (2.0 * eps);
        assert!(
            (d_val.step_up_bond_price.d[0] - fd_scale).abs() < 1e-7 * (1.0 + fd_scale.abs()),
            "horizon={horizon} dual d/d(scale): {} vs fd={fd_scale}",
            d_val.step_up_bond_price.d[0]
        );
        assert!(
            (d_val.step_up_bond_price.d[1] - fd_rec).abs() < 1e-7 * (1.0 + fd_rec.abs()),
            "horizon={horizon} dual d/d(rec): {} vs fd={fd_rec}",
            d_val.step_up_bond_price.d[1]
        );

        // Reverse-mode TapeVar parity.
        let guard = TapeScope::guard_with_capacity(65_536);
        let tv_scale = TapeScope::with_active(|t| t.input(1.2));
        let tv_rec = TapeScope::with_active(|t| t.input(0.4));
        let tv_val = evaluate_jlt_rating_migration_credit(&make_credit_spec(
            tv_scale, tv_rec, horizon, payments,
        ));
        let tape = guard.stop().expect("active tape");
        let adj = tape.gradient_from(tv_val.step_up_bond_price);
        let grad = [adj.gradient(tv_scale), adj.gradient(tv_rec)];
        assert!(
            (tv_val.step_up_bond_price.val() - d_val.step_up_bond_price.val).abs() < 1e-13,
            "horizon={horizon} tape primal mismatch"
        );
        assert!(
            (grad[0] - d_val.step_up_bond_price.d[0]).abs() < 1e-12,
            "horizon={horizon} tape d/d(scale)={} vs dual={}",
            grad[0],
            d_val.step_up_bond_price.d[0]
        );
        assert!(
            (grad[1] - d_val.step_up_bond_price.d[1]).abs() < 1e-12,
            "horizon={horizon} tape d/d(rec)={} vs dual={}",
            grad[1],
            d_val.step_up_bond_price.d[1]
        );
    }

    // 3. Degenerate/non-finite inputs must not panic in the shared Padé linear solver.
    let nan_crcva =
        evaluate_jlt_rating_migration_and_crcva(&JarrowLandoTurnbullRatingMigrationSpec {
            initial_rating_index: 0,
            physical_generator_4x4: [[-0.1, f64::NAN, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
            risk_premium_multipliers: [1.0; 3],
            recovery_rate: 0.4,
            risk_free_rate: 0.03,
            maturity: 1.0,
            base_coupon_rate: 0.05,
            hy_downgrade_stepup_spread: 0.01,
            counterparty_epe_notional: 1.0,
        });
    assert!(nan_crcva.transition_matrix_at_maturity[0][0].is_nan());
    let mut nan_credit = make_credit_spec(1.0, 0.4, 1.0, vec![1.0]);
    nan_credit.generator_matrix[0][1] = f64::INFINITY;
    let nan_val = evaluate_jlt_rating_migration_credit(&nan_credit);
    assert!(nan_val.transition_probabilities[0].is_nan());
}
