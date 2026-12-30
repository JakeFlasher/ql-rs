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
    fn cds_calibration_validates_discount_nodes_and_as_of() {
        let (d, discount, quotes) = strip();
        let mut bad = discount.clone();
        bad.discounts.pop();
        for market in [
            bad,
            DiscountCurve {
                reference_date: d.add_days(-1),
                ..discount.clone()
            },
        ] {
            assert!(matches!(
                CalibratedCreditCurve::bootstrap(d, market, 0.4, &quotes),
                Err(CreditError::InvalidInput)
            ));
        }
        let mut fit = CalibratedCreditCurve::bootstrap(d, discount, 0.4, &quotes).unwrap();
        fit.curve.pillar_times.clear();
        let (value, risk) = fit.value_and_par_cs01(|curve| curve.survival_probability(1.));
        assert!(value.is_nan() && risk.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn quarterly_cds_calibration_resolves_flat_hazards_across_scales() {
        let (d, _, _) = strip();
        let discount = DiscountCurve::new(d, vec![1.], vec![1.]);
        for par_spread in [1e-18, 0.01, 4.2] {
            let quote = CdsQuote {
                maturity_years: 1.,
                par_spread,
            };
            let fit = CalibratedCreditCurve::bootstrap(d, discount.clone(), 0.4, &[quote]).unwrap();
            let v = IsdaCdsEngine::try_price(&benchmark(quote), &discount, &fit.curve).unwrap();
            // With zero rates and accrued premium at default, par = LGD × hazard.
            assert!((v.fair_spread / par_spread - 1.).abs() < 1e-12);
            assert!((0.6 * fit.curve.hazard_rates[0] / par_spread - 1.).abs() < 1e-12);
            assert!((0.6 * fit.sensitivity[(0, 0)] - 1.).abs() < 1e-12);
        }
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
    fn two_state_transition_resolves_both_modes_and_rolls_back() {
        use ql_ad::{TapeScope, TapeVar};
        for (a, b, t) in [
            (50.0_f64, 0.0, 1.0),
            (1e20, 0.01, 1.0),
            (1e200, 0.5e200, 1e-200),
            (0.5e-200, 1e-200, 1e200),
        ] {
            let p = try_markov_transition_2x2([[-a, 0.0], [0.0, -b]], t).unwrap();
            for (row, rate) in [a, b].into_iter().enumerate() {
                let expected = (-rate * t).exp();
                assert!((p[row][row] - expected).abs() <= 5e-15 * expected);
                assert_eq!(p[row][1 - row], 0.0);
            }
        }
        let c = Dual2::<1>::from_value;
        let p = try_markov_transition_2x2(
            [[-Dual2::variable(50.0, 0), c(0.0)], [c(0.0), c(0.0)]],
            c(1.0),
        )
        .unwrap();
        let tail = (-50.0_f64).exp();
        close(p[0][0].d1[0] / tail, -1.0, 1e-14);
        close(p[0][0].d2[0][0] / tail, 1.0, 1e-14);

        let guard = TapeScope::guard();
        let a = TapeScope::with_active(|t| t.input(-1e308));
        let z = TapeVar::zero();
        let before = TapeScope::with_active(|t| t.len());
        assert!(try_markov_transition_2x2([[a, z], [z, z]], TapeVar::from_f64(1e308)).is_err());
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
        let _ = guard.stop();
    }

    #[test]
    fn step_up_bond_conserves_default_mass_and_full_recovery() {
        for hazard in [1e-20_f64, 0.3, 10.0] {
            let report =
                evaluate_bielecki_rating_step_up_coupon_bond(&BieleckiRatingStepUpCouponBondSpec {
                    base_coupon_rate_c0: 0.0,
                    downgrade_step_up_spread_dc: 0.0,
                    ig_to_hy_downgrade_intensity_lambda_down: 0.3,
                    hy_to_ig_upgrade_intensity_lambda_up: 0.1,
                    ig_default_hazard_rate_lambda_d_ig: hazard,
                    hy_default_hazard_rate_lambda_d_hy: hazard,
                    recovery_rate_r: 1.0,
                    ois_discount_rate_r: 0.0,
                    maturity_years_t: 5.0,
                });
            let pd = -(-5.0 * hazard).exp_m1();
            close(report.cumulative_default_probability / pd, 1.0, 1e-14);
            close(report.uncovenanted_straight_bond_value, 100.0, 1e-14);
        }
    }

    #[test]
    fn lando_diagonal_adjustment_preserves_absorbing_states_and_the_series_order() {
        let mut spec = LandoIsraelGeneratorLogarithmSpec {
            transition_matrix_3x3: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            series_order_k: 64,
            fractional_horizon_years: 1.0,
            recovery_rate: 0.4,
            risk_free_rate: 0.03,
        };
        let identity = compute_lando_israel_generator_logarithm_and_migration(&spec);
        assert_eq!(
            identity.fractional_transition_matrix,
            spec.transition_matrix_3x3
        );
        assert_eq!(identity.off_diagonal_negativity_repaired, 0.0);
        assert_eq!(identity.migration_adjusted_ig_spread_bps, 0.0);
        spec.transition_matrix_3x3[0] = [0.5, 0.0, 0.5];
        for order in [1, 2, 64] {
            spec.series_order_k = order;
            let rate = (1..=order)
                .map(|i| 0.5_f64.powi(i as i32) / i as f64)
                .sum::<f64>();
            for t in [0.0, 1e-12, 0.25, 1.0, 30.0] {
                spec.fractional_horizon_years = t;
                let values = compute_lando_israel_generator_logarithm_and_migration(&spec);
                close(values.raw_generator_matrix[0][2], rate, 1e-15);
                assert_eq!(values.fractional_transition_matrix[2], [0.0, 0.0, 1.0]);
                let pd = -(-rate * t).exp_m1();
                close(values.ig_to_default_fractional_pd, pd, 3e-15);
                let spread = if t == 0.0 {
                    0.6 * rate
                } else {
                    -(-0.6 * pd).ln_1p() / t
                };
                close(values.migration_adjusted_ig_spread_bps, spread * 1e4, 1e-14);
            }
        }

        spec.fractional_horizon_years = 4096.0;
        spec.recovery_rate = 0.0;
        let deep = try_compute_lando_israel_generator_logarithm_and_migration(&spec).unwrap();
        assert_eq!(deep.fractional_transition_matrix[0], [0.0, 0.0, 1.0]);
        close(
            deep.migration_adjusted_ig_spread_bps,
            1e4 * 2.0_f64.ln(),
            1e-14,
        );
        spec.transition_matrix_3x3[2] = [0.1, 0.0, 0.9];
        assert!(try_compute_lando_israel_generator_logarithm_and_migration(&spec).is_err());
    }

    #[test]
    fn lando_diagonal_adjustment_removes_only_negative_intensities() {
        let c = Dual2::<1>::from_value;
        let p = Dual2::variable(0.2, 0);
        let spec = LandoIsraelGeneratorLogarithmSpec {
            transition_matrix_3x3: [
                [c(1.0) - p, p, c(0.0)],
                [c(0.0), c(1.0) - p, p],
                [c(0.0), c(0.0), c(1.0)],
            ],
            series_order_k: 2,
            fractional_horizon_years: c(1.0),
            recovery_rate: c(0.4),
            risk_free_rate: c(0.0),
        };
        let out = try_compute_lando_israel_generator_logarithm_and_migration(&spec).unwrap();
        // X - X²/2 gives an IG default rate of -p²/2 and a downgrade rate p+p².
        let repaired = out.off_diagonal_negativity_repaired;
        close(repaired.val, 0.02, 1e-15);
        close(repaired.d1[0], 0.2, 1e-15);
        close(repaired.d2[0][0], 1.0, 1e-15);
        let q = out.regularized_generator_matrix;
        assert_eq!(q[0][2].into_parts(), c(0.0).into_parts());
        close(q[0][0].val, -0.24, 1e-15);
        close(q[0][1].d1[0], 1.4, 1e-15);
        close(q[0][1].d2[0][0], 2.0, 1e-15);
        assert!(out.ig_to_default_fractional_pd.val > 0.0);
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
    fn jlt_risky_zero_spreads_keep_the_zero_horizon_limit_and_deep_survival() {
        let c = Dual2::<1>::from_value;
        let rate = 0.1_f64;
        let result =
            try_evaluate_jlt_rating_migration_and_crcva(&jlt(c(rate), Dual2::variable(0.0, 0)))
                .unwrap();
        let spread = result.credit_spreads_bps_by_rating[0];
        close(spread.val, 1e4 * 0.6 * rate, 1e-14);
        close(spread.d1[0], -1e4 * 0.6 * 0.4 * rate * rate / 2.0, 1e-14);
        let mut spec = jlt(50.0, 1.0);
        spec.recovery_rate = 0.0;
        let deep = try_evaluate_jlt_rating_migration_and_crcva(&spec).unwrap();
        close(deep.credit_spreads_bps_by_rating[0], 500_000.0, 1e-14);
        close(
            deep.vanilla_risky_bond_price / (-50.0_f64).exp(),
            1.0,
            2e-13,
        );
    }
    #[test]
    fn migration_scaling_covers_intense_absorbing_generators_and_joins() {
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
    let p1 = -(-1e-15_f64).exp_m1();
    let p2 = -(-2e-15_f64).exp_m1();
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
    let legacy = bootstrap_base_correlation_curve(&quotes, h, rec, c(0.02), &[0.5, 1.0, 2.0]);
    assert_eq!(legacy, curve);
    for (x, y) in legacy
        .base_correlations
        .iter()
        .zip(&curve.base_correlations)
    {
        assert_eq!(x.into_parts(), y.into_parts());
    }
    for (x, y) in [
        (legacy.hazard_rate, curve.hazard_rate),
        (legacy.recovery_rate, curve.recovery_rate),
        (legacy.risk_free_rate, curve.risk_free_rate),
    ] {
        assert_eq!(x.into_parts(), y.into_parts());
    }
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
fn base_correlation_reprices_market_quotes_and_matches_implicit_risk() {
    use ql_ad::{Dual, Real};
    // Mortensen (2005), Table 2, DJ CDX. Use the first two quotes in
    // this example with annual dates and a flat 2% annual hazard.
    let quotes = [
        BaseCorrelationTrancheQuote {
            attachment: 0.0,
            detachment: 0.03,
            running_spread: 0.05,
            upfront: 0.4,
        },
        BaseCorrelationTrancheQuote {
            attachment: 0.03,
            detachment: 0.07,
            running_spread: 0.03125,
            upfront: 0.0,
        },
    ];
    let times = [1.0, 2.0, 3.0, 4.0, 5.0];
    let curve = bootstrap_base_correlation_curve(&quotes, 0.02, 0.4, 0.03, &times);
    let checked = try_bootstrap_base_correlation_curve(&quotes, 0.02, 0.4, 0.03, &times).unwrap();
    assert_eq!(curve, checked);
    let c = Dual::<4>::from_value;
    let dual_quotes = core::array::from_fn::<_, 2, _>(|i| BaseCorrelationTrancheQuote {
        attachment: quotes[i].attachment,
        detachment: quotes[i].detachment,
        running_spread: Dual::variable(quotes[i].running_spread, i),
        upfront: c(quotes[i].upfront),
    });
    let h = Dual::variable(0.02, 2);
    let r = Dual::variable(0.03, 3);
    let dual_curve = bootstrap_base_correlation_curve(&dual_quotes, h, c(0.4), r, &times);
    let checked = try_bootstrap_base_correlation_curve(&dual_quotes, h, c(0.4), r, &times).unwrap();
    // Independent integration over the Gaussian market factor with
    // a split at the strike, followed by two sequential scalar solves.
    for (i, expected) in [0.4857342902249242, 0.6801455497694961]
        .into_iter()
        .enumerate()
    {
        let rho = dual_curve.base_correlations[i];
        assert_eq!(rho.into_parts(), checked.base_correlations[i].into_parts());
        assert_eq!(curve.base_correlations[i], rho.val);
        assert!((rho.val - expected).abs() < 1e-12);
        let q = dual_quotes[i];
        let (pv, _, _) = price_mezzanine_tranche_base_correlation(
            &dual_curve,
            q.attachment,
            q.detachment,
            q.running_spread,
            c(1.),
        );
        assert!((pv.val - q.upfront.val).abs() < 1e-12);
        assert!(pv.d.iter().all(|x| x.abs() < 1e-10));
    }
    let (npv, fair, annuity) = price_mezzanine_tranche_base_correlation(
        &curve,
        0.02,
        0.05,
        quotes[1].running_spread,
        100.0,
    );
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
    assert!((fair - 0.06959046855905934).abs() < 1e-12);
    // Bump each quote, hazard and rate in the independent integrations.
    for (actual, expected) in
        dual_fair
            .d
            .into_iter()
            .zip([0.2550371853, 0.7028037946, 0.7551987164, 0.0816697706])
    {
        assert!((actual - expected).abs() < 3e-9);
    }
}

#[test]
fn base_correlation_resolves_interior_roots_near_both_endpoints() {
    use ql_ad::Dual2;
    use std::f64::consts::{LN_2, PI};
    // For PD=1/2 and D=LGD/2, upfront = 1−asin(√ρ)/π.
    let c = Dual2::<1>::from_value;
    for rho in [1e-14_f64, 1. - 1e-14, 1.0_f64.next_down()] {
        let u = if rho < 0.5 {
            1. - rho.sqrt().asin() / PI
        } else {
            0.5 + (1. - rho).sqrt().asin() / PI
        };
        let q = BaseCorrelationTrancheQuote {
            attachment: 0.,
            detachment: 0.3,
            running_spread: c(0.),
            upfront: Dual2::variable(u, 0),
        };
        let curve =
            try_bootstrap_base_correlation_curve(&[q], c(LN_2), c(0.4), c(0.), &[1.]).unwrap();
        let x = curve.base_correlations[0];
        let expected = -2. * PI * (rho * (1. - rho)).sqrt();
        assert!((x.val - rho).abs() <= 5e-8 * rho.min(1. - rho));
        assert!((x.d1[0] / expected - 1.).abs() < 5e-8);
        assert!((x.d2[0][0] - 2. * PI * PI * (1. - 2. * rho)).abs() < 1e-8);
    }
}

#[test]
fn no_fitted_curve_survives_a_failed_calibration_or_empty_strip() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let scope = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tx| tx.input(0.05));
    let saved = x * x;
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let before = state();
    let c = TapeVar::from_f64;
    let times = [1., 2., 3., 4., 5.];
    let equity = BaseCorrelationTrancheQuote {
        attachment: 0.,
        detachment: 0.03,
        running_spread: x,
        upfront: c(0.4),
    };
    let mezz = BaseCorrelationTrancheQuote {
        attachment: 0.03,
        detachment: 0.07,
        running_spread: c(0.03125),
        upfront: c(10.),
    };
    let solve = |quotes: &[_]| {
        try_bootstrap_base_correlation_curve(quotes, c(0.02), c(0.4), c(0.03), &times)
    };
    assert!(solve(&[]).is_err());
    // The second quote fails after the first pillar recorded live risk.
    assert!(solve(&[equity, mezz]).is_err());
    assert_eq!(before, state());
    assert!(
        std::panic::catch_unwind(|| {
            bootstrap_base_correlation_curve(&[equity, mezz], c(0.02), c(0.4), c(0.03), &times)
        })
        .is_err()
    );
    assert_eq!(before, state());
    // A negative upfront can offset a running coupon, but the
    // incremental protection PV must still be nonnegative.
    assert!(
        solve(&[
            equity,
            BaseCorrelationTrancheQuote {
                upfront: c(-0.3),
                ..mezz
            }
        ])
        .is_err()
    );
    assert_eq!(before, state());
    let mut fitted = solve(&[
        equity,
        BaseCorrelationTrancheQuote {
            upfront: c(-0.1),
            ..mezz
        },
    ])
    .unwrap();
    let value = |curve: &BaseCorrelationCurve<TapeVar>| {
        price_mezzanine_tranche_base_correlation(curve, 0.03, 0.07, mezz.running_spread, c(1.))
            .0
            .val()
    };
    assert!((value(&fitted) + 0.1).abs() < 1e-12);
    fitted.base_correlations.clear();
    assert!(fitted.interpolate(0.05).val().is_nan());
    assert!(value(&fitted).is_nan());
    let (_, gradient, hessian) = scope.stop().unwrap().value_grad_and_hessian(&saved, &[x]);
    assert_eq!(gradient, [0.1]);
    assert_eq!(hessian[0], [2.]);
}

#[test]
fn flat_base_correlation_uses_shared_risk_only() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let tape = TapeScope::guard_with_hessian();
    let [x, y] = TapeScope::with_active(|tx| [tx.input(0.5), tx.input(0.5)]);
    let c = TapeVar::from_f64;
    let mut curve = BaseCorrelationCurve {
        detachments: vec![0.3, 0.3_f64.next_up()],
        base_correlations: vec![x, x],
        hazard_rate: c(std::f64::consts::LN_2),
        recovery_rate: c(0.4),
        risk_free_rate: c(0.),
        payment_times: vec![1.],
    };
    // A uniform loss on [0,0.6] gives half the one-ulp layer's face.
    let (pv, fair, annuity) =
        price_mezzanine_tranche_base_correlation(&curve, 0.3, 0.3_f64.next_up(), c(0.), c(1.));
    assert!((pv.val() - 0.5).abs() < 1e-14);
    assert!((fair.val() - 2. / 3.).abs() < 1e-14);
    assert!((annuity.val() - 0.75).abs() < 1e-14);
    // Distinct live quotes at equal correlations have two independent
    // gradients, one per base cap.
    curve.detachments = vec![0.15, 0.3];
    curve.base_correlations[1] = y;
    let (pv, _, _) = price_mezzanine_tranche_base_correlation(&curve, 0.15, 0.3, c(0.), c(1.));
    let (_, gradient, _) = tape.stop().unwrap().value_grad_and_hessian(&pv, &[x, y]);
    assert!(gradient[0] > 0.);
    assert!((gradient[1] + 2. / std::f64::consts::PI).abs() < 2e-13);
}

fn flat_annuity(rate: f64, t: f64) -> f64 {
    if rate == 0.0 {
        t
    } else {
        -(-rate * t).exp_m1() / rate
    }
}

#[test]
fn credit_triangle_and_identical_names_reconcile_to_the_same_upfront() {
    let coupon = 0.01;
    let rate = 0.02;
    let n = 1e6;
    for (s, recovery, t, alpha) in [
        (0., 0.4, 5., 0.35),
        (1e-7, 0.4, 0.06, 0.5),
        (0.01, 0.99, 0.1, 0.),
        (0.005, 0.99, 1., 0.5),
        (0.02, 0.4, 1e-11, 0.),
        (0.02, 0.4, 0., 0.),
    ] {
        let value = |spread, r| {
            evaluate_okane_isda_standard_cds_upfront_triangle(&OKaneIsdaStandardCdsUpfrontSpec {
                notional_amount: n,
                market_par_spread_s: spread,
                standard_running_coupon_c: coupon,
                recovery_rate_r: recovery,
                ois_zero_rate_r: r,
                maturity_years_t: t,
                accrued_fraction_alpha: alpha,
            })
        };
        let q = value(s, rate);
        let lgd = 1. - recovery;
        let clean = flat_annuity(rate + s / lgd, t);
        let dirty = clean + 0.25 * alpha;
        let upfront = (s - coupon) * clean;
        assert!((q.credit_triangle_hazard_lambda - s / lgd).abs() < 1e-14);
        assert!((q.clean_risky_pv01 - clean).abs() <= 1e-14 * clean);
        assert!((q.dirty_risky_pv01 - dirty).abs() <= 1e-14 * dirty);
        assert!((q.clean_upfront_fraction - upfront).abs() < 1e-15);
        assert!((q.cash_settlement_upfront_amount - n * (s * clean - coupon * dirty)).abs() < 1e-9);
        assert!((q.jump_to_default_jtd_exposure - n * (lgd - upfront)).abs() < 1e-9);
        for (risk, bumped) in [
            (q.credit_cs01_per_bp, value(s + 1e-4, rate)),
            (q.interest_rate_ir01_per_bp, value(s, rate + 1e-4)),
        ] {
            assert!(
                (q.cash_settlement_upfront_amount + risk - bumped.cash_settlement_upfront_amount)
                    .abs()
                    < 1e-9
            );
        }
        let index =
            evaluate_okane_cds_index_intrinsic_skew_basis(&OKaneCdsIndexIntrinsicSkewSpec {
                constituent_spreads_s: [s; 3],
                market_quoted_index_spread: s,
                standard_index_coupon_c: coupon,
                recovery_rate_r: recovery,
                ois_discount_rate_r: rate,
                maturity_years_t: t,
            });
        assert!((index.equal_weight_average_spread - s).abs() < 1e-16);
        assert!((index.rpv01_weighted_intrinsic_spread - s).abs() < 1e-16);
        assert!(index.index_vs_constituents_basis_pv_bps.abs() < 1e-12);
        assert!((index.intrinsic_portfolio_upfront_pct - upfront * 100.).abs() < 1e-13);
        assert!((index.flat_curve_index_upfront_pct - upfront * 100.).abs() < 1e-13);
    }
}

#[test]
fn intrinsic_cds_spread_has_the_short_maturity_limit_and_its_risk() {
    let c = ql_ad::Dual2::<1>::from_value;
    let index = evaluate_okane_cds_index_intrinsic_skew_basis(&OKaneCdsIndexIntrinsicSkewSpec {
        constituent_spreads_s: [c(0.), c(0.01), c(0.02)],
        market_quoted_index_spread: c(0.01),
        standard_index_coupon_c: c(0.01),
        recovery_rate_r: c(0.5),
        ois_discount_rate_r: c(0.),
        maturity_years_t: ql_ad::Dual2::variable(0., 0),
    });
    // Expand the annuity weights 1 - lambda*t/2 + lambda^2*t^2/6.
    let var = 2. * 0.01_f64.powi(2) / 3.;
    let spread = index.rpv01_weighted_intrinsic_spread;
    assert!((spread.val - 0.01).abs() < 1e-16);
    assert!((spread.d1[0] + var).abs() < 1e-17);
    assert!((spread.d2[0][0] - 0.02 * var / 3.).abs() < 1e-18);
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
    // 75-digit Gamma stop losses at all 20 dates. Differentiate the
    // discounted loss increments and average-balance coupons in r.
    for [rate, expected, slope, curvature] in [
        [
            -0.03_f64,
            0.1376661734340576,
            -0.07362089221058468,
            -0.05862998548073067,
        ],
        [
            0.,
            0.13543214163898554,
            -0.07528170896744294,
            -0.05206079569912759,
        ],
        [
            1e-9,
            0.13543214156370384,
            -0.07528170901950374,
            -0.05206079547731702,
        ],
        [
            0.05,
            0.131607636913075,
            -0.077604767704951,
            -0.04082069223818549,
        ],
    ] {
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
        let spread = tranche.fair_tranche_par_spread;
        assert!((spread.val - expected).abs() < 1e-14);
        assert!((spread.d1[0] - slope).abs() < 1e-14);
        assert!((spread.d2[0][0] - curvature).abs() < 1e-13);
        if rate == 0.0 {
            assert!((a.d2[0][0] - t.powi(3) / 3.0).abs() < 1e-12);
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
        // Payer minus receiver equals the forward CDS. At zero hazard
        // the spread vanishes but its right derivative is still LGD.
        let spread = Dual2::variable(hazard, 0) * (1. - recovery);
        let expected = report.forward_risky_annuity_rpv01 * (c(0.01) - spread) * c(1e4);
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

        // The fixed-size and dynamic reports share the same transition law.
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

    // Both compatibility wrappers return NaNs for nonfinite generators.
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

#[test]
fn clayton_survival_frailty_preserves_the_hazard_marginal_and_theta_risk() {
    use ql_ad::{Dual2, Real};
    fn loss<T: Real>(h: T, theta: T, a: f64, d: f64) -> T {
        evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss(
            &SchonbucherClaytonCopulaCdoSpec {
                pool_hazard_rate_lambda: h,
                recovery_rate_r: T::from_f64(0.4),
                clayton_dependence_theta: theta,
                attachment_point_ka: T::from_f64(a),
                detachment_point_kb: T::from_f64(d),
                risk_free_rate_r: T::zero(),
                maturity_years_t: T::one(),
            },
        )
        .expected_tranche_loss_fraction
    }
    let h = 0.11_f64;
    let mean = 0.6 * -(-h).exp_m1();
    let close = |x: f64, y: f64| assert!((x - y).abs() < 2e-13, "{x:e} vs {y:e}");
    for theta in [0., 0.01, 0.65, 1., 2., 50., 10000.] {
        let cuts = [0., 0.03, 0.07, 0.35, 0.6];
        let parts: f64 = cuts
            .windows(2)
            .map(|w| loss(h, theta, w[0], w[1]) * (w[1] - w[0]))
            .sum();
        close(parts, mean);
    }
    // With theta=1 the frailty is exponential, giving the normalized
    // survival integral explicitly for each excess above K.
    let stop = |k: f64| (0.6 - k) * (-(-h).exp_m1()) * ((-k / 0.6).ln_1p() / h.exp_m1()).exp();
    close(loss(h, 1., 0.03, 0.07), (stop(0.03) - stop(0.07)) / 0.04);
    // Independent 75-digit incomplete-gamma stop losses and derivatives.
    close(loss(h, 0.65, 0.1, 0.1_f64.next_up()), 0.18607614678112327);
    close(loss(1e-20, 0.65, 1e-21, 4e-21), 0.7474625057382178);
    close(loss(h, 10000., 0.35, 0.55), 0.10408328609434497);
    let z = loss(
        Dual2::from_value(h),
        Dual2::<1>::variable(0.65, 0),
        0.03,
        0.07,
    );
    close(z.val, 0.5245253482124757);
    close(z.d1[0], -0.157185245259796);
    close(z.d2[0][0], 0.23022213258128217);
}

#[test]
fn livesey_reuses_one_base_leg_at_a_shared_pillar() {
    let value = |a, d, ra, rd| {
        evaluate_okane_livesey_base_correlation_tranche(&OKaneLiveseyBaseCorrelationSpec {
            portfolio_expected_loss: 0.042,
            attachment_point_ka: a,
            detachment_point_kd: d,
            base_correlation_attachment: ra,
            base_correlation_detachment: rd,
        })
    };
    let x = value(0.03, 0.07, 0.21, 0.34);
    let y = value(0.07, 0.15, 0.34, 0.40);
    assert_eq!(
        x.equity_base_expected_loss_kd,
        y.equity_base_expected_loss_ka
    );
    let a = vasicek_lhp_closed_form_base_tranche_loss(0.042, 0., 0.03, 0.21);
    let d = vasicek_lhp_closed_form_base_tranche_loss(0.042, 0., 0.07, 0.34);
    assert!((x.mezzanine_tranche_loss_fraction - (d - a) / 0.04).abs() < 1e-15);
    assert!(x.mezzanine_tranche_spread_bps.is_nan());
    let end = value(0.15, 1., 0.4, 0.55);
    assert_eq!(end.equity_base_expected_loss_kd, 0.042);
}

#[test]
fn pedersen_okane_fixed_coupon_uses_the_actual_expiry_and_forward_annuity() {
    use ql_ad::{Dual2, Real};
    fn price<T: Real>(
        s: T,
        k: T,
        c: T,
        v: T,
        t: T,
        h: T,
        r: T,
    ) -> PedersenOkaneIndexOptionFepSmileReport<T> {
        evaluate_pedersen_okane_index_option_fep_smile(&PedersenOkaneIndexOptionFepSmileSpec {
            spot_index_spread_s0: s,
            strike_spread_k: k,
            standard_running_coupon_c: c,
            spread_volatility_sigma: v,
            option_expiry_years_te: t,
            index_maturity_years_tm: t + h,
            recovery_rate_r: T::from_f64(0.4),
            ois_discount_rate_r: r,
        })
    }
    let at_expiry = price(0.01, 0.01, 0.01, 0.4, 0., 5., 0.);
    assert_eq!(at_expiry.front_end_protection_pv, 0.);
    assert_eq!(at_expiry.payer_index_swaption_pv_bps, 0.);
    assert_eq!(at_expiry.receiver_index_swaption_pv_bps, 0.);
    let fixed = price(0.01, 0.01, 0.01, 0., 0.5, 4.5, 0.);
    assert_eq!(fixed.receiver_index_swaption_pv_bps, 0.);
    let close = |x: f64, y: f64, tol: f64| assert!((x - y).abs() <= tol, "{x:e} vs {y:e}");
    close(
        fixed.payer_index_swaption_pv_bps,
        fixed.front_end_protection_pv * 1e4,
        1e-14,
    );
    let short = price(0.012, 0.01, 0.01, 0.4, 1., 0.1, -0.02);
    close(short.forward_risky_pv01, 0.1, 2e-16);
    close(short.front_end_protection_pv, 0.012, 2e-17);
    close(short.payer_index_swaption_pv_bps, 122.00000000011785, 3e-13);
    let exhausted = price(500., 0.01, 0.01, 0.45, 2., 5., 0.);
    assert_eq!(exhausted.forward_risky_pv01, 0.);
    close(exhausted.payer_index_swaption_pv_bps, 6000., 2e-12);
    let tiny = price(0.01, 0.01, 0.01, 1e-15, 1e-15, 5., 0.);
    close(tiny.payer_index_swaption_pv_bps, 1e-13, 1e-27);
    let c = Dual2::<1>::from_value;
    let x = price(
        Dual2::variable(0.0085, 0),
        c(0.009),
        c(0.01),
        c(0.45),
        c(0.5),
        c(4.5),
        c(0.035),
    );
    close(
        x.exercise_adjusted_strike_spread.val,
        0.009001803702598217,
        1e-17,
    );
    close(x.payer_receiver_parity_residual.val, 0., 1e-13);
    let s = x.payer_index_swaption_pv_bps;
    close(s.val, 58.16680595942684, 2e-13);
    close(s.d1[0], 28153.035471200208, 1e-9);
    close(s.d2[0][0], 6013607.6691477, 1e-7);
    // Default losses before and after exercise partition the spot leg.
    let u = 0.035 + 0.0085 / 0.6_f64;
    let spot = 0.0085 * (-(-5. * u).exp_m1()) / u;
    close(
        x.front_end_protection_pv.val + 0.0085 * x.forward_risky_pv01.val,
        spot,
        3e-17,
    );
    for scale in [0.025_f64, 4.] {
        let y = price(
            0.0085 / scale,
            0.009 / scale,
            0.01 / scale,
            0.45 / scale.sqrt(),
            0.5 * scale,
            4.5 * scale,
            0.035 / scale,
        );
        close(
            y.forward_risky_pv01 / scale,
            x.forward_risky_pv01.val,
            2e-15,
        );
        close(y.payer_index_swaption_pv_bps, s.val, 2e-13);
    }
}

#[test]
fn modification_cashflows_option_and_exit_fair_value_are_separate() {
    use ql_ad::Dual2;
    let spec = |unit: f64, delta: f64| RsmAsc470DebtModificationSpec {
        carrying_amount: 100. * unit,
        original_par: 100. * unit,
        original_coupon_rate: 0.,
        original_effective_rate: 0.,
        modified_par: 100. * unit,
        modified_coupon_rate: 0.02,
        remaining_years: 1.,
        lender_fee_paid: 2. * unit,
        conversion_option_fv_change: delta * unit,
        market_exit_yield: 0.2,
    };
    for unit in [1., 1e-30, 1e200] {
        for delta in [-10., 0., 10.] {
            let got =
                try_evaluate_rsm_asc470_debt_modification_and_restructuring(&spec(unit, delta))
                    .unwrap();
            assert!((got.pv_modified_cashflows_at_orig_eir / unit - 104.).abs() < 1e-13);
            assert!((got.asc470_50_pv_difference_pct - 0.04).abs() < 2e-15);
            assert!((got.extinguishment_gain_or_loss / unit - 13.).abs() < 1e-13);
            assert!(
                (got.prospective_modified_eir - (102. / (98. - delta.max(0.)) - 1.)).abs() < 2e-14
            );
            if delta != 0. {
                assert!((got.smooth_extinguishment_weight - 0.5).abs() < 2e-15);
            }
        }
    }
    let c = Dual2::<2>::from_value;
    let active = RsmAsc470DebtModificationSpec {
        carrying_amount: c(100.),
        original_par: c(100.),
        original_coupon_rate: c(0.),
        original_effective_rate: c(0.),
        modified_par: c(100.),
        modified_coupon_rate: c(0.02),
        remaining_years: c(1.),
        lender_fee_paid: Dual2::variable(2., 0),
        conversion_option_fv_change: Dual2::variable(10., 1),
        market_exit_yield: c(0.2),
    };
    let got = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&active).unwrap();
    assert_eq!(got.asc470_50_pv_difference_pct.d1, [0.01, 0.]);
    let eir = got.prospective_modified_eir;
    assert!((eir.d1[1] - 102. / 88_f64.powi(2)).abs() < 2e-16);
    assert!((eir.d2[0][1] - 204. / 88_f64.powi(3)).abs() < 2e-17);
    assert!(
        try_evaluate_rsm_asc470_debt_modification_and_restructuring(
            &RsmAsc470DebtModificationSpec {
                market_exit_yield: -1.,
                ..spec(1., 0.)
            }
        )
        .is_err()
    );
}

#[test]
fn modified_zero_coupon_yield_is_the_inverse_carrying_price_less_one() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let price = J::variable(Dual2::variable(0.9, 0));
    let spec = RsmAsc470DebtModificationSpec {
        carrying_amount: price,
        original_par: c(1.),
        original_coupon_rate: c(0.04),
        original_effective_rate: c(0.04),
        modified_par: c(1.),
        modified_coupon_rate: c(0.),
        remaining_years: c(1.),
        lender_fee_paid: c(0.),
        conversion_option_fv_change: c(0.),
        market_exit_yield: c(0.06),
    };
    let y = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&spec)
        .unwrap()
        .prospective_modified_eir;
    let error = y - (c(1.) / price - 1.);
    assert!(error.v.val.abs() < 1e-15);
    assert!(error.dv.val.abs() < 1e-14);
    assert!(error.dv.d1[0].abs() < 1e-14);
    assert!(error.dv.d2[0][0].abs() < 1e-13, "{error:?}");
}

#[test]
fn failed_modified_yield_keeps_the_callers_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_capacity(64);
    let cash = TapeScope::with_active(|t| t.input(100.));
    let c = TapeVar::from_f64;
    let spec = RsmAsc470DebtModificationSpec {
        carrying_amount: cash,
        original_par: cash,
        original_coupon_rate: c(0.05),
        original_effective_rate: c(0.03),
        modified_par: cash,
        modified_coupon_rate: c(0.02),
        remaining_years: c(2.),
        lender_fee_paid: cash,
        conversion_option_fv_change: c(0.),
        market_exit_yield: c(0.02),
    };
    let mark = TapeScope::with_active(|t| t.len());
    assert!(try_evaluate_rsm_asc470_debt_modification_and_restructuring(&spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    assert_eq!(TapeScope::gradient_from(cash * 2.).gradient(cash), 2.);
}

#[test]
fn senior_conversion_requires_equity_valuation_and_cancels_the_old_shares() {
    let s = resolution_waterfall(1.);
    let report = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(&s);
    assert_eq!(report.senior_tlac_bailed_in, 20.);
    assert_eq!(report.post_bail_in_creditor_ownership_share, 1.);
    assert!(report.senior_tlac_resolution_recovery_rate.is_nan());
    assert!(report.ncwo_compensation_shortfall.is_nan());

    // Neither a share count nor a conversion price is a post-resolution mark.
    let recap = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
        &FsbFinmaGsibResolutionBailInWaterfallSpec {
            existing_share_count: 1e18,
            bail_in_conversion_discount: 0.9,
            ..s
        },
    );
    assert_eq!(recap.post_bail_in_creditor_ownership_share, 1.);
    assert!(recap.ncwo_compensation_shortfall.is_nan());
}

fn resolution_waterfall<T: ql_ad::Real>(unit: T) -> FsbFinmaGsibResolutionBailInWaterfallSpec<T> {
    FsbFinmaGsibResolutionBailInWaterfallSpec {
        total_rwa: unit * 1000.,
        pre_resolution_cet1: unit * 120.,
        at1_principal: unit * 20.,
        tier2_principal: unit * 10.,
        senior_tlac_principal: unit * 20.,
        valuation_loss_shock: T::from_f64(0.08),
        target_post_resolution_cet1_ratio: T::from_f64(0.1),
        liquidation_insolvency_haircut: T::from_f64(0.4),
        existing_share_count: unit * 100.,
        bail_in_conversion_discount: T::from_f64(0.2),
    }
}

#[test]
fn resolution_recapitalization_does_not_disappear_inside_the_total_loss() {
    let s = FsbFinmaGsibResolutionBailInWaterfallSpec {
        total_rwa: 1e20,
        pre_resolution_cet1: 1e20,
        valuation_loss_shock: 1.,
        target_post_resolution_cet1_ratio: 1e-20,
        ..resolution_waterfall(1.)
    };
    let report = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(&s);
    assert_eq!(report.at1_written_down_or_converted, 1.);
    assert_eq!(report.post_bail_in_creditor_ownership_share, 0.);
    assert_eq!(report.senior_tlac_bailed_in, 0.);
    assert_eq!(report.senior_tlac_resolution_recovery_rate, 1.);
    assert_eq!(report.ncwo_compensation_shortfall, 0.);
}

#[test]
fn debt_modification_and_bail_in_preserve_currency_units() {
    for unit in [1., 1e-30, 1e200] {
        let got = DamodaranRsmCountryRiskAndDebtModSpec {
            original_effective_interest_rate: 0.03,
            modified_cashflows: vec![110. * unit * 0.03_f64.exp()],
            modification_fees_paid: unit,
            ..country_debt_spec(unit)
        }
        .try_with_market_rates(0.03, 0.012)
        .unwrap();
        assert!((got.country_risk_premium_crp - 0.02).abs() < 1e-16);
        assert_eq!(got.interest_coverage_ratio, 4.);
        assert!((got.rsm_pv_percentage_change - 0.11).abs() < 2e-15);
        assert!(got.is_substantial_extinguishment_10pct);
        // Initial CET1=120 and a loss of 80 leave 40. Reaching the
        // target of 100 requires 60, while base creditor capacity is 50.
        let s = resolution_waterfall(unit);
        let res = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(&s);
        assert!((res.cet1_absorbed_loss / unit - 80.).abs() < 1e-12);
        assert!((res.at1_written_down_or_converted / unit - 20.).abs() < 1e-12);
        assert!((res.tier2_bailed_in / unit - 10.).abs() < 1e-12);
        assert!((res.senior_tlac_bailed_in / unit - 20.).abs() < 1e-12);
        assert!((res.waterfall_conservation_error / unit).abs() < 1e-12);
        assert_eq!(res.post_bail_in_creditor_ownership_share, 1.);
        assert!(res.senior_tlac_resolution_recovery_rate.is_nan());
        assert!(res.ncwo_compensation_shortfall.is_nan());
        let res = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &FsbFinmaGsibResolutionBailInWaterfallSpec {
                tier2_principal: 50. * unit,
                ..s
            },
        );
        assert!((res.tier2_bailed_in / unit - 40.).abs() < 1e-12);
        assert_eq!(res.senior_tlac_bailed_in, 0.);
        assert!((res.waterfall_conservation_error / unit).abs() < 1e-12);
        assert_eq!(res.post_bail_in_creditor_ownership_share, 1.);
        assert_eq!(res.senior_tlac_resolution_recovery_rate, 1.);
        assert_eq!(res.ncwo_compensation_shortfall, 0.);
    }
}

#[test]
fn resolution_waterfall_preserves_small_residuals_across_mirror_cancellations() {
    let base = resolution_waterfall(1.);

    // pre_cet1 == target_cet1 == 1e20, loss == 1 -> recap stays 1.
    let r1 = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
        &FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: 1e20,
            pre_resolution_cet1: 1e20,
            valuation_loss_shock: 1e-20,
            target_post_resolution_cet1_ratio: 1.,
            ..base
        },
    );
    assert_eq!(r1.cet1_absorbed_loss, 1.);
    assert_eq!(r1.at1_written_down_or_converted, 1.);
    assert_eq!(r1.tier2_bailed_in, 0.);
    assert_eq!(r1.senior_tlac_bailed_in, 0.);
    assert_eq!(r1.waterfall_conservation_error, 0.);
    assert_eq!(r1.post_bail_in_creditor_ownership_share, 0.);
    assert_eq!(r1.senior_tlac_resolution_recovery_rate, 1.);
    assert_eq!(r1.ncwo_compensation_shortfall, 0.);

    // at1 == loss == 1e20, recap == 1 -> Tier 2 absorbs 1.
    let r2 = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
        &FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: 1e20,
            pre_resolution_cet1: 0.,
            at1_principal: 1e20,
            valuation_loss_shock: 1.,
            target_post_resolution_cet1_ratio: 1e-20,
            ..base
        },
    );
    assert_eq!(r2.at1_written_down_or_converted, 1e20);
    assert_eq!(r2.tier2_bailed_in, 1.);
    assert_eq!(r2.senior_tlac_bailed_in, 0.);
    assert_eq!(r2.waterfall_conservation_error, 0.);
    assert_eq!(r2.post_bail_in_creditor_ownership_share, 1.);
    assert_eq!(r2.senior_tlac_resolution_recovery_rate, 1.);
    assert_eq!(r2.ncwo_compensation_shortfall, 0.);

    // tier2 == loss == 1e20, recap == 1 -> senior TLAC absorbs 1.
    let r3 = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
        &FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: 1e20,
            pre_resolution_cet1: 0.,
            at1_principal: 0.,
            tier2_principal: 1e20,
            valuation_loss_shock: 1.,
            target_post_resolution_cet1_ratio: 1e-20,
            ..base
        },
    );
    assert_eq!(r3.at1_written_down_or_converted, 0.);
    assert_eq!(r3.tier2_bailed_in, 1e20);
    assert_eq!(r3.senior_tlac_bailed_in, 1.);
    assert_eq!(r3.waterfall_conservation_error, 0.);
    assert_eq!(r3.post_bail_in_creditor_ownership_share, 1.);
    assert!(r3.senior_tlac_resolution_recovery_rate.is_nan());
    assert!(r3.ncwo_compensation_shortfall.is_nan());

    // at1 == recap == 1e20, loss == 1 -> Tier 2 absorbs 1.
    let r4 = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
        &FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: 1e20,
            pre_resolution_cet1: 0.,
            at1_principal: 1e20,
            valuation_loss_shock: 1e-20,
            target_post_resolution_cet1_ratio: 1.,
            ..base
        },
    );
    assert_eq!(r4.at1_written_down_or_converted, 1e20);
    assert_eq!(r4.tier2_bailed_in, 1.);
    assert_eq!(r4.senior_tlac_bailed_in, 0.);
    assert_eq!(r4.waterfall_conservation_error, 0.);
    assert_eq!(r4.post_bail_in_creditor_ownership_share, 1.);
    assert_eq!(r4.senior_tlac_resolution_recovery_rate, 1.);
    assert_eq!(r4.ncwo_compensation_shortfall, 0.);
}

#[test]
fn each_resolution_class_nets_all_prior_claims_before_rounding() {
    // Both the loss and one capital layer are 1e20. The remaining call
    // equals the recapitalization target less the other layers.
    for (pre, at1, tier2, target, junior, senior) in [
        (1., 1e20, 20., 1., 0., 0.),
        (1., 1e20, 20., 2., 1., 0.),
        (0., 1., 1e20, 2., 1e20, 1.),
        (1., 1., 1e20, 4., 1e20, 2.),
        (1., 1e20, 1., 2., 1., 0.),
    ] {
        let report = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &FsbFinmaGsibResolutionBailInWaterfallSpec {
                total_rwa: 1e20,
                pre_resolution_cet1: pre,
                at1_principal: at1,
                tier2_principal: tier2,
                valuation_loss_shock: 1.,
                target_post_resolution_cet1_ratio: target * 1e-20,
                ..resolution_waterfall(1.)
            },
        );
        assert_eq!(report.tier2_bailed_in, junior);
        assert_eq!(report.senior_tlac_bailed_in, senior);
        assert_eq!(report.waterfall_conservation_error, 0.);
        assert_eq!(
            report.post_bail_in_creditor_ownership_share,
            f64::from(junior > 0.)
        );
    }
}

#[test]
fn senior_creditor_shortfall_includes_the_stock_received() {
    // Of 40 senior claims, 30 convert and 10 survive at par. The class
    // would receive 24 in insolvency. An equity mark of 6 leaves a gap of 8.
    for scale in [1., 1e-100, 1e100] {
        let s = FsbFinmaGsibResolutionBailInWaterfallSpec {
            senior_tlac_principal: 40. * scale,
            ..resolution_waterfall(scale)
        };
        for (stock, recovery, shortfall) in [
            (0., 0.25, 14.),
            (6., 0.4, 8.),
            (30., 1., 0.),
            (40., 1.25, 0.),
        ] {
            let r = s.try_with_senior_equity_value(stock * scale).unwrap();
            assert!((r.senior_tlac_bailed_in / scale - 30.).abs() < 5e-14);
            assert!((r.senior_tlac_resolution_recovery_rate - recovery).abs() < 2e-15);
            assert!((r.ncwo_compensation_shortfall / scale - shortfall).abs() < 5e-14);
        }
    }

    // A very small slice of senior debt remains intact.
    let s = FsbFinmaGsibResolutionBailInWaterfallSpec {
        total_rwa: 1e20,
        pre_resolution_cet1: 1.,
        at1_principal: 0.,
        tier2_principal: 0.,
        senior_tlac_principal: 1e20,
        valuation_loss_shock: 1.,
        target_post_resolution_cet1_ratio: 0.,
        ..resolution_waterfall(1.)
    };
    let r = s.try_with_senior_equity_value(0.).unwrap();
    assert_eq!(r.senior_tlac_resolution_recovery_rate, 1e-20);

    // Conversely, a small write-down may disappear in a rounded ratio
    // while still leaving a measurable class-level cash shortfall.
    let s = FsbFinmaGsibResolutionBailInWaterfallSpec {
        senior_tlac_principal: 1e20,
        liquidation_insolvency_haircut: 0.,
        ..resolution_waterfall(1.)
    };
    let r = s.try_with_senior_equity_value(5.).unwrap();
    assert_eq!(r.senior_tlac_resolution_recovery_rate, 1.);
    assert_eq!(r.ncwo_compensation_shortfall, 25.);
}

#[test]
fn senior_creditor_recovery_and_failure_preserve_risk() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let c = Dual2::<2>::from_value;
    let s = FsbFinmaGsibResolutionBailInWaterfallSpec {
        senior_tlac_principal: Dual2::variable(40., 1),
        ..resolution_waterfall(c(1.))
    };
    let r = s
        .try_with_senior_equity_value(Dual2::variable(6., 0))
        .unwrap();
    let price = r.senior_tlac_resolution_recovery_rate;
    assert_eq!(price.d1, [1. / 40., 24. / 1600.]);
    assert!((price.d2[0][1] + 1. / 1600.).abs() < 1e-17);
    assert_eq!(r.ncwo_compensation_shortfall.d1, [-1., -0.4]);
    let _guard = TapeScope::guard_with_capacity(128);
    let unit = TapeScope::with_active(|t| t.input(1.));
    let no_senior = FsbFinmaGsibResolutionBailInWaterfallSpec {
        at1_principal: TapeVar::from_f64(100.),
        ..resolution_waterfall(unit)
    };
    let before = TapeScope::with_active(|t| t.len());
    for mark in [unit, TapeVar::from_f64(-1.), TapeVar::from_f64(f64::NAN)] {
        assert_eq!(
            no_senior.try_with_senior_equity_value(mark),
            Err(CreditError::InvalidInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    assert_eq!(TapeScope::gradient_from(unit * 3.).gradient(unit), 3.);
}

#[test]
fn resolution_waterfall_conserves_smooth_dual2_gradients_at_cet1_exhaustion() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let c = Dual2::<2>::from_value;
    for shock in [0.1 - 1e-6, 0.1, 0.1 + 1e-6] {
        let s = FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: c(1.),
            pre_resolution_cet1: Dual2::variable(0.1, 1),
            at1_principal: c(0.5),
            tier2_principal: c(0.1),
            senior_tlac_principal: c(0.2),
            valuation_loss_shock: Dual2::variable(shock, 0),
            target_post_resolution_cet1_ratio: c(0.1),
            liquidation_insolvency_haircut: c(0.4),
            existing_share_count: c(1.),
            bail_in_conversion_discount: c(0.2),
        };
        let r = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(&s);
        assert!((r.at1_written_down_or_converted.val - shock).abs() < 1e-15);
        assert_eq!(r.at1_written_down_or_converted.d1[0], 1.);
        assert_eq!(r.at1_written_down_or_converted.d1[1], -1.);
        assert_eq!(r.at1_written_down_or_converted.d2, [[0.; 2]; 2]);
        assert!(r.waterfall_conservation_error.val.abs() < 1e-15);
        assert_eq!(r.waterfall_conservation_error.d1, [0.; 2]);
        assert_eq!(r.waterfall_conservation_error.d2, [[0.; 2]; 2]);
    }

    // (a) target_post_resolution_cet1_ratio == 0.0 across CET1 exhaustion in Dual2 and TapeVar.
    for shock in [0.1 - 1e-6, 0.1, 0.1 + 1e-6] {
        let s = FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: c(1.),
            pre_resolution_cet1: Dual2::variable(0.1, 1),
            at1_principal: c(0.5),
            tier2_principal: c(0.1),
            senior_tlac_principal: c(0.2),
            valuation_loss_shock: Dual2::variable(shock, 0),
            target_post_resolution_cet1_ratio: c(0.),
            liquidation_insolvency_haircut: c(0.4),
            existing_share_count: c(1.),
            bail_in_conversion_discount: c(0.2),
        };
        let r = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(&s);
        assert!((r.total_loss_plus_recap_need.val - shock).abs() < 1e-15);
        assert_eq!(r.total_loss_plus_recap_need.d1, [1., 0.]);
        assert_eq!(r.total_loss_plus_recap_need.d2, [[0.; 2]; 2]);
        let absorbed = r.cet1_absorbed_loss + r.at1_written_down_or_converted;
        assert!((absorbed.val - shock).abs() < 1e-15);
        assert_eq!(absorbed.d1, [1., 0.]);
        assert_eq!(absorbed.d2, [[0.; 2]; 2]);
        assert!(r.waterfall_conservation_error.val.abs() < 1e-15);
        assert_eq!(r.waterfall_conservation_error.d1, [0.; 2]);
        assert_eq!(r.waterfall_conservation_error.d2, [[0.; 2]; 2]);

        let guard = TapeScope::guard_with_hessian();
        let [t_shock, t_pre] = TapeScope::with_active(|t| [t.input(shock), t.input(0.1)]);
        let ct = TapeVar::from_f64;
        let rt = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &FsbFinmaGsibResolutionBailInWaterfallSpec {
                total_rwa: ct(1.),
                pre_resolution_cet1: t_pre,
                at1_principal: ct(0.5),
                tier2_principal: ct(0.1),
                senior_tlac_principal: ct(0.2),
                valuation_loss_shock: t_shock,
                target_post_resolution_cet1_ratio: ct(0.),
                liquidation_insolvency_haircut: ct(0.4),
                existing_share_count: ct(1.),
                bail_in_conversion_discount: ct(0.2),
            },
        );
        let absorbed_t = rt.cet1_absorbed_loss + rt.at1_written_down_or_converted;
        let tape = guard.stop().unwrap();
        let (v_need, g_need, h_need) =
            tape.value_grad_and_hessian(&rt.total_loss_plus_recap_need, &[t_shock, t_pre]);
        let (v_abs, g_abs, h_abs) = tape.value_grad_and_hessian(&absorbed_t, &[t_shock, t_pre]);
        let (v_err, g_err, h_err) =
            tape.value_grad_and_hessian(&rt.waterfall_conservation_error, &[t_shock, t_pre]);
        assert!((v_need - shock).abs() < 1e-15 && g_need == vec![1., 0.]);
        assert_eq!(h_need, vec![vec![0., 0.], vec![0., 0.]]);
        assert!((v_abs - shock).abs() < 1e-15 && g_abs == vec![1., 0.]);
        assert_eq!(h_abs, vec![vec![0., 0.], vec![0., 0.]]);
        assert!(v_err.abs() < 1e-15 && g_err == vec![0., 0.]);
        assert_eq!(h_err, vec![vec![0., 0.], vec![0., 0.]]);
    }

    // (b) valuation_loss_shock == 0.0 with active zero-principal tranches in Dual2 and TapeVar.
    let c3 = Dual2::<3>::from_value;
    let r_zero = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
        &FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: c3(1.),
            pre_resolution_cet1: c3(0.1),
            at1_principal: Dual2::variable(0., 0),
            tier2_principal: Dual2::variable(0., 1),
            senior_tlac_principal: Dual2::variable(0., 2),
            valuation_loss_shock: c3(0.),
            target_post_resolution_cet1_ratio: c3(0.1),
            liquidation_insolvency_haircut: c3(0.4),
            existing_share_count: c3(1.),
            bail_in_conversion_discount: c3(0.2),
        },
    );
    for out in [
        r_zero.at1_written_down_or_converted,
        r_zero.tier2_bailed_in,
        r_zero.senior_tlac_bailed_in,
        r_zero.waterfall_conservation_error,
    ] {
        assert_eq!(out.val, 0.);
        assert_eq!(out.d1, [0.; 3]);
        assert_eq!(out.d2, [[0.; 3]; 3]);
    }
    {
        let guard = TapeScope::guard_with_hessian();
        let [t_at1, t_t2, t_sr] =
            TapeScope::with_active(|t| [t.input(0.), t.input(0.), t.input(0.)]);
        let ct = TapeVar::from_f64;
        let rt = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &FsbFinmaGsibResolutionBailInWaterfallSpec {
                total_rwa: ct(1.),
                pre_resolution_cet1: ct(0.1),
                at1_principal: t_at1,
                tier2_principal: t_t2,
                senior_tlac_principal: t_sr,
                valuation_loss_shock: ct(0.),
                target_post_resolution_cet1_ratio: ct(0.1),
                liquidation_insolvency_haircut: ct(0.4),
                existing_share_count: ct(1.),
                bail_in_conversion_discount: ct(0.2),
            },
        );
        let tape = guard.stop().unwrap();
        for out in [
            rt.at1_written_down_or_converted,
            rt.tier2_bailed_in,
            rt.senior_tlac_bailed_in,
            rt.waterfall_conservation_error,
        ] {
            let (v, g, h) = tape.value_grad_and_hessian(&out, &[t_at1, t_t2, t_sr]);
            assert_eq!(v, 0.);
            assert_eq!(g, vec![0., 0., 0.]);
            assert_eq!(h, vec![vec![0.; 3]; 3]);
        }
    }

    // (c) 1e20 mirror cancellation regime in Dual2 and TapeVar.
    let r_mir = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
        &FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: c(1e20),
            pre_resolution_cet1: Dual2::variable(1e20, 1),
            at1_principal: c(20.),
            tier2_principal: c(10.),
            senior_tlac_principal: c(20.),
            valuation_loss_shock: Dual2::variable(1e-20, 0),
            target_post_resolution_cet1_ratio: c(1.),
            liquidation_insolvency_haircut: c(0.4),
            existing_share_count: c(100.),
            bail_in_conversion_discount: c(0.2),
        },
    );
    assert_eq!(r_mir.cet1_absorbed_loss.val, 1.);
    assert_eq!(r_mir.cet1_absorbed_loss.d1, [1e20, 0.]);
    assert_eq!(r_mir.at1_written_down_or_converted.val, 1.);
    assert_eq!(r_mir.at1_written_down_or_converted.d1, [1e20, -1.]);
    assert_eq!(r_mir.at1_written_down_or_converted.d2, [[0.; 2]; 2]);
    assert_eq!(r_mir.waterfall_conservation_error.val, 0.);
    assert_eq!(r_mir.waterfall_conservation_error.d1, [0., 0.]);
    {
        let guard = TapeScope::guard_with_hessian();
        let [t_shock, t_pre] = TapeScope::with_active(|t| [t.input(1e-20), t.input(1e20)]);
        let ct = TapeVar::from_f64;
        let rt = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &FsbFinmaGsibResolutionBailInWaterfallSpec {
                total_rwa: ct(1e20),
                pre_resolution_cet1: t_pre,
                at1_principal: ct(20.),
                tier2_principal: ct(10.),
                senior_tlac_principal: ct(20.),
                valuation_loss_shock: t_shock,
                target_post_resolution_cet1_ratio: ct(1.),
                liquidation_insolvency_haircut: ct(0.4),
                existing_share_count: ct(100.),
                bail_in_conversion_discount: ct(0.2),
            },
        );
        let tape = guard.stop().unwrap();
        let (v_at1, g_at1, h_at1) =
            tape.value_grad_and_hessian(&rt.at1_written_down_or_converted, &[t_shock, t_pre]);
        let (v_err, g_err, h_err) =
            tape.value_grad_and_hessian(&rt.waterfall_conservation_error, &[t_shock, t_pre]);
        assert_eq!(v_at1, 1.);
        assert_eq!(g_at1, vec![1e20, -1.]);
        assert_eq!(h_at1, vec![vec![0., 0.], vec![0., 0.]]);
        assert_eq!(v_err, 0.);
        assert_eq!(g_err, vec![0., 0.]);
        assert_eq!(h_err, vec![vec![0., 0.], vec![0., 0.]]);
    }
}

#[test]
fn resolution_waterfall_rejects_invalid_inputs_and_isolates_invalid_haircut() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let all_nan = |r: FsbFinmaGsibResolutionBailInWaterfallReport<f64>| {
        [
            r.total_loss_plus_recap_need,
            r.cet1_absorbed_loss,
            r.at1_written_down_or_converted,
            r.tier2_bailed_in,
            r.senior_tlac_bailed_in,
            r.senior_tlac_resolution_recovery_rate,
            r.senior_tlac_insolvency_counterfactual_recovery,
            r.ncwo_compensation_shortfall,
            r.post_bail_in_creditor_ownership_share,
            r.waterfall_conservation_error,
        ]
        .into_iter()
        .all(f64::is_nan)
    };
    let base = resolution_waterfall(1.);
    for bad in [
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: -1.,
            ..base
        },
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            pre_resolution_cet1: f64::NAN,
            ..base
        },
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            at1_principal: -1.,
            ..base
        },
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            tier2_principal: f64::INFINITY,
            ..base
        },
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            senior_tlac_principal: -1.,
            ..base
        },
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            valuation_loss_shock: -0.01,
            ..base
        },
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            target_post_resolution_cet1_ratio: f64::NAN,
            ..base
        },
        FsbFinmaGsibResolutionBailInWaterfallSpec {
            total_rwa: 1e200,
            valuation_loss_shock: 1e200,
            ..base
        },
    ] {
        assert!(all_nan(
            evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(&bad)
        ));
    }

    // Invalid inputs return before pushing any reverse-AD tape nodes.
    let _guard = TapeScope::guard_with_capacity(32);
    let unit = TapeScope::with_active(|t| t.input(1.));
    let bad_tape = FsbFinmaGsibResolutionBailInWaterfallSpec {
        valuation_loss_shock: TapeVar::from_f64(-0.05),
        ..resolution_waterfall(unit)
    };
    let mark = TapeScope::with_active(|t| t.len());
    let report = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(&bad_tape);
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    assert!(report.total_loss_plus_recap_need.val().is_nan());

    // Out-of-[0, 1] haircut taints only counterfactual recovery and NCWO.
    for haircut in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let r = evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &FsbFinmaGsibResolutionBailInWaterfallSpec {
                tier2_principal: 50.,
                liquidation_insolvency_haircut: haircut,
                ..base
            },
        );
        assert_eq!(r.total_loss_plus_recap_need, 140.);
        assert_eq!(r.cet1_absorbed_loss, 80.);
        assert_eq!(r.at1_written_down_or_converted, 20.);
        assert_eq!(r.tier2_bailed_in, 40.);
        assert_eq!(r.senior_tlac_bailed_in, 0.);
        assert_eq!(r.senior_tlac_resolution_recovery_rate, 1.);
        assert_eq!(r.post_bail_in_creditor_ownership_share, 1.);
        assert_eq!(r.waterfall_conservation_error, 0.);
        assert!(r.senior_tlac_insolvency_counterfactual_recovery.is_nan());
        assert!(r.ncwo_compensation_shortfall.is_nan());
    }
}

#[test]
fn country_risk_rejects_malformed_inputs_without_losing_independent_debt_terms() {
    let spec = country_debt_spec(1.);
    for share in [-0.1, 1.1, f64::NAN] {
        let out = evaluate_damodaran_rsm_country_risk_and_debt_modification(
            &DamodaranRsmCountryRiskAndDebtModSpec {
                firm_domestic_revenue_share: share,
                ..spec.clone()
            },
        );
        assert!(out.firm_exposure_lambda.is_nan());
        assert_eq!(out.discounted_modified_debt_pv, 90.);
    }
    let out = evaluate_damodaran_rsm_country_risk_and_debt_modification(
        &DamodaranRsmCountryRiskAndDebtModSpec {
            emerging_equity_vol: -0.3,
            ..spec
        },
    );
    assert!(out.country_risk_premium_crp.is_nan());
    assert!(out.is_substantial_extinguishment_10pct);
}

fn country_debt_spec<T: ql_ad::Real>(unit: T) -> DamodaranRsmCountryRiskAndDebtModSpec<T> {
    let c = T::from_f64;
    DamodaranRsmCountryRiskAndDebtModSpec {
        mature_market_erp: c(0.05),
        sovereign_cds_spread: c(0.012),
        sovereign_default_drag_bps: c(20.),
        emerging_equity_vol: c(0.3),
        emerging_govt_bond_vol: c(0.15),
        firm_domestic_revenue_share: c(0.6),
        ebit_operating_income: unit * 12.,
        annual_interest_expense: unit * 3.,
        original_debt_carrying_value: unit * 100.,
        original_effective_interest_rate: c(0.),
        modified_cashflows: vec![unit * 90.],
        modified_payment_times: vec![c(1.)],
        modification_fees_paid: T::zero(),
    }
}

#[test]
fn debt_schedule_is_prospective_and_nonempty() {
    let mut spec = country_debt_spec(1.);
    for time in [-0.01, f64::NAN, f64::INFINITY] {
        spec.modified_payment_times[0] = time;
        let out = evaluate_damodaran_rsm_country_risk_and_debt_modification(&spec);
        assert!(out.discounted_modified_debt_pv.is_nan());
        assert!(out.rsm_pv_percentage_change.is_nan());
        assert!(!out.is_substantial_extinguishment_10pct);
        assert!((out.country_risk_premium_crp - 0.02).abs() < 1e-16);
    }
    spec.modified_payment_times.clear();
    spec.modified_cashflows.clear();
    let out = evaluate_damodaran_rsm_country_risk_and_debt_modification(&spec);
    assert!(out.discounted_modified_debt_pv.is_nan());
    assert!(!out.is_substantial_extinguishment_10pct);
}

#[test]
fn modification_uses_the_signed_fee_before_the_ten_percent_comparison() {
    // At 90 or 110 the fee below is too small to change the rounded PV.
    // It still changes the cash difference, and the decision, on both sides.
    let mut spec = country_debt_spec(1.);
    for sign in [-1., 1.] {
        spec.modified_cashflows[0] = 100. + sign * 10.;
        for fee in [0., 4e-15, -4e-15] {
            spec.modification_fees_paid = sign * fee;
            let out = evaluate_damodaran_rsm_country_risk_and_debt_modification(&spec);
            assert_eq!(out.rsm_pv_percentage_change, (10. + fee) / 100.);
            assert_eq!(out.is_substantial_extinguishment_10pct, fee >= 0.);
        }
    }
}

#[test]
fn original_cash_comparison_does_not_infer_current_replacement_yields() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let legacy = evaluate_damodaran_rsm_country_risk_and_debt_modification(&country_debt_spec(1.));
    assert!(legacy.total_cost_of_equity_ke.is_nan());
    assert!(legacy.synthetic_corporate_default_spread.is_nan());
    assert!(legacy.extinguishment_gain_or_loss.is_nan());
    let spec = country_debt_spec(Dual2::from_value(1.));
    let out = spec
        .try_with_market_rates(Dual2::<2>::variable(-0.01, 0), Dual2::variable(0.025, 1))
        .unwrap();
    assert_eq!(out.rsm_pv_percentage_change.d1, [0.; 2]);
    assert!((out.total_cost_of_equity_ke.val - 0.052).abs() < 1e-16);
    assert_eq!(out.total_cost_of_equity_ke.d1, [1., 0.]);
    let exit = 90. * (-0.015_f64).exp();
    for i in 0..2 {
        assert!((out.extinguishment_gain_or_loss.d1[i] - exit).abs() < 3e-14);
        assert!((out.extinguishment_gain_or_loss.d2[i][1 - i] + exit).abs() < 3e-14);
    }

    let _guard = TapeScope::guard();
    let unit = TapeScope::with_active(|t| t.input(1.));
    let mut invalid = country_debt_spec(unit);
    invalid.modified_payment_times[0] = -unit;
    let mark = TapeScope::with_active(|t| t.len());
    assert_eq!(
        invalid.try_with_market_rates(TapeVar::zero(), unit),
        Err(CreditError::InvalidInput)
    );
    assert_eq!(mark, TapeScope::with_active(|t| t.len()));
    assert_eq!(TapeScope::gradient_from(unit * 2.).gradient(unit), 2.);
}

#[test]
fn annual_modification_keeps_small_fees_in_both_income_and_concessions() {
    for fee in [-4e-15, 4e-15] {
        let spec = RsmAsc470DebtModificationSpec {
            carrying_amount: 100.,
            original_par: 100.,
            original_coupon_rate: 0.,
            original_effective_rate: 0.,
            modified_par: 100.,
            modified_coupon_rate: 0.,
            remaining_years: 1.,
            lender_fee_paid: fee,
            conversion_option_fv_change: 0.,
            market_exit_yield: 0.,
        };
        let out = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&spec).unwrap();
        assert_eq!(out.extinguishment_gain_or_loss, -fee);
        assert_eq!(out.tdr_creditor_concession_loss, (-fee).max(0.));
        assert_eq!(out.asc470_50_pv_difference_pct, fee.abs() / 100.);
        assert!((out.prospective_modified_eir - fee / 100.).abs() < 1e-31);
    }
}

#[test]
fn debt_cashflows_do_not_lose_small_coupons_or_deep_discount_yields() {
    let mut spec = RsmAsc470DebtModificationSpec {
        carrying_amount: 100.,
        original_par: 100.,
        original_coupon_rate: 0.,
        original_effective_rate: 0.,
        modified_par: 100.,
        modified_coupon_rate: 1e-18,
        remaining_years: 2.,
        lender_fee_paid: 0.,
        conversion_option_fv_change: 0.,
        market_exit_yield: 0.,
    };
    let out = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&spec).unwrap();
    assert!((out.prospective_modified_eir - 1e-18).abs() < 1e-32);
    assert!((out.extinguishment_gain_or_loss + 2e-16).abs() < 2e-31);
    assert!((out.asc470_50_pv_difference_pct - 2e-18).abs() < 2e-33);
    spec.modified_coupon_rate = 0.;
    spec.modified_par = 1e62;
    let out = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&spec).unwrap();
    assert!((out.prospective_modified_eir / 1e30 - 1.).abs() < 1e-14);
}

#[test]
fn single_redemption_effective_yield_is_affine_in_the_coupon() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let s = RsmAsc470DebtModificationSpec {
        carrying_amount: c(1.2 / 1001.),
        original_par: c(1.),
        original_coupon_rate: c(0.),
        original_effective_rate: c(0.),
        modified_par: c(1.),
        modified_coupon_rate: Dual2::variable(0.2, 0),
        remaining_years: c(1.),
        lender_fee_paid: c(0.),
        conversion_option_fv_change: c(0.),
        market_exit_yield: c(0.),
    };
    let y = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&s)
        .unwrap()
        .prospective_modified_eir;
    assert!((y.val - 1000.).abs() < 3e-13);
    assert!((y.d1[0] - 1001. / 1.2).abs() < 3e-13);
    assert_eq!(y.d2[0][0], 0.);
}

#[test]
fn long_discount_debt_preserves_the_small_redemption_in_coupon_curvature() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    // Independent differentiation of the 50 individual annual payments.
    // A perpetuity would have zero second derivative with respect to coupon.
    for (basis, yield_rate, curvature) in [
        (2e-19, 5., 5.219408289688974e19),
        (1e-21, 1000., 2.32582122116108e-87),
    ] {
        let s = RsmAsc470DebtModificationSpec {
            carrying_amount: c(basis),
            original_par: c(1.),
            original_coupon_rate: c(0.),
            original_effective_rate: c(0.),
            modified_par: c(1.),
            modified_coupon_rate: Dual2::variable(1e-18, 0),
            remaining_years: c(50.),
            lender_fee_paid: c(0.),
            conversion_option_fv_change: c(0.),
            market_exit_yield: c(0.),
        };
        let y = try_evaluate_rsm_asc470_debt_modification_and_restructuring(&s)
            .unwrap()
            .prospective_modified_eir;
        assert!((y.val / yield_rate - 1.).abs() < 2e-14);
        assert!((y.d2[0][0] / curvature - 1.).abs() < 5e-13, "{y:?}");
    }
}

#[test]
fn damodaran_rsm_non_substantial_modification_and_invalid_denominators() {
    let base = |unit: f64, pv_mult: f64| DamodaranRsmCountryRiskAndDebtModSpec {
        original_effective_interest_rate: 0.03,
        modified_cashflows: vec![pv_mult * unit * 0.03_f64.exp()],
        modification_fees_paid: unit,
        ..country_debt_spec(unit)
    };
    let ref_sub = base(1., 110.).try_with_market_rates(0.03, 0.012).unwrap();
    assert!(
        (ref_sub.extinguishment_gain_or_loss - (99. - 110. * (-0.012_f64).exp())).abs() < 3e-14
    );
    assert!(ref_sub.is_substantial_extinguishment_10pct);
    assert!(ref_sub.extinguishment_gain_or_loss != 0.);
    for unit in [1., 1e-30] {
        let non_sub = evaluate_damodaran_rsm_country_risk_and_debt_modification(&base(unit, 104.));
        assert!(!non_sub.is_substantial_extinguishment_10pct);
        assert!((non_sub.rsm_pv_percentage_change - 0.05).abs() < 2e-15);
        assert_eq!(non_sub.extinguishment_gain_or_loss, 0.);
        let sub = base(unit, 110.).try_with_market_rates(0.03, 0.012).unwrap();
        assert!(sub.is_substantial_extinguishment_10pct);
        assert!(
            (sub.extinguishment_gain_or_loss / unit - ref_sub.extinguishment_gain_or_loss).abs()
                < 1e-13
        );
    }
    for bad_bond_vol in [0., -0.15] {
        let r = evaluate_damodaran_rsm_country_risk_and_debt_modification(
            &DamodaranRsmCountryRiskAndDebtModSpec {
                emerging_govt_bond_vol: bad_bond_vol,
                ..base(1., 110.)
            },
        );
        assert!(r.relative_equity_to_bond_vol_multiplier.is_nan());
        assert!(r.country_risk_premium_crp.is_nan());
        assert!(r.total_cost_of_equity_ke.is_nan());
    }
    let zero_int = evaluate_damodaran_rsm_country_risk_and_debt_modification(
        &DamodaranRsmCountryRiskAndDebtModSpec {
            annual_interest_expense: 0.,
            ..base(1., 110.)
        },
    );
    assert!(zero_int.interest_coverage_ratio.is_nan());
    assert!(zero_int.synthetic_corporate_default_spread.is_nan());
    assert!(zero_int.extinguishment_gain_or_loss.is_nan());
    for bad_carrying in [0., -100.] {
        let r = evaluate_damodaran_rsm_country_risk_and_debt_modification(
            &DamodaranRsmCountryRiskAndDebtModSpec {
                original_debt_carrying_value: bad_carrying,
                ..base(1., 110.)
            },
        );
        assert!(r.rsm_pv_percentage_change.is_nan());
        assert!(!r.is_substantial_extinguishment_10pct);
        assert!(r.extinguishment_gain_or_loss.is_nan());
    }
    let mut unmatched = base(1., 104.);
    unmatched.modified_cashflows.push(20.);
    let report = evaluate_damodaran_rsm_country_risk_and_debt_modification(&unmatched);
    assert!(report.discounted_modified_debt_pv.is_nan());
    assert!(report.rsm_pv_percentage_change.is_nan());
    assert!(!report.is_substantial_extinguishment_10pct);
    assert!(report.extinguishment_gain_or_loss.is_nan());
}

fn recovery_triangle<T: ql_ad::Real>(
    f: T,
    h: T,
    r: T,
    t: T,
    rec: T,
) -> SchonbucherLandoRecoveryConventionReport<T> {
    evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(
        &SchonbucherLandoRecoveryConventionSpec {
            par_amount: f,
            hazard_rate_lambda: h,
            risk_free_rate: r,
            maturity_years: t,
            recovery_rate: rec,
            coupon_rate: T::from_f64(0.03),
        },
    )
}

#[test]
fn recovery_zero_horizon_pays_par_with_the_analytic_time_limits() {
    let c = ql_ad::Dual2::<1>::from_value;
    let x = recovery_triangle(
        c(100.),
        c(0.1),
        c(0.05),
        ql_ad::Dual2::variable(0., 0),
        c(0.4),
    );
    for (got, value, delta, gamma) in [
        (x.rmv_zero_bond_price, 100., -11., 1.21),
        (x.rt_zero_bond_price, 100., -11., 1.45),
        (x.rfv_zero_bond_price, 100., -11., 1.65),
        (x.rmv_implied_spread_bps, 600., 0., 0.),
        (x.rt_implied_spread_bps, 600., -12., -0.16),
        (x.rfv_implied_spread_bps, 600., -22., -1.0266666666666666),
        (x.rt_minus_rmv_jensen_wedge, 0., 0., 0.24),
        (x.rfv_minus_rt_discounting_wedge, 0., 0., 0.2),
        (x.rfv_coupon_bond_fair_value, 100., -8., 1.2),
    ] {
        assert_eq!(got.val, value);
        assert!((got.d1[0] - delta).abs() < 2e-13);
        assert!((got.d2[0][0] - gamma).abs() < 2e-13);
    }
}

#[test]
fn recovery_quotes_and_cash_survive_tiny_wedges_and_extreme_discounting() {
    let close = |got: f64, want: f64| assert!((got / want - 1.).abs() < 2e-13, "{got} != {want}");
    // Independent high-precision discount integrals.
    let x = recovery_triangle(100., 1e-20, 0.05, 1., 0.4);
    close(x.rt_implied_spread_bps, 6e-17);
    close(x.rfv_implied_spread_bps, 5.898312289918077e-17);
    close(x.rt_minus_rmv_jensen_wedge, 1.1414753094008568e-39);
    close(x.rfv_minus_rt_discounting_wedge, 9.672834194002324e-21);
    let tiny = recovery_triangle(100., 0.1, 1e-20, 1., 1.);
    close(tiny.rfv_implied_spread_bps, -4.837418035959573e-18);
    let deep = recovery_triangle(100., 1000., 0., 1., 0.);
    assert_eq!(deep.rt_implied_spread_bps, 1e7);
    assert_eq!(deep.rfv_implied_spread_bps, 1e7);
    let offset = recovery_triangle(100., 1000., -1000., 1., 0.);
    assert_eq!(offset.rt_zero_bond_price, 100.);
    assert_eq!(offset.rfv_zero_bond_price, 100.);
    let safe = recovery_triangle(100., 0., 1000., 1., 0.4);
    assert_eq!(safe.rfv_implied_spread_bps, 0.);
    let small = recovery_triangle(100., 1e-20, 32.1, 1., 0.4);
    close(small.rfv_implied_spread_bps, -0.00010874463143238496);
    let high = recovery_triangle(100., 1., 1000., 1., 0.4);
    close(high.rfv_implied_spread_bps, -9921749.544888107);
    let neg = recovery_triangle(1e-307, 0.02, -710., 1., 0.4);
    close(neg.rt_zero_bond_price, 22.07453130044251);
    close(neg.rfv_zero_bond_price, 21.897833799985194);
    close(neg.rfv_coupon_bond_fair_value, 21.898759076206763);
    close(neg.rfv_implied_spread_bps, 199.88732140442482);
}

fn fast_migration<T: ql_ad::Real>(
    speed: T,
    def: T,
    r: T,
    t: T,
    rec: T,
) -> LandoJltMarkovMigrationSpec<T> {
    LandoJltMarkovMigrationSpec {
        ig_to_hy_rate: speed,
        ig_to_default_rate: def,
        hy_to_ig_rate: speed,
        hy_to_ccc_rate: speed,
        hy_to_default_rate: def,
        ccc_to_hy_rate: speed,
        ccc_to_default_rate: def,
        risk_premium_multiplier_pi: T::one(),
        recovery_rate: rec,
        risk_free_rate: r,
        horizon_years: t,
    }
}

#[test]
fn rapid_rating_migration_preserves_common_killing_and_its_risk() {
    // The common kill rate commutes with the symmetric live chain.
    // Its two nonconstant modes decay as exp(-speed*t) and exp(-3*speed*t).
    for speed in [1e3, 1e12, 1e16] {
        let c = ql_ad::Dual2::<1>::from_value;
        let h = ql_ad::Dual2::variable(0.03, 0);
        let x = evaluate_lando_jlt_markov_rating_migration(&fast_migration(
            c(speed),
            h,
            c(0.),
            c(1.),
            c(0.4),
        ));
        let live = (-0.03_f64).exp();
        assert!(x.row_sum_stochastic_error.val < 2e-15);
        for row in [
            x.ig_transition_probs_q,
            x.hy_transition_probs_q,
            x.ccc_transition_probs_q,
        ] {
            for p in &row[..3] {
                assert!((p.val - live / 3.).abs() < 3e-15);
                assert!((p.d1[0] + live / 3.).abs() < 2e-14);
                assert!((p.d2[0][0] - live / 3.).abs() < 4e-14);
            }
            assert!((row[3].val - (1. - live)).abs() < 3e-15);
        }
    }
}

#[test]
fn migration_preserves_underflowed_survival_and_small_downgrade_losses() {
    let x = evaluate_lando_jlt_markov_rating_migration(&fast_migration(1., 1000., -1000., 1., 0.));
    assert_eq!(x.ig_transition_probs_q[3], 1.);
    assert!((x.ig_risky_zero_bond_price - 1.).abs() < 1e-12);
    assert!((x.ig_credit_spread_bps - 1e7).abs() < 2e-8);
    let mut tiny = fast_migration(0., 1e-20, 0., 1., 0.4);
    tiny.hy_to_default_rate = 2e-20;
    let x = evaluate_lando_jlt_markov_rating_migration(&tiny);
    assert!((x.ig_to_hy_downgrade_price_loss / 6e-21 - 1.).abs() < 2e-14);
    // A one-way switch at rate 1 and killing rates 900 and 902.
    // Survival from IG is exp(-901)*(2-exp(-1)).
    let mut unequal = fast_migration(0., 900., -900., 1., 0.);
    unequal.ig_to_hy_rate = 1.;
    unequal.hy_to_default_rate = 902.;
    let x = evaluate_lando_jlt_markov_rating_migration(&unequal);
    let live = (-1_f64).exp() * (2. - (-1_f64).exp());
    assert!((x.ig_risky_zero_bond_price - live).abs() < 1e-12);
    assert!((x.ig_credit_spread_bps - (900. - live.ln()) * 1e4).abs() < 3e-8);
}

#[test]
fn step_up_hedge_uses_the_discounted_downgrade_loss_per_hundred() {
    // With no upgrade, IG(t)=exp(-(down+h_ig)t). Integrate a single
    // downgrade followed by HY survival, then value four annual dates.
    let s = BieleckiRatingStepUpCouponBondSpec {
        base_coupon_rate_c0: 0.05,
        downgrade_step_up_spread_dc: 0.0125,
        ig_to_hy_downgrade_intensity_lambda_down: 0.3,
        hy_to_ig_upgrade_intensity_lambda_up: 0.,
        ig_default_hazard_rate_lambda_d_ig: 0.01,
        hy_default_hazard_rate_lambda_d_hy: 0.035,
        recovery_rate_r: 0.4,
        ois_discount_rate_r: 0.03,
        maturity_years_t: 4.,
    };
    let q = evaluate_bielecki_rating_step_up_coupon_bond(&s);
    assert!((q.uncovenanted_straight_bond_value - 102.41471720887913).abs() < 2e-13);
    assert!((q.step_up_coupon_protection_pv - 2.145553780776431).abs() < 2e-14);
    assert!((q.downgrade_loss_hedge_ratio - 0.9049266205212324).abs() < 1e-14);
    let at = |h| {
        evaluate_bielecki_rating_step_up_coupon_bond(&BieleckiRatingStepUpCouponBondSpec {
            hy_default_hazard_rate_lambda_d_hy: h,
            ..s
        })
    };
    let tiny = at(0.01_f64.next_up());
    assert!((tiny.downgrade_loss_hedge_ratio / 1.3109300588291294e16 - 1.).abs() < 1e-14);
    assert!(at(0.01).step_up_coupon_protection_pv > 0.);
    assert_eq!(at(0.01).downgrade_loss_hedge_ratio, 0.);
    assert_eq!(at(0.).downgrade_loss_hedge_ratio, 0.);
    let par = evaluate_bielecki_rating_step_up_coupon_bond(&BieleckiRatingStepUpCouponBondSpec {
        recovery_rate_r: 1.,
        ois_discount_rate_r: 0.,
        base_coupon_rate_c0: 0.,
        ..s
    });
    assert_eq!(par.downgrade_loss_hedge_ratio, 0.);
}

#[test]
fn step_up_recovers_the_constant_kill_law_and_hazard_derivatives() {
    use ql_ad::{Dual2, Real};
    let c = Dual2::<1>::from_value;
    let h = Dual2::variable(0.01, 0);
    let s = BieleckiRatingStepUpCouponBondSpec {
        base_coupon_rate_c0: c(0.),
        downgrade_step_up_spread_dc: c(0.0125),
        ig_to_hy_downgrade_intensity_lambda_down: c(0.3),
        hy_to_ig_upgrade_intensity_lambda_up: c(0.1),
        ig_default_hazard_rate_lambda_d_ig: h,
        hy_default_hazard_rate_lambda_d_hy: h,
        recovery_rate_r: c(0.4),
        ois_discount_rate_r: c(0.),
        maturity_years_t: c(4.),
    };
    let q = evaluate_bielecki_rating_step_up_coupon_bond(&s);
    let survival = (-h * 4.).exp();
    let step = (1..=4).fold(c(0.), |sum, j| {
        let t = j as f64;
        sum + (-h * t).exp() * (1.25 * 0.75 * -(-0.4 * t).exp_m1())
    });
    for (got, want) in [
        (q.uncovenanted_straight_bond_value, survival * 60. + 40.),
        (q.step_up_coupon_protection_pv, step),
        (q.step_up_covenanted_bond_value, survival * 60. + 40. + step),
    ] {
        assert!((got.val - want.val).abs() < 2e-13);
        assert!((got.d1[0] - want.d1[0]).abs() < 4e-13);
        assert!((got.d2[0][0] - want.d2[0][0]).abs() < 2e-12);
    }
}
