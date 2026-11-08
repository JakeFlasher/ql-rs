//! Single integration-test target for ql-credit.

// Tests consolidated from credit_suite.rs.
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

// Tests consolidated from structured_credit_suite.rs.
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
