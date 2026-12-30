use ql_credit::*;
use ql_curves::FlatForwardCurve;
use ql_time::*;
use std::sync::Arc;

#[test]
fn forward_option_and_front_end_protection_match_single_name_cpp() {
    let eval = Date::from_ymd(2026, 8, 17).unwrap();
    let start = eval.add_days(184);
    let rule = DateGenerationRule::Cds2015;
    let end = cds_maturity(start, Period::Years(2), rule)
        .unwrap()
        .unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let fol = BusinessDayConvention::Following;
    let sched = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .convention(fol)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(rule)
        .try_build()
        .unwrap();
    let cds = DatedCds::try_new(
        &sched,
        &cal,
        fol,
        start,
        start.add_days(1),
        cal.try_advance(start, Period::Days(3), fol, false).unwrap(),
        true,
        false,
    )
    .unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.03));
    let credit = SurvivalProbabilityCurve::new(eval, vec![5.], vec![0.025]);
    let opt = DatedCdsOption {
        exercise: start,
        side: ProtectionSide::Buyer,
        notional: 1e6,
        strike: 0.01,
        volatility: 0.30,
        recovery: 0.4,
        knocks_out: true,
    };
    let price = |opt| price_dated_cds_option(&cds, &opt, &discount, &credit);
    let ko = price(opt).unwrap();
    // QuantLib 1.44.1 with the ISDA exercise + one calendar day step-in.
    assert!((ko.npv - 6907.8958672557665).abs() < 1e-7);
    assert!((ko.risky_annuity / 1.8793731816632349 - 1.).abs() < 2e-14);
    assert_eq!(ko.front_end_protection_npv, 0.);
    let otm = price(DatedCdsOption {
        notional: 1e308,
        strike: 2.0,
        volatility: 0.0,
        ..opt
    })
    .unwrap();
    assert_eq!(otm.npv, 0.0);
    assert_eq!(otm.forward_spread, ko.forward_spread);
    assert_eq!(otm.risky_annuity, ko.risky_annuity);
    let expired = price(DatedCdsOption {
        exercise: eval,
        ..opt
    })
    .unwrap();
    assert_eq!(expired.npv, 0.);
    assert!(expired.forward_spread.is_none());
    let mut invalid_credit = credit.clone();
    invalid_credit.hazard_rates[0] = -0.02;
    assert!(matches!(
        price_dated_cds_option(
            &cds,
            &DatedCdsOption {
                exercise: eval,
                ..opt
            },
            &discount,
            &invalid_credit
        ),
        Err(CreditError::InvalidInput)
    ));
    let earlier = price(DatedCdsOption {
        exercise: start.add_days(-1),
        ..opt
    })
    .unwrap();
    assert!(ko.npv >= earlier.npv && ko.forward_spread == earlier.forward_spread);
    // When exercise reaches cds.start, forward protection begins strictly after exercise
    // rather than counting pre-expiry protection inside the underlying CDS.
    let later = price(DatedCdsOption {
        exercise: start.add_days(1),
        ..opt
    })
    .unwrap();
    assert!(later.forward_spread.unwrap() < ko.forward_spread.unwrap());
    let nonko = price(DatedCdsOption {
        knocks_out: false,
        ..opt
    })
    .unwrap();
    assert!((nonko.npv - 14309.306184499477).abs() < 1e-7);
    assert!((nonko.front_end_protection_npv - (nonko.npv - ko.npv)).abs() < 1e-11);
    assert!((nonko.forward_spread.unwrap() - 0.013592849943576787).abs() < 2e-14);
    assert!(
        price(DatedCdsOption {
            side: ProtectionSide::Seller,
            knocks_out: false,
            ..opt
        })
        .is_err()
    );
    let rec = price(DatedCdsOption {
        side: ProtectionSide::Seller,
        knocks_out: true,
        ..opt
    })
    .unwrap();
    assert_eq!(rec.front_end_protection_npv, 0.);
    assert!(
        (ko.npv - rec.npv - 1e6 * ko.risky_annuity * (ko.forward_spread.unwrap() - 0.01)).abs()
            < 1e-9
    );
    assert!(
        price(DatedCdsOption {
            volatility: -0.1,
            ..opt
        })
        .is_err()
    );
    assert!(
        price(DatedCdsOption {
            exercise: cds.first_payment_date(),
            ..opt
        })
        .is_err()
    );
}

#[test]
fn dated_cds_option_zero_vol_rebate_parity_and_no_pre_expiry_double_counting() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let eval = Date::from_ymd(2026, 8, 17).unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let fol = BusinessDayConvention::Following;

    // 1. Mid-coupon spot-starting CDS with accrued rebate > 0:
    // Verify sigma -> 0 intrinsic parity uses clean_annuity consistently with fair_spread.
    let sched_start = eval.add_days(-30);
    let sched_end = eval.add_days(365 * 2);
    let sched = ScheduleBuilder::new(sched_start, sched_end, Period::Months(3), cal.clone())
        .convention(fol)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let exercise = eval.add_days(30);
    assert!(exercise < sched.dates()[1]);
    let cds_rebate = DatedCds::try_new(
        &sched,
        &cal,
        fol,
        exercise,
        exercise.add_days(1),
        cal.try_advance(exercise, Period::Days(3), fol, false)
            .unwrap(),
        true,
        true,
    )
    .unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.035));
    let credit = SurvivalProbabilityCurve::new(eval, vec![5.0], vec![0.03]);
    let notional = 1_000_000.0;
    for strike in [0.008, 0.015, 0.030] {
        let cds_val = price_dated_isda_cds(
            &cds_rebate,
            ProtectionSide::Buyer,
            notional,
            strike,
            0.0,
            0.4,
            &discount,
            &credit,
        )
        .unwrap();
        assert!(cds_val.clean_annuity < cds_val.risky_annuity - 1e-4);
        let payer_zv = price_dated_cds_option(
            &cds_rebate,
            &DatedCdsOption {
                exercise,
                side: ProtectionSide::Buyer,
                notional,
                strike,
                volatility: 0.0,
                recovery: 0.4,
                knocks_out: true,
            },
            &discount,
            &credit,
        )
        .unwrap();
        let rec_zv = price_dated_cds_option(
            &cds_rebate,
            &DatedCdsOption {
                exercise,
                side: ProtectionSide::Seller,
                notional,
                strike,
                volatility: 0.0,
                recovery: 0.4,
                knocks_out: true,
            },
            &discount,
            &credit,
        )
        .unwrap();
        assert!((payer_zv.npv - cds_val.npv.max(0.0)).abs() < 1e-9);
        assert!((rec_zv.npv - (-cds_val.npv).max(0.0)).abs() < 1e-9);
        assert!((payer_zv.npv - rec_zv.npv - cds_val.npv).abs() < 1e-9);
    }

    // 2. Pre-expiry CDS start date (cds.start < opt.exercise < first_payment_date):
    // At r = 0, strike = 0, vol = 0, non-KO payer receives (1 - R) on default in (eval, exercise]
    // via FEP plus (1 - R) on default in (exercise, maturity] via the underlying CDS = total PD(0, T).
    let spot_cds = DatedCds::try_new(
        &sched,
        &cal,
        fol,
        eval,
        eval.add_days(1),
        cal.try_advance(eval, Period::Days(3), fol, false).unwrap(),
        true,
        false,
    )
    .unwrap();
    let zero_disc = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.0));
    let nonko_zero = price_dated_cds_option(
        &spot_cds,
        &DatedCdsOption {
            exercise,
            side: ProtectionSide::Buyer,
            notional,
            strike: 0.0,
            volatility: 0.0,
            recovery: 0.4,
            knocks_out: false,
        },
        &zero_disc,
        &credit,
    )
    .unwrap();
    let t_mat = (i64::from(spot_cds.maturity().days()) - i64::from(eval.days())) as f64 / 365.0;
    let exact_total_protection = notional * (1.0 - 0.4) * credit.default_probability(0.0, t_mat);
    assert!(
        (nonko_zero.npv - exact_total_protection).abs() < 1e-8,
        "pre-expiry protection double-counted: got {} vs exact {}",
        nonko_zero.npv,
        exact_total_protection
    );

    // 3. Tape rollback on error in price_dated_cds_option.
    let guard = TapeScope::guard_with_capacity(4_096);
    let strike_tv = TapeScope::with_active(|t| t.input(0.015));
    let vol_tv = TapeScope::with_active(|t| t.input(0.30));
    let rec_tv = TapeScope::with_active(|t| t.input(0.40));
    let disc_tv = IsdaDiscount::Flat(FlatForwardCurve::new(eval, TapeVar::from_f64(0.035)));
    let credit_tv = SurvivalProbabilityCurve::new(eval, vec![5.0], vec![TapeVar::from_f64(0.03)]);
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        price_dated_cds_option(
            &cds_rebate,
            &DatedCdsOption {
                exercise,
                side: ProtectionSide::Seller,
                notional,
                strike: strike_tv,
                volatility: vol_tv,
                recovery: rec_tv,
                knocks_out: false,
            },
            &disc_tv,
            &credit_tv,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn ore_fixed_coupon_cds_swaption_parity_limits_and_ad() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};

    let eval = Date::from_ymd(2026, 8, 17).unwrap();
    let start = eval.add_days(184);
    let rule = DateGenerationRule::Cds2015;
    let end = cds_maturity(start, Period::Years(5), rule)
        .unwrap()
        .unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let fol = BusinessDayConvention::Following;
    let sched = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .convention(fol)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(rule)
        .try_build()
        .unwrap();
    let cds = DatedCds::try_new(
        &sched,
        &cal,
        fol,
        start,
        start.add_days(1),
        cal.try_advance(start, Period::Days(3), fol, false).unwrap(),
        true,
        false,
    )
    .unwrap();
    // Feeding the exact forward from a flat credit curve back as the strike
    // must recover the original hazard, including all of its derivatives.
    {
        type J = ql_ad::Jet1<ql_ad::Dual2<1>>;
        let c = J::from_f64;
        let h = J::variable(ql_ad::Dual2::variable(0.01, 0));
        let z = IsdaDiscount::Flat(FlatForwardCurve::new(eval, c(0.03)));
        let credit = SurvivalProbabilityCurve::try_new(eval, vec![6.], vec![h]).unwrap();
        let k = price_dated_isda_cds(
            &cds,
            ProtectionSide::Buyer,
            1.,
            c(0.),
            c(0.),
            c(0.4),
            &z,
            &credit,
        )
        .unwrap()
        .fair_spread
        .unwrap();
        let opt = DatedFixedCouponCdsOption {
            exercise: start,
            side: ProtectionSide::Buyer,
            notional: 1.,
            fixed_coupon: c(0.01),
            strike_spread: k,
            volatility: c(0.3),
            recovery: c(0.4),
            knocks_out: true,
        };
        let report = try_price_dated_fixed_coupon_cds_option(&cds, &opt, &z, &credit).unwrap();
        for err in [
            report.strike_implied_hazard - h,
            report.adjusted_strike_spread - k,
        ] {
            assert!(err.v.val.abs() < 1e-14);
            assert!(err.dv.val.abs() < 1e-12);
            assert!(err.dv.d1[0].abs() < 1e-11);
            assert!(err.dv.d2[0][0].abs() < 1e-10, "{err:?}");
        }
    }
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.03));
    let credit = SurvivalProbabilityCurve::new(eval, vec![2.0, 6.0], vec![0.025, 0.035]);
    let notional = 10_000_000.0;
    let t_e = (i64::from(start.days()) - i64::from(eval.days())) as f64 / 365.0;
    let df_e = discount.discount_factor(t_e);
    let q_e = credit.survival_probability(t_e);

    // 1. Payer-receiver parity, sigma -> 0 intrinsic parity, and par-strike equality across 100/500 bps.
    for fixed_coupon in [0.01_f64, 0.05_f64] {
        for strike_spread in [0.01_f64, 0.02, 0.05] {
            let payer_ko = try_price_dated_fixed_coupon_cds_option(
                &cds,
                &DatedFixedCouponCdsOption {
                    exercise: start,
                    side: ProtectionSide::Buyer,
                    notional,
                    fixed_coupon,
                    strike_spread,
                    volatility: 0.35,
                    recovery: 0.40,
                    knocks_out: true,
                },
                &discount,
                &credit,
            )
            .unwrap();
            let rec_ko = try_price_dated_fixed_coupon_cds_option(
                &cds,
                &DatedFixedCouponCdsOption {
                    exercise: start,
                    side: ProtectionSide::Seller,
                    notional,
                    fixed_coupon,
                    strike_spread,
                    volatility: 0.35,
                    recovery: 0.40,
                    knocks_out: true,
                },
                &discount,
                &credit,
            )
            .unwrap();
            let payer_nonko = try_price_dated_fixed_coupon_cds_option(
                &cds,
                &DatedFixedCouponCdsOption {
                    exercise: start,
                    side: ProtectionSide::Buyer,
                    notional,
                    fixed_coupon,
                    strike_spread,
                    volatility: 0.35,
                    recovery: 0.40,
                    knocks_out: false,
                },
                &discount,
                &credit,
            )
            .unwrap();

            // Exact payer-receiver parity: P_KO - R_KO = N * A_0 * (S_0 - K').
            let fwd = payer_ko.forward_spread.unwrap();
            let parity_rhs =
                notional * payer_ko.forward_risky_annuity * (fwd - payer_ko.adjusted_strike_spread);
            let upfront_parity_rhs = notional
                * (payer_ko.forward_risky_annuity * (fwd - fixed_coupon)
                    - df_e * q_e * payer_ko.strike_upfront_fraction);
            assert!((payer_ko.npv - rec_ko.npv - parity_rhs).abs() < 1e-7);
            assert!((parity_rhs - upfront_parity_rhs).abs() < 1e-8);
            assert!(
                (payer_nonko.npv - payer_ko.npv - payer_nonko.front_end_protection_npv).abs()
                    < 1e-10
            );
            assert_eq!(payer_ko.front_end_protection_npv, 0.0);
            assert_eq!(rec_ko.front_end_protection_npv, 0.0);

            // Zero-vol intrinsic parity.
            let payer_zv = try_price_dated_fixed_coupon_cds_option(
                &cds,
                &DatedFixedCouponCdsOption {
                    exercise: start,
                    side: ProtectionSide::Buyer,
                    notional,
                    fixed_coupon,
                    strike_spread,
                    volatility: 0.0,
                    recovery: 0.40,
                    knocks_out: true,
                },
                &discount,
                &credit,
            )
            .unwrap();
            let rec_zv = try_price_dated_fixed_coupon_cds_option(
                &cds,
                &DatedFixedCouponCdsOption {
                    exercise: start,
                    side: ProtectionSide::Seller,
                    notional,
                    fixed_coupon,
                    strike_spread,
                    volatility: 0.0,
                    recovery: 0.40,
                    knocks_out: true,
                },
                &discount,
                &credit,
            )
            .unwrap();
            assert!((payer_zv.npv - parity_rhs.max(0.0)).abs() < 1e-8);
            assert!((rec_zv.npv - (-parity_rhs).max(0.0)).abs() < 1e-8);

            // Equality with par-strike CDS option when fixed_coupon == strike_spread.
            if (fixed_coupon - strike_spread).abs() < 1e-15 {
                let par_opt = price_dated_cds_option(
                    &cds,
                    &DatedCdsOption {
                        exercise: start,
                        side: ProtectionSide::Buyer,
                        notional,
                        strike: strike_spread,
                        volatility: 0.35,
                        recovery: 0.40,
                        knocks_out: false,
                    },
                    &discount,
                    &credit,
                )
                .unwrap();
                assert!((payer_nonko.adjusted_strike_spread - strike_spread).abs() < 1e-15);
                assert!(payer_nonko.strike_upfront_fraction.abs() < 1e-15);
                assert!((payer_nonko.npv - par_opt.npv).abs() < 1e-10);
            }
        }
    }

    // 2. Dual and TapeVar AD parity vs central finite differences across strike, coupon, vol, recovery, hazard.
    let c0 = 0.01;
    let k0 = 0.022;
    let v0 = 0.35;
    let r0 = 0.40;
    let h0 = 0.025;
    let eval_f64 = |c: f64, k: f64, v: f64, r: f64, h: f64| {
        let cr = SurvivalProbabilityCurve::new(eval, vec![2.0, 6.0], vec![h, 0.035]);
        try_price_dated_fixed_coupon_cds_option(
            &cds,
            &DatedFixedCouponCdsOption {
                exercise: start,
                side: ProtectionSide::Buyer,
                notional,
                fixed_coupon: c,
                strike_spread: k,
                volatility: v,
                recovery: r,
                knocks_out: false,
            },
            &discount,
            &cr,
        )
        .unwrap()
        .npv
    };
    type D5 = Dual<5>;
    let disc_d = IsdaDiscount::Flat(FlatForwardCurve::new(eval, D5::from_value(0.03)));
    let cred_d = SurvivalProbabilityCurve::new(
        eval,
        vec![2.0, 6.0],
        vec![D5::variable(h0, 4), D5::from_value(0.035)],
    );
    let rep_d = try_price_dated_fixed_coupon_cds_option(
        &cds,
        &DatedFixedCouponCdsOption {
            exercise: start,
            side: ProtectionSide::Buyer,
            notional,
            fixed_coupon: D5::variable(c0, 0),
            strike_spread: D5::variable(k0, 1),
            volatility: D5::variable(v0, 2),
            recovery: D5::variable(r0, 3),
            knocks_out: false,
        },
        &disc_d,
        &cred_d,
    )
    .unwrap();
    let eps = 1e-6;
    let fd = [
        (eval_f64(c0 + eps, k0, v0, r0, h0) - eval_f64(c0 - eps, k0, v0, r0, h0)) / (2.0 * eps),
        (eval_f64(c0, k0 + eps, v0, r0, h0) - eval_f64(c0, k0 - eps, v0, r0, h0)) / (2.0 * eps),
        (eval_f64(c0, k0, v0 + eps, r0, h0) - eval_f64(c0, k0, v0 - eps, r0, h0)) / (2.0 * eps),
        (eval_f64(c0, k0, v0, r0 + eps, h0) - eval_f64(c0, k0, v0, r0 - eps, h0)) / (2.0 * eps),
        (eval_f64(c0, k0, v0, r0, h0 + eps) - eval_f64(c0, k0, v0, r0, h0 - eps)) / (2.0 * eps),
    ];
    for i in 0..5 {
        let scale = fd[i].abs().max(1.0);
        assert!(
            (rep_d.npv.d[i] - fd[i]).abs() <= 1e-5 * scale,
            "lane {i}: ad={} vs fd={}",
            rep_d.npv.d[i],
            fd[i]
        );
    }

    // TapeVar reverse-mode parity + rollback on error.
    let guard = TapeScope::guard_with_capacity(32_768);
    let c_tv = TapeScope::with_active(|t| t.input(c0));
    let k_tv = TapeScope::with_active(|t| t.input(k0));
    let v_tv = TapeScope::with_active(|t| t.input(v0));
    let r_tv = TapeScope::with_active(|t| t.input(r0));
    let h_tv = TapeScope::with_active(|t| t.input(h0));
    let disc_tv = IsdaDiscount::Flat(FlatForwardCurve::new(eval, TapeVar::from_f64(0.03)));
    let cred_tv =
        SurvivalProbabilityCurve::new(eval, vec![2.0, 6.0], vec![h_tv, TapeVar::from_f64(0.035)]);
    let rep_tv = try_price_dated_fixed_coupon_cds_option(
        &cds,
        &DatedFixedCouponCdsOption {
            exercise: start,
            side: ProtectionSide::Buyer,
            notional,
            fixed_coupon: c_tv,
            strike_spread: k_tv,
            volatility: v_tv,
            recovery: r_tv,
            knocks_out: false,
        },
        &disc_tv,
        &cred_tv,
    )
    .unwrap();
    let g = TapeScope::gradient_from(rep_tv.npv);
    for (idx, var) in [c_tv, k_tv, v_tv, r_tv, h_tv].into_iter().enumerate() {
        let scale = rep_d.npv.d[idx].abs().max(1.0);
        assert!((g.gradient(var) - rep_d.npv.d[idx]).abs() <= 1e-10 * scale);
    }
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_price_dated_fixed_coupon_cds_option(
            &cds,
            &DatedFixedCouponCdsOption {
                exercise: start,
                side: ProtectionSide::Buyer,
                notional,
                fixed_coupon: c_tv,
                strike_spread: k_tv,
                volatility: v_tv,
                recovery: TapeVar::from_f64(1.0),
                knocks_out: false,
            },
            &disc_tv,
            &cred_tv,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn asrf_capital_separates_expected_loss_and_finite_pool_recovery_risk() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let spec = GordyAsrfGranularitySpec {
        default_probability: c(0.025),
        loss_given_default: c(0.6),
        asset_correlation: c(0.18),
        confidence_level: c(0.999),
        granularity_adjustment: c(0.025),
        recovery_volatility: D::variable(0.12, 0),
    };
    // Differentiate the conditional variance expression in Gordy & Marrone (4)
    // at the 99.9th percentile, including severity risk only in default.
    let r = evaluate_gordy_asrf_granularity(&spec);
    assert_eq!(r.expected_loss.val, 0.015);
    assert!((r.unexpected_capital.val - 0.1270902596375942).abs() < 1e-15);
    assert!((r.economic_capital.val - 0.15664386702381256).abs() < 1e-15);
    assert!((r.economic_capital.d1[0] - 0.023056167422438233).abs() < 1e-15);
    assert!((r.economic_capital.d2[0][0] - 0.1921347285203186).abs() < 1e-15);
    assert!((r.tail_loss.val - r.economic_capital.val - r.expected_loss.val).abs() < 5e-17);

    let deterministic = evaluate_gordy_asrf_granularity(&GordyAsrfGranularitySpec {
        recovery_volatility: D::variable(0., 0),
        ..spec
    });
    let irb = evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment(
        &VasicekGordyAsrfIrbGranularitySpec {
            unconditional_pd: spec.default_probability,
            downturn_lgd: spec.loss_given_default,
            asset_correlation_rho: spec.asset_correlation,
            confidence_level_alpha: spec.confidence_level,
            effective_maturity_years_m: c(1.),
            herfindahl_concentration_index_h: spec.granularity_adjustment,
        },
    );
    assert_eq!(
        deterministic.economic_capital.val,
        irb.total_granularity_adjusted_capital.val
    );
    assert_eq!(deterministic.economic_capital.d1, [0.]);
    assert_eq!(deterministic.economic_capital.d2, r.economic_capital.d2);
    let granular = evaluate_gordy_asrf_granularity(&GordyAsrfGranularitySpec {
        granularity_adjustment: c(0.),
        ..spec
    });
    assert_eq!(
        granular.economic_capital.into_parts(),
        r.unexpected_capital.into_parts()
    );
}

#[test]
fn asrf_expansion_rejects_impossible_losses_and_restores_the_tape() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    let spec = GordyAsrfGranularitySpec {
        default_probability: 0.5,
        loss_given_default: 0.65,
        asset_correlation: 0.994,
        confidence_level: 0.999,
        granularity_adjustment: 0.015,
        recovery_volatility: 1e-215,
    };
    // Φ(x)/φ(x) overflows here, but the weighted correction is finite.
    let r = try_evaluate_gordy_asrf_granularity(&spec).unwrap();
    assert!((r.economic_capital - 0.32503248363410014).abs() < 5e-16);
    let active = GordyAsrfGranularitySpec {
        default_probability: Dual::from_value(0.01),
        loss_given_default: Dual::from_value(0.6),
        asset_correlation: Dual::from_value(1f64.next_down()),
        confidence_level: Dual::from_value(0.999),
        granularity_adjustment: Dual::<1>::variable(0., 0),
        recovery_volatility: Dual::from_value(0.12),
    };
    assert!(matches!(
        try_evaluate_gordy_asrf_granularity(&active),
        Err(TrancheError::Numerical)
    ));

    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.5));
    let c = TapeVar::from_f64;
    let concentrated = GordyAsrfGranularitySpec {
        default_probability: x,
        loss_given_default: c(0.45),
        asset_correlation: c(0.95),
        confidence_level: c(0.999),
        granularity_adjustment: c(0.05),
        recovery_volatility: c(0.1),
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        try_evaluate_gordy_asrf_granularity(&concentrated),
        Err(TrancheError::InconsistentLoss)
    ));
    assert!(
        evaluate_gordy_asrf_granularity(&concentrated)
            .tail_loss
            .val
            .is_nan()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn asrf_capital_has_no_losses_without_default_or_severity() {
    let base = GordyAsrfGranularitySpec {
        default_probability: 0.025,
        loss_given_default: 0.6,
        asset_correlation: 0.18,
        confidence_level: 0.999,
        granularity_adjustment: 0.025,
        recovery_volatility: 0.12,
    };
    for spec in [
        GordyAsrfGranularitySpec {
            default_probability: 0.,
            ..base
        },
        GordyAsrfGranularitySpec {
            loss_given_default: 0.,
            recovery_volatility: 0.,
            ..base
        },
    ] {
        assert_eq!(spec.validate(), Ok(()));
        let r = evaluate_gordy_asrf_granularity(&spec);
        assert_eq!(
            [
                r.expected_loss,
                r.unexpected_capital,
                r.economic_capital,
                r.tail_loss
            ],
            [0.; 4]
        );
    }
    let certain = evaluate_gordy_asrf_granularity(&GordyAsrfGranularitySpec {
        default_probability: 1.,
        recovery_volatility: 0.,
        ..base
    });
    assert_eq!([certain.economic_capital, certain.tail_loss], [0., 0.6]);
    let independent = evaluate_gordy_asrf_granularity(&GordyAsrfGranularitySpec {
        asset_correlation: 0.,
        granularity_adjustment: 0.,
        ..base
    });
    assert_eq!(
        [independent.economic_capital, independent.tail_loss],
        [0., 0.015]
    );
    for bad in [
        GordyAsrfGranularitySpec {
            granularity_adjustment: -0.02,
            ..base
        },
        GordyAsrfGranularitySpec {
            granularity_adjustment: 1.01,
            ..base
        },
        GordyAsrfGranularitySpec {
            confidence_level: 0.,
            ..base
        },
        GordyAsrfGranularitySpec {
            confidence_level: 1.,
            ..base
        },
        GordyAsrfGranularitySpec {
            asset_correlation: -0.1,
            ..base
        },
        GordyAsrfGranularitySpec {
            asset_correlation: 0.,
            ..base
        },
        GordyAsrfGranularitySpec {
            asset_correlation: 1.,
            ..base
        },
        GordyAsrfGranularitySpec {
            default_probability: 1.,
            ..base
        },
        GordyAsrfGranularitySpec {
            recovery_volatility: 0.5,
            ..base
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

#[test]
fn capital_sensitivity_validates_domains_and_ad_seeds() {
    use ql_ad::Dual;
    let bad_gordy = GordyAsrfGranularitySpec {
        default_probability: Dual::<1> {
            val: 0.02,
            d: [f64::NAN],
        },
        loss_given_default: Dual::from_value(0.45),
        asset_correlation: Dual::from_value(0.20),
        confidence_level: Dual::from_value(0.999),
        granularity_adjustment: Dual::from_value(0.01),
        recovery_volatility: Dual::from_value(0.10),
    };
    assert!(bad_gordy.validate().is_err());
    let c = Dual::from_value;
    let good = GordyAsrfGranularitySpec {
        default_probability: c(0.02),
        ..bad_gordy
    };
    assert!(good.validate().is_ok());
    for bad in [
        GordyAsrfGranularitySpec {
            default_probability: c(-0.02),
            ..good
        },
        GordyAsrfGranularitySpec {
            loss_given_default: c(1.1),
            ..good
        },
        GordyAsrfGranularitySpec {
            asset_correlation: c(1.01),
            ..good
        },
        GordyAsrfGranularitySpec {
            confidence_level: c(1.1),
            ..good
        },
        GordyAsrfGranularitySpec {
            recovery_volatility: c(-0.1),
            ..good
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

#[test]
fn fixed_coupon_at_par_preserves_zero_and_tiny_strikes_before_rounding_the_upfront() {
    let eval = Date::from_ymd(2026, 8, 17).unwrap();
    let exercise = eval.add_days(184);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let cds = DatedCdsBenchmark::standard(
        exercise,
        Period::Years(5),
        cal,
        DatedCdsQuote::ParSpread(0.),
    )
    .unwrap()
    .cds;
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.03));
    let credit = SurvivalProbabilityCurve::new(eval, vec![6.], vec![0.]);
    let price = |strike_spread, credit: &SurvivalProbabilityCurve| {
        try_price_dated_fixed_coupon_cds_option(
            &cds,
            &DatedFixedCouponCdsOption {
                exercise,
                side: ProtectionSide::Seller,
                notional: 1e9,
                fixed_coupon: 0.01,
                strike_spread,
                volatility: 0.35,
                recovery: 0.4,
                knocks_out: true,
            },
            &discount,
            credit,
        )
        .unwrap()
    };
    for strike in [0., 1e-100] {
        let h = price(strike, &credit).strike_implied_hazard;
        let matched = SurvivalProbabilityCurve::new(eval, vec![6.], vec![h]);
        let v = price(strike, &matched);
        assert_eq!(v.adjusted_strike_spread, strike);
        if strike == 0. {
            assert_eq!(v.npv, 0.);
        }
    }
}

#[test]
fn exercise_cuts_off_front_end_protection_even_on_contractual_start() {
    let date = Date::from_ymd(2025, 1, 3).unwrap();
    let exercise = date.add_days(30);
    let maturity = date.add_days(365);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let fol = BusinessDayConvention::Following;
    let schedule = ScheduleBuilder::new(date, maturity, Period::Years(1), cal.clone())
        .convention(fol)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(date, 0.));
    let curve = SurvivalProbabilityCurve::new(date, vec![2.], vec![0.1]);
    let instrument = |step| {
        DatedCds::try_new(
            &schedule,
            &cal,
            fol,
            date,
            step,
            exercise.add_days(3),
            true,
            false,
        )
        .unwrap()
    };
    let target = -600000. * (-0.1_f64).exp_m1();
    let running = DatedCdsOption {
        exercise,
        side: ProtectionSide::Buyer,
        notional: 1e6,
        strike: 0.,
        volatility: 0.2,
        recovery: 0.4,
        knocks_out: false,
    };
    let fixed = DatedFixedCouponCdsOption {
        exercise,
        side: ProtectionSide::Buyer,
        notional: 1e6,
        fixed_coupon: 0.,
        strike_spread: 0.,
        volatility: 0.2,
        recovery: 0.4,
        knocks_out: false,
    };
    for lag in [-1, 0, 1] {
        let cds = instrument(exercise.add_days(lag));
        let a = price_dated_cds_option(&cds, &running, &discount, &curve).unwrap();
        let b = try_price_dated_fixed_coupon_cds_option(&cds, &fixed, &discount, &curve).unwrap();
        assert!((a.npv - target).abs() < 1e-9, "{lag}: {a:?}");
        assert_eq!(a.npv, b.npv);
    }
    // The final payment is adjusted from Saturday to Monday, but no
    // credit protection remains to buy after the Saturday close.
    let cds = instrument(exercise);
    assert_eq!(cds.first_payment_date(), maturity.add_days(2));
    for e in [maturity, maturity.add_days(1)] {
        assert!(matches!(
            price_dated_cds_option(
                &cds,
                &DatedCdsOption {
                    exercise: e,
                    ..running
                },
                &discount,
                &curve
            ),
            Err(CreditError::InvalidInput)
        ));
        assert!(matches!(
            try_price_dated_fixed_coupon_cds_option(
                &cds,
                &DatedFixedCouponCdsOption {
                    exercise: e,
                    ..fixed
                },
                &discount,
                &curve
            ),
            Err(CreditError::InvalidInput)
        ));
    }
}
