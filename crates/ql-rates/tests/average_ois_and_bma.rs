use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_instruments::SwapType;
use ql_models::IrLgm1fParametrization;
use ql_rates::{
    AverageOisBmaError, AverageOisConvexityModel, AverageOisFixedCoupon, AverageOisOvernightCoupon,
    DatedAverageOis, DatedFixedBmaSwap, FixedBmaFixedCoupon, FixedBmaFloatingCoupon,
    bma_weekly_resets,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::collections::BTreeMap;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

// =============================================================================
// 1. DatedAverageOis: Arithmetic Formula, Rate Cutoff, Fixings, Convexity & AD
// =============================================================================

#[test]
fn average_ois_exact_arithmetic_formula_rate_cutoff_and_historical_fixings() {
    let as_of = d(2025, 3, 19); // Wednesday inside a 10-day coupon period
    let start = d(2025, 3, 13); // Thursday
    let end = d(2025, 3, 27); // Thursday (10 business days, 14 calendar days)
    let cal = BitsetCalendar::weekends_only();
    let dc = DayCounter::Act360;
    let notional = 10_000_000.0;
    let gearing = 1.1;
    let spread = 0.0015;
    let tau = dc.year_fraction(start, end, None, None);

    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.048, dc.clone());
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.045, dc.clone());

    let mut fixings = BTreeMap::new();
    fixings.insert(d(2025, 3, 13), 0.0500); // Thu (1 day)
    fixings.insert(d(2025, 3, 14), 0.0520); // Fri (3 days across weekend!)
    fixings.insert(d(2025, 3, 17), 0.0510); // Mon (1 day)
    fixings.insert(d(2025, 3, 18), 0.0490); // Tue (1 day)
    fixings.insert(d(2025, 3, 19), 0.0485); // Wed == as_of (1 day, optional but supplied)

    let make_swap = |cutoff: usize, fixed_rate: f64, swap_type: SwapType| {
        DatedAverageOis::new(
            swap_type,
            vec![AverageOisFixedCoupon {
                accrual_start: start,
                accrual_end: end,
                payment_date: end,
                notional,
                fixed_rate,
                accrual_fraction: tau,
            }],
            vec![AverageOisOvernightCoupon {
                accrual_start: start,
                accrual_end: end,
                payment_date: end,
                notional,
                gearing,
                spread,
                accrual_fraction: tau,
                rate_cutoff: cutoff,
            }],
            dc.clone(),
        )
        .unwrap()
    };

    // Missing historical fixing < as_of must error with MissingFixing.
    let swap0 = make_swap(0, 0.05, SwapType::Payer);
    let miss_err = swap0
        .evaluate_discounting(as_of, &cal, &fwd, &disc, &dc, |dt| {
            if dt == d(2025, 3, 14) {
                None
            } else {
                fixings.get(&dt).copied()
            }
        })
        .unwrap_err();
    assert!(matches!(miss_err, AverageOisBmaError::MissingFixing(dt) if dt == d(2025, 3, 14)));

    // Exact hand calculation for rate_cutoff = 0 and rate_cutoff = 3.
    let biz_days = [
        d(2025, 3, 13),
        d(2025, 3, 14),
        d(2025, 3, 17),
        d(2025, 3, 18),
        d(2025, 3, 19),
        d(2025, 3, 20),
        d(2025, 3, 21),
        d(2025, 3, 24),
        d(2025, 3, 25),
        d(2025, 3, 26),
        d(2025, 3, 27),
    ];
    let proj_rate = |d0: Date, d1: Date| -> f64 {
        let t0 = dc.year_fraction(as_of, d0, None, None);
        let t1 = dc.year_fraction(as_of, d1, None, None);
        let dj = dc.year_fraction(d0, d1, None, None);
        (fwd.discount_factor(t0) / fwd.discount_factor(t1) - 1.0) / dj
    };

    for cutoff in [0usize, 3usize] {
        let swap = make_swap(cutoff, 0.05, SwapType::Payer);
        let val = swap
            .evaluate_discounting(as_of, &cal, &fwd, &disc, &dc, |dt| {
                fixings.get(&dt).copied()
            })
            .unwrap();
        let cval = &val.coupon_valuations[0];

        let n_p = biz_days.len() - 1;
        let lock_idx = n_p - 1 - cutoff;
        let mut raw_rates = Vec::with_capacity(n_p);
        let mut weights = Vec::with_capacity(n_p);
        for j in 0..n_p {
            let (d0, d1) = (biz_days[j], biz_days[j + 1]);
            weights.push(dc.year_fraction(d0, d1, None, None));
            let r = fixings
                .get(&d0)
                .copied()
                .unwrap_or_else(|| proj_rate(d0, d1));
            raw_rates.push(r);
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for j in 0..n_p {
            let rj = if j > lock_idx {
                raw_rates[lock_idx]
            } else {
                raw_rates[j]
            };
            num += weights[j] * rj;
            den += weights[j];
        }
        let exp_avg = num / den;
        let exp_cpn_rate = gearing * exp_avg + spread;
        let df_pay = disc.discount_factor(dc.year_fraction(as_of, end, None, None));

        assert!((cval.arithmetic_average_rate - exp_avg).abs() < 1e-14);
        assert!((cval.coupon_rate - exp_cpn_rate).abs() < 1e-14);
        assert!((cval.npv - notional * tau * exp_cpn_rate * df_pay).abs() < 1e-8);
        assert_eq!(cval.sub_periods, n_p);
        assert_eq!(cval.locked_out_periods, cutoff);
        assert!((val.npv - (val.fixed_leg_npv + val.overnight_leg_npv)).abs() < 1e-10);

        // Fair fixed rate and fair overnight spread zero out NPV exactly (even with gearing != 1).
        let fair_k = val.fair_fixed_rate.unwrap();
        let par_k_swap = make_swap(cutoff, fair_k, SwapType::Payer);
        let par_k_npv = par_k_swap
            .npv(as_of, &cal, &fwd, &disc, &dc, None, |dt| {
                fixings.get(&dt).copied()
            })
            .unwrap();
        assert!(par_k_npv.abs() < 1e-8);

        let fair_s = val.fair_overnight_spread.unwrap();
        let mut par_s_swap = make_swap(cutoff, 0.05, SwapType::Payer);
        par_s_swap.overnight_coupons[0].spread = fair_s;
        assert!(
            par_s_swap
                .npv(as_of, &cal, &fwd, &disc, &dc, None, |dt| fixings
                    .get(&dt)
                    .copied())
                .unwrap()
                .abs()
                < 1e-8
        );

        // Payer == -Receiver.
        let recv = make_swap(cutoff, 0.05, SwapType::Receiver);
        let rval = recv
            .evaluate_discounting(as_of, &cal, &fwd, &disc, &dc, |dt| {
                fixings.get(&dt).copied()
            })
            .unwrap();
        assert!((val.npv + rval.npv).abs() < 1e-10);
        assert!((val.fixed_leg_npv + rval.fixed_leg_npv).abs() < 1e-10);
        assert!((val.overnight_leg_npv + rval.overnight_leg_npv).abs() < 1e-10);
    }

    // rate_cutoff >= n_p must fail cleanly.
    let bad_cut = make_swap(10, 0.05, SwapType::Payer);
    assert!(
        bad_cut
            .evaluate_discounting(as_of, &cal, &fwd, &disc, &dc, |dt| fixings
                .get(&dt)
                .copied())
            .is_err()
    );
}

#[test]
fn average_ois_hull_white_and_lgm1f_convexity_match_analytic_ho_lee_limit() {
    // Use null_calendar so daily weights are uniform 1/365 and compare against exact Ho-Lee limit:
    //   delta_avg = -(sigma^2 / 6) * (T_e - T_s) * (T_e + 2 * T_s)   (for r -> 0, kappa -> 0).
    let as_of = d(2025, 1, 1);
    let start = d(2026, 1, 1); // T_s = 1.0
    let end = d(2027, 1, 1); // T_e = 2.0
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;
    let tau = dc.year_fraction(start, end, None, None);

    let swap = DatedAverageOis::new(
        SwapType::Payer,
        vec![AverageOisFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: 10_000_000.0,
            fixed_rate: 0.03,
            accrual_fraction: tau,
        }],
        vec![AverageOisOvernightCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: 10_000_000.0,
            gearing: 1.0,
            spread: 0.0,
            accrual_fraction: tau,
            rate_cutoff: 0,
        }],
        dc.clone(),
    )
    .unwrap();

    // 1. Zero-vol limit equals pure discounting identically.
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.03, dc.clone());
    let base = swap
        .evaluate_discounting(as_of, &cal, &disc, &disc, &dc, |_| None)
        .unwrap();
    let zero_vol = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: 0.05,
        volatility: 0.0,
    };
    let val_zv = swap
        .evaluate(as_of, &cal, &disc, &disc, &dc, Some(&zero_vol), |_| None)
        .unwrap();
    assert!((val_zv.npv - base.npv).abs() < 1e-13);
    assert_eq!(val_zv.convexity_adjustment_npv, 0.0);

    // 2. HullWhite1F matches IrLgm1fParametrization::from_hull_white_constant identically.
    let kappa = 0.04;
    let sigma = 0.015;
    let hw = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: kappa,
        volatility: sigma,
    };
    let lgm = AverageOisConvexityModel::Lgm1F(
        IrLgm1fParametrization::from_hull_white_constant(kappa, sigma).unwrap(),
    );
    let val_hw = swap
        .evaluate(as_of, &cal, &disc, &disc, &dc, Some(&hw), |_| None)
        .unwrap();
    let val_lgm = swap
        .evaluate(as_of, &cal, &disc, &disc, &dc, Some(&lgm), |_| None)
        .unwrap();
    assert!((val_hw.npv - val_lgm.npv).abs() < 1e-12);
    assert!(val_hw.coupon_valuations[0].convexity_adjustment_rate < 0.0);
    assert!(val_hw.convexity_adjustment_npv < 0.0);

    // Higher vol produces strictly larger negative convexity adjustment.
    let hw_hi = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: kappa,
        volatility: 2.0 * sigma,
    };
    let val_hi = swap
        .evaluate(as_of, &cal, &disc, &disc, &dc, Some(&hw_hi), |_| None)
        .unwrap();
    assert!(val_hi.convexity_adjustment_npv < val_hw.convexity_adjustment_npv);

    // 3. Ho-Lee (kappa -> 0, flat r = 0) analytic check:
    //    exact continuous limit = -(sigma^2 / 6) * (T_e - T_s) * (T_e + 2 T_s).
    let flat0 = FlatForwardCurve::with_day_counter(as_of, 0.0, dc.clone());
    let hl = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: 0.0,
        volatility: sigma,
    };
    let val_hl = swap
        .evaluate(as_of, &cal, &flat0, &flat0, &dc, Some(&hl), |_| None)
        .unwrap();
    let ts = dc.year_fraction(as_of, start, None, None);
    let te = dc.year_fraction(as_of, end, None, None);
    let analytic = -(sigma * sigma / 6.0) * (te - ts) * (te + 2.0 * ts);
    let numeric = val_hl.coupon_valuations[0].convexity_adjustment_rate;
    let rel_err = (numeric - analytic).abs() / analytic.abs();
    assert!(
        rel_err < 5e-3,
        "Ho-Lee daily discretization numeric={numeric:.8e} vs analytic={analytic:.8e} (rel={rel_err:.4e})"
    );
}

#[test]
fn average_ois_exact_ad_dual_dual2_and_tapevar_with_convexity() {
    let as_of = d(2025, 3, 20);
    let start = d(2025, 6, 20);
    let end = d(2025, 9, 20);
    let cal = BitsetCalendar::weekends_only();
    let dc = DayCounter::Act360;
    let tau = dc.year_fraction(start, end, None, None);

    let eval_f64 = |r: f64, k_fix: f64, kappa: f64, sigma: f64| -> (f64, f64) {
        let crv = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
        let swap = DatedAverageOis::new(
            SwapType::Payer,
            vec![AverageOisFixedCoupon {
                accrual_start: start,
                accrual_end: end,
                payment_date: end,
                notional: 10_000_000.0,
                fixed_rate: k_fix,
                accrual_fraction: tau,
            }],
            vec![AverageOisOvernightCoupon {
                accrual_start: start,
                accrual_end: end,
                payment_date: end,
                notional: 10_000_000.0,
                gearing: 1.0,
                spread: 0.001,
                accrual_fraction: tau,
                rate_cutoff: 2,
            }],
            dc.clone(),
        )
        .unwrap();
        let hw = AverageOisConvexityModel::HullWhite1F {
            mean_reversion: kappa,
            volatility: sigma,
        };
        let v = swap
            .evaluate(as_of, &cal, &crv, &crv, &dc, Some(&hw), |_| None)
            .unwrap();
        (v.npv, v.fair_fixed_rate.unwrap())
    };

    let (r0, k0, kap0, sig0) = (0.042, 0.040, 0.05, 0.014);
    let eps = 1e-6;
    let (v0, _) = eval_f64(r0, k0, kap0, sig0);
    let fd_r =
        (eval_f64(r0 + eps, k0, kap0, sig0).0 - eval_f64(r0 - eps, k0, kap0, sig0).0) / (2.0 * eps);
    let fd_k =
        (eval_f64(r0, k0 + eps, kap0, sig0).0 - eval_f64(r0, k0 - eps, kap0, sig0).0) / (2.0 * eps);
    let fd_kap =
        (eval_f64(r0, k0, kap0 + eps, sig0).0 - eval_f64(r0, k0, kap0 - eps, sig0).0) / (2.0 * eps);
    let fd_sig =
        (eval_f64(r0, k0, kap0, sig0 + eps).0 - eval_f64(r0, k0, kap0, sig0 - eps).0) / (2.0 * eps);
    let fd_sig2 = (eval_f64(r0, k0, kap0, sig0 + eps).0 - 2.0 * v0
        + eval_f64(r0, k0, kap0, sig0 - eps).0)
        / (eps * eps);

    // Dual<4>
    let r_d = Dual::<4>::variable(r0, 0);
    let k_d = Dual::<4>::variable(k0, 1);
    let kap_d = Dual::<4>::variable(kap0, 2);
    let sig_d = Dual::<4>::variable(sig0, 3);
    let crv_d = FlatForwardCurve::with_day_counter(as_of, r_d, dc.clone());
    let swap_d = DatedAverageOis::new(
        SwapType::Payer,
        vec![AverageOisFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual::<4>::from_f64(10_000_000.0),
            fixed_rate: k_d,
            accrual_fraction: tau,
        }],
        vec![AverageOisOvernightCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual::<4>::from_f64(10_000_000.0),
            gearing: Dual::<4>::one(),
            spread: Dual::<4>::from_f64(0.001),
            accrual_fraction: tau,
            rate_cutoff: 2,
        }],
        dc.clone(),
    )
    .unwrap();
    let hw_d = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: kap_d,
        volatility: sig_d,
    };
    let val_d = swap_d
        .evaluate(as_of, &cal, &crv_d, &crv_d, &dc, Some(&hw_d), |_| None)
        .unwrap();
    assert!((val_d.npv.d[0] - fd_r).abs() / fd_r.abs() < 1e-6);
    assert!((val_d.npv.d[1] - fd_k).abs() / fd_k.abs() < 1e-6);
    assert!((val_d.npv.d[2] - fd_kap).abs() / fd_kap.abs().max(1e-4) < 1e-5);
    assert!((val_d.npv.d[3] - fd_sig).abs() / fd_sig.abs().max(1e-4) < 1e-5);

    // Dual2<1> second derivative wrt volatility
    let sig_d2 = Dual2::<1>::variable(sig0, 0);
    let crv_d2 = FlatForwardCurve::with_day_counter(as_of, Dual2::<1>::from_f64(r0), dc.clone());
    let swap_d2 = DatedAverageOis::new(
        SwapType::Payer,
        vec![AverageOisFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual2::<1>::from_f64(10_000_000.0),
            fixed_rate: Dual2::<1>::from_f64(k0),
            accrual_fraction: tau,
        }],
        vec![AverageOisOvernightCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual2::<1>::from_f64(10_000_000.0),
            gearing: Dual2::<1>::one(),
            spread: Dual2::<1>::from_f64(0.001),
            accrual_fraction: tau,
            rate_cutoff: 2,
        }],
        dc.clone(),
    )
    .unwrap();
    let hw_d2 = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: Dual2::<1>::from_f64(kap0),
        volatility: sig_d2,
    };
    let val_d2 = swap_d2
        .evaluate(as_of, &cal, &crv_d2, &crv_d2, &dc, Some(&hw_d2), |_| None)
        .unwrap();
    assert!((val_d2.npv.d2[0][0] - fd_sig2).abs() / fd_sig2.abs().max(1.0) < 1e-4);

    // TapeVar with rollback_on_err check & tape.clear()
    let guard = TapeScope::guard_with_capacity(65_536);
    let (r_t, k_t, kap_t, sig_t) =
        TapeScope::with_active(|t| (t.input(r0), t.input(k0), t.input(kap0), t.input(sig0)));
    let crv_t = FlatForwardCurve::with_day_counter(as_of, r_t, dc.clone());
    let swap_t = DatedAverageOis::new(
        SwapType::Payer,
        vec![AverageOisFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: TapeVar::from_f64(10_000_000.0),
            fixed_rate: k_t,
            accrual_fraction: tau,
        }],
        vec![AverageOisOvernightCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: TapeVar::from_f64(10_000_000.0),
            gearing: TapeVar::one(),
            spread: TapeVar::from_f64(0.001),
            accrual_fraction: tau,
            rate_cutoff: 2,
        }],
        dc.clone(),
    )
    .unwrap();

    // Invalid negative volatility rolls back the tape cleanly.
    let len0 = TapeScope::with_active(|t| t.len());
    let bad_hw = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: kap_t,
        volatility: TapeVar::from_f64(-0.01),
    };
    assert!(
        swap_t
            .evaluate(as_of, &cal, &crv_t, &crv_t, &dc, Some(&bad_hw), |_| None)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    let hw_t = AverageOisConvexityModel::HullWhite1F {
        mean_reversion: kap_t,
        volatility: sig_t,
    };
    let val_t = swap_t
        .evaluate(as_of, &cal, &crv_t, &crv_t, &dc, Some(&hw_t), |_| None)
        .unwrap();
    let adj = TapeScope::gradient_from(val_t.npv);
    assert!((adj.gradient(r_t) - fd_r).abs() / fd_r.abs() < 1e-6);
    assert!((adj.gradient(k_t) - fd_k).abs() / fd_k.abs() < 1e-6);
    assert!((adj.gradient(kap_t) - fd_kap).abs() / fd_kap.abs().max(1e-4) < 1e-5);
    assert!((adj.gradient(sig_t) - fd_sig).abs() / fd_sig.abs().max(1e-4) < 1e-5);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

// =============================================================================
// 2. DatedFixedBmaSwap: SIFMA Weekly Resets, Day-Weighting, Ratio & AD
// =============================================================================

#[test]
fn bma_weekly_resets_reject_unrepresentable_thursday_boundaries() {
    let cal = BitsetCalendar::weekends_only();
    for (start, end) in [
        (Date::MAX.add_days(-1), Date::MAX),
        (Date::from_days(i32::MIN), Date::from_days(i32::MIN + 1)),
    ] {
        assert!(matches!(
            bma_weekly_resets(start, end, &cal),
            Err(AverageOisBmaError::Calendar(ql_time::TimeError::OutOfRange))
        ));
    }
}

#[test]
fn bma_weekly_resets_thursday_boundaries_holiday_adjustment_and_exact_day_sum() {
    // Include a Wednesday holiday (2025-07-02) to verify Preceding adjustment to Tuesday 2025-07-01.
    let mut cal = BitsetCalendar::weekends_only();
    let wed_hol = d(2025, 7, 2); // Wednesday
    cal.add_holiday(wed_hol).unwrap();

    // Check every weekday start offset over a 91-day irregular stub period.
    for offset in 0..7 {
        let start = Date::from_days(d(2025, 6, 15).days() + offset);
        let end = Date::from_days(start.days() + 91);
        let resets = bma_weekly_resets(start, end, &cal).unwrap();
        assert!(!resets.is_empty());

        let total_days: u32 = resets.iter().map(|r| r.weight_days).sum();
        assert_eq!(total_days, (end.days() - start.days()) as u32);
        assert_eq!(resets.first().unwrap().accrual_start, start);
        assert_eq!(resets.last().unwrap().accrual_end, end);

        for (i, r) in resets.iter().enumerate() {
            // Every unclipped effective_start is Thursday (EPOCH day 0 is Thursday) and spans 7 days.
            assert_eq!(r.effective_start.days().rem_euclid(7), 0);
            assert_eq!(r.effective_end.days() - r.effective_start.days(), 7);
            assert_eq!(
                r.weight_days,
                (r.accrual_end.days() - r.accrual_start.days()) as u32
            );
            assert!(r.fixing_date < r.effective_start);
            assert!(cal.is_business_day(r.fixing_date));
            if r.effective_start == d(2025, 7, 3) {
                assert_eq!(r.fixing_date, d(2025, 7, 1)); // Preceding from Wednesday holiday
            }
            if i > 0 {
                assert_eq!(r.accrual_start, resets[i - 1].accrual_end);
            }
        }
    }
}

#[test]
fn fixed_bma_swap_day_weighted_formula_fixings_implied_ratio_and_identities() {
    let as_of = d(2025, 4, 15);
    let start = d(2025, 4, 1);
    let mat = d(2026, 4, 1);
    let cal = BitsetCalendar::weekends_only();
    let dc_fix = DayCounter::Thirty360(ql_time::Thirty360Convention::Us);
    let dc_bma = DayCounter::ActActIsda;
    let clock = DayCounter::Act365Fixed;

    let fixed_sched = ScheduleBuilder::new(start, mat, Period::Months(6), cal.clone().into())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Forward)
        .build();
    let bma_sched = ScheduleBuilder::new(start, mat, Period::Months(3), cal.clone().into())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Forward)
        .build();

    // Taxable SOFR/OIS curve at 5.00%, BMA tax-exempt forward curve at 3.50% (exact 70% ratio).
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.0500, clock.clone());
    let bma_fwd = FlatForwardCurve::with_day_counter(as_of, 0.0350, clock.clone());

    // Supply historical BMA fixings for the weekly resets on/before as_of = 2025-04-15.
    let first_resets = bma_weekly_resets(bma_sched.dates()[0], bma_sched.dates()[1], &cal).unwrap();
    let mut hist = BTreeMap::new();
    for (k, r) in first_resets.iter().enumerate() {
        if r.fixing_date <= as_of {
            hist.insert(r.fixing_date, 0.0340 + 0.0005 * k as f64);
        }
    }

    let swap = DatedFixedBmaSwap::from_schedules(
        SwapType::Payer,
        10_000_000.0,
        &fixed_sched,
        0.0360,
        &dc_fix,
        &cal,
        BusinessDayConvention::ModifiedFollowing,
        &bma_sched,
        &dc_bma,
        clock.clone(),
        &cal,
        BusinessDayConvention::ModifiedFollowing,
        1.0,
        0.0,
    )
    .unwrap();

    // Missing historical fixing < as_of must error with MissingFixing.
    let first_hist_date = *hist.keys().next().unwrap();
    let miss = swap
        .evaluate(as_of, &cal, &bma_fwd, &disc, &clock, |dt| {
            if dt == first_hist_date {
                None
            } else {
                hist.get(&dt).copied()
            }
        })
        .unwrap_err();
    assert!(matches!(miss, AverageOisBmaError::MissingFixing(dt) if dt == first_hist_date));

    let val = swap
        .evaluate(as_of, &cal, &bma_fwd, &disc, &clock, |dt| {
            hist.get(&dt).copied()
        })
        .unwrap();

    // Hand-verify first quarterly BMA coupon day-weighted average.
    let mut num = 0.0;
    let mut den = 0.0;
    for r in &first_resets {
        let rate = if let Some(&f) = hist.get(&r.fixing_date) {
            f
        } else {
            let t0 = clock.year_fraction(as_of, r.effective_start, None, None);
            let t1 = clock.year_fraction(as_of, r.effective_end, None, None);
            let tau_w = clock.year_fraction(r.effective_start, r.effective_end, None, None);
            (bma_fwd.discount_factor(t0) / bma_fwd.discount_factor(t1) - 1.0) / tau_w
        };
        num += f64::from(r.weight_days) * rate;
        den += f64::from(r.weight_days);
    }
    let exp_avg = num / den;
    assert!((val.coupon_valuations[0].bma_average_rate - exp_avg).abs() < 1e-14);
    assert_eq!(val.coupon_valuations[0].known_fixings, hist.len());

    // Verify swap identities & forwarding methods.
    assert!((val.npv - (val.fixed_leg_npv + val.bma_leg_npv)).abs() < 1e-10);
    assert!(
        (swap
            .npv(as_of, &cal, &bma_fwd, &disc, &clock, |dt| hist
                .get(&dt)
                .copied())
            .unwrap()
            - val.npv)
            .abs()
            < 1e-12
    );
    assert!(
        (swap
            .bma_leg_npv(as_of, &cal, &bma_fwd, &disc, &clock, |dt| hist
                .get(&dt)
                .copied())
            .unwrap()
            - val.bma_leg_npv)
            .abs()
            < 1e-12
    );
    assert!(
        (swap
            .fixed_leg_npv(as_of, &cal, &bma_fwd, &disc, &clock, |dt| hist
                .get(&dt)
                .copied())
            .unwrap()
            - val.fixed_leg_npv)
            .abs()
            < 1e-12
    );

    // Fair fixed rate zeroes NPV exactly.
    let fair_k = val.fair_fixed_rate.unwrap();
    let mut par = swap.clone();
    for c in &mut par.fixed_coupons {
        c.fixed_rate = fair_k;
    }
    assert!(
        par.npv(as_of, &cal, &bma_fwd, &disc, &clock, |dt| hist
            .get(&dt)
            .copied())
            .unwrap()
            .abs()
            < 1e-8
    );

    // Forward-starting quarterly Fixed-vs-BMA swap on 3.50% BMA vs 5.00% taxable curve:
    // weekly simple 3.50% / quarterly simple 5.00% matches analytic ratio to < 1e-12 (~0.696).
    let fwd_bma_sched = ScheduleBuilder::new(
        d(2025, 7, 1),
        d(2026, 7, 1),
        Period::Months(3),
        cal.clone().into(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let fwd_fix_sched = ScheduleBuilder::new(
        d(2025, 7, 1),
        d(2026, 7, 1),
        Period::Months(6),
        cal.clone().into(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let fwd_swap = DatedFixedBmaSwap::from_schedules(
        SwapType::Payer,
        10_000_000.0,
        &fwd_fix_sched,
        0.035,
        &clock,
        &cal,
        BusinessDayConvention::Unadjusted,
        &fwd_bma_sched,
        &clock,
        clock.clone(),
        &cal,
        BusinessDayConvention::Unadjusted,
        1.0,
        0.0,
    )
    .unwrap();
    let fwd_val = fwd_swap
        .evaluate(as_of, &cal, &bma_fwd, &disc, &clock, |_| None)
        .unwrap();
    let ratio = fwd_val.implied_bma_ratio.unwrap();
    let exp_ratio_approx =
        ((0.035_f64 * 7.0 / 365.0).exp_m1() / (7.0 / 365.0)) / ((0.050_f64 * 0.25).exp_m1() / 0.25);
    assert!(
        (ratio - exp_ratio_approx).abs() < 5e-4,
        "implied_bma_ratio={ratio} vs exp={exp_ratio_approx}"
    );
    assert!(
        (ratio - fwd_val.fair_fixed_rate.unwrap() / fwd_val.taxable_fair_fixed_rate.unwrap()).abs()
            < 1e-14
    );

    // On a single 1-week Thu-to-Thu coupon with identical BMA and taxable curve, implied_bma_ratio == 1.0 identically.
    let one_week = DatedFixedBmaSwap::new(
        SwapType::Payer,
        vec![FixedBmaFixedCoupon {
            accrual_start: d(2025, 7, 3),
            accrual_end: d(2025, 7, 10),
            payment_date: d(2025, 7, 10),
            notional: 10_000_000.0,
            fixed_rate: 0.05,
            accrual_fraction: 7.0 / 365.0,
        }],
        vec![FixedBmaFloatingCoupon {
            accrual_start: d(2025, 7, 3),
            accrual_end: d(2025, 7, 10),
            payment_date: d(2025, 7, 10),
            notional: 10_000_000.0,
            gearing: 1.0,
            spread: 0.0,
            accrual_fraction: 7.0 / 365.0,
        }],
        clock.clone(),
    )
    .unwrap();
    let ratio_id = one_week
        .implied_bma_ratio(as_of, &cal, &disc, &disc, &clock, |_| None)
        .unwrap()
        .unwrap();
    assert!((ratio_id - 1.0).abs() < 1e-14);

    // Zero taxable curve yields implied_bma_ratio == None.
    let zero_crv = FlatForwardCurve::with_day_counter(as_of, 0.0, clock.clone());
    let val_z = fwd_swap
        .evaluate_with_taxable_curve(as_of, &cal, &bma_fwd, &disc, &zero_crv, &clock, |_| None)
        .unwrap();
    assert_eq!(val_z.implied_bma_ratio, None);
}

#[test]
fn fixed_bma_swap_exact_ad_dual_dual2_and_tapevar() {
    let as_of = d(2025, 3, 20);
    let start = d(2025, 6, 20);
    let end = d(2025, 12, 20);
    let cal = BitsetCalendar::weekends_only();
    let clock = DayCounter::Act365Fixed;
    let tau = clock.year_fraction(start, end, None, None);

    let eval_f64 = |r_bma: f64, r_disc: f64, k_fix: f64| -> (f64, f64) {
        let bma_c = FlatForwardCurve::with_day_counter(as_of, r_bma, clock.clone());
        let disc_c = FlatForwardCurve::with_day_counter(as_of, r_disc, clock.clone());
        let swap = DatedFixedBmaSwap::new(
            SwapType::Payer,
            vec![FixedBmaFixedCoupon {
                accrual_start: start,
                accrual_end: end,
                payment_date: end,
                notional: 10_000_000.0,
                fixed_rate: k_fix,
                accrual_fraction: tau,
            }],
            vec![FixedBmaFloatingCoupon {
                accrual_start: start,
                accrual_end: end,
                payment_date: end,
                notional: 10_000_000.0,
                gearing: 1.0,
                spread: 0.0005,
                accrual_fraction: tau,
            }],
            clock.clone(),
        )
        .unwrap();
        let v = swap
            .evaluate(as_of, &cal, &bma_c, &disc_c, &clock, |_| None)
            .unwrap();
        (v.npv, v.implied_bma_ratio.unwrap())
    };

    let (rb0, rd0, k0) = (0.032, 0.046, 0.034);
    let eps = 1e-6;
    let (n0, rat0) = eval_f64(rb0, rd0, k0);
    let fd_n_rb = (eval_f64(rb0 + eps, rd0, k0).0 - eval_f64(rb0 - eps, rd0, k0).0) / (2.0 * eps);
    let fd_n_rd = (eval_f64(rb0, rd0 + eps, k0).0 - eval_f64(rb0, rd0 - eps, k0).0) / (2.0 * eps);
    let fd_n_k = (eval_f64(rb0, rd0, k0 + eps).0 - eval_f64(rb0, rd0, k0 - eps).0) / (2.0 * eps);
    let fd_rat_rb = (eval_f64(rb0 + eps, rd0, k0).1 - eval_f64(rb0 - eps, rd0, k0).1) / (2.0 * eps);
    let eps2 = 1e-4;
    let fd_n_rb2 = (eval_f64(rb0 + eps2, rd0, k0).0 - 2.0 * n0 + eval_f64(rb0 - eps2, rd0, k0).0)
        / (eps2 * eps2);

    // Dual<3>
    let rb_d = Dual::<3>::variable(rb0, 0);
    let rd_d = Dual::<3>::variable(rd0, 1);
    let k_d = Dual::<3>::variable(k0, 2);
    let bma_d = FlatForwardCurve::with_day_counter(as_of, rb_d, clock.clone());
    let disc_d = FlatForwardCurve::with_day_counter(as_of, rd_d, clock.clone());
    let swap_d = DatedFixedBmaSwap::new(
        SwapType::Payer,
        vec![FixedBmaFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual::<3>::from_f64(10_000_000.0),
            fixed_rate: k_d,
            accrual_fraction: tau,
        }],
        vec![FixedBmaFloatingCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual::<3>::from_f64(10_000_000.0),
            gearing: Dual::<3>::one(),
            spread: Dual::<3>::from_f64(0.0005),
            accrual_fraction: tau,
        }],
        clock.clone(),
    )
    .unwrap();
    let val_d = swap_d
        .evaluate(as_of, &cal, &bma_d, &disc_d, &clock, |_| None)
        .unwrap();
    assert!(
        (val_d.npv.val - n0).abs() < 1e-10,
        "dual val={} vs f64 n0={}",
        val_d.npv.val,
        n0
    );
    assert!((val_d.implied_bma_ratio.unwrap().val - rat0).abs() < 1e-14);
    assert!((val_d.npv.d[0] - fd_n_rb).abs() / fd_n_rb.abs() < 1e-6);
    assert!((val_d.npv.d[1] - fd_n_rd).abs() / fd_n_rd.abs().max(1.0) < 1e-5);
    assert!((val_d.npv.d[2] - fd_n_k).abs() / fd_n_k.abs() < 1e-6);
    assert!((val_d.implied_bma_ratio.unwrap().d[0] - fd_rat_rb).abs() / fd_rat_rb.abs() < 1e-6);

    // Dual2<1> second derivative wrt BMA forward rate
    let rb_d2 = Dual2::<1>::variable(rb0, 0);
    let bma_d2 = FlatForwardCurve::with_day_counter(as_of, rb_d2, clock.clone());
    let disc_d2 =
        FlatForwardCurve::with_day_counter(as_of, Dual2::<1>::from_f64(rd0), clock.clone());
    let swap_d2 = DatedFixedBmaSwap::new(
        SwapType::Payer,
        vec![FixedBmaFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual2::<1>::from_f64(10_000_000.0),
            fixed_rate: Dual2::<1>::from_f64(k0),
            accrual_fraction: tau,
        }],
        vec![FixedBmaFloatingCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: Dual2::<1>::from_f64(10_000_000.0),
            gearing: Dual2::<1>::one(),
            spread: Dual2::<1>::from_f64(0.0005),
            accrual_fraction: tau,
        }],
        clock.clone(),
    )
    .unwrap();
    let val_d2 = swap_d2
        .evaluate(as_of, &cal, &bma_d2, &disc_d2, &clock, |_| None)
        .unwrap();
    assert!((val_d2.npv.d2[0][0] - fd_n_rb2).abs() / fd_n_rb2.abs().max(1.0) < 1e-4);

    // TapeVar with rollback_on_err & tape.clear()
    let guard = TapeScope::guard_with_capacity(65_536);
    let (rb_t, rd_t, k_t) = TapeScope::with_active(|t| (t.input(rb0), t.input(rd0), t.input(k0)));
    let bma_t = FlatForwardCurve::with_day_counter(as_of, rb_t, clock.clone());
    let disc_t = FlatForwardCurve::with_day_counter(as_of, rd_t, clock.clone());
    let swap_t = DatedFixedBmaSwap::new(
        SwapType::Payer,
        vec![FixedBmaFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: TapeVar::from_f64(10_000_000.0),
            fixed_rate: k_t,
            accrual_fraction: tau,
        }],
        vec![FixedBmaFloatingCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: end,
            notional: TapeVar::from_f64(10_000_000.0),
            gearing: TapeVar::one(),
            spread: TapeVar::from_f64(0.0005),
            accrual_fraction: tau,
        }],
        clock.clone(),
    )
    .unwrap();

    // Error rollback check (as_of precedes curve ref date).
    let len0 = TapeScope::with_active(|t| t.len());
    assert!(
        swap_t
            .evaluate(d(2025, 1, 1), &cal, &bma_t, &disc_t, &clock, |_| None)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    let val_t = swap_t
        .evaluate(as_of, &cal, &bma_t, &disc_t, &clock, |_| None)
        .unwrap();
    let adj = TapeScope::gradient_from(val_t.npv);
    assert!((adj.gradient(rb_t) - fd_n_rb).abs() / fd_n_rb.abs() < 1e-6);
    assert!((adj.gradient(rd_t) - fd_n_rd).abs() / fd_n_rd.abs().max(1.0) < 1e-5);
    assert!((adj.gradient(k_t) - fd_n_k).abs() / fd_n_k.abs() < 1e-6);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn red_team_weekend_ois_value_dates_and_bma_payment_lag_ratio() {
    let cal = BitsetCalendar::weekends_only();
    let dc = DayCounter::Act360;
    let clock = DayCounter::Act365Fixed;

    // 1. Unadjusted OIS coupon ending Saturday 2025-09-20: Friday 2025-09-19 fixing projects over
    //    1BD [2025-09-19, 2025-09-22] (matching flat Act360 simple rate from kinked curve).
    let as_of = d(2025, 9, 18);
    let fri = d(2025, 9, 19);
    let sat = d(2025, 9, 20);
    let mon = d(2025, 9, 22);
    let disc = ql_curves::DiscountCurve::try_new(
        as_of,
        vec![
            clock.year_fraction(as_of, fri, None, None),
            clock.year_fraction(as_of, sat, None, None),
            clock.year_fraction(as_of, mon, None, None),
        ],
        vec![0.99985, 0.99980, 0.99940],
    )
    .unwrap();
    let ois = DatedAverageOis::new(
        SwapType::Payer,
        vec![AverageOisFixedCoupon {
            accrual_start: as_of,
            accrual_end: sat,
            payment_date: mon,
            notional: 1_000_000.0,
            fixed_rate: 0.04,
            accrual_fraction: dc.year_fraction(as_of, sat, None, None),
        }],
        vec![AverageOisOvernightCoupon {
            accrual_start: as_of,
            accrual_end: sat,
            payment_date: mon,
            notional: 1_000_000.0,
            gearing: 1.0,
            spread: 0.0,
            rate_cutoff: 0,
            accrual_fraction: dc.year_fraction(as_of, sat, None, None),
        }],
        dc.clone(),
    )
    .unwrap();
    let val_proj = ois
        .evaluate_discounting(as_of, &cal, &disc, &disc, &clock, |_| None)
        .unwrap();
    let r_thu = (1.0 - 0.99985) / (0.99985 * dc.year_fraction(as_of, fri, None, None));
    let r_fri_1bd = (0.99985 - 0.99940) / (0.99940 * dc.year_fraction(fri, mon, None, None));
    let w_thu = dc.year_fraction(as_of, fri, None, None);
    let w_fri = dc.year_fraction(fri, sat, None, None);
    let expected_avg = (r_thu * w_thu + r_fri_1bd * w_fri) / (w_thu + w_fri);
    assert!((val_proj.coupon_valuations[0].unadjusted_average_rate - expected_avg).abs() < 1e-13);

    // 2. Fixed-BMA swap evaluated in payment-lag window (accrual_end <= as_of < payment_date)
    //    preserves clean implied_bma_ratio across remaining unseasoned coupons.
    let bma_as_of = d(2025, 4, 2);
    let bma_crv = FlatForwardCurve::with_day_counter(bma_as_of, 0.028, clock.clone());
    let tax_crv = FlatForwardCurve::with_day_counter(bma_as_of, 0.040, clock.clone());
    let bma_swap = DatedFixedBmaSwap::new(
        SwapType::Payer,
        vec![
            FixedBmaFixedCoupon {
                accrual_start: d(2025, 1, 2),
                accrual_end: d(2025, 4, 2),
                payment_date: d(2025, 4, 4),
                notional: 5_000_000.0,
                fixed_rate: 0.028,
                accrual_fraction: 0.25,
            },
            FixedBmaFixedCoupon {
                accrual_start: d(2025, 4, 2),
                accrual_end: d(2025, 7, 2),
                payment_date: d(2025, 7, 4),
                notional: 5_000_000.0,
                fixed_rate: 0.028,
                accrual_fraction: 0.25,
            },
        ],
        vec![
            FixedBmaFloatingCoupon {
                accrual_start: d(2025, 1, 2),
                accrual_end: d(2025, 4, 2),
                payment_date: d(2025, 4, 4),
                notional: 5_000_000.0,
                gearing: 1.0,
                spread: 0.0,
                accrual_fraction: 0.25,
            },
            FixedBmaFloatingCoupon {
                accrual_start: d(2025, 4, 2),
                accrual_end: d(2025, 7, 2),
                payment_date: d(2025, 7, 4),
                notional: 5_000_000.0,
                gearing: 1.0,
                spread: 0.0,
                accrual_fraction: 0.25,
            },
        ],
        dc,
    )
    .unwrap();
    let bma_val = bma_swap
        .evaluate_with_taxable_curve(
            bma_as_of,
            &cal,
            &bma_crv,
            &tax_crv,
            &tax_crv,
            &clock,
            |_| Some(0.028),
        )
        .unwrap();
    let ratio = bma_val.implied_bma_ratio.unwrap();
    assert!(
        (ratio - 0.028 / 0.040).abs() < 5e-3,
        "implied_bma_ratio={ratio} should stay near 0.70 during payment lag"
    );
}

fn one_period_swaps<T: Real>(
    start: Date,
    end: Date,
    pay: Date,
    n: T,
    common: T,
) -> (DatedAverageOis<T>, DatedFixedBmaSwap<T>) {
    let dc = DayCounter::Act365Fixed;
    let tau = dc.year_fraction(start, end, None, None);
    let ois = DatedAverageOis::new(
        SwapType::Payer,
        vec![AverageOisFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: pay,
            notional: n,
            fixed_rate: common,
            accrual_fraction: tau,
        }],
        vec![AverageOisOvernightCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: pay,
            notional: n,
            gearing: T::one(),
            spread: common,
            accrual_fraction: tau,
            rate_cutoff: 0,
        }],
        dc.clone(),
    )
    .unwrap();
    let bma = DatedFixedBmaSwap::new(
        SwapType::Payer,
        vec![FixedBmaFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: pay,
            notional: n,
            fixed_rate: common,
            accrual_fraction: tau,
        }],
        vec![FixedBmaFloatingCoupon {
            accrual_start: start,
            accrual_end: end,
            payment_date: pay,
            notional: n,
            gearing: T::one(),
            spread: common,
            accrual_fraction: tau,
        }],
        dc,
    )
    .unwrap();
    (ois, bma)
}

#[test]
fn signed_daily_and_weekly_growth_survive_equal_fixed_and_spread_payments() {
    type J = Dual2<1>;
    let a = Date::EPOCH;
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;
    let z = FlatForwardCurve::new(a, J::zero());
    let n = J::from_value(1e18);
    let (ois, bma) = one_period_swaps(a.add_days(7), a.add_days(14), a.add_days(14), n, J::one());
    let (_, bare) = one_period_swaps(a.add_days(7), a.add_days(14), a.add_days(14), n, J::zero());
    for r in [-1e-18, 1e-18] {
        let f = FlatForwardCurve::new(a, J::variable(r, 0));
        let on = ois
            .evaluate_discounting(a, &cal, &f, &z, &dc, |_| None)
            .unwrap();
        let weekly = bma.evaluate(a, &cal, &f, &z, &dc, |_| None).unwrap();
        for (x, days) in [(on.npv, 1.), (weekly.npv, 7.)] {
            let annuity = n.val * 7. / 365.;
            assert!((x.val / (annuity * r) - 1.).abs() < 1e-14);
            assert!((x.d1[0] / annuity - 1.).abs() < 1e-14);
            assert!((x.d2[0][0] / annuity - days / 365.).abs() < 1e-14);
        }
        let taxable = FlatForwardCurve::new(a, J::from_value(r / 0.7));
        let ratio = bare
            .evaluate_with_taxable_curve(a, &cal, &f, &z, &taxable, &dc, |_| None)
            .unwrap()
            .implied_bma_ratio
            .unwrap();
        assert!((ratio.val - 0.7).abs() < 1e-14);
        assert!((ratio.d1[0] * r - 0.7).abs() < 1e-14);
        assert_eq!(weekly.implied_bma_ratio, None);
    }
}

#[test]
fn average_ois_anchors_the_clock_and_integrates_late_hull_white_loadings() {
    type J = Dual2<1>;
    let a = Date::EPOCH;
    let cal = BitsetCalendar::null_calendar();
    let z = FlatForwardCurve::new(a, J::zero());
    let r = J::variable(0.03, 0);
    let f = FlatForwardCurve::new(a, r);
    let (today, _) = one_period_swaps(a, a.add_days(1), a.add_days(1), J::one(), J::zero());
    let cash = today
        .evaluate_discounting(a, &cal, &f, &z, &DayCounter::Act360IncludeLast, |_| None)
        .unwrap();
    assert!((cash.npv.val - (r.val * 2. / 360.).exp_m1()).abs() < 2e-15);
    let (ois, _) = one_period_swaps(
        a.add_days(365),
        a.add_days(366),
        a.add_days(731),
        J::one(),
        J::zero(),
    );
    let sigma = J::variable(0.01, 0);
    for k in [0.01, 40., 150., 200., 400.] {
        let model = AverageOisConvexityModel::HullWhite1F {
            mean_reversion: J::from_value(k),
            volatility: sigma,
        };
        let mark = ois
            .evaluate(
                a,
                &cal,
                &z,
                &z,
                &DayCounter::Act365Fixed,
                Some(&model),
                |_| None,
            )
            .unwrap();
        // Cancel the exponential factors in H and zeta analytically.
        let b = |k: f64, t: f64| -(-k * t).exp_m1() / k;
        let c = b(k, 1. / 365.) * (-k / 365.).exp() * b(k, 1.) * b(2. * k, 1.);
        let expected = (-sigma * sigma * c).exp_m1();
        assert!((mark.npv.val / expected.val - 1.).abs() < 1e-11);
        assert!((mark.npv.d1[0] / expected.d1[0] - 1.).abs() < 1e-11);
        assert!((mark.npv.d2[0][0] / expected.d2[0][0] - 1.).abs() < 1e-11);
    }
}

#[test]
fn opposite_published_resets_keep_the_middle_payment_and_swaps_revalidate_terms() {
    let a = Date::EPOCH;
    let cal = BitsetCalendar::null_calendar();
    let dc = DayCounter::Act365Fixed;
    let (mut on, _) = one_period_swaps(a.add_days(7), a.add_days(10), a.add_days(31), 1., 0.);
    let (_, mut bma) = one_period_swaps(a.add_days(7), a.add_days(28), a.add_days(31), 1., 0.);
    let as_of = a.add_days(30);
    let z = FlatForwardCurve::new(as_of, 0.);
    let rates = [1e30, 1., -1e30];
    let daily = on
        .evaluate_discounting(as_of, &cal, &z, &z, &dc, |date| {
            Some(rates[(date.days() - 7) as usize])
        })
        .unwrap();
    let weekly = bma
        .evaluate(as_of, &cal, &z, &z, &dc, |date| {
            Some(rates[((date.days() - 6) / 7) as usize])
        })
        .unwrap();
    assert_eq!(daily.coupon_valuations[0].coupon_rate, 1. / 3.);
    assert_eq!(weekly.coupon_valuations[0].coupon_rate, 1. / 3.);
    on.fixed_coupons[0].notional = -1.;
    bma.bma_coupons.clear();
    assert!(matches!(
        on.evaluate_discounting(as_of, &cal, &z, &z, &dc, |_| None),
        Err(AverageOisBmaError::InvalidTerms(_))
    ));
    assert!(matches!(
        bma.evaluate(as_of, &cal, &z, &z, &dc, |_| None),
        Err(AverageOisBmaError::InvalidTerms(_))
    ));
}
