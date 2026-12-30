use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_instruments::SwapType;
use ql_math::quadrature_ode::probabilist_gauss_hermite;
use ql_models::{IrLgm1fParametrization, price_lgm1f_european_swaption};
use ql_rates::{
    DatedKnockOutSwap, DatedMultiLegOption, DatedRateDigitalOption, KnockOutAndDigitalError,
    KnockOutDirection, KnockOutSwapBarrierSpec, KnockOutSwapFixedCoupon, KnockOutSwapFloatCoupon,
    KnockOutSwapGridConfig, KnockOutSwapObservable, LgmConvolutionSolver, MultiLegExercise,
    RateDigitalCallSpreadEngine, RateDigitalKind, RateDigitalSmile, RateDigitalSmileModel,
    RateDigitalSwaptionSettlement,
};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).expect("valid date")
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual:.16e}, expected {expected:.16e}, diff {:.3e} > tol {tol:.3e}",
        (actual - expected).abs()
    );
}

fn make_ko_swap<T: Real>(
    swap_type: SwapType,
    swap_start: Date,
    swap_maturity: Date,
    fixed_rate: T,
    barriers: Vec<KnockOutSwapBarrierSpec<T>>,
) -> DatedKnockOutSwap<T> {
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    DatedKnockOutSwap::vanilla(
        swap_type,
        T::one(),
        swap_start,
        swap_maturity,
        fixed_rate,
        Period::Years(1),
        Period::Months(6),
        &dc,
        &dc,
        &cal,
        BusinessDayConvention::Unadjusted,
        T::zero(),
        0,
        barriers,
    )
    .expect("valid KO swap")
}

// =============================================================================
// Part 1: DatedKnockOutSwap Tests
// =============================================================================

#[test]
fn knockout_swap_limits_monotonicity_and_zero_vol() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2026, 1, 2);
    let swap_maturity = d(2031, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.036, dc.clone());
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.011).unwrap();
    let cfg = KnockOutSwapGridConfig::default();

    let obs_dates = [d(2026, 1, 2), d(2027, 1, 2), d(2028, 1, 2), d(2029, 1, 2)];

    // 1. Wide barrier -> exact convergence to vanilla swap & survival_probability == 1.
    let wide_up: Vec<_> = obs_dates
        .iter()
        .map(|&dt| KnockOutSwapBarrierSpec {
            observation_date: dt,
            barrier: 0.50,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: None,
        })
        .collect();
    let wide_dn: Vec<_> = obs_dates
        .iter()
        .map(|&dt| KnockOutSwapBarrierSpec {
            observation_date: dt,
            barrier: -0.50,
            direction: KnockOutDirection::DownAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: None,
        })
        .collect();
    let mut swap = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, 0.034, wide_up);
    let v_wide_up = swap
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
    for oversized in [
        KnockOutSwapGridConfig {
            nx: usize::MAX,
            ..cfg
        },
        KnockOutSwapGridConfig {
            gl_order: usize::MAX,
            ..cfg
        },
    ] {
        assert!(
            swap.price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &oversized)
                .is_err()
        );
    }
    swap.barriers.swap(0, 1);
    assert!(matches!(
        swap.price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg),
        Err(KnockOutAndDigitalError::InvalidDates(_))
    ));
    let v_wide_dn = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, 0.034, wide_dn)
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
    assert_close(
        v_wide_up.npv,
        v_wide_up.vanilla_swap_npv,
        1e-10,
        "wide UpAndOut vs vanilla",
    );
    assert_close(
        v_wide_up.survival_probability,
        1.0,
        1e-10,
        "wide UpAndOut survival",
    );
    assert_close(
        v_wide_up.knockout_option_value,
        0.0,
        1e-10,
        "wide UpAndOut option",
    );
    assert_close(
        v_wide_dn.npv,
        v_wide_dn.vanilla_swap_npv,
        1e-10,
        "wide DownAndOut vs vanilla",
    );
    assert_close(
        v_wide_dn.survival_probability,
        1.0,
        1e-10,
        "wide DownAndOut survival",
    );

    // 2. Always knocked out with rebate -> exact discounted rebate PV & survival == 0.
    let rebate = 0.015;
    let always_ko = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.034,
        vec![KnockOutSwapBarrierSpec {
            observation_date: swap_start,
            barrier: -0.50,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: Some(rebate),
        }],
    )
    .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
    .unwrap();
    let t_obs = dc.year_fraction(as_of, swap_start, None, None);
    let expected_rebate_pv = rebate * disc.discount_factor(t_obs);
    assert_close(
        always_ko.npv,
        expected_rebate_pv,
        1e-11,
        "always-KO rebate PV",
    );
    assert_close(
        always_ko.survival_probability,
        0.0,
        1e-12,
        "always-KO survival",
    );

    // 3. Monotonicity:
    //    (a) Single-date UpAndOut payer swap (K=0.025): continuation value is strictly positive
    //        for every B > K, so tightening B down to K strictly decreases BOTH NPV and survival.
    let mut prev_npv = f64::INFINITY;
    let mut prev_surv = f64::INFINITY;
    for &b in &[0.065, 0.055, 0.045, 0.038, 0.032, 0.026, 0.025] {
        let res = make_ko_swap(
            SwapType::Payer,
            swap_start,
            swap_maturity,
            0.025,
            vec![KnockOutSwapBarrierSpec {
                observation_date: swap_start,
                barrier: b,
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: None,
            }],
        )
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
        assert!(
            res.npv < prev_npv,
            "single-date UpAndOut payer NPV should decrease as B tightens to K ({b}): {} vs {}",
            res.npv,
            prev_npv
        );
        assert!(
            res.survival_probability < prev_surv,
            "single-date UpAndOut survival should decrease as B tightens ({b}): {} vs {}",
            res.survival_probability,
            prev_surv
        );
        prev_npv = res.npv;
        prev_surv = res.survival_probability;
    }

    //    (b) Multi-date Bermudan UpAndOut payer swap (K=0.025): NPV and survival strictly decrease
    //        across positive-continuation barriers, and survival decreases universally down to -5%.
    let mut prev_m_npv = f64::INFINITY;
    let mut prev_m_surv = f64::INFINITY;
    for &b in &[0.075, 0.065, 0.055, 0.048, 0.042] {
        let specs: Vec<_> = obs_dates
            .iter()
            .map(|&dt| KnockOutSwapBarrierSpec {
                observation_date: dt,
                barrier: b,
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: None,
            })
            .collect();
        let res = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, 0.025, specs)
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap();
        assert!(
            res.npv < prev_m_npv,
            "multi-date UpAndOut payer NPV should decrease as barrier tightens ({b}): {} vs {}",
            res.npv,
            prev_m_npv
        );
        assert!(
            res.survival_probability < prev_m_surv,
            "multi-date UpAndOut survival should decrease as barrier tightens ({b}): {} vs {}",
            res.survival_probability,
            prev_m_surv
        );
        prev_m_npv = res.npv;
        prev_m_surv = res.survival_probability;
    }
    for &b in &[0.035, 0.025, 0.015, -0.050] {
        let specs: Vec<_> = obs_dates
            .iter()
            .map(|&dt| KnockOutSwapBarrierSpec {
                observation_date: dt,
                barrier: b,
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: None,
            })
            .collect();
        let res = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, 0.025, specs)
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap();
        assert!(
            res.survival_probability < prev_m_surv,
            "multi-date UpAndOut survival should decrease universally ({b}): {} vs {}",
            res.survival_probability,
            prev_m_surv
        );
        prev_m_surv = res.survival_probability;
    }

    // 4. Zero-volatility deterministic limit.
    let lgm0 = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.0).unwrap();
    let v_det_surv = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.034,
        vec![KnockOutSwapBarrierSpec {
            observation_date: swap_start,
            barrier: 0.050,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: Some(0.01),
        }],
    )
    .price_lgm1f(as_of, &lgm0, &disc, &fwd, &dc, &cfg)
    .unwrap();
    let v_det_ko = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.034,
        vec![KnockOutSwapBarrierSpec {
            observation_date: swap_start,
            barrier: 0.020,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: Some(0.01),
        }],
    )
    .price_lgm1f(as_of, &lgm0, &disc, &fwd, &dc, &cfg)
    .unwrap();
    assert_close(
        v_det_surv.npv,
        v_det_surv.vanilla_swap_npv,
        1e-13,
        "zero-vol survives",
    );
    assert_close(
        v_det_surv.survival_probability,
        1.0,
        1e-15,
        "zero-vol surv=1",
    );
    assert_close(
        v_det_ko.npv,
        0.01 * disc.discount_factor(t_obs),
        1e-13,
        "zero-vol KO rebate",
    );
    assert_close(v_det_ko.survival_probability, 0.0, 1e-15, "zero-vol surv=0");
}

#[test]
fn knockout_swap_single_bermudan_exact_swaption_decomposition() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2027, 1, 2); // 2Y forward start
    let swap_maturity = d(2032, 1, 2); // 5Y swap
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.030, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.035, dc.clone());
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.012).unwrap();
    let cfg = KnockOutSwapGridConfig::default();

    // Test across ITM, ATM, and OTM fixed rates K.
    for &k_fixed in &[0.028, 0.035, 0.044] {
        // Independent LGM1F European payer & receiver swaptions via LgmConvolutionSolver.
        let conv = LgmConvolutionSolver::new(7.5, 16, 7.0, 32).unwrap();
        let payer_swpt_opt = DatedMultiLegOption::vanilla_swaption(
            true,
            1.0,
            swap_start,
            swap_maturity,
            k_fixed,
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            0.0,
            0,
            MultiLegExercise::European {
                exercise_date: swap_start,
                rebate: None,
            },
        )
        .unwrap();
        let rec_swpt_opt = DatedMultiLegOption::vanilla_swaption(
            false,
            1.0,
            swap_start,
            swap_maturity,
            k_fixed,
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            0.0,
            0,
            MultiLegExercise::European {
                exercise_date: swap_start,
                rebate: None,
            },
        )
        .unwrap();
        let payer_swpt = conv
            .price(&payer_swpt_opt, as_of, &lgm, &disc, &fwd, &dc)
            .unwrap()
            .npv;
        let rec_swpt = conv
            .price(&rec_swpt_opt, as_of, &lgm, &disc, &fwd, &dc)
            .unwrap()
            .npv;

        // Barrier at B == K_fixed triggers exactly when remaining swap value > 0 (UpAndOut) or < 0 (DownAndOut).
        let b_up = vec![KnockOutSwapBarrierSpec {
            observation_date: swap_start,
            barrier: k_fixed,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: None,
        }];
        let b_dn = vec![KnockOutSwapBarrierSpec {
            observation_date: swap_start,
            barrier: k_fixed,
            direction: KnockOutDirection::DownAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: None,
        }];

        let payer_up = make_ko_swap(
            SwapType::Payer,
            swap_start,
            swap_maturity,
            k_fixed,
            b_up.clone(),
        )
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
        let payer_dn = make_ko_swap(
            SwapType::Payer,
            swap_start,
            swap_maturity,
            k_fixed,
            b_dn.clone(),
        )
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
        let rec_up = make_ko_swap(
            SwapType::Receiver,
            swap_start,
            swap_maturity,
            k_fixed,
            b_up.clone(),
        )
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
        let rec_dn = make_ko_swap(
            SwapType::Receiver,
            swap_start,
            swap_maturity,
            k_fixed,
            b_dn.clone(),
        )
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();

        // Exact single-curve decomposition against closed-form Jamshidian LGM1F swaption (< 1e-9)!
        let t_exp = dc.year_fraction(as_of, swap_start, None, None);
        let pay_dates: Vec<Date> = (1..=5).map(|i| d(2027 + i, 1, 2)).collect();
        let pay_times: Vec<f64> = pay_dates
            .iter()
            .map(|&dt| dc.year_fraction(as_of, dt, None, None))
            .collect();
        let accruals: Vec<f64> = std::iter::once(swap_start)
            .chain(pay_dates.iter().copied())
            .collect::<Vec<_>>()
            .windows(2)
            .map(|w| dc.year_fraction(w[0], w[1], None, None))
            .collect();
        let jam_payer = price_lgm1f_european_swaption(
            &lgm, &fwd, t_exp, t_exp, &pay_times, &accruals, k_fixed, true,
        )
        .unwrap();
        let jam_rec = price_lgm1f_european_swaption(
            &lgm, &fwd, t_exp, t_exp, &pay_times, &accruals, k_fixed, false,
        )
        .unwrap();
        let sc_payer_up = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, k_fixed, b_up)
            .price_lgm1f(as_of, &lgm, &fwd, &fwd, &dc, &cfg)
            .unwrap();
        let sc_payer_dn = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, k_fixed, b_dn)
            .price_lgm1f(as_of, &lgm, &fwd, &fwd, &dc, &cfg)
            .unwrap();
        assert_close(
            sc_payer_up.npv,
            sc_payer_up.vanilla_swap_npv - jam_payer,
            1e-9,
            "Single-curve Payer UpAndOut == Vanilla - Jamshidian PayerSwaption",
        );
        assert_close(
            sc_payer_up.npv,
            -jam_rec,
            1e-9,
            "Single-curve Payer UpAndOut == -Jamshidian ReceiverSwaption",
        );
        assert_close(
            sc_payer_dn.npv,
            jam_payer,
            1e-9,
            "Single-curve Payer DownAndOut == Jamshidian PayerSwaption",
        );

        // Dual-curve decomposition identities against LgmConvolutionSolver:
        // 1. Payer UpAndOut(B=K) == VanillaPayer - PayerSwaption == -ReceiverSwaption
        assert_close(
            payer_up.npv,
            payer_up.vanilla_swap_npv - payer_swpt,
            2e-5,
            "Payer UpAndOut == Vanilla - PayerSwaption",
        );
        assert_close(
            payer_up.npv,
            -rec_swpt,
            2e-5,
            "Payer UpAndOut == -ReceiverSwaption",
        );
        // 2. Payer DownAndOut(B=K) == PayerSwaption
        assert_close(
            payer_dn.npv,
            payer_swpt,
            2e-5,
            "Payer DownAndOut == PayerSwaption",
        );
        // 3. Receiver UpAndOut(B=K) == ReceiverSwaption
        assert_close(
            rec_up.npv,
            rec_swpt,
            2e-5,
            "Receiver UpAndOut == ReceiverSwaption",
        );
        // 4. Receiver DownAndOut(B=K) == VanillaReceiver - ReceiverSwaption == -PayerSwaption
        assert_close(
            rec_dn.npv,
            rec_dn.vanilla_swap_npv - rec_swpt,
            2e-5,
            "Receiver DownAndOut == Vanilla - ReceiverSwaption",
        );
        // 5. Partition of unity: UpAndOut + DownAndOut == VanillaSwap and survival sums to 1.
        assert_close(
            payer_up.npv + payer_dn.npv,
            payer_up.vanilla_swap_npv,
            1e-10,
            "UpAndOut + DownAndOut == Vanilla",
        );
        assert_close(
            payer_up.survival_probability + payer_dn.survival_probability,
            1.0,
            1e-10,
            "survival partition of unity",
        );
    }
}

#[test]
fn knockout_swap_multi_date_bermudan_and_ibor_observable() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2025, 1, 2); // spot-starting: first year coupons precede first barrier!
    let swap_maturity = d(2030, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.036, dc.clone());
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.011).unwrap();
    let cfg = KnockOutSwapGridConfig::default();

    let obs = [d(2026, 1, 2), d(2027, 1, 2), d(2028, 1, 2), d(2029, 1, 2)];

    // 1. Multi-date Bermudan survival <= every individual single-date survival.
    let multi_specs: Vec<_> = obs
        .iter()
        .map(|&dt| KnockOutSwapBarrierSpec {
            observation_date: dt,
            barrier: 0.042,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: None,
        })
        .collect();
    let v_multi = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.035,
        multi_specs,
    )
    .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
    .unwrap();
    for &dt in &obs {
        let v_single = make_ko_swap(
            SwapType::Payer,
            swap_start,
            swap_maturity,
            0.035,
            vec![KnockOutSwapBarrierSpec {
                observation_date: dt,
                barrier: 0.042,
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: None,
            }],
        )
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
        assert!(
            v_multi.survival_probability < v_single.survival_probability,
            "multi-date survival {} should be < single-date survival {}",
            v_multi.survival_probability,
            v_single.survival_probability
        );
    }

    // 2. IborFixing observable: UpAndOut + DownAndOut == VanillaSwap & rebate linearity.
    let ibor_obs = KnockOutSwapObservable::IborFixing {
        fixing_start: d(2027, 1, 2),
        fixing_end: d(2027, 7, 2),
        index_accrual_fraction: dc.year_fraction(d(2027, 1, 2), d(2027, 7, 2), None, None),
    };
    let v_ib_up = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.035,
        vec![KnockOutSwapBarrierSpec {
            observation_date: d(2027, 1, 2),
            barrier: 0.040,
            direction: KnockOutDirection::UpAndOut,
            observable: ibor_obs,
            rebate: None,
        }],
    )
    .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
    .unwrap();
    let v_ib_dn = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.035,
        vec![KnockOutSwapBarrierSpec {
            observation_date: d(2027, 1, 2),
            barrier: 0.040,
            direction: KnockOutDirection::DownAndOut,
            observable: ibor_obs,
            rebate: None,
        }],
    )
    .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
    .unwrap();
    let v_ib_pre = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.035,
        vec![KnockOutSwapBarrierSpec {
            observation_date: d(2027, 1, 2),
            barrier: -0.50,
            direction: KnockOutDirection::UpAndOut,
            observable: ibor_obs,
            rebate: None,
        }],
    )
    .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
    .unwrap();
    // Both UpAndOut and DownAndOut always receive pre-barrier coupons (2025..2027),
    // so UpAndOut + DownAndOut == VanillaSwap + PreBarrierPV identically!
    assert_close(
        v_ib_up.npv + v_ib_dn.npv,
        v_ib_up.vanilla_swap_npv + v_ib_pre.npv,
        1e-10,
        "IborFixing UpAndOut + DownAndOut == Vanilla + PreBarrierPV",
    );
    assert_close(
        v_ib_up.survival_probability + v_ib_dn.survival_probability,
        1.0,
        1e-10,
        "IborFixing survival sum == 1",
    );

    // Rebate linearity on single-date KO swap.
    let v_ib_reb1 = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.035,
        vec![KnockOutSwapBarrierSpec {
            observation_date: d(2027, 1, 2),
            barrier: 0.040,
            direction: KnockOutDirection::UpAndOut,
            observable: ibor_obs,
            rebate: Some(0.01),
        }],
    )
    .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
    .unwrap();
    let v_ib_reb2 = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        0.035,
        vec![KnockOutSwapBarrierSpec {
            observation_date: d(2027, 1, 2),
            barrier: 0.040,
            direction: KnockOutDirection::UpAndOut,
            observable: ibor_obs,
            rebate: Some(0.02),
        }],
    )
    .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
    .unwrap();
    let d1 = v_ib_reb1.npv - v_ib_up.npv;
    let d2 = v_ib_reb2.npv - v_ib_up.npv;
    assert!(d1 > 1e-4);
    assert_close(d2, 2.0 * d1, 1e-12, "rebate linearity");
}

// =============================================================================
// Part 2: DatedRateDigitalOption & RateDigitalCallSpreadEngine Tests
// =============================================================================

#[test]
fn rate_digital_analytical_skew_vs_call_spread_convergence_and_parity() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.036, dc.clone());

    let kinds = [
        RateDigitalKind::CashOrNothingCall,
        RateDigitalKind::CashOrNothingPut,
        RateDigitalKind::AssetOrNothingCall,
        RateDigitalKind::AssetOrNothingPut,
    ];

    let engines = vec![
        (
            "ShiftedLognormal-Flat",
            RateDigitalCallSpreadEngine::new(
                RateDigitalSmileModel::ShiftedLognormal { shift: 0.02 },
                RateDigitalSmile::Flat { vol: 0.28 },
                1e-4,
            )
            .unwrap(),
            0.038,
        ),
        (
            "ShiftedLognormal-LinearSkew",
            RateDigitalCallSpreadEngine::new(
                RateDigitalSmileModel::ShiftedLognormal { shift: 0.02 },
                RateDigitalSmile::LinearSkew {
                    atm_vol: 0.28,
                    anchor_strike: 0.035,
                    skew: -1.8,
                },
                1e-4,
            )
            .unwrap(),
            0.039,
        ),
        (
            "ShiftedLognormal-Quadratic",
            RateDigitalCallSpreadEngine::new(
                RateDigitalSmileModel::ShiftedLognormal { shift: 0.02 },
                RateDigitalSmile::QuadraticSmile {
                    atm_vol: 0.26,
                    anchor_strike: 0.036,
                    skew: -1.5,
                    convexity: 25.0,
                },
                1e-4,
            )
            .unwrap(),
            0.041,
        ),
        (
            "ShiftedLognormal-SABR",
            RateDigitalCallSpreadEngine::new(
                RateDigitalSmileModel::ShiftedLognormal { shift: 0.02 },
                RateDigitalSmile::ShiftedSabr {
                    alpha: 0.045,
                    beta: 0.5,
                    rho: -0.35,
                    nu: 0.45,
                },
                1e-4,
            )
            .unwrap(),
            0.040,
        ),
        (
            "Normal-LinearSkew",
            RateDigitalCallSpreadEngine::new(
                RateDigitalSmileModel::Normal,
                RateDigitalSmile::LinearSkew {
                    atm_vol: 0.0085,
                    anchor_strike: 0.036,
                    skew: -0.06,
                },
                1e-4,
            )
            .unwrap(),
            0.032,
        ),
        (
            "Normal-SABR-beta0.5",
            RateDigitalCallSpreadEngine::new(
                RateDigitalSmileModel::Normal,
                RateDigitalSmile::NormalSabr {
                    alpha: 0.042,
                    beta: 0.5,
                    rho: -0.25,
                    nu: 0.40,
                },
                1e-4,
            )
            .unwrap(),
            0.030,
        ),
        (
            "Normal-SABR-beta0-NegStrike",
            RateDigitalCallSpreadEngine::new(
                RateDigitalSmileModel::Normal,
                RateDigitalSmile::NormalSabr {
                    alpha: 0.009,
                    beta: 0.0,
                    rho: -0.30,
                    nu: 0.35,
                },
                1e-4,
            )
            .unwrap(),
            -0.005,
        ),
    ];

    let tau_6m = dc.year_fraction(d(2027, 1, 2), d(2027, 7, 2), None, None);

    for (label, engine, strike) in &engines {
        let mut ibor_vals = [0.0; 4];
        let mut ibor_fwd = 0.0;
        let mut ibor_scale = 0.0;

        for (idx, &kind) in kinds.iter().enumerate() {
            let opt = DatedRateDigitalOption::ibor_digital(
                kind,
                *strike,
                1_000_000.0,
                true,
                d(2027, 1, 2),
                d(2027, 1, 2),
                d(2027, 7, 2),
                d(2027, 7, 2),
                tau_6m,
                None,
            )
            .unwrap();
            let v_ana = engine.price(&opt, as_of, &disc, &fwd, &dc).unwrap();
            let v_cs_1e3 = engine
                .price_via_call_spread(&opt, as_of, &disc, &fwd, &dc, 1e-3)
                .unwrap();
            let v_cs_1e4 = engine
                .price_via_call_spread(&opt, as_of, &disc, &fwd, &dc, 1e-4)
                .unwrap();
            let v_cs_1e5 = engine
                .price_via_call_spread(&opt, as_of, &disc, &fwd, &dc, 1e-5)
                .unwrap();

            // Tight call-spread converges quadratically O(eps^2) to exact analytical + skew!
            let e3 = (v_cs_1e3.npv - v_ana.npv).abs();
            let e4 = (v_cs_1e4.npv - v_ana.npv).abs();
            let e5 = (v_cs_1e5.npv - v_ana.npv).abs();
            assert!(
                e5 < 1e-3 * v_ana.npv.abs().max(1.0) && e5 < 5e-2,
                "{label} {kind:?}: call-spread(1e-5) did not converge to analytical+skew: ana={} cs={} diff={e5:.3e}",
                v_ana.npv,
                v_cs_1e5.npv
            );
            if e3 > 1e-6 {
                assert!(
                    e4 < e3 * 0.05,
                    "{label} {kind:?}: expected quadratic convergence e4={e4:.3e} << e3={e3:.3e}"
                );
            }
            if label.contains("Flat") {
                assert_close(v_ana.skew_adjustment_npv, 0.0, 1e-12, "flat skew adj == 0");
            }

            // Short position exact negation.
            let mut short_opt = opt.clone();
            short_opt.is_long = false;
            let v_short = engine.price(&short_opt, as_of, &disc, &fwd, &dc).unwrap();
            assert_close(v_short.npv, -v_ana.npv, 1e-10, "short negation");

            ibor_vals[idx] = v_ana.npv;
            ibor_fwd = v_ana.forward_rate;
            ibor_scale = v_ana.annuity_or_discount_factor;
        }

        // Exact smile-invariant put-call parities:
        // CoN_Call + CoN_Put == payoff * scale
        // AoN_Call + AoN_Put == payoff * scale * forward
        assert_close(
            ibor_vals[0] + ibor_vals[1],
            1_000_000.0 * ibor_scale,
            1e-6,
            &format!("{label} CoN put-call parity"),
        );
        assert_close(
            ibor_vals[2] + ibor_vals[3],
            1_000_000.0 * ibor_scale * ibor_fwd,
            1e-6,
            &format!("{label} AoN put-call parity"),
        );
    }

    // Swaption digitals across all 3 settlement modes + ATM (F == K) SABR Taylor branch.
    let sabr_eng = &engines[3].1;
    for &settlement in &[
        RateDigitalSwaptionSettlement::PhysicalAnnuity,
        RateDigitalSwaptionSettlement::CashIrrAnnuity,
        RateDigitalSwaptionSettlement::CashLumpSum,
    ] {
        // Probe forward swap rate first to test exact ATM (F == K) SABR continuity.
        let probe = DatedRateDigitalOption::swaption_digital(
            RateDigitalKind::CashOrNothingCall,
            0.036,
            100_000.0,
            true,
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2032, 1, 2),
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            settlement,
        )
        .unwrap();
        let f_atm = sabr_eng
            .price(&probe, as_of, &disc, &fwd, &dc)
            .unwrap()
            .forward_rate;

        for &kind in &kinds {
            let opt = DatedRateDigitalOption::swaption_digital(
                kind,
                f_atm,
                100_000.0,
                true,
                d(2027, 1, 2),
                d(2027, 1, 2),
                d(2027, 1, 2),
                d(2032, 1, 2),
                Period::Years(1),
                Period::Months(6),
                &dc,
                &dc,
                &cal,
                BusinessDayConvention::Unadjusted,
                settlement,
            )
            .unwrap();
            let v_ana = sabr_eng.price(&opt, as_of, &disc, &fwd, &dc).unwrap();
            let v_cs = sabr_eng
                .price_via_call_spread(&opt, as_of, &disc, &fwd, &dc, 1e-5)
                .unwrap();
            assert_close(
                v_cs.npv,
                v_ana.npv,
                5e-2,
                &format!("ATM swaption digital {settlement:?} {kind:?}"),
            );
        }
    }

    // Matured digital option returns zero.
    let expired = DatedRateDigitalOption::ibor_digital(
        RateDigitalKind::CashOrNothingCall,
        0.035,
        1_000_000.0,
        true,
        d(2024, 6, 1),
        d(2024, 6, 1),
        d(2024, 12, 1),
        d(2024, 12, 1),
        0.5,
        Some(0.04),
    )
    .unwrap();
    let v_exp = sabr_eng.price(&expired, as_of, &disc, &fwd, &dc).unwrap();
    assert_close(v_exp.npv, 0.0, 1e-15, "matured digital returns 0");
}

// =============================================================================
// Part 3: AD Sensitivities (Dual<1> & ArenaTape vs Central FD) & Rollback Safety
// =============================================================================

#[test]
fn ad_dual_and_arena_tape_knockout_swap_and_rate_digital_vs_fd() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2026, 1, 2);
    let swap_maturity = d(2030, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let cfg = KnockOutSwapGridConfig::default();

    // --- A. Multi-date Bermudan DatedKnockOutSwap AD (Dual<1> & ArenaTape vs FD) ---
    let obs = [d(2026, 1, 2), d(2027, 1, 2), d(2028, 1, 2)];
    let eval_ko = |r: f64, k_fix: f64, barrier: f64, sigma: f64, reb: f64| -> f64 {
        let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
        let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, sigma).unwrap();
        let specs: Vec<_> = obs
            .iter()
            .map(|&dt| KnockOutSwapBarrierSpec {
                observation_date: dt,
                barrier,
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: Some(reb),
            })
            .collect();
        make_ko_swap(SwapType::Payer, swap_start, swap_maturity, k_fix, specs)
            .price_lgm1f(as_of, &lgm, &curve, &curve, &dc, &cfg)
            .unwrap()
            .npv
    };
    let (r0, kf0, bar0, sig0, reb0) = (0.035, 0.033, 0.042, 0.011, 0.005);
    let h = 1e-5;
    let fd_r = (eval_ko(r0 + h, kf0, bar0, sig0, reb0) - eval_ko(r0 - h, kf0, bar0, sig0, reb0))
        / (2.0 * h);
    let fd_kf = (eval_ko(r0, kf0 + h, bar0, sig0, reb0) - eval_ko(r0, kf0 - h, bar0, sig0, reb0))
        / (2.0 * h);
    let fd_bar = (eval_ko(r0, kf0, bar0 + h, sig0, reb0) - eval_ko(r0, kf0, bar0 - h, sig0, reb0))
        / (2.0 * h);
    let fd_sig = (eval_ko(r0, kf0, bar0, sig0 + h, reb0) - eval_ko(r0, kf0, bar0, sig0 - h, reb0))
        / (2.0 * h);
    let fd_reb = (eval_ko(r0, kf0, bar0, sig0, reb0 + h) - eval_ko(r0, kf0, bar0, sig0, reb0 - h))
        / (2.0 * h);

    // Dual<1> check on KO swap barrier sensitivity.
    {
        let c1 = Dual::<1>::from_value;
        let curve = FlatForwardCurve::with_day_counter(as_of, c1(r0), dc.clone());
        let lgm = IrLgm1fParametrization::from_hull_white_constant(c1(0.03), c1(sig0)).unwrap();
        let specs: Vec<_> = obs
            .iter()
            .map(|&dt| KnockOutSwapBarrierSpec {
                observation_date: dt,
                barrier: Dual::<1>::variable(bar0, 0),
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: Some(c1(reb0)),
            })
            .collect();
        let out = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, c1(kf0), specs)
            .price_lgm1f(as_of, &lgm, &curve, &curve, &dc, &cfg)
            .unwrap();
        assert_close(out.npv.d[0], fd_bar, 5e-4, "Dual<1> KO dNPV/dbarrier");
    }

    // Reverse-mode ArenaTape check across all 5 KO swap parameters simultaneously.
    {
        let _guard = TapeScope::guard();
        let (tr, tkf, tbar, tsig, treb) = TapeScope::with_active(|t| {
            (
                t.input(r0),
                t.input(kf0),
                t.input(bar0),
                t.input(sig0),
                t.input(reb0),
            )
        });
        let curve = FlatForwardCurve::with_day_counter(as_of, tr, dc.clone());
        let lgm = IrLgm1fParametrization::from_hull_white_constant(TapeVar::from_f64(0.03), tsig)
            .unwrap();
        let specs: Vec<_> = obs
            .iter()
            .map(|&dt| KnockOutSwapBarrierSpec {
                observation_date: dt,
                barrier: tbar,
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: Some(treb),
            })
            .collect();
        let out = make_ko_swap(SwapType::Payer, swap_start, swap_maturity, tkf, specs)
            .price_lgm1f(as_of, &lgm, &curve, &curve, &dc, &cfg)
            .unwrap();
        let grad = TapeScope::gradient_from(out.npv);
        assert_close(grad.gradient(tr), fd_r, 5e-4, "Tape KO dNPV/dr");
        assert_close(grad.gradient(tkf), fd_kf, 5e-4, "Tape KO dNPV/dk_fixed");
        assert_close(grad.gradient(tbar), fd_bar, 5e-4, "Tape KO dNPV/dbarrier");
        assert_close(grad.gradient(tsig), fd_sig, 5e-4, "Tape KO dNPV/dsigma");
        assert_close(grad.gradient(treb), fd_reb, 5e-5, "Tape KO dNPV/drebate");
    }

    // --- B. RateDigitalCallSpreadEngine SABR (Shifted & Normal) AD vs Central FD ---
    let eval_dig_sabr = |r: f64, k: f64, alpha: f64, rho: f64, nu: f64, use_cs: bool| -> f64 {
        let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
        let eng = RateDigitalCallSpreadEngine::new(
            RateDigitalSmileModel::ShiftedLognormal { shift: 0.02 },
            RateDigitalSmile::ShiftedSabr {
                alpha,
                beta: 0.5,
                rho,
                nu,
            },
            1e-4,
        )
        .unwrap();
        let opt = DatedRateDigitalOption::swaption_digital(
            RateDigitalKind::AssetOrNothingCall,
            k,
            100.0,
            true,
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2032, 1, 2),
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            RateDigitalSwaptionSettlement::CashIrrAnnuity,
        )
        .unwrap();
        if use_cs {
            eng.price_via_call_spread(&opt, as_of, &curve, &curve, &dc, 1e-4)
                .unwrap()
                .npv
        } else {
            eng.price(&opt, as_of, &curve, &curve, &dc).unwrap().npv
        }
    };

    let (dr0, dk0, da0, drho0, dnu0) = (0.036, 0.040, 0.045, -0.35, 0.45);
    for &use_cs in &[false, true] {
        let tag = if use_cs {
            "CallSpread"
        } else {
            "Analytical+Skew"
        };
        let fd_r = (eval_dig_sabr(dr0 + h, dk0, da0, drho0, dnu0, use_cs)
            - eval_dig_sabr(dr0 - h, dk0, da0, drho0, dnu0, use_cs))
            / (2.0 * h);
        let fd_k = (eval_dig_sabr(dr0, dk0 + h, da0, drho0, dnu0, use_cs)
            - eval_dig_sabr(dr0, dk0 - h, da0, drho0, dnu0, use_cs))
            / (2.0 * h);
        let fd_a = (eval_dig_sabr(dr0, dk0, da0 + h, drho0, dnu0, use_cs)
            - eval_dig_sabr(dr0, dk0, da0 - h, drho0, dnu0, use_cs))
            / (2.0 * h);
        let fd_rho = (eval_dig_sabr(dr0, dk0, da0, drho0 + h, dnu0, use_cs)
            - eval_dig_sabr(dr0, dk0, da0, drho0 - h, dnu0, use_cs))
            / (2.0 * h);
        let fd_nu = (eval_dig_sabr(dr0, dk0, da0, drho0, dnu0 + h, use_cs)
            - eval_dig_sabr(dr0, dk0, da0, drho0, dnu0 - h, use_cs))
            / (2.0 * h);

        // Dual<1> check on strike derivative.
        let c1 = Dual::<1>::from_value;
        let curve_d = FlatForwardCurve::with_day_counter(as_of, c1(dr0), dc.clone());
        let eng_d = RateDigitalCallSpreadEngine::new(
            RateDigitalSmileModel::ShiftedLognormal { shift: c1(0.02) },
            RateDigitalSmile::ShiftedSabr {
                alpha: c1(da0),
                beta: c1(0.5),
                rho: c1(drho0),
                nu: c1(dnu0),
            },
            1e-4,
        )
        .unwrap();
        let opt_d = DatedRateDigitalOption::swaption_digital(
            RateDigitalKind::AssetOrNothingCall,
            Dual::<1>::variable(dk0, 0),
            c1(100.0),
            true,
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2032, 1, 2),
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            RateDigitalSwaptionSettlement::CashIrrAnnuity,
        )
        .unwrap();
        let res_d = if use_cs {
            eng_d
                .price_via_call_spread(&opt_d, as_of, &curve_d, &curve_d, &dc, 1e-4)
                .unwrap()
        } else {
            eng_d.price(&opt_d, as_of, &curve_d, &curve_d, &dc).unwrap()
        };
        assert_close(
            res_d.npv.d[0],
            fd_k,
            1e-3,
            &format!("Dual<1> {tag} dNPV/dK"),
        );

        // ArenaTape check across all 5 inputs simultaneously (verifying mixed SABR skew partials!).
        let _guard = TapeScope::guard();
        let (tr, tk, ta, trho, tnu) = TapeScope::with_active(|t| {
            (
                t.input(dr0),
                t.input(dk0),
                t.input(da0),
                t.input(drho0),
                t.input(dnu0),
            )
        });
        let curve = FlatForwardCurve::with_day_counter(as_of, tr, dc.clone());
        let eng = RateDigitalCallSpreadEngine::new(
            RateDigitalSmileModel::ShiftedLognormal {
                shift: TapeVar::from_f64(0.02),
            },
            RateDigitalSmile::ShiftedSabr {
                alpha: ta,
                beta: TapeVar::from_f64(0.5),
                rho: trho,
                nu: tnu,
            },
            1e-4,
        )
        .unwrap();
        let opt = DatedRateDigitalOption::swaption_digital(
            RateDigitalKind::AssetOrNothingCall,
            tk,
            TapeVar::from_f64(100.0),
            true,
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2032, 1, 2),
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            RateDigitalSwaptionSettlement::CashIrrAnnuity,
        )
        .unwrap();
        let out = if use_cs {
            eng.price_via_call_spread(&opt, as_of, &curve, &curve, &dc, 1e-4)
                .unwrap()
        } else {
            eng.price(&opt, as_of, &curve, &curve, &dc).unwrap()
        };
        let grad = TapeScope::gradient_from(out.npv);
        assert_close(
            grad.gradient(tr),
            fd_r,
            1e-3,
            &format!("Tape {tag} dNPV/dr"),
        );
        assert_close(
            grad.gradient(tk),
            fd_k,
            1e-3,
            &format!("Tape {tag} dNPV/dK"),
        );
        assert_close(
            grad.gradient(ta),
            fd_a,
            1e-3,
            &format!("Tape {tag} dNPV/dalpha"),
        );
        assert_close(
            grad.gradient(trho),
            fd_rho,
            1e-4,
            &format!("Tape {tag} dNPV/drho"),
        );
        assert_close(
            grad.gradient(tnu),
            fd_nu,
            1e-4,
            &format!("Tape {tag} dNPV/dnu"),
        );
    }

    // Normal SABR (beta=0.5) Tape AD check on CashOrNothingPut.
    let eval_norm = |f: f64, k: f64, alpha: f64, rho: f64, nu: f64| -> f64 {
        let eng = RateDigitalCallSpreadEngine::new(
            RateDigitalSmileModel::Normal,
            RateDigitalSmile::NormalSabr {
                alpha,
                beta: 0.5,
                rho,
                nu,
            },
            1e-4,
        )
        .unwrap();
        eng.price_from_forward(
            RateDigitalKind::CashOrNothingPut,
            f,
            k,
            2.0,
            100.0,
            0.94,
            true,
        )
        .unwrap()
        .npv
    };
    let fd_nf = (eval_norm(0.036 + h, 0.032, 0.042, -0.25, 0.40)
        - eval_norm(0.036 - h, 0.032, 0.042, -0.25, 0.40))
        / (2.0 * h);
    let fd_nrho = (eval_norm(0.036, 0.032, 0.042, -0.25 + h, 0.40)
        - eval_norm(0.036, 0.032, 0.042, -0.25 - h, 0.40))
        / (2.0 * h);
    {
        let _guard = TapeScope::guard();
        let (tf, tk, ta, trho, tnu) = TapeScope::with_active(|t| {
            (
                t.input(0.036),
                t.input(0.032),
                t.input(0.042),
                t.input(-0.25),
                t.input(0.40),
            )
        });
        let eng = RateDigitalCallSpreadEngine::new(
            RateDigitalSmileModel::Normal,
            RateDigitalSmile::NormalSabr {
                alpha: ta,
                beta: TapeVar::from_f64(0.5),
                rho: trho,
                nu: tnu,
            },
            1e-4,
        )
        .unwrap();
        let out = eng
            .price_from_forward(
                RateDigitalKind::CashOrNothingPut,
                tf,
                tk,
                2.0,
                TapeVar::from_f64(100.0),
                TapeVar::from_f64(0.94),
                true,
            )
            .unwrap();
        let grad = TapeScope::gradient_from(out.npv);
        assert_close(grad.gradient(tf), fd_nf, 1e-3, "Tape NormalSABR dNPV/dF");
        assert_close(
            grad.gradient(trho),
            fd_nrho,
            1e-4,
            "Tape NormalSABR dNPV/drho",
        );
    }
}

#[test]
fn tape_scope_rollback_on_err_zero_leak() {
    let _guard = TapeScope::guard();
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let (r, kf, bar, sig, strike, vol) = TapeScope::with_active(|t| {
        (
            t.input(0.035),
            t.input(0.035),
            t.input(0.042),
            t.input(0.011),
            t.input(0.035),
            t.input(0.25),
        )
    });
    let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
    let lgm =
        IrLgm1fParametrization::from_hull_white_constant(TapeVar::from_f64(0.03), sig).unwrap();
    let ko = make_ko_swap(
        SwapType::Payer,
        d(2026, 1, 2),
        d(2029, 1, 2),
        kf,
        vec![KnockOutSwapBarrierSpec {
            observation_date: d(2026, 1, 2),
            barrier: bar,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: None,
        }],
    );
    let dig = DatedRateDigitalOption::ibor_digital(
        RateDigitalKind::CashOrNothingCall,
        strike,
        TapeVar::from_f64(1.0),
        true,
        d(2027, 1, 2),
        d(2027, 1, 2),
        d(2027, 7, 2),
        d(2027, 7, 2),
        0.5,
        None,
    )
    .unwrap();
    let eng = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::ShiftedLognormal {
            shift: TapeVar::from_f64(0.0),
        },
        RateDigitalSmile::Flat { vol },
        1e-4,
    )
    .unwrap();

    let baseline = TapeScope::with_active(|t| t.len());
    let check = |label: &str| {
        let cur = TapeScope::with_active(|t| t.len());
        assert_eq!(
            cur, baseline,
            "TapeVar leaked after error in {label}: {cur} != {baseline}"
        );
    };

    assert!(matches!(
        DatedKnockOutSwap::<TapeVar>::new(SwapType::Payer, vec![], vec![], vec![]),
        Err(KnockOutAndDigitalError::InvalidTerms(_))
    ));
    check("DatedKnockOutSwap::new");

    assert!(
        DatedKnockOutSwap::vanilla(
            SwapType::Payer,
            TapeVar::from_f64(1.0),
            d(2029, 1, 2),
            d(2026, 1, 2), // start > maturity
            kf,
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            TapeVar::from_f64(0.0),
            0,
            vec![],
        )
        .is_err()
    );
    check("DatedKnockOutSwap::vanilla");

    assert!(
        ko.price_lgm1f(
            d(2024, 1, 1), // precedes curve
            &lgm,
            &curve,
            &curve,
            &dc,
            &KnockOutSwapGridConfig::default(),
        )
        .is_err()
    );
    check("DatedKnockOutSwap::price_lgm1f");

    assert!(
        DatedRateDigitalOption::ibor_digital(
            RateDigitalKind::CashOrNothingCall,
            strike,
            TapeVar::from_f64(-1.0), // negative payoff
            true,
            d(2027, 1, 2),
            d(2027, 1, 2),
            d(2027, 7, 2),
            d(2027, 7, 2),
            0.5,
            None,
        )
        .is_err()
    );
    check("DatedRateDigitalOption::ibor_digital");

    assert!(
        DatedRateDigitalOption::swaption_digital(
            RateDigitalKind::CashOrNothingCall,
            strike,
            TapeVar::from_f64(1.0),
            true,
            d(2028, 1, 2), // expiry > swap_start
            d(2028, 1, 2),
            d(2027, 1, 2),
            d(2030, 1, 2),
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            RateDigitalSwaptionSettlement::PhysicalAnnuity,
        )
        .is_err()
    );
    check("DatedRateDigitalOption::swaption_digital");

    assert!(
        RateDigitalCallSpreadEngine::new(
            RateDigitalSmileModel::Normal,
            RateDigitalSmile::ShiftedSabr {
                alpha: TapeVar::from_f64(0.04),
                beta: TapeVar::from_f64(0.5),
                rho: TapeVar::from_f64(-0.2),
                nu: TapeVar::from_f64(0.3),
            },
            1e-4,
        )
        .is_err()
    );
    check("RateDigitalCallSpreadEngine::new");

    assert!(eng.price(&dig, d(2024, 1, 1), &curve, &curve, &dc).is_err());
    check("RateDigitalCallSpreadEngine::price");

    assert!(
        eng.price_via_call_spread(&dig, as_of, &curve, &curve, &dc, -1e-4)
            .is_err()
    );
    check("RateDigitalCallSpreadEngine::price_via_call_spread");

    assert!(
        eng.price_from_forward(
            RateDigitalKind::CashOrNothingCall,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(-0.01), // negative strike with shift=0
            1.0,
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(0.95),
            true,
        )
        .is_err()
    );
    check("RateDigitalCallSpreadEngine::price_from_forward");

    assert!(
        eng.price_via_call_spread_from_forward(
            RateDigitalKind::CashOrNothingCall,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.03),
            1.0,
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(0.95),
            true,
            0.0, // invalid eps == 0
        )
        .is_err()
    );
    check("RateDigitalCallSpreadEngine::price_via_call_spread_from_forward");

    let skew_eng = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::LinearSkew {
            atm_vol: vol,
            anchor_strike: strike,
            skew: TapeVar::from_f64(-10.0),
        },
        1e-4,
    )
    .unwrap();
    assert!(
        skew_eng
            .smile_vol_and_skew(strike, TapeVar::from_f64(0.535), 1.0)
            .is_err()
    );
    check("RateDigitalCallSpreadEngine::smile_vol_and_skew");
}

#[test]
fn knockout_swap_negative_slope_and_constant_observable() {
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.032, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.036, dc.clone());
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.012).unwrap();
    let cfg = KnockOutSwapGridConfig::default();

    let make_custom = |gearing: f64, spread: f64, dir: KnockOutDirection, barrier: f64| {
        let dates = [
            d(2026, 1, 2),
            d(2027, 1, 2),
            d(2028, 1, 2),
            d(2029, 1, 2),
            d(2030, 1, 2),
        ];
        let fixed: Vec<_> = dates
            .windows(2)
            .map(|w| KnockOutSwapFixedCoupon {
                accrual_start: w[0],
                accrual_end: w[1],
                payment_date: w[1],
                notional: 1.0,
                fixed_rate: 0.04,
                accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
            })
            .collect();
        let float: Vec<_> = dates
            .windows(2)
            .map(|w| {
                let tau = dc.year_fraction(w[0], w[1], None, None);
                KnockOutSwapFloatCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    fixing_date: w[0],
                    fixing_start: w[0],
                    fixing_end: w[1],
                    payment_date: w[1],
                    notional: 1.0,
                    accrual_fraction: tau,
                    index_accrual_fraction: tau,
                    gearing,
                    spread,
                    historical_fixing: None,
                }
            })
            .collect();
        DatedKnockOutSwap::new(
            SwapType::Payer,
            fixed,
            float,
            vec![KnockOutSwapBarrierSpec {
                observation_date: d(2026, 1, 2),
                barrier,
                direction: dir,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: None,
            }],
        )
        .unwrap()
    };

    // 1. Inverse-floater leg (gearing = -1.0, spread = 0.08): RemainingSwapRate decreases with z.
    let v_up = make_custom(-1.0, 0.08, KnockOutDirection::UpAndOut, 0.04)
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
    let v_dn = make_custom(-1.0, 0.08, KnockOutDirection::DownAndOut, 0.04)
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();
    assert!(
        v_up.survival_probability > 0.15 && v_up.survival_probability < 0.85,
        "interior inverse-floater UpAndOut survival must be strictly interior, got {}",
        v_up.survival_probability
    );
    assert_close(
        v_up.survival_probability + v_dn.survival_probability,
        1.0,
        1e-10,
        "inverse-floater survival partition",
    );
    assert_close(
        v_up.npv + v_dn.npv,
        v_up.vanilla_swap_npv,
        1e-10,
        "inverse-floater NPV partition",
    );

    // Independent sign check: for UpAndOut with B = K_fixed = 0.04 on a Payer swap
    // (receiving inverse-floater R(z) - K), knocking out when R(z) >= 0.04 removes all positive
    // states, so UpAndOut NPV MUST be strictly negative and DownAndOut NPV strictly positive!
    assert!(
        v_up.npv < -1e-3,
        "inverse-floater Payer UpAndOut(B=K) must be < 0 (positive states knocked out), got {}",
        v_up.npv
    );
    assert!(
        v_dn.npv > 1e-3,
        "inverse-floater Payer DownAndOut(B=K) must be > 0 (negative states knocked out), got {}",
        v_dn.npv
    );

    // Monotonicity: raising UpAndOut barrier increases survival; out-of-range limits hold.
    let mut prev_surv = -1.0;
    for &b in &[-0.50, 0.02, 0.035, 0.045, 0.06, 0.50] {
        let res = make_custom(-1.0, 0.08, KnockOutDirection::UpAndOut, b)
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap();
        assert!(
            res.survival_probability >= prev_surv,
            "inverse-floater UpAndOut survival must increase with barrier ({b})"
        );
        prev_surv = res.survival_probability;
    }
    assert_close(
        make_custom(-1.0, 0.08, KnockOutDirection::UpAndOut, 0.50)
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap()
            .survival_probability,
        1.0,
        1e-10,
        "inverse-floater wide UpAndOut survives",
    );
    assert_close(
        make_custom(-1.0, 0.08, KnockOutDirection::UpAndOut, -0.50)
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap()
            .survival_probability,
        0.0,
        1e-12,
        "inverse-floater low UpAndOut KOs",
    );

    // 2. Constant observable (gearing = 0.0, spread = 0.04): boundary equality knocks out both ways.
    for &(dir, b, expected_surv) in &[
        (KnockOutDirection::UpAndOut, 0.04, 0.0),
        (KnockOutDirection::DownAndOut, 0.04, 0.0),
        (KnockOutDirection::UpAndOut, 0.05, 1.0),
        (KnockOutDirection::DownAndOut, 0.05, 0.0),
        (KnockOutDirection::UpAndOut, 0.03, 0.0),
        (KnockOutDirection::DownAndOut, 0.03, 1.0),
    ] {
        let res = make_custom(0.0, 0.04, dir, b)
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap();
        assert_close(
            res.survival_probability,
            expected_surv,
            1e-10,
            &format!("constant obs {dir:?} B={b}"),
        );
    }

    // 3. AD (Dual2<1> & ArenaTape Hessian) wrt barrier on negative-slope RemainingSwapRate.
    let eval_inv = |bar: f64| -> f64 {
        make_custom(-1.0, 0.08, KnockOutDirection::UpAndOut, bar)
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap()
            .npv
    };
    let (b_inv, hb) = (0.042, 1e-4);
    let fd1 = (eval_inv(b_inv + hb) - eval_inv(b_inv - hb)) / (2.0 * hb);
    let fd2 = (eval_inv(b_inv + hb) - 2.0 * eval_inv(b_inv) + eval_inv(b_inv - hb)) / (hb * hb);
    let make_custom_t = |bar: Dual2<1>| {
        let c2 = Dual2::<1>::from_value;
        let dates = [
            d(2026, 1, 2),
            d(2027, 1, 2),
            d(2028, 1, 2),
            d(2029, 1, 2),
            d(2030, 1, 2),
        ];
        let fixed: Vec<_> = dates
            .windows(2)
            .map(|w| KnockOutSwapFixedCoupon {
                accrual_start: w[0],
                accrual_end: w[1],
                payment_date: w[1],
                notional: c2(1.0),
                fixed_rate: c2(0.04),
                accrual_fraction: dc.year_fraction(w[0], w[1], None, None),
            })
            .collect();
        let float: Vec<_> = dates
            .windows(2)
            .map(|w| {
                let tau = dc.year_fraction(w[0], w[1], None, None);
                KnockOutSwapFloatCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    fixing_date: w[0],
                    fixing_start: w[0],
                    fixing_end: w[1],
                    payment_date: w[1],
                    notional: c2(1.0),
                    accrual_fraction: tau,
                    index_accrual_fraction: tau,
                    gearing: c2(-1.0),
                    spread: c2(0.08),
                    historical_fixing: None,
                }
            })
            .collect();
        DatedKnockOutSwap::new(
            SwapType::Payer,
            fixed,
            float,
            vec![KnockOutSwapBarrierSpec {
                observation_date: d(2026, 1, 2),
                barrier: bar,
                direction: KnockOutDirection::UpAndOut,
                observable: KnockOutSwapObservable::RemainingSwapRate,
                rebate: None,
            }],
        )
        .unwrap()
    };
    let c2 = Dual2::<1>::from_value;
    let disc2 = FlatForwardCurve::with_day_counter(as_of, c2(0.032), dc.clone());
    let fwd2 = FlatForwardCurve::with_day_counter(as_of, c2(0.036), dc.clone());
    let lgm2 = IrLgm1fParametrization::from_hull_white_constant(c2(0.03), c2(0.012)).unwrap();
    let v_inv_d2 = make_custom_t(Dual2::<1>::variable(b_inv, 0))
        .price_lgm1f(as_of, &lgm2, &disc2, &fwd2, &dc, &cfg)
        .unwrap();
    assert_close(
        v_inv_d2.npv.d1[0],
        fd1,
        1e-5,
        "inverse-floater Dual2 dNPV/dB",
    );
    assert_close(
        v_inv_d2.npv.d2[0][0],
        fd2,
        2e-2,
        "inverse-floater Dual2 d2NPV/dB2",
    );
}

#[test]
fn knockout_swap_second_order_ift_hessian_dual2_and_arena_tape() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2027, 1, 2);
    let swap_maturity = d(2031, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let cfg = KnockOutSwapGridConfig::default();
    let (r0, b0, sig0) = (0.035, 0.042, 0.012);
    let tau_6m = dc.year_fraction(d(2027, 1, 2), d(2027, 7, 2), None, None);
    let ibor_obs = KnockOutSwapObservable::IborFixing {
        fixing_start: d(2027, 1, 2),
        fixing_end: d(2027, 7, 2),
        index_accrual_fraction: tau_6m,
    };

    // 1. Single-date IborFixing KO swap: exact closed-form dSurv/dB and d2Surv/dB2 vs Dual2 & Tape!
    let lgm0 = IrLgm1fParametrization::from_hull_white_constant(0.03, sig0).unwrap();
    let t_obs = dc.year_fraction(as_of, swap_start, None, None);
    let t_end = dc.year_fraction(as_of, d(2027, 7, 2), None, None);
    let (hs, he, zeta) = (lgm0.h(t_obs), lgm0.h(t_end), lgm0.zeta(t_obs));
    let dh = he - hs;
    let sigma_k = zeta.sqrt();
    let fr = (r0 * (t_end - t_obs)).exp();
    let z_exact = (((1.0 + tau_6m * b0) / fr).ln() - 0.5 * (he * he - hs * hs) * zeta) / dh;
    let dz_db = tau_6m / (dh * (1.0 + tau_6m * b0));
    let d2z_db2 = -tau_6m * tau_6m / (dh * (1.0 + tau_6m * b0).powi(2));
    let y_c = z_exact / sigma_k;
    let phi = (-0.5 * y_c * y_c).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let exact_dsurv_db = phi * (dz_db / sigma_k);
    let exact_d2surv_db2 = phi * (d2z_db2 / sigma_k - y_c * (dz_db / sigma_k).powi(2));

    // Dual2<2> wrt (r, barrier) on IborFixing KO swap.
    let c2 = Dual2::<2>::from_value;
    let r_d2 = Dual2::<2>::variable(r0, 0);
    let b_d2 = Dual2::<2>::variable(b0, 1);
    let curve2 = FlatForwardCurve::with_day_counter(as_of, r_d2, dc.clone());
    let lgm2 = IrLgm1fParametrization::from_hull_white_constant(c2(0.03), c2(sig0)).unwrap();
    let v_ib_d2 = make_ko_swap(
        SwapType::Payer,
        swap_start,
        swap_maturity,
        c2(0.035),
        vec![KnockOutSwapBarrierSpec {
            observation_date: swap_start,
            barrier: b_d2,
            direction: KnockOutDirection::UpAndOut,
            observable: ibor_obs,
            rebate: None,
        }],
    )
    .price_lgm1f(as_of, &lgm2, &curve2, &curve2, &dc, &cfg)
    .unwrap();
    assert_close(
        v_ib_d2.survival_probability.d1[1],
        exact_dsurv_db,
        1e-8,
        "IborFixing Dual2 dSurv/dB",
    );
    assert_close(
        v_ib_d2.survival_probability.d2[1][1],
        exact_d2surv_db2,
        1e-6,
        "IborFixing Dual2 d2Surv/dB2",
    );

    // ArenaTape Hessian wrt (r, barrier) matches Dual2<2> identically on BOTH IborFixing & RemainingSwapRate.
    for &(label, obs) in &[
        ("IborFixing", ibor_obs),
        (
            "RemainingSwapRate",
            KnockOutSwapObservable::RemainingSwapRate,
        ),
    ] {
        let eval_f64 = |r: f64, bar: f64| -> (f64, f64) {
            let c = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
            let v = make_ko_swap(
                SwapType::Payer,
                swap_start,
                swap_maturity,
                0.035,
                vec![KnockOutSwapBarrierSpec {
                    observation_date: swap_start,
                    barrier: bar,
                    direction: KnockOutDirection::UpAndOut,
                    observable: obs,
                    rebate: None,
                }],
            )
            .price_lgm1f(as_of, &lgm0, &c, &c, &dc, &cfg)
            .unwrap();
            (v.npv, v.survival_probability)
        };
        let (hr, hb) = (1e-4, 1e-4);
        let (n00, s00) = eval_f64(r0, b0);
        let fd_n_rr = (eval_f64(r0 + hr, b0).0 - 2.0 * n00 + eval_f64(r0 - hr, b0).0) / (hr * hr);
        let fd_n_bb = (eval_f64(r0, b0 + hb).0 - 2.0 * n00 + eval_f64(r0, b0 - hb).0) / (hb * hb);
        let fd_n_rb = (eval_f64(r0 + hr, b0 + hb).0
            - eval_f64(r0 + hr, b0 - hb).0
            - eval_f64(r0 - hr, b0 + hb).0
            + eval_f64(r0 - hr, b0 - hb).0)
            / (4.0 * hr * hb);
        let fd_s_bb = (eval_f64(r0, b0 + hb).1 - 2.0 * s00 + eval_f64(r0, b0 - hb).1) / (hb * hb);
        let fd_s_rb = (eval_f64(r0 + hr, b0 + hb).1
            - eval_f64(r0 + hr, b0 - hb).1
            - eval_f64(r0 - hr, b0 + hb).1
            + eval_f64(r0 - hr, b0 - hb).1)
            / (4.0 * hr * hb);

        let v_d2 = make_ko_swap(
            SwapType::Payer,
            swap_start,
            swap_maturity,
            c2(0.035),
            vec![KnockOutSwapBarrierSpec {
                observation_date: swap_start,
                barrier: b_d2,
                direction: KnockOutDirection::UpAndOut,
                observable: obs,
                rebate: None,
            }],
        )
        .price_lgm1f(as_of, &lgm2, &curve2, &curve2, &dc, &cfg)
        .unwrap();

        let g = TapeScope::guard_with_hessian();
        let (tr, tb) = TapeScope::with_active(|t| (t.input(r0), t.input(b0)));
        let curve_t = FlatForwardCurve::with_day_counter(as_of, tr, dc.clone());
        let lgm_t = IrLgm1fParametrization::from_hull_white_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(sig0),
        )
        .unwrap();
        let v_t = make_ko_swap(
            SwapType::Payer,
            swap_start,
            swap_maturity,
            TapeVar::from_f64(0.035),
            vec![KnockOutSwapBarrierSpec {
                observation_date: swap_start,
                barrier: tb,
                direction: KnockOutDirection::UpAndOut,
                observable: obs,
                rebate: None,
            }],
        )
        .price_lgm1f(as_of, &lgm_t, &curve_t, &curve_t, &dc, &cfg)
        .unwrap();
        let tape = g.stop().unwrap();
        let (_, _, h_npv) = tape.value_grad_and_hessian(&v_t.npv, &[tr, tb]);
        let (_, _, h_surv) = tape.value_grad_and_hessian(&v_t.survival_probability, &[tr, tb]);

        assert_close(
            v_d2.npv.d2[0][0],
            fd_n_rr,
            2e-2,
            &format!("{label} Dual2 d2NPV/dr2"),
        );
        assert_close(
            v_d2.npv.d2[1][1],
            fd_n_bb,
            2e-2,
            &format!("{label} Dual2 d2NPV/dB2"),
        );
        assert_close(
            v_d2.npv.d2[0][1],
            fd_n_rb,
            2e-2,
            &format!("{label} Dual2 d2NPV/(dr dB)"),
        );
        assert_close(
            v_d2.survival_probability.d2[1][1],
            fd_s_bb,
            5e-2,
            &format!("{label} Dual2 d2Surv/dB2"),
        );
        assert_close(
            v_d2.survival_probability.d2[0][1],
            fd_s_rb,
            5e-2,
            &format!("{label} Dual2 d2Surv/(dr dB)"),
        );
        assert_close(
            h_npv[0][0],
            v_d2.npv.d2[0][0],
            1e-9,
            &format!("{label} Tape vs Dual2 d2NPV/dr2"),
        );
        assert_close(
            h_npv[0][1],
            v_d2.npv.d2[0][1],
            1e-9,
            &format!("{label} Tape vs Dual2 d2NPV/(dr dB)"),
        );
        assert_close(
            h_npv[1][1],
            v_d2.npv.d2[1][1],
            1e-9,
            &format!("{label} Tape vs Dual2 d2NPV/dB2"),
        );
        assert_close(
            h_surv[1][1],
            v_d2.survival_probability.d2[1][1],
            1e-9,
            &format!("{label} Tape vs Dual2 d2Surv/dB2"),
        );
    }
}

#[test]
fn knockout_swap_brownian_bridge_martingale_for_fixing_lag_before_observation() {
    let as_of = d(2025, 1, 2);
    let swap_start = d(2027, 1, 2);
    let swap_maturity = d(2031, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let cal = BitsetCalendar::null_calendar();
    let disc = FlatForwardCurve::with_day_counter(as_of, 0.030, dc.clone());
    let fwd = FlatForwardCurve::with_day_counter(as_of, 0.036, dc.clone());
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.015).unwrap();
    let cfg = KnockOutSwapGridConfig::default();

    // 1. Wide-barrier martingale invariance when 0 < t_fix < t_obs (fixing_days = 2 and 60 days):
    //    E[PV(t_obs, z(t_obs))] MUST equal exact time-0 vanilla swap NPV!
    for &fixing_days in &[2_i32, 60_i32] {
        let wide_bar = vec![KnockOutSwapBarrierSpec {
            observation_date: swap_start, // accrual_start > fixing_date => 0 < tf < t_obs
            barrier: 0.50,
            direction: KnockOutDirection::UpAndOut,
            observable: KnockOutSwapObservable::RemainingSwapRate,
            rebate: None,
        }];
        let swap = DatedKnockOutSwap::vanilla(
            SwapType::Payer,
            1.0,
            swap_start,
            swap_maturity,
            0.035,
            Period::Years(1),
            Period::Months(6),
            &dc,
            &dc,
            &cal,
            BusinessDayConvention::Unadjusted,
            0.0,
            fixing_days,
            wide_bar,
        )
        .unwrap();
        let val = swap
            .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
            .unwrap();
        assert_close(
            val.npv,
            val.vanilla_swap_npv,
            1e-10,
            &format!("Brownian-bridge martingale parity (fixing_days={fixing_days})"),
        );
        assert_close(
            val.survival_probability,
            1.0,
            1e-10,
            &format!("wide barrier survival (fixing_days={fixing_days})"),
        );
    }

    // 2. Single-coupon exact 2D joint Gaussian verification of E[CF(z(t_f)) * P(t_obs, t_p)/N(t_obs) * 1_{Ibor(t_obs) < B}]:
    //    fixing_date = 2026-07-02 (t_f = 1.5), obs_date = accrual_start = 2027-01-02 (t_obs = 2.0),
    //    payment_date = 2027-07-02 (t_p = 2.5).
    let fix_dt = d(2026, 7, 2);
    let obs_dt = d(2027, 1, 2);
    let pay_dt = d(2027, 7, 2);
    let tau = dc.year_fraction(obs_dt, pay_dt, None, None);
    let ibor_obs = KnockOutSwapObservable::IborFixing {
        fixing_start: obs_dt,
        fixing_end: pay_dt,
        index_accrual_fraction: tau,
    };
    let bar = 0.038;
    let one_cpn_swap = DatedKnockOutSwap::new(
        SwapType::Payer,
        vec![KnockOutSwapFixedCoupon {
            accrual_start: obs_dt,
            accrual_end: pay_dt,
            payment_date: pay_dt,
            notional: 1.0,
            fixed_rate: 0.0,
            accrual_fraction: tau,
        }],
        vec![KnockOutSwapFloatCoupon {
            accrual_start: obs_dt,
            accrual_end: pay_dt,
            fixing_date: fix_dt,
            fixing_start: obs_dt,
            fixing_end: pay_dt,
            payment_date: pay_dt,
            notional: 1.0,
            accrual_fraction: tau,
            index_accrual_fraction: tau,
            gearing: 1.0,
            spread: 0.0,
            historical_fixing: None,
        }],
        vec![KnockOutSwapBarrierSpec {
            observation_date: obs_dt,
            barrier: bar,
            direction: KnockOutDirection::UpAndOut,
            observable: ibor_obs,
            rebate: None,
        }],
    )
    .unwrap();
    let v_ko = one_cpn_swap
        .price_lgm1f(as_of, &lgm, &disc, &fwd, &dc, &cfg)
        .unwrap();

    // Independent exact conditional Gaussian integral:
    // For fixed z_f, z_t = z_f + sqrt(zt - zf) * X2 < z_bar iff X2 < u = (z_bar - z_f)/sqrt(dz),
    // and E[exp(-hp*z_t - 0.5*hp^2*zt) * 1_{X2 < u} | z_f] = exp(-hp*z_f - 0.5*hp^2*zf) * Phi(u + hp*sqrt(dz)).
    let (tf, to, tp) = (
        dc.year_fraction(as_of, fix_dt, None, None),
        dc.year_fraction(as_of, obs_dt, None, None),
        dc.year_fraction(as_of, pay_dt, None, None),
    );
    let (zf, zt) = (lgm.zeta(tf), lgm.zeta(to));
    let (hs, he, hp) = (lgm.h(to), lgm.h(tp), lgm.h(tp));
    let dh = he - hs;
    let fr = fwd.discount_factor(to) / fwd.discount_factor(tp);
    let pd = disc.discount_factor(tp);
    let z_bar = (((1.0 + tau * bar) / fr).ln() - 0.5 * (he * he - hs * hs) * zt) / dh;
    let std_dz = (zt - zf).sqrt();
    let gh = probabilist_gauss_hermite(35).unwrap();
    let mut ref_npv = 0.0;
    for (&x1, &w1) in gh.nodes().iter().zip(gh.weights()) {
        let z_f_val = zf.sqrt() * x1;
        let ratio_f = fr * (dh * z_f_val + 0.5 * (he * he - hs * hs) * zf).exp();
        let rate_f = (ratio_f - 1.0) / tau;
        let u = (z_bar - z_f_val) / std_dz;
        let cond_red =
            pd * (-hp * z_f_val - 0.5 * hp * hp * zf).exp() * (u + hp * std_dz).norm_cdf();
        ref_npv += w1 * tau * rate_f * cond_red;
    }
    assert_close(
        v_ko.npv,
        ref_npv,
        1e-10,
        "exact conditional Gaussian reference for 0 < tf < t_obs",
    );

    // 3. AD (Dual2<1>) wrt LGM volatility sigma when 0 < tf < t_obs matches central FD.
    let eval_sig = |sig: f64| -> f64 {
        let lgm_s = IrLgm1fParametrization::from_hull_white_constant(0.03, sig).unwrap();
        one_cpn_swap
            .price_lgm1f(as_of, &lgm_s, &disc, &fwd, &dc, &cfg)
            .unwrap()
            .npv
    };
    let (sig0, hsig) = (0.015, 1e-5);
    let fd_s1 = (eval_sig(sig0 + hsig) - eval_sig(sig0 - hsig)) / (2.0 * hsig);
    let fd_s2 =
        (eval_sig(sig0 + hsig) - 2.0 * eval_sig(sig0) + eval_sig(sig0 - hsig)) / (hsig * hsig);
    let c2 = Dual2::<1>::from_value;
    let disc2 = FlatForwardCurve::with_day_counter(as_of, c2(0.030), dc.clone());
    let fwd2 = FlatForwardCurve::with_day_counter(as_of, c2(0.036), dc.clone());
    let lgm2 =
        IrLgm1fParametrization::from_hull_white_constant(c2(0.03), Dual2::<1>::variable(sig0, 0))
            .unwrap();
    let swap2 = DatedKnockOutSwap::new(
        SwapType::Payer,
        vec![KnockOutSwapFixedCoupon {
            accrual_start: obs_dt,
            accrual_end: pay_dt,
            payment_date: pay_dt,
            notional: c2(1.0),
            fixed_rate: c2(0.0),
            accrual_fraction: tau,
        }],
        vec![KnockOutSwapFloatCoupon {
            accrual_start: obs_dt,
            accrual_end: pay_dt,
            fixing_date: fix_dt,
            fixing_start: obs_dt,
            fixing_end: pay_dt,
            payment_date: pay_dt,
            notional: c2(1.0),
            accrual_fraction: tau,
            index_accrual_fraction: tau,
            gearing: c2(1.0),
            spread: c2(0.0),
            historical_fixing: None,
        }],
        vec![KnockOutSwapBarrierSpec {
            observation_date: obs_dt,
            barrier: c2(bar),
            direction: KnockOutDirection::UpAndOut,
            observable: ibor_obs,
            rebate: None,
        }],
    )
    .unwrap();
    let v_sig_d2 = swap2
        .price_lgm1f(as_of, &lgm2, &disc2, &fwd2, &dc, &cfg)
        .unwrap();
    assert_close(
        v_sig_d2.npv.d1[0],
        fd_s1,
        1e-6,
        "Brownian-bridge Dual2 dNPV/dsig",
    );
    assert_close(
        v_sig_d2.npv.d2[0][0],
        fd_s2,
        1e-3,
        "Brownian-bridge Dual2 d2NPV/dsig2",
    );
}

#[test]
fn digital_large_shift_preserves_rate_difference_and_asset_value() {
    use RateDigitalKind::*;
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::ShiftedLognormal { shift: 1e16 },
        RateDigitalSmile::Flat { vol: 1e-16 },
        1e-5,
    )
    .unwrap();
    // With unit normal standard deviation in the large-shift limit, d = (1 - 0) / 1.
    for (kind, expected) in [
        (CashOrNothingCall, 1.0_f64.norm_cdf()),
        (CashOrNothingPut, (-1.0_f64).norm_cdf()),
        (AssetOrNothingCall, 1.0_f64.norm_cdf() + 1.0_f64.norm_pdf()),
        (
            AssetOrNothingPut,
            (-1.0_f64).norm_cdf() - 1.0_f64.norm_pdf(),
        ),
    ] {
        let v = engine
            .price_from_forward(kind, 1.0, 0.0, 1.0, 1.0, 1.0, true)
            .unwrap();
        assert_close(v.npv, expected, 2e-14, "displaced rate digital");
    }
}

#[test]
fn digital_rejects_unrepresentable_spreads_and_invalid_displaced_rates() {
    let kind = RateDigitalKind::CashOrNothingCall;
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::ShiftedLognormal { shift: 0.0 },
        RateDigitalSmile::Flat { vol: 0.2 },
        1e-5,
    )
    .unwrap();
    assert!(
        engine
            .price_via_call_spread_from_forward(kind, 1.0, 1.0, 1.0, 1.0, 1.0, true, 1e-20)
            .is_err()
    );
    assert!(
        engine
            .price_from_forward(kind, 1.0, -0.5, 0.0, 1.0, 1.0, true)
            .is_err()
    );
}

#[test]
fn digital_expiry_uses_actual_width_of_rounded_strike_pair() {
    use RateDigitalKind::{CashOrNothingCall, CashOrNothingPut};
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::ShiftedLognormal { shift: 0.0 },
        RateDigitalSmile::Flat { vol: 0.2 },
        1e-5,
    )
    .unwrap();
    // At 1.0 adjacent representable strikes have different spacing on each side.
    for (kind, fwd) in [
        (CashOrNothingCall, 1.0_f64.next_up()),
        (CashOrNothingPut, 1.0_f64.next_down()),
    ] {
        let v = engine
            .price_via_call_spread_from_forward(kind, fwd, 1.0, 0.0, 1.0, 1.0, true, 1.5e-16)
            .unwrap();
        assert_eq!(v.npv, 1.0);
    }
}

#[test]
fn dated_digital_requires_past_observations_and_filters_future_prints() {
    let today = d(2026, 1, 7);
    let start = today.add_days(2);
    let end = start.add_days(180);
    let paid = end.add_days(2);
    let clock = DayCounter::Act360IncludeLast;
    let curve = FlatForwardCurve::new(today, 0.03);
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::Flat { vol: 0.02 },
        1e-4,
    )
    .unwrap();
    let run = |fixing, history, as_of| {
        let opt = DatedRateDigitalOption::ibor_digital(
            RateDigitalKind::CashOrNothingCall,
            0.04,
            100.,
            true,
            fixing,
            start,
            end,
            paid,
            0.5,
            history,
        )
        .unwrap();
        engine.price(&opt, as_of, &curve, &curve, &clock)
    };
    let past = today.add_days(-1);
    let future = today.add_days(1);
    assert!(matches!(
        run(past, None, today),
        Err(KnockOutAndDigitalError::InvalidDates(_))
    ));
    assert_eq!(run(past, None, paid).unwrap().npv, 0.);
    for date in [past, today] {
        let v = run(date, Some(0.041), today).unwrap();
        let df = curve.discount_factor(clock.year_fraction(today, paid, None, None));
        assert_close(v.npv, 100. * df, 1e-13, "fixed digital");
        assert_eq!(v.vanilla_vega, 0.);
    }
    assert_eq!(run(today, None, today).unwrap().npv, 0.);
    assert_eq!(
        run(future, Some(0.08), today).unwrap(),
        run(future, None, today).unwrap()
    );
    let swaption = DatedRateDigitalOption::swaption_digital(
        RateDigitalKind::CashOrNothingCall,
        0.04,
        100.,
        true,
        past,
        paid,
        start,
        d(2028, 1, 9),
        Period::Years(1),
        Period::Months(6),
        &clock,
        &clock,
        &BitsetCalendar::null_calendar(),
        BusinessDayConvention::Unadjusted,
        RateDigitalSwaptionSettlement::CashLumpSum,
    )
    .unwrap();
    assert!(matches!(
        engine.price(&swaption, today, &curve, &curve, &clock),
        Err(KnockOutAndDigitalError::InvalidDates(_))
    ));
    assert_eq!(
        engine
            .price(&swaption, paid, &curve, &curve, &clock)
            .unwrap()
            .npv,
        0.
    );
}

#[test]
fn knockout_swap_observes_only_known_fixings_on_outstanding_coupons() {
    let today = d(2026, 1, 7);
    let end = d(2026, 7, 7);
    let curve = FlatForwardCurve::new(today, 0.03);
    let clock = DayCounter::Act360IncludeLast;
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.011).unwrap();
    let cfg = KnockOutSwapGridConfig::default();
    let run = |start, history, as_of| {
        let mut swap = make_ko_swap(SwapType::Payer, start, end, 0., vec![]);
        swap.float_coupons[0].historical_fixing = history;
        swap.price_lgm1f(as_of, &lgm, &curve, &curve, &clock, &cfg)
    };
    let past = today.add_days(-1);
    let future = today.add_days(1);
    assert!(matches!(
        run(past, None, today),
        Err(KnockOutAndDigitalError::InvalidDates(_))
    ));
    assert_eq!(run(past, None, end).unwrap().npv, 0.);
    let df = curve.discount_factor(clock.year_fraction(today, end, None, None));
    let tau = DayCounter::Act365Fixed.year_fraction(today, end, None, None);
    assert_close(
        run(today, Some(0.05), today).unwrap().npv,
        0.05 * tau * df,
        1e-14,
        "known coupon",
    );
    assert_close(
        run(today, None, today).unwrap().npv,
        1. - df,
        1e-14,
        "forecast today",
    );
    assert_eq!(
        run(future, Some(0.08), today).unwrap(),
        run(future, None, today).unwrap()
    );
}

#[test]
fn signed_sub_ulp_fixings_drive_digital_and_knockout_decisions() {
    let today = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let lgm = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.).unwrap();
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::Flat { vol: 0. },
        1e-4,
    )
    .unwrap();
    for r in [-1e-20, 1e-20] {
        let c = FlatForwardCurve::new(today, r);
        let kind = if r > 0. {
            RateDigitalKind::CashOrNothingCall
        } else {
            RateDigitalKind::CashOrNothingPut
        };
        for start in [today, today.add_days(365)] {
            let end = start.add_days(365);
            let option = DatedRateDigitalOption::ibor_digital(
                kind, 0., 1., true, start, start, end, end, 1., None,
            )
            .unwrap();
            let price = engine.price(&option, today, &c, &c, &dc).unwrap();
            assert!((price.forward_rate / r - 1.).abs() < 1e-14);
            assert_eq!(price.npv, 1.);
            let swaption = DatedRateDigitalOption::swaption_digital(
                kind,
                0.,
                1.,
                true,
                start,
                end,
                start,
                end,
                Period::Years(1),
                Period::Years(1),
                &dc,
                &dc,
                &BitsetCalendar::null_calendar(),
                BusinessDayConvention::Unadjusted,
                RateDigitalSwaptionSettlement::CashLumpSum,
            )
            .unwrap();
            assert_eq!(engine.price(&swaption, today, &c, &c, &dc).unwrap().npv, 1.);
            let knock = KnockOutSwapBarrierSpec {
                observation_date: start,
                barrier: 0.5 * r,
                direction: if r > 0. {
                    KnockOutDirection::UpAndOut
                } else {
                    KnockOutDirection::DownAndOut
                },
                observable: KnockOutSwapObservable::IborFixing {
                    fixing_start: start,
                    fixing_end: end,
                    index_accrual_fraction: 1.,
                },
                rebate: None,
            };
            let swap = make_ko_swap(SwapType::Payer, start, end, 0., vec![knock]);
            let p = swap
                .price_lgm1f(today, &lgm, &c, &c, &dc, &KnockOutSwapGridConfig::default())
                .unwrap();
            assert!((p.vanilla_swap_npv / r - 1.).abs() < 1e-14);
            assert_eq!((p.npv, p.survival_probability), (0., 0.));
        }
    }
}

#[test]
fn shifted_sabr_digital_keeps_the_unshifted_strike_gap() {
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::ShiftedLognormal { shift: 1e16 },
        RateDigitalSmile::ShiftedSabr {
            alpha: 1e-16,
            beta: 1.,
            rho: 0.,
            nu: 0.5,
        },
        1e-4,
    )
    .unwrap();
    // At rho=0 and beta=1, sigma = alpha (1+nu² T/12) z/asinh(z).
    let z = 0.5_f64;
    let chi = z.asinh();
    let scale = 1e-16 * (1. + 0.25 / 12.);
    let (vol, slope) = engine.smile_vol_and_skew(1., 0., 1.).unwrap();
    assert!((vol / (scale * z / chi) - 1.).abs() < 3e-15, "{vol:e}");
    let expected = -0.5 * scale * (chi - z / (1. + z * z).sqrt()) / (chi * chi);
    assert!((slope / expected - 1.).abs() < 2e-14, "{slope:e}");
}

#[test]
fn digital_preserves_tiny_skew_cash_and_large_tail_payments() {
    let kind = RateDigitalKind::CashOrNothingCall;
    for (model, f, k) in [
        (RateDigitalSmileModel::Normal, 0., 40.),
        (
            RateDigitalSmileModel::ShiftedLognormal { shift: 0. },
            1.,
            39.5_f64.exp(),
        ),
    ] {
        let engine =
            RateDigitalCallSpreadEngine::new(model, RateDigitalSmile::Flat { vol: 1. }, 1e-4)
                .unwrap();
        let pv = engine
            .price_from_forward(kind, f, k, 1., 1e300, 1., true)
            .unwrap();
        // 10^300 Phi(-40), evaluated with a 75 digit complementary error function.
        assert!((pv.npv / 3.65589354091503e-50 - 1.).abs() < 2e-12, "{pv:?}");
    }
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::LinearSkew {
            atm_vol: 0.01,
            anchor_strike: -0.01,
            skew: 1e-20,
        },
        1e-4,
    )
    .unwrap();
    let v = engine
        .price_from_forward(kind, -0.01, -0.01, 1., 1., 1., true)
        .unwrap();
    assert!((v.skew_adjustment_npv / (-1e-20 / std::f64::consts::TAU.sqrt()) - 1.).abs() < 1e-14);
}

#[test]
fn digital_rechecks_public_swaption_term_lengths_and_engine_parameters() {
    let today = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let c = FlatForwardCurve::new(today, 0.02);
    let start = today.add_days(365);
    let mut option = DatedRateDigitalOption::swaption_digital(
        RateDigitalKind::CashOrNothingCall,
        0.,
        1.,
        true,
        start,
        start,
        start,
        start.add_days(730),
        Period::Years(1),
        Period::Years(1),
        &dc,
        &dc,
        &BitsetCalendar::null_calendar(),
        BusinessDayConvention::Unadjusted,
        RateDigitalSwaptionSettlement::CashLumpSum,
    )
    .unwrap();
    let mut engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::Flat { vol: 0.01 },
        1e-4,
    )
    .unwrap();
    if let ql_rates::RateDigitalUnderlying::Swaption {
        fixed_accrual_fractions,
        ..
    } = &mut option.underlying
    {
        fixed_accrual_fractions.pop();
    }
    assert!(engine.price(&option, today, &c, &c, &dc).is_err());
    engine.smile = RateDigitalSmile::NormalSabr {
        alpha: 0.01,
        beta: 0.,
        rho: 1.,
        nu: 0.2,
    };
    assert!(engine.smile_vol_and_skew(-0.02, -0.02, 1.).is_err());
}

#[test]
fn normal_sabr_digital_preserves_mixed_risk_and_gamma() {
    fn price<T: Real>(forward: T, strike: T) -> T {
        let c = T::from_f64;
        RateDigitalCallSpreadEngine::new(
            RateDigitalSmileModel::Normal,
            RateDigitalSmile::NormalSabr {
                alpha: c(0.042),
                beta: c(0.5),
                rho: c(-0.25),
                nu: c(0.40),
            },
            1e-4,
        )
        .unwrap()
        .price_from_forward(
            RateDigitalKind::CashOrNothingPut,
            forward,
            strike,
            2.,
            c(100.),
            c(0.94),
            true,
        )
        .unwrap()
        .npv
    }
    let f = 0.036;
    for k in [0.032, 0.036] {
        let out = price(Dual2::<2>::variable(f, 0), Dual2::variable(k, 1));
        let h = 2e-6;
        let y = price(f, k);
        let d1 = (price(f + h, k) - price(f - h, k)) / (2. * h);
        let dff = (price(f + h, k) + price(f - h, k) - 2. * y) / (h * h);
        let dfk =
            (price(f + h, k + h) + price(f - h, k - h) - price(f + h, k - h) - price(f - h, k + h))
                / (4. * h * h);
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| [t.input(f), t.input(k)]);
        let p = price(x[0], x[1]);
        let tape = guard.stop().unwrap();
        let (_, g, hh) = tape.value_grad_and_hessian(&p, &x);
        for (ad, oracle, tolerance) in [
            (out.d1[0], d1, 2e-4),
            (out.d2[0][0], dff, 0.1),
            (out.d2[0][1], dfk, 0.1),
            (g[0], d1, 2e-4),
            (hh[0][0], dff, 0.1),
            (hh[0][1], dfk, 0.1),
        ] {
            assert_close(ad, oracle, tolerance, "normal SABR digital");
        }
    }
}

#[test]
fn tight_digital_price_spreads_keep_the_intrinsic_slope_on_both_sides() {
    use RateDigitalKind::{CashOrNothingCall, CashOrNothingPut};
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::Flat { vol: 1e-6 },
        1e-20,
    )
    .unwrap();
    for (f, kind) in [(0.03, CashOrNothingCall), (-0.03, CashOrNothingPut)] {
        let v = engine
            .price_via_call_spread_from_forward(kind, f, 0., 1., 0.125, 1., true, 1e-20)
            .unwrap();
        assert_eq!(v.npv, 0.125);
    }
}

#[test]
fn passive_zero_gearing_in_a_knockout_swap_needs_no_past_ibor_print() {
    let start = d(2025, 1, 2);
    let end = d(2025, 7, 2);
    let at = d(2025, 2, 2);
    let f = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let mut swap = make_ko_swap(SwapType::Payer, start, end, 0.01, vec![]);
    let model = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.01).unwrap();
    swap.float_coupons[0].gearing = 0.;
    swap.float_coupons[0].spread = 0.03;
    let v = swap
        .price_lgm1f(at, &model, &f, &f, &dc, &Default::default())
        .unwrap();
    assert_close(v.npv, 0.02 * 181. / 365., 1e-16, "fixed spread only");
}

#[test]
fn tight_digital_price_spreads_keep_smile_risk_when_endpoint_prices_round_together() {
    type J = Dual2<1>;
    let c = J::from_value;
    let f = J::variable(0., 0);
    for model in [
        RateDigitalSmileModel::Normal,
        RateDigitalSmileModel::ShiftedLognormal { shift: J::one() },
    ] {
        let engine = RateDigitalCallSpreadEngine::new(
            model,
            RateDigitalSmile::LinearSkew {
                atm_vol: c(0.01),
                anchor_strike: J::zero(),
                skew: c(0.2),
            },
            1e-20,
        )
        .unwrap();
        for kind in [
            RateDigitalKind::CashOrNothingCall,
            RateDigitalKind::CashOrNothingPut,
        ] {
            let direct = engine
                .price_from_forward(kind, f, J::zero(), 1., J::one(), J::one(), true)
                .unwrap()
                .npv;
            let spread = engine
                .price_via_call_spread_from_forward(
                    kind,
                    f,
                    J::zero(),
                    1.,
                    J::one(),
                    J::one(),
                    true,
                    1e-20,
                )
                .unwrap()
                .npv;
            assert_close(spread.val, direct.val, 1e-15, "cash");
            assert_close(spread.d1[0], direct.d1[0], 1e-13, "delta");
            assert_close(spread.d2[0][0], direct.d2[0][0], 2e-12, "gamma");
        }
    }
}

#[test]
fn quadratic_digital_uses_the_midpoint_of_the_rounded_strikes() {
    let k = 1.;
    let eps = 1.5e-16;
    let convexity = 1e14;
    let engine = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::QuadraticSmile {
            atm_vol: 0.01,
            anchor_strike: k,
            skew: 0.2,
            convexity,
        },
        eps,
    )
    .unwrap();
    let price = engine
        .price_via_call_spread_from_forward(
            RateDigitalKind::CashOrNothingCall,
            k,
            k,
            1.,
            1.,
            1.,
            true,
            eps,
        )
        .unwrap()
        .npv;
    // At 1, the next float is twice as far as the preceding float.
    // The mean strike is 1 + 2^-54. The ATM digital also shifts by that offset.
    let offset = 2_f64.powi(-54);
    let skew = 0.2 + convexity * offset;
    assert_close(
        price,
        0.5 - (skew + offset / 0.01) * 0_f64.norm_pdf(),
        2e-15,
        "rounded midpoint",
    );
}

#[test]
fn remote_digitals_include_the_cash_scale_in_every_vanilla_component() {
    use RateDigitalKind::*;
    let normal = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::Normal,
        RateDigitalSmile::Flat { vol: 1. },
        1e-4,
    )
    .unwrap();
    // Gaussian tail and first moment at the actual f64 endpoints, evaluated
    // with an 85-digit Mills expansion. The two gaps give distinct prices.
    for (eps, expected) in [
        (1e-4, 3.655_903_296_057_825e-150),
        (2e-3, 3.659_796_841_422_423e-150),
    ] {
        for (kind, k) in [
            (CashOrNothingCall, 40.),
            (CashOrNothingPut, -40.),
            (AssetOrNothingCall, 40.),
            (AssetOrNothingPut, -40.),
        ] {
            let value = normal
                .price_via_call_spread_from_forward(kind, 0., k, 1., 1e200, 1., true, eps)
                .unwrap()
                .npv;
            let expected = if kind.is_asset_or_nothing() {
                k * expected + k.signum() * 9.128_344_722_912_972e-152
            } else {
                expected
            };
            assert_close(value / expected, 1., 3e-12, "paid spread");
        }
    }

    let shifted = RateDigitalCallSpreadEngine::new(
        RateDigitalSmileModel::ShiftedLognormal { shift: 1. },
        RateDigitalSmile::Flat { vol: 1e-6 },
        1e-4,
    )
    .unwrap();
    // 1e200 times the difference of the two displaced Gaussian tails.
    for (kind, k, expected) in [
        (AssetOrNothingCall, 4e-5, 1.510_850_376_415_421e-154),
        (AssetOrNothingPut, -4e-5, -1.417_185_206_499_624e-154),
    ] {
        let value = shifted
            .price_from_forward(kind, 0., k, 1., 1e200, 1., true)
            .unwrap()
            .npv;
        assert_close(value / expected, 1., 1e-12, "paid shifted asset");
    }
}

mod knockout_limits {
    use super::*;
    type J = Dual2<1>;

    fn one_period<T: Real>(spread: T, gearing: T, notional: T) -> DatedKnockOutSwap<T> {
        let start = d(2025, 1, 2).add_days(365);
        let dc = DayCounter::Act365Fixed;
        let mut swap = DatedKnockOutSwap::vanilla(
            SwapType::Payer,
            notional,
            start,
            start.add_days(365),
            spread,
            Period::Years(1),
            Period::Years(1),
            &dc,
            &dc,
            &BitsetCalendar::null_calendar(),
            BusinessDayConvention::Unadjusted,
            spread,
            0,
            vec![],
        )
        .unwrap();
        swap.float_coupons[0].gearing = gearing;
        swap
    }

    fn observe<T: Real>(barrier: T, ibor: bool, up: bool) -> KnockOutSwapBarrierSpec<T> {
        let start = d(2025, 1, 2).add_days(365);
        KnockOutSwapBarrierSpec {
            observation_date: start,
            barrier,
            direction: if up {
                KnockOutDirection::UpAndOut
            } else {
                KnockOutDirection::DownAndOut
            },
            observable: if ibor {
                KnockOutSwapObservable::IborFixing {
                    fixing_start: start,
                    fixing_end: start.add_days(365),
                    index_accrual_fraction: 1.,
                }
            } else {
                KnockOutSwapObservable::RemainingSwapRate
            },
            rebate: None,
        }
    }

    fn price<T: Real>(
        swap: &DatedKnockOutSwap<T>,
        k: T,
        sigma: T,
        r: T,
    ) -> ql_rates::KnockOutSwapValuation<T> {
        let today = d(2025, 1, 2);
        let m = IrLgm1fParametrization::from_hull_white_constant(k, sigma).unwrap();
        let f = FlatForwardCurve::new(today, r);
        let disc = FlatForwardCurve::new(today, T::zero());
        let cfg = KnockOutSwapGridConfig {
            sx: 9.,
            nx: 20,
            sy: 8.,
            gl_order: 32,
        };
        swap.price_lgm1f(today, &m, &disc, &f, &DayCounter::Act365Fixed, &cfg)
            .unwrap()
    }

    #[test]
    fn small_positive_width_retains_the_normal_cut_and_its_risk() {
        for sigma in [0.01, 1e-14, 1e-16, 1e-200] {
            for ibor in [true, false] {
                let mut swap = one_period(J::zero(), J::one(), J::one());
                let x = J::variable(0.25, 0);
                swap.barriers.push(observe(x * sigma, ibor, true));
                // With H(t)=t, the [1,2] reset has log growth sigma*Z + 3*sigma²/2.
                let expected = ((x * sigma).ln_1p() / sigma - 1.5 * sigma).norm_cdf();
                let v =
                    price(&swap, J::zero(), J::from_value(sigma), J::zero()).survival_probability;
                assert_close(v.val, expected.val, 1e-13, "survival");
                assert_close(v.d1[0], expected.d1[0], 1e-12, "survival delta");
                assert_close(v.d2[0][0], expected.d2[0][0], 1e-12, "survival gamma");
            }
        }
        // Positive and negative gearing reverse the surviving half-space.
        for g in [1., -1., 1e-19] {
            let mut swap = one_period(0.03125, g, 1e18);
            swap.barriers.push(observe(0.03125, false, true));
            for sigma in [0.01, 1e-18] {
                let v = price(&swap, 0., sigma, 0.);
                assert_close(
                    v.survival_probability,
                    (-1.5 * sigma * g.signum()).norm_cdf(),
                    1e-13,
                    "signed survival",
                );
                if sigma == 1e-18 {
                    assert_close(
                        v.npv / g.abs(),
                        -0_f64.norm_pdf(),
                        1e-10,
                        "half-normal coupon",
                    );
                }
            }
        }
    }

    #[test]
    fn constant_rate_ties_and_adjacent_levels_remain_distinct() {
        let rate = 0.03125_f64;
        for up in [false, true] {
            for b in [rate.next_down(), rate, rate.next_up()] {
                let mut swap = one_period(rate, 0., 1.);
                swap.barriers.push(observe(b, false, up));
                let survives = if up { b > rate } else { b < rate };
                let v = price(&swap, 0., 0.01, 0.);
                assert_close(
                    v.survival_probability,
                    if survives { 1. } else { 0. },
                    1e-13,
                    "exact tie",
                );
            }
        }
    }

    #[test]
    fn netting_preserves_opposite_cash_risk_and_payment_delay() {
        let mut swap = one_period(0.03125, 1., 1e18);
        swap.barriers.push(observe(1., false, true));
        let v = price(&swap, 0., 0., 1e-18);
        assert_eq!((v.npv, v.vanilla_swap_npv), (1., 1.));

        let z = J::zero();
        let mut swap = one_period(z, z, J::one());
        let base = swap.fixed_coupons[0];
        let x = J::variable(0., 0);
        swap.fixed_coupons = [x * 1e30, x + x * x, -x * 1e30]
            .map(|fixed_rate| KnockOutSwapFixedCoupon { fixed_rate, ..base })
            .to_vec();
        let v = price(&swap, z, z, z);
        assert_eq!(v.npv.d1, [-1.]);
        assert_eq!(v.npv.d2, [[-2.]]);

        let mut swap = one_period(0., 1., 1.);
        swap.float_coupons[0].payment_date = d(2025, 1, 2).add_days(365 * 3);
        for k in [0.01, 40., 200., 400.] {
            let b = |k: f64| -(-k).exp_m1() / k;
            let expected = (-1e-4 * b(k) * b(k) * (-k).exp() * b(2. * k)).exp_m1();
            let v = price(&swap, k, 0.01, 0.);
            assert_close(v.npv / expected, 1., 2e-13, "lagged reset");
        }
        let mut swap = one_period(0., 1., 1e308);
        swap.fixed_coupons[0].accrual_fraction = 2.;
        swap.float_coupons[0].accrual_fraction = 2.;
        let v = price(&swap, 0., 0., 1e-8);
        assert_close(
            v.npv / 1e308 / 2.,
            1e-8_f64.exp_m1(),
            1e-22,
            "large notional",
        );
    }
}
