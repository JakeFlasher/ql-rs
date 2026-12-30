use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_fixed_income::{
    BondBasketConstituent, BondCreditCurve, DatedBondBasket, DatedBondTerms, DatedFixedBondSpec,
    LgmCallPutPriceQuote, LgmCallableBondCallPutEvent, LgmCallableBondCoupon,
    LgmCallableBondCreditMode, LgmCallableBondError, LgmCallableBondModel,
    LgmCallableBondRollbackMethod, LgmCallableBondSpec, NumericLgmCallableBondConfig,
    NumericLgmCallableBondEngine, solve_implied_bond_spread,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency, Thirty360Convention,
};
use std::sync::Arc;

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

fn make_bond<T: Real>(
    effective: Date,
    maturity: Date,
    notional: T,
    coupon_rate: T,
    events: Vec<LgmCallableBondCallPutEvent<T>>,
) -> LgmCallableBondSpec<T> {
    LgmCallableBondSpec::from_fixed_schedule(
        effective,
        maturity,
        notional,
        coupon_rate,
        Frequency::Semiannual,
        Arc::new(BitsetCalendar::null_calendar()),
        BusinessDayConvention::Unadjusted,
        DayCounter::Act365Fixed,
        events,
    )
    .expect("valid fixed bond spec")
}

fn flat_credit<T: Real>(as_of: Date, hazard: T) -> BondCreditCurve<T> {
    BondCreditCurve::FlatHazardRate {
        reference_date: as_of,
        hazard_rate: hazard,
        day_counter: DayCounter::Act365Fixed,
    }
}

/// Independent analytical risky bond valuation matching both credit modes.
#[allow(clippy::too_many_arguments)]
fn independent_analytical_risky_bond(
    bond: &LgmCallableBondSpec<f64>,
    as_of: Date,
    flat_r: f64,
    static_spread: f64,
    hazard: f64,
    recovery: f64,
    credit_mode: LgmCallableBondCreditMode,
    credit_steps_per_year: usize,
) -> f64 {
    let dc = DayCounter::Act365Fixed;
    let t_red = dc.year_fraction(as_of, bond.redemption_date, None, None);
    let mut raw = vec![0.0, t_red];
    for c in &bond.coupons {
        let tp = dc.year_fraction(as_of, c.payment_date, None, None);
        if tp > 0.0 {
            raw.push(tp);
        }
    }
    raw.sort_by(|a, b| a.total_cmp(b));
    raw.dedup_by(|b, a| (*b - *a).abs() <= 1e-11);

    let mut times = vec![raw[0]];
    for w in raw.windows(2) {
        let dt = w[1] - w[0];
        if credit_mode == LgmCallableBondCreditMode::StepSurvivalRecovery
            && hazard >= 0.0
            && dt > 1e-11
        {
            let n_sub = ((dt * credit_steps_per_year as f64).ceil() as usize).max(1);
            for j in 1..n_sub {
                times.push(w[0] + dt * (j as f64) / (n_sub as f64));
            }
        }
        times.push(w[1]);
    }

    let p_ref = |t: f64| (-flat_r * t).exp();
    let q_surv = |t: f64| (-hazard * t).exp();

    let mut pv = 0.0;
    for c in &bond.coupons {
        let tp = dc.year_fraction(as_of, c.payment_date, None, None);
        if tp > 1e-11 {
            let df = match credit_mode {
                LgmCallableBondCreditMode::StepSurvivalRecovery => {
                    p_ref(tp) * (-static_spread * tp).exp() * q_surv(tp)
                }
                LgmCallableBondCreditMode::EffectiveBondDiscount => {
                    p_ref(tp) * (-static_spread * tp).exp() * q_surv(tp).powf(1.0 - recovery)
                }
            };
            pv += c.amount * df;
        }
    }
    let df_red = match credit_mode {
        LgmCallableBondCreditMode::StepSurvivalRecovery => {
            p_ref(t_red) * (-static_spread * t_red).exp() * q_surv(t_red)
        }
        LgmCallableBondCreditMode::EffectiveBondDiscount => {
            p_ref(t_red) * (-static_spread * t_red).exp() * q_surv(t_red).powf(1.0 - recovery)
        }
    };
    pv += bond.redemption_amount * df_red;

    if credit_mode == LgmCallableBondCreditMode::StepSurvivalRecovery && hazard > 0.0 {
        for w in times.windows(2) {
            let dq = q_surv(w[0]) - q_surv(w[1]);
            let tm = 0.5 * (w[0] + w[1]);
            pv += dq * recovery * bond.notional * p_ref(tm) * (-static_spread * tm).exp();
        }
    }
    pv
}

#[test]
fn short_first_coupon_uses_the_regular_period_for_price_accrual_and_risk() {
    type D = Dual<1>;
    let a = d(2025, 5, 18);
    let s = d(2025, 6, 1);
    let bond = LgmCallableBondSpec::from_fixed_schedule(
        a,
        d(2026, 7, 15),
        D::from_value(100.),
        D::variable(0.05, 0),
        Frequency::Semiannual,
        Arc::new(BitsetCalendar::null_calendar()),
        BusinessDayConvention::Unadjusted,
        DayCounter::ActActIsma,
        vec![],
    )
    .unwrap();
    // 58-day stub in the 181-day regular period from Jan 15 to Jul 15.
    for (cash, days) in [
        (bond.coupons[0].amount, 58.),
        (bond.accrued_interest_at(s).unwrap(), 14.),
    ] {
        assert_close(cash.val, 2.5 * days / 181., 1e-14, "ICMA payment");
        assert_close(cash.d[0], 50. * days / 181., 1e-13, "ICMA coupon risk");
    }
}

#[test]
fn fixed_schedule_rejects_nonrecurring_frequencies() {
    for frequency in [Frequency::Once, Frequency::NoFrequency] {
        assert!(matches!(
            LgmCallableBondSpec::from_fixed_schedule(
                d(2025, 1, 2),
                d(2028, 1, 2),
                100.0,
                0.05,
                frequency,
                Arc::new(BitsetCalendar::null_calendar()),
                BusinessDayConvention::Unadjusted,
                DayCounter::Act365Fixed,
                vec![],
            ),
            Err(LgmCallableBondError::InvalidInput(_))
        ));
    }
}

#[test]
fn callable_bond_zero_vol_and_high_strike_analytical_parity() {
    let as_of = d(2025, 1, 2);
    let maturity = d(2030, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let flat_r = 0.035;
    let static_spread = 0.0045;
    let hazard = 0.015;
    let recovery = 0.40;
    let curve = FlatForwardCurve::with_day_counter(as_of, flat_r, dc.clone());
    let credit = flat_credit(as_of, hazard);

    let call_dates = [d(2027, 1, 2), d(2028, 1, 2), d(2029, 1, 2)];
    let high_call_events: Vec<_> = call_dates
        .iter()
        .map(|&dt| {
            LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(500.0))
        })
        .collect();
    let bond_plain = make_bond(as_of, maturity, 100.0, 0.055, vec![]);
    let bond_high_call = make_bond(as_of, maturity, 100.0, 0.055, high_call_events);

    for &credit_mode in &[
        LgmCallableBondCreditMode::StepSurvivalRecovery,
        LgmCallableBondCreditMode::EffectiveBondDiscount,
    ] {
        let analytic = independent_analytical_risky_bond(
            &bond_plain,
            as_of,
            flat_r,
            static_spread,
            hazard,
            recovery,
            credit_mode,
            12,
        );

        // 1. Zero-vol exact parity for both Gauss-Hermite and Crank-Nicolson.
        for &method in &[
            LgmCallableBondRollbackMethod::GaussHermiteConvolution,
            LgmCallableBondRollbackMethod::CrankNicolson,
        ] {
            let cfg = NumericLgmCallableBondConfig {
                rollback_method: method,
                credit_mode,
                american_steps_per_year: 12,
                credit_steps_per_year: 12,
                ..NumericLgmCallableBondConfig::default()
            };
            let eng0 = NumericLgmCallableBondEngine::from_hull_white(0.03, 0.0, cfg).unwrap();
            let v_plain = eng0
                .price(
                    &bond_plain,
                    as_of,
                    &curve,
                    &dc,
                    static_spread,
                    Some(&credit),
                    recovery,
                )
                .unwrap();
            let v_high = eng0
                .price(
                    &bond_high_call,
                    as_of,
                    &curve,
                    &dc,
                    static_spread,
                    Some(&credit),
                    recovery,
                )
                .unwrap();
            assert_close(v_plain.dirty_npv, analytic, 1e-12, "plain zero-vol");
            assert_close(v_high.dirty_npv, analytic, 1e-12, "high-strike zero-vol");
            assert_close(v_high.embedded_option_value, 0.0, 1e-12, "zero option val");
        }

        // 2. Positive-vol martingale & stochastic recovery exactness (unreachable call strike).
        let cfg_gh = NumericLgmCallableBondConfig {
            credit_mode,
            ..NumericLgmCallableBondConfig::default()
        };
        let eng_vol = NumericLgmCallableBondEngine::from_hull_white(0.03, 0.012, cfg_gh).unwrap();
        let v_vol = eng_vol
            .price(
                &bond_high_call,
                as_of,
                &curve,
                &dc,
                static_spread,
                Some(&credit),
                recovery,
            )
            .unwrap();
        assert_close(
            v_vol.dirty_npv,
            analytic,
            1e-7,
            "positive-vol unreachable call martingale parity",
        );
        assert_close(
            v_vol.underlying_noncallable_dirty_npv,
            analytic,
            1e-12,
            "underlying analytical",
        );
    }

    // 3. At zero recovery (R = 0), StepSurvivalRecovery and EffectiveBondDiscount match identically.
    let eng_step = NumericLgmCallableBondEngine::from_hull_white(
        0.03,
        0.01,
        NumericLgmCallableBondConfig {
            credit_mode: LgmCallableBondCreditMode::StepSurvivalRecovery,
            ..NumericLgmCallableBondConfig::default()
        },
    )
    .unwrap();
    let eng_eff = NumericLgmCallableBondEngine::from_hull_white(
        0.03,
        0.01,
        NumericLgmCallableBondConfig {
            credit_mode: LgmCallableBondCreditMode::EffectiveBondDiscount,
            ..NumericLgmCallableBondConfig::default()
        },
    )
    .unwrap();
    let v_step_r0 = eng_step
        .price(
            &bond_plain,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            0.0,
        )
        .unwrap();
    let v_eff_r0 = eng_eff
        .price(
            &bond_plain,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            0.0,
        )
        .unwrap();
    assert_close(
        v_step_r0.dirty_npv,
        v_eff_r0.dirty_npv,
        1e-12,
        "R=0 step vs effective credit mode parity",
    );

    // 4. PiecewiseHazardRate & SurvivalProbabilities match flat hazard when constant.
    let pw_credit = BondCreditCurve::PiecewiseHazardRate {
        reference_date: as_of,
        times: vec![1.0, 3.0, 6.0],
        hazard_rates: vec![hazard, hazard, hazard],
        day_counter: dc.clone(),
    };
    let surv_credit = BondCreditCurve::SurvivalProbabilities {
        reference_date: as_of,
        times: vec![1.0, 3.0, 6.0],
        survival_probs: vec![
            (-hazard * 1.0).exp(),
            (-hazard * 3.0).exp(),
            (-hazard * 6.0).exp(),
        ],
        day_counter: dc.clone(),
    };
    let v_flat = eng_step
        .price(
            &bond_plain,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    let v_pw = eng_step
        .price(
            &bond_plain,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&pw_credit),
            recovery,
        )
        .unwrap();
    let v_sp = eng_step
        .price(
            &bond_plain,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&surv_credit),
            recovery,
        )
        .unwrap();
    assert_close(
        v_pw.dirty_npv,
        v_flat.dirty_npv,
        1e-12,
        "piecewise hazard parity",
    );
    assert_close(
        v_sp.dirty_npv,
        v_flat.dirty_npv,
        1e-12,
        "survival prob parity",
    );

    // 5. from_dated_bond_terms matches from_fixed_schedule.
    let fixed_spec = DatedFixedBondSpec::new(
        as_of,
        maturity,
        0.055,
        Frequency::Semiannual,
        100.0,
        Arc::new(BitsetCalendar::null_calendar()),
        BusinessDayConvention::Unadjusted,
        DayCounter::Act365Fixed,
    );
    let dated_terms = DatedBondTerms::try_from_spec(&fixed_spec).unwrap();
    let from_terms =
        LgmCallableBondSpec::from_dated_bond_terms(&dated_terms, 100.0, vec![]).unwrap();
    let v_terms = eng_step
        .price(
            &from_terms,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    assert_close(
        v_terms.dirty_npv,
        v_flat.dirty_npv,
        1e-11,
        "from_dated_bond_terms parity",
    );

    // 6. StepSurvivalRecovery converges at O(dt^2) to exact continuous recovery integral.
    let t_red = dc.year_fraction(as_of, maturity, None, None);
    let exact_cont_coupons_red: f64 = bond_plain
        .coupons
        .iter()
        .map(|c| {
            let tp = dc.year_fraction(as_of, c.payment_date, None, None);
            c.amount * (-(flat_r + static_spread + hazard) * tp).exp()
        })
        .sum::<f64>()
        + bond_plain.redemption_amount * (-(flat_r + static_spread + hazard) * t_red).exp();
    let rate_tot = flat_r + static_spread + hazard;
    let exact_cont_rec =
        recovery * bond_plain.notional * (hazard / rate_tot) * (1.0 - (-rate_tot * t_red).exp());
    let exact_cont = exact_cont_coupons_red + exact_cont_rec;
    let err_at_steps = |steps: usize| -> f64 {
        let eng = NumericLgmCallableBondEngine::from_hull_white(
            0.03,
            0.0,
            NumericLgmCallableBondConfig {
                credit_steps_per_year: steps,
                ..NumericLgmCallableBondConfig::default()
            },
        )
        .unwrap();
        (eng.price(
            &bond_plain,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap()
        .dirty_npv
            - exact_cont)
            .abs()
    };
    let (e12, e24, e48) = (err_at_steps(12), err_at_steps(24), err_at_steps(48));
    assert!(e12 < 1e-5 && e24 < e12 * 0.3 && e48 < e24 * 0.3);
}

#[test]
fn callable_putable_ordering_conventions_and_solver_parity() {
    let issue = d(2024, 10, 1);
    let as_of = d(2025, 1, 15); // mid-period valuation -> positive accrued interest
    let maturity = d(2030, 10, 1);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.04, dc.clone());
    let credit = flat_credit(as_of, 0.01);
    let static_spread = 0.0025;
    let recovery = 0.40;

    let ex_dates = [
        d(2026, 10, 1),
        d(2027, 10, 1),
        d(2028, 10, 1),
        d(2029, 10, 1),
    ];
    let calls: Vec<_> = ex_dates
        .iter()
        .map(|&dt| {
            LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(100.5))
        })
        .collect();
    let puts: Vec<_> = ex_dates
        .iter()
        .map(|&dt| LgmCallableBondCallPutEvent::bermudan_put(dt, LgmCallPutPriceQuote::Clean(99.5)))
        .collect();
    let mut both = calls.clone();
    both.extend(puts.iter().copied());

    let b_plain = make_bond(issue, maturity, 100.0, 0.0525, vec![]);
    let b_call = make_bond(issue, maturity, 100.0, 0.0525, calls);
    let b_put = make_bond(issue, maturity, 100.0, 0.0525, puts);
    let b_both = make_bond(issue, maturity, 100.0, 0.0525, both);

    let cfg_gh = NumericLgmCallableBondConfig::default();
    let eng_gh = NumericLgmCallableBondEngine::from_hull_white(0.03, 0.012, cfg_gh).unwrap();

    let v_plain = eng_gh
        .price(
            &b_plain,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    let v_call = eng_gh
        .price(
            &b_call,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    let v_put = eng_gh
        .price(
            &b_put,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    let v_both = eng_gh
        .price(
            &b_both,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();

    // Accrued interest is strictly positive on mid-period as_of.
    assert!(v_plain.accrued_interest > 1.0);
    for v in [v_plain, v_call, v_put, v_both] {
        assert_close(
            v.clean_npv,
            v.dirty_npv - v.accrued_interest,
            1e-12,
            "clean=dirty-acc",
        );
        assert_close(
            v.embedded_option_value,
            v.dirty_npv - v.underlying_noncallable_dirty_npv,
            1e-12,
            "embedded option decomposition",
        );
    }

    // Strict Putable > NonCallable > Callable ordering and Callable <= CallablePutable <= Putable.
    assert!(
        v_put.dirty_npv > v_plain.dirty_npv + 0.1,
        "putable {} should strictly exceed plain {}",
        v_put.dirty_npv,
        v_plain.dirty_npv
    );
    assert!(
        v_plain.dirty_npv > v_call.dirty_npv + 0.1,
        "plain {} should strictly exceed callable {}",
        v_plain.dirty_npv,
        v_call.dirty_npv
    );
    assert!(v_call.embedded_option_value < -0.1);
    assert!(v_put.embedded_option_value > 0.1);
    assert!(v_call.dirty_npv < v_both.dirty_npv && v_both.dirty_npv < v_put.dirty_npv);

    // Mid-period exercise date: Clean(K) vs Dirty(K + accrued_at_ex) exact identity.
    let mid_ex = d(2027, 7, 1); // halfway between 2027-04-01 and 2027-10-01
    let acc_mid = b_plain.accrued_interest_at(mid_ex).unwrap();
    assert!(acc_mid > 1.0);
    let b_mid_clean = make_bond(
        issue,
        maturity,
        100.0,
        0.0525,
        vec![LgmCallableBondCallPutEvent::bermudan_call(
            mid_ex,
            LgmCallPutPriceQuote::Clean(100.0),
        )],
    );
    let b_mid_dirty = make_bond(
        issue,
        maturity,
        100.0,
        0.0525,
        vec![LgmCallableBondCallPutEvent::bermudan_call(
            mid_ex,
            LgmCallPutPriceQuote::Dirty(100.0 + acc_mid),
        )],
    );
    let v_mc = eng_gh
        .price(
            &b_mid_clean,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    let v_md = eng_gh
        .price(
            &b_mid_dirty,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    assert_close(
        v_mc.dirty_npv,
        v_md.dirty_npv,
        1e-12,
        "mid-period clean vs dirty strike equivalence",
    );

    // American callable over [2026-10-01, 2029-10-01] <= Bermudan callable on annual dates.
    let b_amer = make_bond(
        issue,
        maturity,
        100.0,
        0.0525,
        vec![LgmCallableBondCallPutEvent::american_call(
            d(2026, 10, 1),
            d(2029, 10, 1),
            LgmCallPutPriceQuote::Clean(100.5),
        )],
    );
    let v_amer = eng_gh
        .price(
            &b_amer,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    assert!(
        v_amer.dirty_npv < v_call.dirty_npv,
        "American callable {} should be <= Bermudan callable {}",
        v_amer.dirty_npv,
        v_call.dirty_npv
    );

    // Crank-Nicolson PDE rollback agrees tightly with Gauss-Hermite convolution.
    let cfg_cn = NumericLgmCallableBondConfig {
        rollback_method: LgmCallableBondRollbackMethod::CrankNicolson,
        sx: 6.5,
        nx: 16,
        american_steps_per_year: 36,
        ..NumericLgmCallableBondConfig::default()
    };
    let eng_cn = NumericLgmCallableBondEngine::from_hull_white(0.03, 0.012, cfg_cn).unwrap();
    let v_call_cn = eng_cn
        .price(
            &b_call,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    let v_put_cn = eng_cn
        .price(
            &b_put,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    assert_close(
        v_call_cn.dirty_npv,
        v_call.dirty_npv,
        3e-2,
        "CN vs GH callable",
    );
    assert_close(
        v_put_cn.dirty_npv,
        v_put.dirty_npv,
        3e-2,
        "CN vs GH putable",
    );

    // Piecewise Hull-White with constant knots matches constant Hull-White to machine precision.
    let pw_model = LgmCallableBondModel::hull_white_piecewise(
        vec![1.5, 3.5],
        vec![0.03, 0.03, 0.03],
        vec![0.012, 0.012, 0.012],
    )
    .unwrap();
    let eng_pw = NumericLgmCallableBondEngine::new(pw_model, cfg_gh).unwrap();
    let v_call_pw = eng_pw
        .price(
            &b_call,
            as_of,
            &curve,
            &dc,
            static_spread,
            Some(&credit),
            recovery,
        )
        .unwrap();
    assert_close(
        v_call_pw.dirty_npv,
        v_call.dirty_npv,
        1e-12,
        "piecewise vs constant HW parity",
    );
}

#[test]
fn solve_implied_bond_spread_roundtrip_and_error_checks() {
    let issue = d(2024, 9, 15);
    let as_of = d(2025, 1, 15);
    let maturity = d(2030, 9, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.035, dc.clone());
    let credit = flat_credit(as_of, 0.012);
    let recovery = 0.40;

    let call_events = vec![
        LgmCallableBondCallPutEvent::bermudan_call(
            d(2027, 9, 15),
            LgmCallPutPriceQuote::Clean(101.0),
        ),
        LgmCallableBondCallPutEvent::bermudan_call(
            d(2028, 9, 15),
            LgmCallPutPriceQuote::Clean(100.5),
        ),
        LgmCallableBondCallPutEvent::bermudan_call(
            d(2029, 9, 15),
            LgmCallPutPriceQuote::Clean(100.0),
        ),
    ];
    let b_plain = make_bond(issue, maturity, 100.0, 0.055, vec![]);
    let b_call = make_bond(issue, maturity, 100.0, 0.055, call_events);

    for &credit_mode in &[
        LgmCallableBondCreditMode::StepSurvivalRecovery,
        LgmCallableBondCreditMode::EffectiveBondDiscount,
    ] {
        let cfg = NumericLgmCallableBondConfig {
            credit_mode,
            ..NumericLgmCallableBondConfig::default()
        };
        let eng = NumericLgmCallableBondEngine::from_hull_white(0.03, 0.011, cfg).unwrap();

        for bond in [&b_plain, &b_call] {
            for &s_true in &[-0.005, 0.0, 0.0085, 0.0275] {
                let val = eng
                    .price(bond, as_of, &curve, &dc, s_true, Some(&credit), recovery)
                    .unwrap();

                let s_dirty = solve_implied_bond_spread(
                    &eng,
                    bond,
                    as_of,
                    &curve,
                    &dc,
                    Some(&credit),
                    recovery,
                    LgmCallPutPriceQuote::Dirty(val.dirty_npv),
                    (-0.20, 0.50),
                )
                .unwrap();
                assert_close(s_dirty, s_true, 1e-12, "implied spread dirty roundtrip");

                let s_clean = solve_implied_bond_spread(
                    &eng,
                    bond,
                    as_of,
                    &curve,
                    &dc,
                    Some(&credit),
                    recovery,
                    LgmCallPutPriceQuote::Clean(val.clean_npv),
                    (-0.20, 0.50),
                )
                .unwrap();
                assert_close(s_clean, s_true, 1e-12, "implied spread clean roundtrip");
            }
        }
    }

    // Error paths: unbracketed target & inverted bracket.
    let eng = NumericLgmCallableBondEngine::from_hull_white(
        0.03,
        0.01,
        NumericLgmCallableBondConfig::default(),
    )
    .unwrap();
    let err_unbrack = solve_implied_bond_spread(
        &eng,
        &b_plain,
        as_of,
        &curve,
        &dc,
        Some(&credit),
        recovery,
        LgmCallPutPriceQuote::Dirty(500.0),
        (-0.05, 0.10),
    );
    assert!(matches!(
        err_unbrack,
        Err(LgmCallableBondError::SpreadSolveFailed(_))
    ));
    let err_brack = solve_implied_bond_spread(
        &eng,
        &b_plain,
        as_of,
        &curve,
        &dc,
        Some(&credit),
        recovery,
        LgmCallPutPriceQuote::Dirty(100.0),
        (0.10, -0.05),
    );
    assert!(matches!(
        err_brack,
        Err(LgmCallableBondError::InvalidInput(_))
    ));
}

#[test]
fn dated_bond_basket_linearity_jtd_dv01_and_multicurve() {
    let as_of = d(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve_usd = FlatForwardCurve::with_day_counter(as_of, 0.038, dc.clone());
    let curve_eur = FlatForwardCurve::with_day_counter(as_of, 0.026, dc.clone());

    let b1 = make_bond(d(2024, 10, 15), d(2028, 10, 15), 100.0, 0.050, vec![]);
    let b2 = make_bond(d(2024, 8, 15), d(2030, 8, 15), 100.0, 0.058, vec![]);
    let b3 = make_bond(d(2024, 11, 15), d(2029, 11, 15), 100.0, 0.045, vec![]);
    let b4 = make_bond(d(2024, 7, 15), d(2031, 7, 15), 100.0, 0.062, vec![]);

    let c1 = BondBasketConstituent {
        issuer_id: "ISSUER_A".to_string(),
        bond_id: "A_2028".to_string(),
        weight: 2_000.0,
        fx_rate_to_base: 1.0,
        bond: b1.clone(),
        static_spread: 0.0080,
        credit_curve: Some(flat_credit(as_of, 0.012)),
        recovery_rate: 0.40,
    };
    let c2 = BondBasketConstituent {
        issuer_id: "ISSUER_A".to_string(),
        bond_id: "A_2030".to_string(),
        weight: 1_500.0,
        fx_rate_to_base: 1.0,
        bond: b2.clone(),
        static_spread: 0.0110,
        credit_curve: Some(flat_credit(as_of, 0.012)),
        recovery_rate: 0.40,
    };
    let c3 = BondBasketConstituent {
        issuer_id: "ISSUER_B".to_string(),
        bond_id: "B_2029".to_string(),
        weight: 3_000.0,
        fx_rate_to_base: 1.08,
        bond: b3.clone(),
        static_spread: 0.0045,
        credit_curve: Some(flat_credit(as_of, 0.006)),
        recovery_rate: 0.50,
    };
    let c4 = BondBasketConstituent {
        issuer_id: "ISSUER_C".to_string(),
        bond_id: "C_2031".to_string(),
        weight: 1_000.0,
        fx_rate_to_base: 1.0,
        bond: b4.clone(),
        static_spread: 0.0165,
        credit_curve: Some(flat_credit(as_of, 0.025)),
        recovery_rate: 0.30,
    };

    // 1. Single-constituent basket matches NumericLgmCallableBondEngine identically.
    let single = DatedBondBasket::new(vec![c1.clone()]).unwrap();
    let v_single = single.value(as_of, &curve_usd, &dc).unwrap();
    let eng = NumericLgmCallableBondEngine::from_hull_white(
        0.03,
        0.01,
        NumericLgmCallableBondConfig::default(),
    )
    .unwrap();
    let v_eng = eng
        .price(
            &c1.bond,
            as_of,
            &curve_usd,
            &dc,
            c1.static_spread,
            c1.credit_curve.as_ref(),
            c1.recovery_rate,
        )
        .unwrap();
    assert_close(
        v_single.constituents[0].standalone_dirty_npv,
        v_eng.dirty_npv,
        1e-12,
        "single basket vs engine dirty",
    );
    assert_close(
        v_single.dirty_npv,
        c1.weight * v_eng.dirty_npv,
        1e-10,
        "single basket weighted dirty",
    );
    assert_close(
        v_single.basket_spread,
        c1.static_spread,
        1e-14,
        "single basket spread",
    );

    // 2. Full basket linearity, JTD aggregation, and spread DV01 vs FD.
    let basket =
        DatedBondBasket::new(vec![c1.clone(), c2.clone(), c3.clone(), c4.clone()]).unwrap();
    let val = basket.value(as_of, &curve_usd, &dc).unwrap();
    assert_eq!(val.constituents.len(), 4);
    assert_eq!(val.issuer_jtd.len(), 3);

    // Exact per-constituent & per-issuer JTD check.
    let mut sum_jtd = 0.0;
    for (ci, vi) in basket.constituents.iter().zip(&val.constituents) {
        let expected_jtd = ci.weight
            * ci.fx_rate_to_base
            * (vi.standalone_dirty_npv - ci.recovery_rate * ci.bond.notional);
        assert_close(vi.jump_to_default, expected_jtd, 1e-10, "constituent JTD");
        sum_jtd += expected_jtd;
    }
    assert_close(val.total_jtd, sum_jtd, 1e-10, "total JTD sum");
    assert_close(
        val.issuer_jtd["ISSUER_A"],
        val.constituents[0].jump_to_default + val.constituents[1].jump_to_default,
        1e-10,
        "shared issuer JTD aggregation",
    );
    let issuer_sum: f64 = val.issuer_jtd.values().sum();
    assert_close(
        issuer_sum,
        val.total_jtd,
        1e-10,
        "issuer map sums to total JTD",
    );

    // Weight-scaling linearity & basket-spread invariance.
    let scale = 2.75;
    let scaled = DatedBondBasket::new(
        basket
            .constituents
            .iter()
            .map(|c| BondBasketConstituent {
                weight: c.weight * scale,
                ..c.clone()
            })
            .collect(),
    )
    .unwrap();
    let v_scaled = scaled.value(as_of, &curve_usd, &dc).unwrap();
    assert_close(
        v_scaled.dirty_npv,
        val.dirty_npv * scale,
        1e-9,
        "scaled dirty",
    );
    assert_close(
        v_scaled.clean_npv,
        val.clean_npv * scale,
        1e-9,
        "scaled clean",
    );
    assert_close(
        v_scaled.spread_dv01,
        val.spread_dv01 * scale,
        1e-11,
        "scaled dv01",
    );
    assert_close(
        v_scaled.total_jtd,
        val.total_jtd * scale,
        1e-9,
        "scaled jtd",
    );
    assert_close(
        v_scaled.basket_spread,
        val.basket_spread,
        1e-14,
        "spread scale invariance",
    );

    // Identical-spread invariance.
    let flat_sp = 0.0123;
    let same_sp = DatedBondBasket::new(
        basket
            .constituents
            .iter()
            .map(|c| BondBasketConstituent {
                static_spread: flat_sp,
                ..c.clone()
            })
            .collect(),
    )
    .unwrap();
    assert_close(
        same_sp.value(as_of, &curve_usd, &dc).unwrap().basket_spread,
        flat_sp,
        1e-14,
        "uniform spread invariance",
    );

    // Spread DV01 matches central FD parallel 1bp spread shift.
    let h = 1e-6;
    let bump = |dh: f64| {
        DatedBondBasket::new(
            basket
                .constituents
                .iter()
                .map(|c| BondBasketConstituent {
                    static_spread: c.static_spread + dh,
                    ..c.clone()
                })
                .collect(),
        )
        .unwrap()
        .value(as_of, &curve_usd, &dc)
        .unwrap()
        .dirty_npv
    };
    let dv01_fd = -(bump(h) - bump(-h)) / (2.0 * h) * 1e-4;
    assert_close(val.spread_dv01, dv01_fd, 1e-7, "basket spread DV01 vs FD");

    // Multi-curve valuation matches sum of individual curves.
    let curves: Vec<&dyn YieldTermStructure<f64>> =
        vec![&curve_usd, &curve_usd, &curve_eur, &curve_usd];
    let v_multi = basket.value_with_curves(as_of, &curves, &dc).unwrap();
    let v_b3_eur = DatedBondBasket::new(vec![c3.clone()])
        .unwrap()
        .value(as_of, &curve_eur, &dc)
        .unwrap();
    assert_close(
        v_multi.constituents[2].weighted_dirty_npv,
        v_b3_eur.dirty_npv,
        1e-10,
        "EUR constituent multi-curve parity",
    );
}

#[test]
fn ad_dual_and_arena_tape_sensitivities_vs_central_fd() {
    let issue = d(2024, 10, 1);
    let as_of = d(2025, 1, 15);
    let maturity = d(2029, 10, 1);
    let dc = DayCounter::Act365Fixed;

    let call_dates = [d(2026, 10, 1), d(2027, 10, 1), d(2028, 10, 1)];
    let cfg = NumericLgmCallableBondConfig {
        smooth_exercise_eps: Some(0.05),
        ..NumericLgmCallableBondConfig::default()
    };

    let eval_callable =
        |r: f64, sigma: f64, spread: f64, hazard: f64, rec: f64, k_call: f64| -> f64 {
            let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
            let credit = flat_credit(as_of, hazard);
            let events: Vec<_> = call_dates
                .iter()
                .map(|&dt| {
                    LgmCallableBondCallPutEvent::bermudan_call(
                        dt,
                        LgmCallPutPriceQuote::Clean(k_call),
                    )
                })
                .collect();
            let bond = make_bond(issue, maturity, 100.0, 0.055, events);
            let eng = NumericLgmCallableBondEngine::from_hull_white(0.03, sigma, cfg).unwrap();
            eng.price(&bond, as_of, &curve, &dc, spread, Some(&credit), rec)
                .unwrap()
                .dirty_npv
        };

    let (r0, sig0, sp0, haz0, rec0, k0) = (0.04, 0.012, 0.005, 0.012, 0.40, 100.5);
    let h = 1e-5;
    let fd_r = (eval_callable(r0 + h, sig0, sp0, haz0, rec0, k0)
        - eval_callable(r0 - h, sig0, sp0, haz0, rec0, k0))
        / (2.0 * h);
    let fd_sig = (eval_callable(r0, sig0 + h, sp0, haz0, rec0, k0)
        - eval_callable(r0, sig0 - h, sp0, haz0, rec0, k0))
        / (2.0 * h);
    let fd_sp = (eval_callable(r0, sig0, sp0 + h, haz0, rec0, k0)
        - eval_callable(r0, sig0, sp0 - h, haz0, rec0, k0))
        / (2.0 * h);
    let fd_haz = (eval_callable(r0, sig0, sp0, haz0 + h, rec0, k0)
        - eval_callable(r0, sig0, sp0, haz0 - h, rec0, k0))
        / (2.0 * h);
    let fd_rec = (eval_callable(r0, sig0, sp0, haz0, rec0 + h, k0)
        - eval_callable(r0, sig0, sp0, haz0, rec0 - h, k0))
        / (2.0 * h);
    let fd_k = (eval_callable(r0, sig0, sp0, haz0, rec0, k0 + h)
        - eval_callable(r0, sig0, sp0, haz0, rec0, k0 - h))
        / (2.0 * h);

    // 1. Forward-mode Dual<1> check on callable bond.
    let eval_dual =
        |r: Dual<1>, sig: Dual<1>, sp: Dual<1>, haz: Dual<1>, rec: Dual<1>, k: Dual<1>| {
            let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
            let credit = flat_credit(as_of, haz);
            let events: Vec<_> = call_dates
                .iter()
                .map(|&dt| {
                    LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(k))
                })
                .collect();
            let bond = make_bond(
                issue,
                maturity,
                Dual::from_value(100.0),
                Dual::from_value(0.055),
                events,
            );
            let eng =
                NumericLgmCallableBondEngine::from_hull_white(Dual::from_value(0.03), sig, cfg)
                    .unwrap();
            eng.price(&bond, as_of, &curve, &dc, sp, Some(&credit), rec)
                .unwrap()
                .dirty_npv
        };
    let c = Dual::from_value;
    assert_close(
        eval_dual(
            Dual::variable(r0, 0),
            c(sig0),
            c(sp0),
            c(haz0),
            c(rec0),
            c(k0),
        )
        .d[0],
        fd_r,
        5e-4,
        "Dual dV/dr",
    );
    assert_close(
        eval_dual(
            c(r0),
            Dual::variable(sig0, 0),
            c(sp0),
            c(haz0),
            c(rec0),
            c(k0),
        )
        .d[0],
        fd_sig,
        5e-4,
        "Dual dV/dsigma",
    );
    assert_close(
        eval_dual(
            c(r0),
            c(sig0),
            Dual::variable(sp0, 0),
            c(haz0),
            c(rec0),
            c(k0),
        )
        .d[0],
        fd_sp,
        5e-4,
        "Dual dV/dspread",
    );
    assert_close(
        eval_dual(
            c(r0),
            c(sig0),
            c(sp0),
            Dual::variable(haz0, 0),
            c(rec0),
            c(k0),
        )
        .d[0],
        fd_haz,
        5e-4,
        "Dual dV/dhazard",
    );
    assert_close(
        eval_dual(
            c(r0),
            c(sig0),
            c(sp0),
            c(haz0),
            Dual::variable(rec0, 0),
            c(k0),
        )
        .d[0],
        fd_rec,
        5e-4,
        "Dual dV/drec",
    );
    assert_close(
        eval_dual(
            c(r0),
            c(sig0),
            c(sp0),
            c(haz0),
            c(rec0),
            Dual::variable(k0, 0),
        )
        .d[0],
        fd_k,
        5e-4,
        "Dual dV/dk_call",
    );

    // 2. Reverse-mode ArenaTape check on callable bond.
    {
        let _guard = TapeScope::guard();
        let (tr, tsig, tsp, thaz, trec, tk) = TapeScope::with_active(|t| {
            (
                t.input(r0),
                t.input(sig0),
                t.input(sp0),
                t.input(haz0),
                t.input(rec0),
                t.input(k0),
            )
        });
        let curve = FlatForwardCurve::with_day_counter(as_of, tr, dc.clone());
        let credit = flat_credit(as_of, thaz);
        let events: Vec<_> = call_dates
            .iter()
            .map(|&dt| {
                LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(tk))
            })
            .collect();
        let bond = make_bond(
            issue,
            maturity,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.055),
            events,
        );
        let eng = NumericLgmCallableBondEngine::from_hull_white(TapeVar::from_f64(0.03), tsig, cfg)
            .unwrap();
        let out = eng
            .price(&bond, as_of, &curve, &dc, tsp, Some(&credit), trec)
            .unwrap()
            .dirty_npv;
        let grad = TapeScope::gradient_from(out);
        assert_close(grad.gradient(tr), fd_r, 5e-4, "Tape dV/dr");
        assert_close(grad.gradient(tsig), fd_sig, 5e-4, "Tape dV/dsigma");
        assert_close(grad.gradient(tsp), fd_sp, 5e-4, "Tape dV/dspread");
        assert_close(grad.gradient(thaz), fd_haz, 5e-4, "Tape dV/dhazard");
        assert_close(grad.gradient(trec), fd_rec, 5e-4, "Tape dV/drec");
        assert_close(grad.gradient(tk), fd_k, 5e-4, "Tape dV/dk_call");
    }

    // 3. solve_implied_bond_spread IFT derivatives via Dual<1>, Dual2<1>, and ArenaTape vs FD.
    let p_mkt0 = eval_callable(r0, sig0, sp0, haz0, rec0, k0);
    let eval_oas = |p_mkt: f64, sigma: f64, hazard: f64, rec: f64| -> f64 {
        let curve = FlatForwardCurve::with_day_counter(as_of, r0, dc.clone());
        let credit = flat_credit(as_of, hazard);
        let events: Vec<_> = call_dates
            .iter()
            .map(|&dt| {
                LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(k0))
            })
            .collect();
        let bond = make_bond(issue, maturity, 100.0, 0.055, events);
        let eng = NumericLgmCallableBondEngine::from_hull_white(0.03, sigma, cfg).unwrap();
        solve_implied_bond_spread(
            &eng,
            &bond,
            as_of,
            &curve,
            &dc,
            Some(&credit),
            rec,
            LgmCallPutPriceQuote::Dirty(p_mkt),
            (-0.15, 0.30),
        )
        .unwrap()
    };
    let hp = 1e-4;
    let fd_ds_dp = (eval_oas(p_mkt0 + hp, sig0, haz0, rec0)
        - eval_oas(p_mkt0 - hp, sig0, haz0, rec0))
        / (2.0 * hp);
    let fd_ds_dsig = (eval_oas(p_mkt0, sig0 + h, haz0, rec0)
        - eval_oas(p_mkt0, sig0 - h, haz0, rec0))
        / (2.0 * h);
    let fd_ds_dhaz = (eval_oas(p_mkt0, sig0, haz0 + h, rec0)
        - eval_oas(p_mkt0, sig0, haz0 - h, rec0))
        / (2.0 * h);
    let fd_ds_drec = (eval_oas(p_mkt0, sig0, haz0, rec0 + h)
        - eval_oas(p_mkt0, sig0, haz0, rec0 - h))
        / (2.0 * h);
    let fd_d2s_dp2 = (eval_oas(p_mkt0 + hp, sig0, haz0, rec0)
        - 2.0 * eval_oas(p_mkt0, sig0, haz0, rec0)
        + eval_oas(p_mkt0 - hp, sig0, haz0, rec0))
        / (hp * hp);

    {
        let _guard = TapeScope::guard();
        let (tp, tsig, thaz, trec) = TapeScope::with_active(|t| {
            (t.input(p_mkt0), t.input(sig0), t.input(haz0), t.input(rec0))
        });
        let curve = FlatForwardCurve::with_day_counter(as_of, TapeVar::from_f64(r0), dc.clone());
        let credit = flat_credit(as_of, thaz);
        let events: Vec<_> = call_dates
            .iter()
            .map(|&dt| {
                LgmCallableBondCallPutEvent::bermudan_call(
                    dt,
                    LgmCallPutPriceQuote::Clean(TapeVar::from_f64(k0)),
                )
            })
            .collect();
        let bond = make_bond(
            issue,
            maturity,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.055),
            events,
        );
        let eng = NumericLgmCallableBondEngine::from_hull_white(TapeVar::from_f64(0.03), tsig, cfg)
            .unwrap();
        let s_out = solve_implied_bond_spread(
            &eng,
            &bond,
            as_of,
            &curve,
            &dc,
            Some(&credit),
            trec,
            LgmCallPutPriceQuote::Dirty(tp),
            (-0.15, 0.30),
        )
        .unwrap();
        assert_close(s_out.val(), sp0, 1e-11, "Tape OAS primal");
        let grad = TapeScope::gradient_from(s_out);
        assert_close(grad.gradient(tp), fd_ds_dp, 1e-6, "Tape ds/dP_mkt");
        assert_close(grad.gradient(tsig), fd_ds_dsig, 5e-5, "Tape ds/dsigma");
        assert_close(grad.gradient(thaz), fd_ds_dhaz, 5e-5, "Tape ds/dhazard");
        assert_close(grad.gradient(trec), fd_ds_drec, 5e-5, "Tape ds/drec");
    }

    // Dual<1> and Dual2<1> IFT checks on solve_implied_bond_spread.
    {
        let c1 = Dual::<1>::from_value;
        let curve = FlatForwardCurve::with_day_counter(as_of, c1(r0), dc.clone());
        let credit = flat_credit(as_of, c1(haz0));
        let events: Vec<_> = call_dates
            .iter()
            .map(|&dt| {
                LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(c1(k0)))
            })
            .collect();
        let bond = make_bond(issue, maturity, c1(100.0), c1(0.055), events);
        let eng = NumericLgmCallableBondEngine::from_hull_white(
            c1(0.03),
            Dual::<1>::variable(sig0, 0),
            cfg,
        )
        .unwrap();
        let s_d1 = solve_implied_bond_spread(
            &eng,
            &bond,
            as_of,
            &curve,
            &dc,
            Some(&credit),
            c1(rec0),
            LgmCallPutPriceQuote::Dirty(c1(p_mkt0)),
            (-0.15, 0.30),
        )
        .unwrap();
        assert_close(s_d1.d[0], fd_ds_dsig, 5e-5, "Dual<1> ds/dsigma");

        let c2 = Dual2::<1>::from_value;
        let curve2 = FlatForwardCurve::with_day_counter(as_of, c2(r0), dc.clone());
        let credit2 = flat_credit(as_of, c2(haz0));
        let events2: Vec<_> = call_dates
            .iter()
            .map(|&dt| {
                LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(c2(k0)))
            })
            .collect();
        let bond2 = make_bond(issue, maturity, c2(100.0), c2(0.055), events2);
        let eng2 = NumericLgmCallableBondEngine::from_hull_white(c2(0.03), c2(sig0), cfg).unwrap();
        let s_d2 = solve_implied_bond_spread(
            &eng2,
            &bond2,
            as_of,
            &curve2,
            &dc,
            Some(&credit2),
            c2(rec0),
            LgmCallPutPriceQuote::Dirty(Dual2::<1>::variable(p_mkt0, 0)),
            (-0.15, 0.30),
        )
        .unwrap();
        assert_close(s_d2.d1[0], fd_ds_dp, 1e-6, "Dual2<1> ds/dP_mkt");
        assert_close(s_d2.d2[0][0], fd_d2s_dp2, 1e-4, "Dual2<1> d2s/dP_mkt2");
    }

    // 4. DatedBondBasket AD sensitivities (Dual<1> and ArenaTape vs FD).
    let eval_basket = |r: f64, sp1: f64, rec1: f64, haz1: f64, w1: f64| -> (f64, f64, f64) {
        let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
        let b1 = make_bond(issue, d(2028, 10, 1), 100.0, 0.05, vec![]);
        let b2 = make_bond(issue, d(2030, 10, 1), 100.0, 0.06, vec![]);
        let basket = DatedBondBasket::new(vec![
            BondBasketConstituent {
                issuer_id: "A".into(),
                bond_id: "A1".into(),
                weight: w1,
                fx_rate_to_base: 1.0,
                bond: b1,
                static_spread: sp1,
                credit_curve: Some(flat_credit(as_of, haz1)),
                recovery_rate: rec1,
            },
            BondBasketConstituent {
                issuer_id: "B".into(),
                bond_id: "B1".into(),
                weight: 100.0,
                fx_rate_to_base: 1.0,
                bond: b2,
                static_spread: 0.014,
                credit_curve: Some(flat_credit(as_of, 0.018)),
                recovery_rate: 0.35,
            },
        ])
        .unwrap();
        let v = basket.value(as_of, &curve, &dc).unwrap();
        (v.dirty_npv, v.basket_spread, v.total_jtd)
    };
    let (br0, bsp0, brec0, bhaz0, bw0) = (0.035, 0.007, 0.40, 0.01, 150.0);
    let fd_b_sp_dirty = (eval_basket(br0, bsp0 + h, brec0, bhaz0, bw0).0
        - eval_basket(br0, bsp0 - h, brec0, bhaz0, bw0).0)
        / (2.0 * h);
    let fd_b_sp_bspr = (eval_basket(br0, bsp0 + h, brec0, bhaz0, bw0).1
        - eval_basket(br0, bsp0 - h, brec0, bhaz0, bw0).1)
        / (2.0 * h);
    let fd_b_rec_jtd = (eval_basket(br0, bsp0, brec0 + h, bhaz0, bw0).2
        - eval_basket(br0, bsp0, brec0 - h, bhaz0, bw0).2)
        / (2.0 * h);
    let fd_b_haz_dirty = (eval_basket(br0, bsp0, brec0, bhaz0 + h, bw0).0
        - eval_basket(br0, bsp0, brec0, bhaz0 - h, bw0).0)
        / (2.0 * h);

    {
        let _guard = TapeScope::guard();
        let (tr, tsp, trec, thaz, tw) = TapeScope::with_active(|t| {
            (
                t.input(br0),
                t.input(bsp0),
                t.input(brec0),
                t.input(bhaz0),
                t.input(bw0),
            )
        });
        let curve = FlatForwardCurve::with_day_counter(as_of, tr, dc.clone());
        let b1 = make_bond(
            issue,
            d(2028, 10, 1),
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.05),
            vec![],
        );
        let b2 = make_bond(
            issue,
            d(2030, 10, 1),
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.06),
            vec![],
        );
        let basket = DatedBondBasket::new(vec![
            BondBasketConstituent {
                issuer_id: "A".into(),
                bond_id: "A1".into(),
                weight: tw,
                fx_rate_to_base: TapeVar::from_f64(1.0),
                bond: b1,
                static_spread: tsp,
                credit_curve: Some(flat_credit(as_of, thaz)),
                recovery_rate: trec,
            },
            BondBasketConstituent {
                issuer_id: "B".into(),
                bond_id: "B1".into(),
                weight: TapeVar::from_f64(100.0),
                fx_rate_to_base: TapeVar::from_f64(1.0),
                bond: b2,
                static_spread: TapeVar::from_f64(0.014),
                credit_curve: Some(flat_credit(as_of, TapeVar::from_f64(0.018))),
                recovery_rate: TapeVar::from_f64(0.35),
            },
        ])
        .unwrap();
        let v = basket.value(as_of, &curve, &dc).unwrap();
        let g_dirty = TapeScope::gradient_from(v.dirty_npv);
        assert_close(
            g_dirty.gradient(tsp),
            fd_b_sp_dirty,
            1e-3,
            "Tape basket dDirty/dsp1",
        );
        assert_close(
            g_dirty.gradient(thaz),
            fd_b_haz_dirty,
            1e-3,
            "Tape basket dDirty/dhaz1",
        );
        let g_bspr = TapeScope::gradient_from(v.basket_spread);
        assert_close(
            g_bspr.gradient(tsp),
            fd_b_sp_bspr,
            1e-5,
            "Tape basket dBasketSpread/dsp1",
        );
        let g_jtd = TapeScope::gradient_from(v.total_jtd);
        assert_close(
            g_jtd.gradient(trec),
            fd_b_rec_jtd,
            1e-3,
            "Tape basket dJTD/drec1",
        );
    }
}

#[test]
fn tape_scope_rollback_on_err_zero_leak() {
    let _guard = TapeScope::guard();
    let as_of = d(2025, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let (r, sig, sp, rec, notl) = TapeScope::with_active(|t| {
        (
            t.input(0.04),
            t.input(0.01),
            t.input(0.005),
            t.input(0.40),
            t.input(100.0),
        )
    });
    let curve = FlatForwardCurve::with_day_counter(as_of, r, dc.clone());
    let bond = make_bond(as_of, d(2028, 1, 2), notl, TapeVar::from_f64(0.05), vec![]);
    let eng = NumericLgmCallableBondEngine::from_hull_white(
        TapeVar::from_f64(0.03),
        sig,
        NumericLgmCallableBondConfig::default(),
    )
    .unwrap();
    let basket = DatedBondBasket::new(vec![BondBasketConstituent {
        issuer_id: "A".into(),
        bond_id: "A1".into(),
        weight: TapeVar::from_f64(1.0),
        fx_rate_to_base: TapeVar::from_f64(1.0),
        bond: bond.clone(),
        static_spread: sp,
        credit_curve: None,
        recovery_rate: rec,
    }])
    .unwrap();

    let baseline = TapeScope::with_active(|t| t.len());
    let check = |label: &str| {
        let cur = TapeScope::with_active(|t| t.len());
        assert_eq!(
            cur, baseline,
            "TapeVar leaked after error in {label}: {cur} != {baseline}"
        );
    };

    assert!(
        LgmCallableBondModel::hull_white_piecewise(
            vec![1.0],
            vec![TapeVar::from_f64(0.03), TapeVar::from_f64(0.03)],
            vec![sig, TapeVar::from_f64(-0.01)],
        )
        .is_err()
    );
    check("hull_white_piecewise");

    assert!(
        LgmCallableBondSpec::new(
            vec![LgmCallableBondCoupon {
                accrual_start: d(2025, 1, 2),
                accrual_end: d(2025, 1, 2), // invalid: start == end
                payment_date: d(2025, 7, 2),
                amount: TapeVar::from_f64(2.5),
                notional: notl,
            }],
            d(2026, 1, 2),
            notl,
            notl,
            dc.clone(),
            vec![],
        )
        .is_err()
    );
    check("LgmCallableBondSpec::new");

    assert!(
        LgmCallableBondSpec::from_fixed_schedule(
            d(2026, 1, 2),
            d(2025, 1, 2), // effective > maturity
            notl,
            TapeVar::from_f64(0.05),
            Frequency::Semiannual,
            Arc::new(BitsetCalendar::null_calendar()),
            BusinessDayConvention::Unadjusted,
            dc.clone(),
            vec![],
        )
        .is_err()
    );
    check("LgmCallableBondSpec::from_fixed_schedule");

    assert!(
        NumericLgmCallableBondEngine::from_hull_white(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(-0.01),
            NumericLgmCallableBondConfig::default(),
        )
        .is_err()
    );
    check("NumericLgmCallableBondEngine::from_hull_white");

    assert!(
        eng.price(
            &bond,
            as_of,
            &curve,
            &dc,
            sp,
            None,
            TapeVar::from_f64(1.5), // recovery > 1
        )
        .is_err()
    );
    check("NumericLgmCallableBondEngine::price");

    assert!(
        solve_implied_bond_spread(
            &eng,
            &bond,
            as_of,
            &curve,
            &dc,
            None,
            rec,
            LgmCallPutPriceQuote::Dirty(TapeVar::from_f64(500.0)), // unbracketed
            (-0.05, 0.10),
        )
        .is_err()
    );
    check("solve_implied_bond_spread");

    assert!(DatedBondBasket::<TapeVar>::new(vec![]).is_err());
    check("DatedBondBasket::new");

    assert!(basket.value(d(2024, 1, 1), &curve, &dc).is_err()); // as_of precedes curve
    check("DatedBondBasket::value");

    assert!(basket.value_with_curves(as_of, &[], &dc).is_err());
    check("DatedBondBasket::value_with_curves");
}

#[test]
fn solve_implied_bond_spread_second_order_ift_mixed_partials_dual2_and_tape() {
    let as_of = d(2025, 1, 2);
    let mat_5y = d(2030, 1, 2); // Act365Fixed: 5Y = 1826/365
    let dc = DayCounter::Act365Fixed;
    let t_mat = dc.year_fraction(as_of, mat_5y, None, None);
    let r0 = 0.04;
    let s0 = 0.01;
    let p0 = 100.0 * (-(r0 + s0) * t_mat).exp();
    let cfg = NumericLgmCallableBondConfig::default();

    // 1. Exact analytical 5Y zero-coupon bond P(r, s) = 100 * exp(-T * (r + s)):
    //    s(r, P) = -(1/T) * ln(P/100) - r => ds/dr = -1, d2s/dr2 = 0, d2s/(dr dP) = 0,
    //    d2s/dP2 = 1 / (T * P^2).
    {
        let r_d2 = Dual2::<2>::variable(r0, 0);
        let p_d2 = Dual2::<2>::variable(p0, 1);
        let curve = FlatForwardCurve::with_day_counter(as_of, r_d2, dc.clone());
        let zcb = LgmCallableBondSpec::new(
            vec![],
            mat_5y,
            Dual2::from_value(100.0),
            Dual2::from_value(100.0),
            dc.clone(),
            vec![],
        )
        .unwrap();
        let eng = NumericLgmCallableBondEngine::from_hull_white(
            Dual2::from_value(0.03),
            Dual2::from_value(0.01),
            cfg,
        )
        .unwrap();
        let s_d2 = solve_implied_bond_spread(
            &eng,
            &zcb,
            as_of,
            &curve,
            &dc,
            None,
            Dual2::from_value(0.4),
            LgmCallPutPriceQuote::Dirty(p_d2),
            (-0.20, 0.50),
        )
        .unwrap();
        assert_close(s_d2.val, s0, 1e-13, "ZCB Dual2 primal");
        assert_close(s_d2.d1[0], -1.0, 1e-13, "ZCB Dual2 ds/dr");
        assert_close(s_d2.d1[1], -1.0 / (t_mat * p0), 1e-13, "ZCB Dual2 ds/dP");
        assert_close(s_d2.d2[0][0], 0.0, 1e-12, "ZCB Dual2 d2s/dr2 == 0");
        assert_close(s_d2.d2[0][1], 0.0, 1e-12, "ZCB Dual2 d2s/(dr dP) == 0");
        assert_close(
            s_d2.d2[1][1],
            1.0 / (t_mat * p0 * p0),
            1e-12,
            "ZCB Dual2 d2s/dP2",
        );
    }
    {
        let g = TapeScope::guard_with_hessian();
        let (tr, tp) = TapeScope::with_active(|t| (t.input(r0), t.input(p0)));
        let curve = FlatForwardCurve::with_day_counter(as_of, tr, dc.clone());
        let zcb = LgmCallableBondSpec::new(
            vec![],
            mat_5y,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(100.0),
            dc.clone(),
            vec![],
        )
        .unwrap();
        let eng = NumericLgmCallableBondEngine::from_hull_white(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            cfg,
        )
        .unwrap();
        let s_t = solve_implied_bond_spread(
            &eng,
            &zcb,
            as_of,
            &curve,
            &dc,
            None,
            TapeVar::from_f64(0.4),
            LgmCallPutPriceQuote::Dirty(tp),
            (-0.20, 0.50),
        )
        .unwrap();
        let tape = g.stop().unwrap();
        let (v, grad, hess) = tape.value_grad_and_hessian(&s_t, &[tr, tp]);
        assert_close(v, s0, 1e-13, "ZCB Tape primal");
        assert_close(grad[0], -1.0, 1e-13, "ZCB Tape ds/dr");
        assert_close(grad[1], -1.0 / (t_mat * p0), 1e-13, "ZCB Tape ds/dP");
        assert_close(hess[0][0], 0.0, 1e-12, "ZCB Tape d2s/dr2 == 0");
        assert_close(hess[0][1], 0.0, 1e-12, "ZCB Tape d2s/(dr dP) == 0");
        assert_close(
            hess[1][1],
            1.0 / (t_mat * p0 * p0),
            1e-12,
            "ZCB Tape d2s/dP2",
        );
    }

    // 2. Smooth callable risky bond 2nd-order Hessian wrt (r, sigma) under both GH and CN:
    //    Dual2<2> and ArenaTape Hessians match each other and central FD.
    let issue = d(2024, 10, 1);
    let as_of_c = d(2025, 1, 15);
    let maturity = d(2029, 10, 1);
    let call_dates = [d(2026, 10, 1), d(2027, 10, 1), d(2028, 10, 1)];
    let (rc0, sig0, sp0, haz0, rec0, k0) = (0.04, 0.012, 0.006, 0.012, 0.40, 100.5);

    for &method in &[
        LgmCallableBondRollbackMethod::GaussHermiteConvolution,
        LgmCallableBondRollbackMethod::CrankNicolson,
    ] {
        let cfg_s = NumericLgmCallableBondConfig {
            rollback_method: method,
            smooth_exercise_eps: Some(0.15),
            american_steps_per_year: 12,
            credit_steps_per_year: 6,
            ..NumericLgmCallableBondConfig::default()
        };
        let curve0 = FlatForwardCurve::with_day_counter(as_of_c, rc0, dc.clone());
        let credit0 = flat_credit(as_of_c, haz0);
        let events0: Vec<_> = call_dates
            .iter()
            .map(|&dt| {
                LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(k0))
            })
            .collect();
        let bond0 = make_bond(issue, maturity, 100.0, 0.055, events0);
        let eng0 = NumericLgmCallableBondEngine::from_hull_white(0.03, sig0, cfg_s).unwrap();
        let p_mkt = eng0
            .price(&bond0, as_of_c, &curve0, &dc, sp0, Some(&credit0), rec0)
            .unwrap()
            .dirty_npv;

        let eval_oas = |r: f64, sig: f64| -> f64 {
            let curve = FlatForwardCurve::with_day_counter(as_of_c, r, dc.clone());
            let eng = NumericLgmCallableBondEngine::from_hull_white(0.03, sig, cfg_s).unwrap();
            solve_implied_bond_spread(
                &eng,
                &bond0,
                as_of_c,
                &curve,
                &dc,
                Some(&credit0),
                rec0,
                LgmCallPutPriceQuote::Dirty(p_mkt),
                (-0.15, 0.30),
            )
            .unwrap()
        };
        let (hr, hs) = (1e-4, 5e-5);
        let f00 = eval_oas(rc0, sig0);
        let fd_rr = (eval_oas(rc0 + hr, sig0) - 2.0 * f00 + eval_oas(rc0 - hr, sig0)) / (hr * hr);
        let fd_ss = (eval_oas(rc0, sig0 + hs) - 2.0 * f00 + eval_oas(rc0, sig0 - hs)) / (hs * hs);
        let fd_rs = (eval_oas(rc0 + hr, sig0 + hs)
            - eval_oas(rc0 + hr, sig0 - hs)
            - eval_oas(rc0 - hr, sig0 + hs)
            + eval_oas(rc0 - hr, sig0 - hs))
            / (4.0 * hr * hs);

        // Dual2<2> Hessian.
        let c2 = Dual2::<2>::from_value;
        let r_d2 = Dual2::<2>::variable(rc0, 0);
        let sig_d2 = Dual2::<2>::variable(sig0, 1);
        let curve2 = FlatForwardCurve::with_day_counter(as_of_c, r_d2, dc.clone());
        let credit2 = flat_credit(as_of_c, c2(haz0));
        let events2: Vec<_> = call_dates
            .iter()
            .map(|&dt| {
                LgmCallableBondCallPutEvent::bermudan_call(dt, LgmCallPutPriceQuote::Clean(c2(k0)))
            })
            .collect();
        let bond2 = make_bond(issue, maturity, c2(100.0), c2(0.055), events2);
        let eng2 = NumericLgmCallableBondEngine::from_hull_white(c2(0.03), sig_d2, cfg_s).unwrap();
        let s_d2 = solve_implied_bond_spread(
            &eng2,
            &bond2,
            as_of_c,
            &curve2,
            &dc,
            Some(&credit2),
            c2(rec0),
            LgmCallPutPriceQuote::Dirty(c2(p_mkt)),
            (-0.15, 0.30),
        )
        .unwrap();
        assert_close(
            s_d2.d2[0][0],
            fd_rr,
            2e-2,
            &format!("{method:?} Dual2 d2s/dr2"),
        );
        assert_close(
            s_d2.d2[1][1],
            fd_ss,
            5e-2,
            &format!("{method:?} Dual2 d2s/dsig2"),
        );
        assert_close(
            s_d2.d2[0][1],
            fd_rs,
            2e-2,
            &format!("{method:?} Dual2 d2s/(dr dsig)"),
        );

        // ArenaTape Hessian matches Dual2 to tight numerical precision.
        if method == LgmCallableBondRollbackMethod::GaussHermiteConvolution {
            let g = TapeScope::guard_with_hessian();
            let (tr, tsig) = TapeScope::with_active(|t| (t.input(rc0), t.input(sig0)));
            let curve_t = FlatForwardCurve::with_day_counter(as_of_c, tr, dc.clone());
            let credit_t = flat_credit(as_of_c, TapeVar::from_f64(haz0));
            let events_t: Vec<_> = call_dates
                .iter()
                .map(|&dt| {
                    LgmCallableBondCallPutEvent::bermudan_call(
                        dt,
                        LgmCallPutPriceQuote::Clean(TapeVar::from_f64(k0)),
                    )
                })
                .collect();
            let bond_t = make_bond(
                issue,
                maturity,
                TapeVar::from_f64(100.0),
                TapeVar::from_f64(0.055),
                events_t,
            );
            let eng_t =
                NumericLgmCallableBondEngine::from_hull_white(TapeVar::from_f64(0.03), tsig, cfg_s)
                    .unwrap();
            let s_t = solve_implied_bond_spread(
                &eng_t,
                &bond_t,
                as_of_c,
                &curve_t,
                &dc,
                Some(&credit_t),
                TapeVar::from_f64(rec0),
                LgmCallPutPriceQuote::Dirty(TapeVar::from_f64(p_mkt)),
                (-0.15, 0.30),
            )
            .unwrap();
            let tape = g.stop().unwrap();
            let (_, grad, hess) = tape.value_grad_and_hessian(&s_t, &[tr, tsig]);
            assert_close(grad[0], s_d2.d1[0], 1e-11, "Tape vs Dual2 ds/dr");
            assert_close(grad[1], s_d2.d1[1], 1e-11, "Tape vs Dual2 ds/dsig");
            assert_close(hess[0][0], s_d2.d2[0][0], 1e-9, "Tape vs Dual2 d2s/dr2");
            assert_close(
                hess[0][1],
                s_d2.d2[0][1],
                1e-9,
                "Tape vs Dual2 d2s/(dr dsig)",
            );
            assert_close(hess[1][1], s_d2.d2[1][1], 1e-9, "Tape vs Dual2 d2s/dsig2");
        }
    }
}

#[test]
fn exercise_accrued_dc_payment_lag_overlapping_windows_and_matured_basket_jtd() {
    let as_of = d(2025, 1, 1);
    let maturity = d(2030, 1, 1);
    let curve_dc = DayCounter::Act365Fixed;
    let coupon_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.045, curve_dc.clone());
    let eng = NumericLgmCallableBondEngine::from_hull_white(
        0.03,
        0.012,
        NumericLgmCallableBondConfig::default(),
    )
    .unwrap();

    // 1. Thirty360(BondBasis) 5.25% semiannual bond on Act365Fixed curve called on 2027-03-01:
    //    accrued = 5.25/2 * (60/180) = 0.875 exactly, so Clean(100) == Dirty(100.875).
    let call_dt = d(2027, 3, 1);
    let make_30360 = |events| {
        LgmCallableBondSpec::from_fixed_schedule(
            as_of,
            maturity,
            100.0,
            0.0525,
            Frequency::Semiannual,
            Arc::new(BitsetCalendar::null_calendar()),
            BusinessDayConvention::Unadjusted,
            coupon_dc.clone(),
            events,
        )
        .unwrap()
    };
    let b_clean = make_30360(vec![LgmCallableBondCallPutEvent::bermudan_call(
        call_dt,
        LgmCallPutPriceQuote::Clean(100.0),
    )]);
    let acc_exact = b_clean.accrued_interest_at(call_dt).unwrap();
    assert_close(acc_exact, 0.875, 1e-14, "Thirty360 BondBasis exact accrued");
    let b_dirty = make_30360(vec![LgmCallableBondCallPutEvent::bermudan_call(
        call_dt,
        LgmCallPutPriceQuote::Dirty(100.0 + acc_exact),
    )]);
    let v_clean = eng
        .price(&b_clean, as_of, &curve, &curve_dc, 0.0, None, 0.4)
        .unwrap();
    let v_dirty = eng
        .price(&b_dirty, as_of, &curve, &curve_dc, 0.0, None, 0.4)
        .unwrap();
    assert_close(
        v_clean.dirty_npv,
        v_dirty.dirty_npv,
        1e-12,
        "Thirty360 Clean(100) == Dirty(100.875)",
    );

    // 2. Payment-lag window [accrual_end, payment_date): accrued includes the fully accrued
    //    unpaid coupon so Clean(K) == Dirty(K + accrued) and par call does not strip the coupon.
    let lagged_coupons = vec![
        LgmCallableBondCoupon {
            accrual_start: d(2025, 1, 1),
            accrual_end: d(2026, 1, 1),
            payment_date: d(2026, 1, 11),
            amount: 5.0,
            notional: 100.0,
        },
        LgmCallableBondCoupon {
            accrual_start: d(2026, 1, 1),
            accrual_end: d(2027, 1, 1),
            payment_date: d(2027, 1, 11),
            amount: 5.0,
            notional: 100.0,
        },
        LgmCallableBondCoupon {
            accrual_start: d(2027, 1, 1),
            accrual_end: d(2028, 1, 1),
            payment_date: d(2028, 1, 11),
            amount: 5.0,
            notional: 100.0,
        },
    ];
    let lag_call_dt = d(2027, 1, 5); // strictly inside [2027-01-01, 2027-01-11)
    let b_lag_clean = LgmCallableBondSpec::new(
        lagged_coupons.clone(),
        d(2028, 1, 11),
        100.0,
        100.0,
        curve_dc.clone(),
        vec![LgmCallableBondCallPutEvent::bermudan_call(
            lag_call_dt,
            LgmCallPutPriceQuote::Clean(100.0),
        )],
    )
    .unwrap();
    let acc_lag = b_lag_clean.accrued_interest_at(lag_call_dt).unwrap();
    // Includes 5.0 unpaid coupon + 4/365 * 5.0 of next period.
    assert_close(
        acc_lag,
        5.0 + 5.0 * (4.0 / 365.0),
        1e-12,
        "lagged accrued includes unpaid coupon",
    );
    let b_lag_dirty = LgmCallableBondSpec::new(
        lagged_coupons,
        d(2028, 1, 11),
        100.0,
        100.0,
        curve_dc.clone(),
        vec![LgmCallableBondCallPutEvent::bermudan_call(
            lag_call_dt,
            LgmCallPutPriceQuote::Dirty(100.0 + acc_lag),
        )],
    )
    .unwrap();
    let v_lc = eng
        .price(&b_lag_clean, as_of, &curve, &curve_dc, 0.0, None, 0.4)
        .unwrap();
    let v_ld = eng
        .price(&b_lag_dirty, as_of, &curve, &curve_dc, 0.0, None, 0.4)
        .unwrap();
    assert_close(
        v_lc.dirty_npv,
        v_ld.dirty_npv,
        1e-12,
        "payment-lag Clean(100) == Dirty(100 + accrued)",
    );

    // 3. Contiguous / overlapping American step-down call & step-up put windows sharing a boundary
    //    combine via min dirty call strike / max dirty put strike independently of input order.
    let c_w1 = LgmCallableBondCallPutEvent::american_call(
        d(2026, 7, 1),
        d(2027, 7, 1),
        LgmCallPutPriceQuote::Clean(102.0),
    );
    let c_w2 = LgmCallableBondCallPutEvent::american_call(
        d(2027, 7, 1),
        d(2028, 7, 1),
        LgmCallPutPriceQuote::Clean(100.0),
    );
    let v_c12 = eng
        .price(
            &make_30360(vec![c_w1, c_w2]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    let v_c21 = eng
        .price(
            &make_30360(vec![c_w2, c_w1]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    assert_close(
        v_c12.dirty_npv,
        v_c21.dirty_npv,
        1e-13,
        "overlapping calls order-independent",
    );

    // Same boundary date with two Bermudan calls -> must pick tighter strike 99.0 regardless of order.
    let bc_hi =
        LgmCallableBondCallPutEvent::bermudan_call(call_dt, LgmCallPutPriceQuote::Clean(103.0));
    let bc_lo =
        LgmCallableBondCallPutEvent::bermudan_call(call_dt, LgmCallPutPriceQuote::Clean(99.0));
    let v_bc_min = eng
        .price(
            &make_30360(vec![bc_lo]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    let v_bc_hl = eng
        .price(
            &make_30360(vec![bc_hi, bc_lo]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    let v_bc_lh = eng
        .price(
            &make_30360(vec![bc_lo, bc_hi]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    assert_close(
        v_bc_hl.dirty_npv,
        v_bc_min.dirty_npv,
        1e-13,
        "call min [hi,lo]",
    );
    assert_close(
        v_bc_lh.dirty_npv,
        v_bc_min.dirty_npv,
        1e-13,
        "call min [lo,hi]",
    );

    // Same boundary date with two Bermudan puts -> must pick higher strike 102.0 regardless of order.
    let bp_lo =
        LgmCallableBondCallPutEvent::bermudan_put(call_dt, LgmCallPutPriceQuote::Clean(98.0));
    let bp_hi =
        LgmCallableBondCallPutEvent::bermudan_put(call_dt, LgmCallPutPriceQuote::Clean(102.0));
    let v_bp_max = eng
        .price(
            &make_30360(vec![bp_hi]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    let v_bp_lh = eng
        .price(
            &make_30360(vec![bp_lo, bp_hi]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    let v_bp_hl = eng
        .price(
            &make_30360(vec![bp_hi, bp_lo]),
            as_of,
            &curve,
            &curve_dc,
            0.0,
            None,
            0.4,
        )
        .unwrap();
    assert_close(
        v_bp_lh.dirty_npv,
        v_bp_max.dirty_npv,
        1e-13,
        "put max [lo,hi]",
    );
    assert_close(
        v_bp_hl.dirty_npv,
        v_bp_max.dirty_npv,
        1e-13,
        "put max [hi,lo]",
    );

    // 4. DatedBondBasket: matured constituent has 0 active notional and 0 JTD;
    //    live amortizing constituent uses active outstanding notional (grid.notional_at_grid[0]).
    let basket_as_of = d(2026, 3, 1);
    let curve_b = FlatForwardCurve::with_day_counter(basket_as_of, 0.04, curve_dc.clone());
    let matured_bond = make_bond(d(2023, 1, 1), d(2026, 1, 1), 100.0, 0.05, vec![]);
    let amort_bond = LgmCallableBondSpec::new(
        vec![
            LgmCallableBondCoupon {
                accrual_start: d(2025, 1, 1),
                accrual_end: d(2026, 1, 1),
                payment_date: d(2026, 1, 1),
                amount: 5.0,
                notional: 100.0,
            },
            LgmCallableBondCoupon {
                accrual_start: d(2026, 1, 1),
                accrual_end: d(2027, 1, 1),
                payment_date: d(2027, 1, 1),
                amount: 3.0,
                notional: 60.0,
            },
        ],
        d(2027, 1, 1),
        60.0,
        100.0, // original face 100, active outstanding 60
        curve_dc.clone(),
        vec![],
    )
    .unwrap();

    let basket = DatedBondBasket::new(vec![
        BondBasketConstituent {
            issuer_id: "MATURED".into(),
            bond_id: "M1".into(),
            weight: 10.0,
            fx_rate_to_base: 1.0,
            bond: matured_bond,
            static_spread: 0.005,
            credit_curve: Some(flat_credit(basket_as_of, 0.01)),
            recovery_rate: 0.40,
        },
        BondBasketConstituent {
            issuer_id: "AMORT".into(),
            bond_id: "A1".into(),
            weight: 5.0,
            fx_rate_to_base: 1.0,
            bond: amort_bond,
            static_spread: 0.005,
            credit_curve: Some(flat_credit(basket_as_of, 0.01)),
            recovery_rate: 0.40,
        },
    ])
    .unwrap();
    let bv = basket.value(basket_as_of, &curve_b, &curve_dc).unwrap();
    assert_close(
        bv.constituents[0].standalone_dirty_npv,
        0.0,
        1e-15,
        "matured dirty == 0",
    );
    assert_close(
        bv.constituents[0].jump_to_default,
        0.0,
        1e-15,
        "matured JTD == 0",
    );
    assert_close(
        bv.issuer_jtd["MATURED"],
        0.0,
        1e-15,
        "matured issuer JTD == 0",
    );
    assert_close(
        bv.total_weighted_notional,
        5.0 * 60.0,
        1e-12,
        "active notional excludes matured & uses amortizing outstanding",
    );
    let expected_amort_jtd = 5.0 * (bv.constituents[1].standalone_dirty_npv - 0.40 * 60.0);
    assert_close(
        bv.constituents[1].jump_to_default,
        expected_amort_jtd,
        1e-12,
        "amortizing JTD uses active notional 60",
    );
    assert_close(bv.total_jtd, expected_amort_jtd, 1e-12, "total JTD");
}

#[test]
fn redemption_day_exercise_preserves_coupon_and_noncallable_value() {
    let issue = d(2025, 1, 15);
    let maturity = d(2026, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::with_day_counter(issue, 0.0, dc.clone());
    let engine = NumericLgmCallableBondEngine::from_hull_white(
        0.03,
        0.1,
        NumericLgmCallableBondConfig {
            nx: 2,
            sx: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    for (event, amount) in [
        (
            LgmCallableBondCallPutEvent::bermudan_call(maturity, LgmCallPutPriceQuote::Clean(96.0)),
            96.0,
        ),
        (
            LgmCallableBondCallPutEvent::bermudan_put(maturity, LgmCallPutPriceQuote::Dirty(104.0)),
            104.0,
        ),
    ] {
        let bond = make_bond(issue, maturity, 100.0, 0.05, vec![event]);
        let px = engine
            .price(&bond, issue, &curve, &dc, 0.0, None, 0.0)
            .unwrap();
        assert_close(px.dirty_npv, amount + 5.0, 1e-11, "ex-coupon exercise");
        assert_close(
            px.underlying_noncallable_dirty_npv,
            105.0,
            1e-11,
            "straight bond",
        );
    }
}

#[test]
fn callable_bond_rejects_unrepresentable_grid_dimensions() {
    for cfg in [
        NumericLgmCallableBondConfig {
            nx: usize::MAX,
            ..Default::default()
        },
        NumericLgmCallableBondConfig {
            hermite_order: usize::MAX,
            ..Default::default()
        },
        NumericLgmCallableBondConfig {
            rannacher_steps: usize::MAX,
            ..Default::default()
        },
    ] {
        assert!(NumericLgmCallableBondEngine::from_hull_white(0.03, 0.01, cfg).is_err());
    }
}

#[test]
fn calendar_dates_control_exercise_cash_and_basket_exposure() {
    let engine =
        NumericLgmCallableBondEngine::from_hull_white(0.03, 0., Default::default()).unwrap();
    for (as_of, maturity, dc) in [
        (d(2025, 1, 30), d(2025, 1, 31), DayCounter::Thirty360Euro),
        (d(2024, 2, 28), d(2024, 2, 29), DayCounter::Act365NoLeap),
        (
            d(2025, 1, 4),
            d(2025, 1, 6),
            DayCounter::Business252(Arc::new(BitsetCalendar::weekend_only())),
        ),
    ] {
        let start = maturity.add_months(-6, false);
        let coupon = LgmCallableBondCoupon {
            accrual_start: start,
            accrual_end: maturity,
            payment_date: maturity,
            amount: 5.,
            notional: 100.,
        };
        let mut bond = LgmCallableBondSpec::new(
            vec![coupon],
            maturity,
            100.,
            100.,
            DayCounter::Act365Fixed,
            vec![],
        )
        .unwrap();
        let curve = FlatForwardCurve::new(as_of, 0.);
        let price = |b: &_| {
            engine
                .price(b, as_of, &curve, &dc, 0., None, 0.4)
                .unwrap()
                .dirty_npv
        };
        assert_eq!(price(&bond), 105.);
        // Exercise before the coupon replaces all remaining cash. On payment
        // day the coupon remains due, even when both dates share a model time.
        for (date, expected) in [(as_of, 70.), (maturity, 75.)] {
            bond.call_put_events = vec![LgmCallableBondCallPutEvent::bermudan_call(
                date,
                LgmCallPutPriceQuote::Dirty(70.),
            )];
            assert_eq!(price(&bond), expected);
        }
        let basket = DatedBondBasket::new(vec![BondBasketConstituent {
            issuer_id: "I".into(),
            bond_id: "B".into(),
            weight: 1.,
            fx_rate_to_base: 1.,
            bond,
            static_spread: 0.,
            credit_curve: None,
            recovery_rate: 0.4,
        }])
        .unwrap();
        let live = basket.value(as_of, &curve, &dc).unwrap();
        assert_eq!(
            (live.dirty_npv, live.total_weighted_notional, live.total_jtd),
            (105., 100., 65.)
        );
        let expired = basket
            .value(maturity, &curve, &DayCounter::Act360IncludeLast)
            .unwrap();
        assert_eq!(
            (
                expired.dirty_npv,
                expired.total_weighted_notional,
                expired.total_jtd
            ),
            (0., 0., 0.)
        );
    }
}

#[test]
fn paid_coupon_and_expired_call_do_not_affect_clean_value() {
    let pay = d(2025, 1, 31);
    let end = d(2025, 2, 2);
    let coupon = LgmCallableBondCoupon {
        accrual_start: d(2024, 8, 2),
        accrual_end: end,
        payment_date: pay,
        amount: 5.,
        notional: 100.,
    };
    let mut bond = LgmCallableBondSpec::new(
        vec![coupon],
        d(2025, 7, 31),
        100.,
        100.,
        DayCounter::Act360,
        vec![],
    )
    .unwrap();
    let engine =
        NumericLgmCallableBondEngine::from_hull_white(0.03, 0., Default::default()).unwrap();
    let price = |date, b: &_| {
        engine
            .price(
                b,
                date,
                &FlatForwardCurve::new(date, 0.),
                &DayCounter::Act360IncludeLast,
                0.,
                None,
                0.,
            )
            .unwrap()
    };
    assert!(bond.accrued_interest_at(pay.add_days(-1)).unwrap() > 0.);
    bond.call_put_events
        .push(LgmCallableBondCallPutEvent::bermudan_call(
            pay,
            LgmCallPutPriceQuote::Clean(70.),
        ));
    assert_eq!(price(pay.add_days(-1), &bond).dirty_npv, 75.);
    assert_eq!(price(pay, &bond).dirty_npv, 70.);
    // Yesterday's exercise maps to zero on the inclusive clock.
    let after = price(pay.add_days(1), &bond);
    assert_eq!((after.dirty_npv, after.clean_npv), (100., 100.));
}

#[test]
fn survival_uses_its_own_clock_and_curve_origin() {
    let as_of = d(2025, 1, 1);
    let end = d(2026, 1, 1);
    let origin = as_of.add_days(-30);
    let dc = DayCounter::Act360IncludeLast;
    let curve = FlatForwardCurve::new(origin, 0.06);
    let bond =
        LgmCallableBondSpec::new(vec![], end, 100., 100., DayCounter::Act365Fixed, vec![]).unwrap();
    let credit = flat_credit(origin, 0.1);
    let expected = 100. * (-0.06_f64 * 365. / 360. - 0.1).exp();
    for credit_mode in [
        LgmCallableBondCreditMode::StepSurvivalRecovery,
        LgmCallableBondCreditMode::EffectiveBondDiscount,
    ] {
        let config = NumericLgmCallableBondConfig {
            credit_mode,
            ..Default::default()
        };
        let engine = NumericLgmCallableBondEngine::from_hull_white(0.03, 0., config).unwrap();
        let p = engine
            .price(&bond, as_of, &curve, &dc, 0., Some(&credit), 0.)
            .unwrap();
        assert_close(
            p.dirty_npv,
            expected,
            1e-12,
            "independent discount and survival",
        );
    }
}

#[test]
fn lgm_spreads_and_basket_weights_are_independent_of_cash_units() {
    type J = Dual2<1>;
    let c = J::from_value;
    let as_of = d(2025, 1, 2);
    let maturity = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let engine =
        NumericLgmCallableBondEngine::from_hull_white(c(0.03), c(0.), Default::default()).unwrap();
    let curve = FlatForwardCurve::new(as_of, c(0.02));
    for unit in [1e-200, 1., 1e200] {
        let bond = LgmCallableBondSpec::new(vec![], maturity, c(unit), c(unit), dc.clone(), vec![])
            .unwrap();
        let quote = J::variable(0.94, 0);
        let spread = solve_implied_bond_spread(
            &engine,
            &bond,
            as_of,
            &curve,
            &dc,
            None,
            c(0.),
            LgmCallPutPriceQuote::Dirty(quote * unit),
            (-0.2, 0.5),
        )
        .unwrap();
        assert_close(spread.val, -0.94_f64.ln() - 0.02, 1e-13, "one-year OAS");
        assert_close(spread.d1[0], -1. / 0.94, 1e-12, "one-year OAS derivative");
        assert_close(
            spread.d2[0][0],
            1. / 0.94_f64.powi(2),
            1e-11,
            "one-year OAS curvature",
        );
        let basket = DatedBondBasket::new(vec![BondBasketConstituent {
            issuer_id: "A".into(),
            bond_id: "A1".into(),
            weight: c(-1.),
            fx_rate_to_base: c(1.),
            bond,
            static_spread: spread,
            credit_curve: None,
            recovery_rate: c(0.),
        }])
        .unwrap();
        let v = basket.value(as_of, &curve, &dc).unwrap();
        assert_close(
            v.basket_spread.val,
            spread.val,
            1e-14,
            "single-name basket spread",
        );
        assert_close(
            v.basket_spread.d1[0],
            spread.d1[0],
            1e-12,
            "basket quote derivative",
        );
    }
}

#[test]
fn lgm_maturity_call_replaces_large_principal_without_losing_small_cash() {
    let as_of = d(2025, 1, 2);
    let maturity = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let engine =
        NumericLgmCallableBondEngine::from_hull_white(0.03, 0., Default::default()).unwrap();
    let curve = FlatForwardCurve::new(as_of, 0.);
    let bond = LgmCallableBondSpec::new(
        vec![LgmCallableBondCoupon {
            accrual_start: as_of,
            accrual_end: maturity,
            payment_date: maturity,
            amount: 2.,
            notional: 1e30,
        }],
        maturity,
        1e30,
        1e30,
        dc.clone(),
        vec![LgmCallableBondCallPutEvent::bermudan_call(
            maturity,
            LgmCallPutPriceQuote::Clean(3.),
        )],
    )
    .unwrap();
    let price = engine
        .price(&bond, as_of, &curve, &dc, 0., None, 0.)
        .unwrap();
    assert_eq!(price.dirty_npv, 5.);
    let spread = solve_implied_bond_spread(
        &engine,
        &bond,
        as_of,
        &curve,
        &dc,
        None,
        0.,
        LgmCallPutPriceQuote::Dirty(4.),
        (-0.5, 0.5),
    )
    .unwrap();
    assert_close(spread, 1.25_f64.ln(), 1e-13, "terminal call spread");
}

#[test]
fn lgm_mutated_public_terms_and_crossed_small_strikes_are_rejected() {
    let as_of = d(2025, 1, 2);
    let maturity = d(2026, 1, 2);
    let dc = DayCounter::Act365Fixed;
    let engine =
        NumericLgmCallableBondEngine::from_hull_white(0.03, 0., Default::default()).unwrap();
    let curve = FlatForwardCurve::new(as_of, 0.);
    let mut bond = make_bond(as_of, maturity, 1e-20, 0.04, vec![]);
    let mut basket = DatedBondBasket::new(vec![BondBasketConstituent {
        issuer_id: "A".into(),
        bond_id: "A1".into(),
        weight: 1.,
        fx_rate_to_base: 1.,
        bond: bond.clone(),
        static_spread: 0.01,
        credit_curve: None,
        recovery_rate: 0.,
    }])
    .unwrap();
    assert_close(
        basket.value(as_of, &curve, &dc).unwrap().basket_spread,
        0.01,
        1e-14,
        "small DV01",
    );
    basket.constituents[0].fx_rate_to_base = 0.;
    assert!(basket.value(as_of, &curve, &dc).is_err());
    basket.constituents.clear();
    assert!(basket.value_with_curves(as_of, &[], &dc).is_err());
    bond.coupons[0].amount = -1.;
    assert!(bond.accrued_interest_at(d(2025, 3, 5)).is_err());
    assert!(
        engine
            .price(&bond, as_of, &curve, &dc, 0., None, 0.)
            .is_err()
    );
    bond.coupons[0].amount = 0.;
    for date in [as_of, maturity] {
        bond.call_put_events = vec![
            LgmCallableBondCallPutEvent::bermudan_call(date, LgmCallPutPriceQuote::Clean(0.8e-20)),
            LgmCallableBondCallPutEvent::bermudan_put(date, LgmCallPutPriceQuote::Clean(0.9e-20)),
        ];
        assert!(
            engine
                .price(&bond, as_of, &curve, &dc, 0., None, 0.)
                .is_err()
        );
    }
}

#[test]
fn recovery_exposure_changes_at_the_accrual_boundary_with_no_cash_payment() {
    let a = d(2025, 1, 1);
    let next = a.add_days(180);
    let end = a.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let bond = LgmCallableBondSpec::new(
        vec![LgmCallableBondCoupon {
            accrual_start: next,
            accrual_end: end,
            payment_date: end,
            amount: 0.,
            notional: 40.,
        }],
        end,
        40.,
        100.,
        dc.clone(),
        vec![],
    )
    .unwrap();
    let cc = flat_credit(a, 0.2);
    let rf = FlatForwardCurve::new(a, 0.);
    let q = (-0.2_f64 * 180. / 365.).exp();
    let survival = (-0.2_f64).exp();
    let expected = 40. * survival + 0.5 * (100. * (1. - q) + 40. * (q - survival));
    for steps in [1, 12] {
        let engine = NumericLgmCallableBondEngine::from_hull_white(
            0.,
            0.,
            NumericLgmCallableBondConfig {
                credit_steps_per_year: steps,
                ..Default::default()
            },
        )
        .unwrap();
        let pv = engine
            .price(&bond, a, &rf, &dc, 0., Some(&cc), 0.5)
            .unwrap();
        assert_close(pv.dirty_npv, expected, 1e-12, "recovery exposure");
    }
}

#[test]
fn exact_survival_power_retains_small_representable_credit_losses() {
    let a = d(2025, 1, 1);
    let end = a.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let hazard = 2.0_f64.powi(-50);
    let face = 2.0_f64.powi(54);
    let cc = flat_credit(a, hazard);
    let rf = FlatForwardCurve::new(a, 0.);
    let expected = face * (-hazard * 0.5).exp();
    let bond = LgmCallableBondSpec::new(vec![], end, face, face, dc.clone(), vec![]).unwrap();
    let engine = NumericLgmCallableBondEngine::from_hull_white(
        0.,
        0.,
        NumericLgmCallableBondConfig {
            credit_mode: LgmCallableBondCreditMode::EffectiveBondDiscount,
            ..Default::default()
        },
    )
    .unwrap();
    let pv = engine
        .price(&bond, a, &rf, &dc, 0., Some(&cc), 0.5)
        .unwrap();
    assert_eq!(face - pv.dirty_npv, face - expected);
}

#[test]
fn lgm_state_width_and_delta_survive_variance_underflow_and_overflow() {
    type J = Dual2<1>;
    for sigma in [1e-180, 1e170] {
        let m =
            LgmCallableBondModel::hull_white_constant(J::zero(), J::variable(sigma, 0)).unwrap();
        let width = m.sqrt_zeta(2.);
        assert_close(width.val / sigma, 2_f64.sqrt(), 1e-14, "state width");
        assert_close(width.d1[0], 2_f64.sqrt(), 1e-14, "width delta");
        assert_eq!(width.d2[0][0], 0.);
    }
    let k = 710_f64;
    let rising = LgmCallableBondModel::hull_white_constant(k, 1.).unwrap();
    let falling = LgmCallableBondModel::hull_white_constant(-k, 1.).unwrap();
    let h = (k - k.ln()).exp();
    let width = (k - 0.5 * (2. * k).ln()).exp();
    assert_close(falling.h(1.) / h, 1., 1e-13, "integrated H'");
    assert_close(rising.sqrt_zeta(1.) / width, 1., 1e-13, "peak volatility");

    // At t = 3, zeta = 2 sigma^2 + 0.01. The first two segments
    // contribute to the width's curvature even at sigma = 0.
    let sigma = J::variable(0., 0);
    let model = LgmCallableBondModel::hull_white_piecewise(
        vec![1., 2.],
        vec![J::zero(); 3],
        vec![sigma, sigma, J::from_value(0.1)],
    )
    .unwrap();
    assert_close(model.sqrt_zeta(3.).d2[0][0], 20., 1e-14, "width gamma");
}

#[test]
fn lgm_rollback_converges_to_exchange_value_when_variance_rounds_to_zero() {
    let a = Date::EPOCH;
    let dc = DayCounter::Act365Fixed;
    let call = LgmCallableBondCallPutEvent::bermudan_call(
        a.add_days(365),
        LgmCallPutPriceQuote::Dirty(100.),
    );
    let bond =
        LgmCallableBondSpec::new(vec![], a.add_days(730), 100., 100., dc.clone(), vec![call])
            .unwrap();
    let (sigma, k) = (1e-180, 410_f64);
    let m = LgmCallableBondModel::hull_white_piecewise(vec![1.], vec![0., -k], vec![sigma, 0.])
        .unwrap();
    let f = FlatForwardCurve::new(a, 0.);
    // The issuer exchanges two equal-PV zeros. At exercise the log
    // price ratio has width (H(2) - H(1)) sqrt(zeta(1)).
    let width = sigma * k.exp_m1() / k;
    let expected = -100. * ql_math::erf(width / 8_f64.sqrt());
    for rollback_method in [
        LgmCallableBondRollbackMethod::GaussHermiteConvolution,
        LgmCallableBondRollbackMethod::CrankNicolson,
    ] {
        let mut previous = 0.03;
        for (nx, hermite_order, credit_steps_per_year) in [(8, 16, 12), (16, 48, 24), (32, 96, 36)]
        {
            let config = NumericLgmCallableBondConfig {
                nx,
                hermite_order,
                rollback_method,
                credit_steps_per_year,
                ..Default::default()
            };
            let engine = NumericLgmCallableBondEngine::new(m.clone(), config).unwrap();
            let price = engine.price(&bond, a, &f, &dc, 0., None, 0.).unwrap();
            let error = (price.embedded_option_value / expected - 1.).abs();
            assert!(
                error < previous,
                "{rollback_method:?} nx={nx}, relative error {error}"
            );
            previous = error;
        }
        assert!(previous < 0.005);
    }
}
