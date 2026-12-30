use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_curves::{
    Compounding, DiscountCurve, FixingBasis, FixingPolicy, FlatForwardCurve, IndexFixings,
    RateIndex, TodayFixing,
};
use ql_instruments::{
    DatedFloatingBondCoupon, DatedIborSwap, DatedIborSwapTerms, DatedOisError, DatedOisTerms,
    FloatingBondCouponKind, IborCoupon, IndexMarket, OisMaturity, OisPayment, OisSwapBuilder,
    StubIborCandidate, StubIborConvention, StubIborCoupon, StubIborError, StubIndexSelection,
    SwapType, SwapValuationDates,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DayCounter as Dc, Frequency, Period,
};
use std::sync::Arc;

fn start() -> Date {
    Date::from_ymd(2024, 1, 10).unwrap()
}
fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= expected.abs() * 5e-14,
        "{actual:e} vs {expected:e}"
    );
}
fn term(months: i32) -> StubIborCandidate {
    StubIborCandidate {
        index: Arc::new(RateIndex::euribor(Period::Months(months)).unwrap()),
        currency: *b"EUR",
    }
}
fn stub(terms: &[StubIborCandidate], days: i32) -> StubIborCoupon {
    let end = start().add_days(days);
    let selection = if terms.len() > 1 {
        StubIndexSelection::Interpolated
    } else {
        StubIndexSelection::Closest
    };
    StubIborCoupon::resolve(
        terms,
        start(),
        end,
        end.add_days(7),
        Dc::Act360,
        None,
        StubIborConvention {
            selection,
            ..Default::default()
        },
    )
    .unwrap()
}
fn term_market<'a, C>(history: &'a IndexFixings, forward: &'a C) -> IndexMarket<'a, C> {
    IndexMarket {
        as_of: start(),
        history,
        forward,
        policy: FixingPolicy::default(),
        curve_clock: &Dc::Act360,
    }
}

#[test]
fn ibor_cash_and_accrual_keep_the_notional_scale() {
    let index = term(1);
    let fix = index.index.fixing_date(start()).unwrap();
    let forward = FlatForwardCurve::new(start(), 0.);
    for (days, rate, face) in [
        (1, f64::from_bits(1), 1e308),
        (720, 1e308, 0.25),
        (720, 1e308, 0.),
        (720, -0.02, 1e308),
    ] {
        let end = start().add_days(days);
        let history = IndexFixings::try_new(&index.index, vec![(fix, rate)]).unwrap();
        let m = term_market(&history, &forward);
        let regular = IborCoupon::resolve(
            index.index.clone(),
            start(),
            end,
            end.add_days(7),
            Dc::Act360,
            None,
            Default::default(),
        )
        .unwrap();
        let stub = stub(std::slice::from_ref(&index), days);
        let cash = (rate * face) * (f64::from(days) / 360.);
        near(
            stub.value(std::slice::from_ref(&m), face, 1., 0.)
                .unwrap()
                .amount,
            cash,
        );
        near(regular.value(&m, face, 1., 0.).unwrap().amount, cash);
        near(regular.accrued_amount(end, &m, face, 1., 0.).unwrap(), cash);
        let coupon = DatedFloatingBondCoupon {
            coupon: FloatingBondCouponKind::Ibor(regular),
            notional: face,
            gearing: 1.,
            spread: 0.,
        };
        near(coupon.amount(&m).unwrap(), cash);
        near(coupon.accrued_amount(end.add_days(7), &m).unwrap(), cash);
        assert_eq!(coupon.accrued_amount(end.add_days(8), &m).unwrap(), 0.);
    }
}

#[test]
fn ex_coupon_carry_is_the_unpaid_remainder_with_the_opposite_sign() {
    let ix = term(1).index;
    let end = start().add_days(60);
    let ex = end.add_days(-1);
    let cp = IborCoupon::resolve(
        ix.clone(),
        start(),
        end,
        end.add_days(2),
        Dc::Act360,
        None,
        Default::default(),
    )
    .unwrap()
    .with_ex_coupon_date(ex)
    .unwrap();
    let tiny = f64::from_bits(1);
    let history = IndexFixings::try_new(&ix, vec![(cp.fixing_date(), tiny)]).unwrap();
    let curve = FlatForwardCurve::new(start(), 0.);
    let m = term_market(&history, &curve);
    let day = (tiny * 1e308) / 360.;
    near(
        cp.accrued_amount(ex.add_days(-1), &m, 1e308, 1., 0.)
            .unwrap(),
        58. * day,
    );
    near(cp.accrued_amount(ex, &m, 1e308, 1., 0.).unwrap(), -day);
    assert_eq!(cp.accrued_amount(end, &m, 1e308, 1., 0.).unwrap(), 0.);
}

#[test]
fn weighted_deposits_preserve_constant_fixings_and_exact_offsets() {
    let pair = [term(1), term(3)];
    let ix = &pair[0].index;
    let f = ix.fixing_date(start()).unwrap();
    let short = ix.resolve(f).unwrap().maturity_date;
    let long = pair[1].index.resolve(f).unwrap().maturity_date;
    let span = long - short;
    let curve = FlatForwardCurve::new(start(), 0.);
    assert_eq!(span, 58);
    for days in 1..span {
        let cp = stub(&pair, short - start() + days);
        let fixing = |a, b| {
            let hs = IndexFixings::try_new(ix, vec![(f, a)]).unwrap();
            let hl = IndexFixings::try_new(&pair[1].index, vec![(f, b)]).unwrap();
            let markets = [term_market(&hl, &curve), term_market(&hs, &curve)];
            cp.value(&markets, 1., 1., 0.).unwrap().fixing
        };
        for x in [f64::from_bits(1), 0.07, f64::MAX] {
            assert_eq!(fixing(x, x), x, "{days}");
        }
        // Opposite rates in binary-exact 1/1024 units cancel by day count.
        assert_eq!(
            fixing(f64::from(days) / 1024., -f64::from(span - days) / 1024.),
            0.,
            "{days}"
        );
    }
}

#[test]
fn scaled_coupon_cash_carries_second_order_risk_and_rolls_back_true_overflow() {
    let ix = term(1);
    let cp = stub(std::slice::from_ref(&ix), 720);
    let history = IndexFixings::try_new(&ix.index, vec![(cp.fixing_date(), 1e308)]).unwrap();
    let x = Dual2::<1>::new(1., 0);
    let curve = FlatForwardCurve::new(start(), Dual2::zero());
    let cash = cp
        .value(
            &[term_market(&history, &curve)],
            0.25,
            0.5 * x * x,
            Dual2::zero(),
        )
        .unwrap()
        .amount;
    near(cash.val, 2.5e307);
    near(cash.d1[0], 5e307);
    near(cash.d2[0][0], 5e307);
    let guard = TapeScope::guard();
    let g = TapeScope::with_active(|t| t.input(1.));
    let forward = FlatForwardCurve::new(start(), TapeVar::zero());
    let m = term_market(&history, &forward);
    let recorded = TapeScope::with_active(|t| t.len());
    assert_eq!(
        cp.value(&[m], 1., g, TapeVar::zero()),
        Err(StubIborError::InvalidValue)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), recorded);
    let _ = guard.stop();
}

fn ois(
    index: Arc<RateIndex>,
    days: i32,
    face: f64,
    comp: Compounding,
) -> ql_instruments::BuiltOisSwap {
    let cal = Arc::new(index.fixing_calendar().clone());
    let end = start().add_days(days);
    let mut b = OisSwapBuilder::new(start(), *b"USD", OisMaturity::Date(end), cal.clone())
        .with_fixed_compounding(comp);
    b.effective_date = Some(start());
    let p = OisPayment {
        calendar: &cal,
        lag_business_days: 2,
        convention: Bdc::Following,
    };
    let once = Period::Frequency(1, Frequency::Once);
    b.build(DatedOisTerms {
        side: SwapType::Receiver,
        notional: face,
        index,
        fixed_tenor: once,
        overnight_tenor: once,
        fixed_clock: Dc::Act360,
        overnight_clock: Dc::Act360,
        fixed_payment: p,
        overnight_payment: p,
        overnight_convention: Default::default(),
    })
    .unwrap()
}
fn overnight() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::overnight(
            "ON",
            Arc::new(BitsetCalendar::weekend_only()),
            0,
            1,
            Dc::Act360,
        )
        .unwrap(),
    )
}
#[test]
fn single_simple_cash_agrees_with_resolved_swap_and_refuses_actual_overflow() {
    let ix = overnight();
    let history = IndexFixings::empty(&ix);
    let c = FlatForwardCurve::new(start(), 0.);
    let m = term_market(&history, &c);
    let dates = SwapValuationDates::at(start());
    let swap = ois(ix.clone(), 720, 0.25, Compounding::Simple).swap;
    assert_eq!(swap.fixed_coupon_amount(None, 0, 1e308), Ok(5e307));
    let pv = swap
        .price(&m, &c, &Dc::Act360, dates, 1e308, 0., 0.)
        .unwrap();
    assert_eq!(pv.fixed_leg_npv, 5e307);
    assert_eq!(
        swap.implied_fixed_rate(&c, &Dc::Act360, dates, pv.npv),
        Ok(1e308)
    );
    let large = ois(ix, 720, 1., Compounding::Simple).swap;
    assert_eq!(
        large.fixed_coupon_amount(None, 0, 1e308),
        Err(DatedOisError::InvalidValue)
    );
}
#[test]
fn dated_annuity_and_coupon_cash_discount_before_losing_scale() {
    let ix = overnight();
    let history = IndexFixings::empty(&ix);
    let forward = FlatForwardCurve::new(start(), 0.);
    let m = term_market(&history, &forward);
    let dates = SwapValuationDates::at(start());
    let rate = 0.06;
    for (days, n, df) in [
        (720, 1e308, 0.125),
        (720, 0.125, 1e308),
        (1, 1e308, 1e-322),
        (1, 1e-322, 1e308),
    ] {
        let discount = DiscountCurve::new(start(), vec![1. / 360., 5.], vec![df; 2]);
        let tau = f64::from(days) / 360.;
        let expected = (n * df) * tau;
        let built = ois(ix.clone(), days, n, Compounding::Simple);
        let payments = OisPayment {
            calendar: ix.fixing_calendar(),
            lag_business_days: 2,
            convention: Bdc::Following,
        };
        let swap = DatedIborSwap::from_schedules(
            &built.fixed_schedule,
            &built.overnight_schedule,
            DatedIborSwapTerms {
                side: SwapType::Receiver,
                notional: n,
                index: term(1).index,
                fixed_tenor: Period::Days(days),
                float_tenor: Period::Days(days),
                fixed_clock: Dc::Act360,
                float_clock: Dc::Act360,
                fixed_payment: payments,
                float_payment: payments,
                coupon_convention: Default::default(),
            },
        )
        .unwrap();
        let base = swap
            .price(&m, &discount, &Dc::Act360, dates, rate, 0., 0.)
            .unwrap();
        near(base.fixed_annuity, expected);
        near(base.fixed_leg_npv, expected * rate);
        for comp in [
            Compounding::Simple,
            Compounding::Compounded(Frequency::Annual),
            Compounding::Continuous,
            Compounding::SimpleThenCompounded(Frequency::Annual),
            Compounding::CompoundedThenSimple(Frequency::Annual),
        ] {
            let swap = built.swap.clone().with_fixed_compounding(comp).unwrap();
            let target = match comp {
                Compounding::Continuous => (tau * rate).exp_m1() * (n * df),
                Compounding::Compounded(_) => (tau * rate.ln_1p()).exp_m1() * (n * df),
                _ => expected * rate,
            };
            let value = swap
                .price(&m, &discount, &Dc::Act360, dates, rate, 0., 0.)
                .unwrap();
            near(value.fixed_annuity, expected);
            near(value.fixed_leg_npv, target);
            near(value.npv, target);
            near(value.fair_external_spread.unwrap(), target / expected);
            near(
                swap.implied_fixed_rate(&discount, &Dc::Act360, dates, target)
                    .unwrap(),
                rate,
            );
            let at_par = swap
                .price(
                    &m,
                    &discount,
                    &Dc::Act360,
                    dates,
                    rate,
                    0.,
                    target / expected,
                )
                .unwrap();
            near(at_par.overnight_leg_npv, -target);
            near(at_par.fair_fixed_rate.unwrap(), rate);
            assert!(at_par.npv.abs() <= target * 5e-14);
        }
    }
}

#[test]
fn actual_holiday_sofr_binds_publication_entitlement_and_payment() {
    let ix = Arc::new(RateIndex::sofr());
    let swap = ois(ix.clone(), 6, 1_000_000., Compounding::Simple).swap;
    // NY Fed fixings for Jan 10, 11 and 12 2024 were all 5.31%. Jan 15
    // was a holiday. Friday carries across four days on one simple deposit.
    let closes = [0, 1, 2].map(|i| (start().add_days(i), 0.0531));
    let history = IndexFixings::try_new(&ix, closes.to_vec()).unwrap();
    let empty = IndexFixings::empty(&ix);
    let curve = FlatForwardCurve::new(start(), 0.);
    let cp = &swap.overnight_leg()[0];
    assert_eq!(cp.payment_date(), start().add_days(8));
    let value = |as_of, today, settlement, include, h| {
        let market = IndexMarket {
            policy: FixingPolicy {
                basis: FixingBasis::PublicationDate,
                today,
            },
            as_of,
            ..term_market(h, &curve)
        };
        let dates = SwapValuationDates {
            settlement,
            npv_date: start(),
            include_settlement_payments: include,
        };
        swap.price(&market, &curve, &Dc::Act360, dates, 0., 1., 0.)
    };
    let end = start().add_days(6);
    let pay = cp.payment_date();
    for (as_of, today) in [
        (end.add_days(-1), TodayFixing::Require),
        (end, TodayFixing::Forecast),
    ] {
        let x = value(as_of, today, end, false, &history).unwrap();
        near(x.npv, -1e6 * 0.00029502175625);
    }
    let cash = 885.1958190861875; // 1e6 * ((1+r/360)^2*(1+4*r/360)-1)
    for (settlement, include) in [(end, false), (pay, true)] {
        let x = value(end, TodayFixing::Require, settlement, include, &history).unwrap();
        near(x.overnight_leg_npv, -cash);
        near(x.fair_fixed_rate.unwrap(), cash * 60. / 1e6);
    }
    assert!(value(end, TodayFixing::Require, pay, true, &empty).is_err());
    let settled = value(end, TodayFixing::Require, pay, false, &empty).unwrap();
    assert_eq!((settled.npv, settled.fair_fixed_rate), (0., None));
}

#[test]
fn published_di_has_distinct_close_and_availability_cuts() {
    use ql_instruments::{
        B3CdiAccumulator, B3CdiRounding, CdiSwapError, DatedCdiSwap, b3_cdi_daily_rate_e8,
    };
    // BCB SGS 4389 and 12, Jan 10-12 2024. The matched annual quote
    // is 11.65% and the daily net rate is 0.043739%.
    assert_eq!(b3_cdi_daily_rate_e8(1165), Ok(43_739));
    let friday = start().add_days(2);
    let monday = start().add_days(5);
    let index = RateIndex::cdi();
    let acc = B3CdiAccumulator::from_business_period(
        1_123_456,
        start(),
        monday,
        index.fixing_calendar(),
        |_| Some(1165),
    )
    .unwrap();
    assert_eq!(acc.gross_e16(), Ok(10_014_748_897_659_093));
    let swap = DatedCdiSwap::new(SwapType::Payer, 1e6, start(), monday, monday).unwrap();
    let factor = |date, basis| {
        let mut fetched = Vec::new();
        let factor = swap.published_factor_e8(
            date,
            FixingPolicy {
                basis,
                today: TodayFixing::Require,
            },
            1_123_456,
            B3CdiRounding::HalfUp,
            |d| {
                fetched.push(d);
                Some(1165)
            },
        );
        (factor, fetched)
    };
    let expected = (Ok(100_147_489), vec![start(), start().add_days(1), friday]);
    assert_eq!(factor(friday, FixingBasis::FixingDate), expected);
    assert_eq!(
        factor(friday, FixingBasis::PublicationDate),
        (
            Err(CdiSwapError::Unpublished(friday)),
            expected.1[..2].to_vec()
        )
    );
    assert_eq!(factor(monday, FixingBasis::PublicationDate), expected);
}

#[test]
fn zero_forwards_give_identical_spread_cash_at_zero_and_nonzero_gearing() {
    let ix = overnight();
    let history = IndexFixings::empty(&ix);
    let curve = FlatForwardCurve::new(start(), 0.);
    let m = term_market(&history, &curve);
    let dates = SwapValuationDates::at(start());
    for (n, df, r) in [(1e-322, 1e308, 0.06), (1e308, 0.125, 720.)] {
        let swap = ois(ix.clone(), 1, n, Compounding::Simple).swap;
        let discount = DiscountCurve::new(start(), vec![1. / 360., 5.], vec![df; 2]);
        let cash = (df * n) * (r / 360.);
        for g in [0., 1.] {
            let v = swap
                .price(&m, &discount, &Dc::Act360, dates, 0., g, r)
                .unwrap();
            near(v.overnight_leg_npv, -cash);
            near(v.npv, -cash);
            near(v.fair_fixed_rate.unwrap(), r);
        }
    }
}

#[test]
fn periodic_and_continuous_growth_may_exceed_unit_range_before_cash_scaling() {
    let curve = FlatForwardCurve::new(start(), 0.);
    let dates = SwapValuationDates::at(start());
    let face = 1e-300;
    for (comp, rate, cash, slope, curvature) in [
        (
            Compounding::Continuous,
            360.,
            4.920700930263816e12,
            9.841401860527632e12,
            1.9682803721055264e13,
        ),
        // Over exactly two years the annually compounded coupon is a quadratic.
        (
            Compounding::Compounded(Frequency::Annual),
            1e200,
            1e100,
            2e-100,
            2e-300,
        ),
    ] {
        let swap = ois(overnight(), 720, face, comp).swap;
        let jet = swap
            .fixed_coupon_amount(None, 0, Dual2::<1>::new(rate, 0))
            .unwrap();
        near(jet.val, cash);
        near(jet.d1[0], slope);
        near(jet.d2[0][0], curvature);
        near(
            swap.implied_fixed_rate(&curve, &Dc::Act360, dates, cash)
                .unwrap(),
            rate,
        );
    }
    let swap = ois(overnight(), 720, 1e300, Compounding::Continuous).swap;
    let jet = swap
        .fixed_coupon_amount(None, 0, Dual2::<1>::new(-400., 0))
        .unwrap();
    let slope = (2e300 * (-400f64).exp()) * (-400f64).exp();
    assert_eq!(jet.val, -1e300);
    near(jet.d1[0], slope);
    near(jet.d2[0][0], 2. * slope);
}

#[test]
fn scaled_compound_cash_keeps_the_third_derivative() {
    type J = ql_ad::Jet1<Dual2<1>>;
    for (rate, face) in [
        (180., 1e-150),
        (360., 1e-300),
        (360., 1e-310),
        (-400., 1e300),
    ] {
        let swap = ois(overnight(), 720, face, Compounding::Continuous).swap;
        let x = J::variable(Dual2::new(rate, 0));
        let v = swap.fixed_coupon_amount(None, 0, x).unwrap();
        let gross = (face * rate.exp()) * rate.exp();
        near(v.dv.d2[0][0], 8. * gross);
        if rate > 0. {
            let curve = FlatForwardCurve::new(start(), 0.);
            let implied = swap
                .implied_fixed_rate(
                    &curve,
                    &Dc::Act360,
                    SwapValuationDates::at(start()),
                    v.v.val,
                )
                .unwrap();
            near(implied, rate);
        }
    }
    // A three-year annual coupon is a cubic with a constant third derivative.
    let face = 1e-260;
    let swap = ois(
        overnight(),
        1080,
        face,
        Compounding::Compounded(Frequency::Annual),
    )
    .swap;
    let x = J::variable(Dual2::new(1e101, 0));
    let v = swap.fixed_coupon_amount(None, 0, x).unwrap();
    near(v.dv.d2[0][0], 6. * face);
}

#[test]
fn compounded_cash_keeps_the_callers_hessian_after_an_overflow() {
    type J = ql_ad::Jet1<TapeVar>;
    let swap = ois(overnight(), 720, 1e-300, Compounding::Continuous).swap;
    let guard = TapeScope::guard_with_hessian();
    let rate = TapeScope::with_active(|t| t.input(360.));
    let coupon = swap
        .fixed_coupon_amount(None, 0, J::variable(rate))
        .unwrap();
    let large = J::variable(rate * 4.);
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        swap.fixed_coupon_amount(None, 0, large),
        Err(DatedOisError::InvalidValue)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let tape = guard.stop().unwrap();
    let (a, g, h) = tape.value_grad_and_hessian(&coupon.dv, &[rate]);
    let gross = (1e-300 * 360f64.exp()) * 360f64.exp();
    near(a, 2. * gross);
    near(g[0], 4. * gross);
    near(h[0][0], 8. * gross);
}

#[test]
fn a_rounded_zero_annuity_can_still_determine_the_par_rate() {
    let ix = overnight();
    let hist = IndexFixings::empty(&ix);
    let curve = FlatForwardCurve::new(start(), 0.);
    let market = term_market(&hist, &curve);
    let dates = SwapValuationDates::at(start());
    let face = 1e-322;
    let swap = ois(ix.clone(), 1, face, Compounding::Simple).swap;
    let spread = 1e308;
    let cash = (face * spread) / 360.;
    for gearing in [0., 1.] {
        let val = swap
            .price(&market, &curve, &Dc::Act360, dates, 0., gearing, spread)
            .unwrap();
        assert_eq!(val.fixed_annuity, 0.);
        near(val.overnight_leg_npv, -cash);
        near(val.npv, -cash);
        near(val.fair_fixed_rate.unwrap(), spread);
        near(
            swap.implied_fixed_rate(&curve, &Dc::Act360, dates, cash)
                .unwrap(),
            spread,
        );
        let at_par = swap
            .price(&market, &curve, &Dc::Act360, dates, spread, gearing, spread)
            .unwrap();
        near(at_par.fixed_leg_npv, cash);
        near(at_par.fair_external_spread.unwrap(), spread);
        assert!(at_par.npv.abs() <= cash * 5e-14);
    }
}

#[test]
fn one_period_compounding_keeps_zero_curvature_and_a_positive_base() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let comp = Compounding::Compounded(Frequency::Semiannual);
    let swap = ois(overnight(), 180, 100., comp).swap;
    for r in [0.03, (-2f64).next_up()] {
        let v = swap
            .fixed_coupon_amount(None, 0, J::variable(Dual2::new(r, 0)))
            .unwrap();
        assert_eq!(v.v.val, 50. * r);
        assert_eq!((v.dv.val, v.dv.d1[0], v.dv.d2[0][0]), (50., 0., 0.));
    }
    assert_eq!(
        swap.fixed_coupon_amount(None, 0, -2.),
        Err(DatedOisError::InvalidValue)
    );
}

#[test]
fn a_compounded_payment_can_identify_a_quote_even_when_the_annuity_underflows() {
    let swap = ois(overnight(), 1, 1e-322, Compounding::Continuous).swap;
    let curve = FlatForwardCurve::new(start(), 0.);
    let dates = SwapValuationDates::at(start());
    // At 500 log units the gross factor fits. At 1,000 it does not.
    for rate in [180_000., 360_000.] {
        let cash = swap.fixed_coupon_amount(None, 0, rate).unwrap();
        assert!(cash.is_normal());
        near(
            swap.implied_fixed_rate(&curve, &Dc::Act360, dates, cash)
                .unwrap(),
            rate,
        );
    }
}
