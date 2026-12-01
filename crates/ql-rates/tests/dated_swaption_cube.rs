use ql_ad::{Dual, Real};
use ql_curves::{FlatForwardCurve, IndexFixings, RateIndex, SwapPayment, YieldTermStructure};
use ql_instruments::{DatedIborSwap, DatedIborSwapTerms, IndexMarket, SwapType};
use ql_rates::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DateGenerationRule, DayCounter as Dc, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn refdate() -> Date {
    Date::from_ymd(2024, 2, 28).unwrap()
}
fn cube<T: Real>(
    normal: bool,
    atm_bump: T,
    wing_bump: T,
    shift_bump: T,
) -> DatedSwaptionSmileCube<T> {
    let s = if normal { 0.04 } else { 1. };
    let cal = BitsetCalendar::target();
    let expiries = |months: &[i32]| {
        months
            .iter()
            .map(|m| {
                cal.try_advance(refdate(), Period::Months(*m), B::ModifiedFollowing, false)
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let matrix = |f: &dyn Fn(usize, usize) -> T| {
        (0..3)
            .map(|i| (0..3).map(|j| f(i, j)).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let vs = matrix(&|i, j| {
        (T::from_f64(0.20 + 0.023 * i as f64 - 0.009 * j as f64)
            + if i == 1 && j == 1 {
                atm_bump
            } else {
                T::zero()
            })
            * s
    });
    let shifts = matrix(&|i, j| {
        T::from_f64(0.021 + 0.001 * i as f64 + 0.002 * j as f64)
            + if i == 1 && j == 1 {
                shift_bump
            } else {
                T::zero()
            }
    });
    let atm = DatedSwaptionVolMatrix::new(
        refdate(),
        Dc::Act365Fixed,
        expiries(&[6, 24, 60]),
        vec![Period::Years(1), Period::Years(3), Period::Years(7)],
        vs,
        if normal {
            SwaptionMatrixRegime::Normal
        } else {
            SwaptionMatrixRegime::ShiftedLognormal { shifts }
        },
        true,
    )
    .unwrap();
    let planes = vec![
        matrix(&|i, j| T::from_f64(s * (0.013 + 0.002 * i as f64 - 0.001 * j as f64))),
        matrix(&|_, _| T::zero()),
        matrix(&|i, j| {
            (T::from_f64(0.022 - 0.002 * i as f64 + 0.003 * j as f64)
                + if i == 1 && j == 1 {
                    wing_bump
                } else {
                    T::zero()
                })
                * s
        }),
    ];
    DatedSwaptionSmileCube::new(
        atm,
        expiries(&[3, 18, 48]),
        vec![Period::Months(6), Period::Years(2), Period::Years(6)],
        vec![-0.012, 0., 0.015],
        planes,
    )
    .unwrap()
}
fn index(index: Arc<RateIndex>, short: bool, cal: &Arc<BitsetCalendar>) -> DatedSwapIndex {
    DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: if short { "EUR-short" } else { "EUR-long" }.into(),
            tenor: Period::Years(if short { 1 } else { 10 }),
            fixing_days: 2,
            fixing_calendar: cal.clone(),
            fixed_leg_tenor: Period::Months(if short { 6 } else { 12 }),
            fixed_leg_convention: B::ModifiedFollowing,
            fixed_leg_clock: if short { Dc::Act360 } else { Dc::Act365Fixed },
            ibor_index: index,
            forecast: Default::default(),
        },
        vec![],
    )
    .unwrap()
}
fn market<'a, T: Real>(
    i: &'a DatedSwapIndex,
    f: &'a dyn YieldTermStructure<T>,
    h: &'a IndexFixings,
    disc: &'a dyn YieldTermStructure<T>,
) -> DatedSwapIndexMarket<'a, T> {
    DatedSwapIndexMarket {
        index: i,
        ibor: IndexMarket {
            as_of: refdate(),
            forward: f,
            history: h,
            policy: Default::default(),
            curve_clock: &Dc::Act365Fixed,
        },
        discount: disc,
        discount_clock: &Dc::Act365Fixed,
        today: Default::default(),
    }
}
#[allow(clippy::too_many_arguments)]
fn run<T: Real>(
    normal: bool,
    shocks: [T; 6],
    ex: i32,
    months: i32,
    pay: bool,
    cash: bool,
) -> (Date, T, T, DatedSwaptionValue<T>) {
    let [
        rates_bump,
        atm_bump,
        wing_bump,
        shift_bump,
        trade_bump,
        disc_bump,
    ] = shocks;
    let cal = Arc::new(BitsetCalendar::target());
    let dt = refdate();
    let cv = cube(normal, atm_bump, wing_bump, shift_bump);
    let (short_idx, long_idx) = (
        Arc::new(RateIndex::euribor(Period::Months(3)).unwrap()),
        Arc::new(RateIndex::euribor(Period::Months(6)).unwrap()),
    );
    let (si, li) = (
        index(short_idx.clone(), true, &cal),
        index(long_idx.clone(), false, &cal),
    );
    let (hs, hl) = (
        IndexFixings::empty(&short_idx),
        IndexFixings::empty(&long_idx),
    );
    let (sf, lf, tf, dc) = (
        FlatForwardCurve::new(dt, rates_bump * 0.002 + 0.017),
        FlatForwardCurve::new(dt, rates_bump * (-0.003) + 0.045),
        FlatForwardCurve::new(dt, trade_bump + 0.036),
        FlatForwardCurve::new(dt, disc_bump + 0.024),
    );
    let (sm, lm) = (market(&si, &sf, &hs, &dc), market(&li, &lf, &hl, &dc));
    let exercise = cal
        .try_advance(dt, Period::Months(ex), B::ModifiedFollowing, false)
        .unwrap();
    let start = cal
        .try_advance(exercise, Period::Days(2), B::Following, false)
        .unwrap();
    let sched = |m| {
        ScheduleBuilder::from_tenor(
            start,
            Period::Months(months),
            Period::Months(m),
            cal.clone(),
        )
        .unwrap()
        .convention(B::ModifiedFollowing)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap()
    };
    let p = SwapPayment {
        calendar: &cal,
        convention: B::ModifiedFollowing,
        lag_business_days: 0,
    };
    let sw = DatedIborSwap::from_schedules(
        &sched(6),
        &sched(3),
        DatedIborSwapTerms {
            side: if pay {
                SwapType::Payer
            } else {
                SwapType::Receiver
            },
            notional: 1e6,
            index: short_idx,
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(3),
            fixed_clock: Dc::Act365Fixed,
            float_clock: Dc::Act360,
            fixed_payment: p,
            float_payment: p,
            coupon_convention: Default::default(),
        },
    )
    .unwrap();
    let style = if cash {
        DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve)
    } else {
        DatedSwaptionSettlement::Physical
    };
    let option =
        DatedEuropeanSwaption::new(sw, exercise, T::from_f64(0.029), T::from_f64(0.0012), style)
            .unwrap();
    let fw = IndexMarket {
        as_of: dt,
        forward: &tf,
        history: &hs,
        policy: Default::default(),
        curve_clock: &Dc::Act365Fixed,
    };
    let smile = cv
        .smile(exercise, Period::Months(months), &sm, &lm, true)
        .unwrap();
    let shift = match smile.model {
        OptionletModel::Normal => T::zero(),
        OptionletModel::ShiftedLognormal { shift } => shift,
    };
    let v = option
        .price(
            &fw,
            &dc,
            &Dc::Act365Fixed,
            cv.atm_surface().reference_date(),
            cv.atm_surface().clock(),
            false,
            |q| Ok(cv.quote_for_swaption(q, &sm, &lm, true)?),
        )
        .unwrap();
    (exercise, smile.atm_forward, shift, v)
}
fn close(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() < e, "{a:.16} vs {b:.16}");
}
#[test]
fn short_market_index_not_trade_forward_sets_smile_moneyness() {
    let (_, a, _, v) = run(false, [0.; 6], 12, 12, false, true);
    let details = v.details.unwrap();
    close(a, 0.016853373655688685, 5e-14);
    close(details.forward, 0.03627133376049566, 5e-14);
    close(
        details.implied_volatility.unwrap(),
        0.22359644325601563,
        5e-14,
    );
    close(v.npv, 1577.7839988759674, 2e-8);
    let (_, b, _, _) = run(false, [0.; 6], 12, 13, false, false);
    close(b, 0.04573528444104856, 5e-14);
}
#[test]
fn term_smile_and_its_market_atm_have_independent_risk() {
    let zero = Dual::<3>::from_value(0.);
    let mut x = [zero; 6];
    x[0] = Dual::variable(0., 0);
    x[1] = Dual::variable(0., 1);
    x[2] = Dual::variable(0., 2);
    for months in [12, 13] {
        let z = run(false, x, 12, months, true, false).3.npv;
        for j in 0..3 {
            let h = 1e-6;
            let pv = |e| {
                let mut q = [0.; 6];
                q[j] = e;
                run(false, q, 12, months, true, false).3.npv
            };
            // 1Y is exactly the first ATM tenor knot, and the long-family
            // strike at 13M is on the left wing, so these particular bumps vanish.
            if months == 12 && j == 1 || months == 13 && j == 2 {
                assert_eq!(z.d[j], 0.)
            } else {
                assert!(z.d[j].abs() > 1e-3)
            }
            close(z.d[j], (pv(h) - pv(-h)) / (2. * h), 2e-4);
        }
    }
}

#[test]
fn time_query_rolls_the_fixing_but_keeps_displacement_on_original_axes() {
    let c = cube(false, 0., 0., 0.);
    let cal = Arc::new(BitsetCalendar::target());
    let (e, u) = (
        Arc::new(RateIndex::euribor(Period::Months(3)).unwrap()),
        Arc::new(RateIndex::euribor(Period::Months(6)).unwrap()),
    );
    let (si, li) = (index(e.clone(), true, &cal), index(u.clone(), false, &cal));
    let (h, k) = (IndexFixings::empty(&e), IndexFixings::empty(&u));
    let d = refdate();
    let (a, b, discount) = (
        FlatForwardCurve::new(d, 0.017),
        FlatForwardCurve::new(d, 0.045),
        FlatForwardCurve::new(d, 0.024),
    );
    let (s, l) = (
        market(&si, &a, &h, &discount),
        market(&li, &b, &k, &discount),
    );
    let saturday = Date::from_ymd(2025, 3, 1).unwrap();
    let monday = saturday.add_days(2);
    let time = Dc::Act365Fixed.year_fraction(d, saturday, None, None);
    let months = 13.2 / 12.;
    assert!(c.smile(saturday, Period::Months(13), &s, &l, true).is_err());
    let section = c.smile(monday, Period::Months(13), &s, &l, true).unwrap();
    let raw = c.quote_at_time(time, months, 0.029, &s, &l, true).unwrap();
    close(
        raw.volatility,
        section.quote(0.029).unwrap().volatility,
        3e-13,
    );
    let shift = |m: OptionletModel| match m {
        OptionletModel::ShiftedLognormal { shift } => shift,
        _ => panic!(),
    };
    close(shift(raw.model), 0.021437591240875915, 5e-15);
    close(shift(section.model), 0.021424574209245744, 5e-15);
}
