mod common;

use common::close;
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

#[test]
fn small_upper_mark_keeps_its_value_strike_slope_and_quote_risk() {
    type D = Dual<2>;
    let c = D::from_value;
    let expiries = vec![refdate().add_days(365), refdate().add_days(730)];
    let tenors = vec![Period::Years(1), Period::Years(2)];
    let atm = DatedSwaptionVolMatrix::new(
        refdate(),
        Dc::Act365Fixed,
        expiries.clone(),
        tenors.clone(),
        vec![vec![c(0.); 2]; 2],
        SwaptionMatrixRegime::Normal,
        false,
    )
    .unwrap();
    let build = |offsets: [f64; 2], marks: [D; 2]| {
        DatedSwaptionSmileCube::new(
            atm.clone(),
            expiries.clone(),
            tenors.clone(),
            offsets.to_vec(),
            marks.map(|v| vec![vec![v; 2]; 2]).to_vec(),
        )
        .unwrap()
    };
    let cal = Arc::new(BitsetCalendar::target());
    let ibor = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let si = index(ibor.clone(), true, &cal);
    let li = index(ibor.clone(), false, &cal);
    let h = IndexFixings::empty(&ibor);
    let curve = FlatForwardCurve::new(refdate(), c(0.04));
    let short = market(&si, &curve, &h, &curve);
    let long = market(&li, &curve, &h, &curve);
    let wing = D::variable(1e-20, 0);
    let cube = build([-0.01, 0.], [c(0.2), wing]);
    let mut section = cube
        .smile(expiries[0], tenors[0], &short, &long, false)
        .unwrap();
    let strike = D::variable(section.atm_forward.val, 1);
    let v = section.quote(strike).unwrap().volatility;
    assert_eq!(v.val, wing.val);
    assert_eq!(v.d, [1., -20.]);
    section.model = OptionletModel::ShiftedLognormal { shift: c(f64::NAN) };
    assert!(matches!(
        section.quote(strike),
        Err(SwaptionCubeError::InvalidVolatility)
    ));
    // The midpoint of adjacent floats may round to the upper node.
    let lower = 1_f64.next_up();
    let upper = lower.next_up();
    let cube = build([lower, upper], [c(0.2), wing]);
    let mut section = cube
        .smile(expiries[0], tenors[0], &short, &long, false)
        .unwrap();
    section.atm_forward = c(0.);
    assert_eq!(
        section.quote(c(upper)).unwrap().volatility.into_parts(),
        wing.into_parts()
    );
    // A unit slope is representable even when the extrapolation weight overflows.
    let cube = build([0., 1e-320], [c(0.), c(1e-320)]);
    let mut section = cube
        .smile(expiries[0], tenors[0], &short, &long, false)
        .unwrap();
    section.atm_forward = c(0.);
    let strike = D::variable(0.01, 1);
    assert_eq!(
        section.quote(strike).unwrap().volatility.into_parts(),
        strike.into_parts()
    );
}

#[test]
fn exact_time_pillar_uses_its_quoted_fixing_date() {
    let d = Date::EPOCH;
    let fix = d.add_days(29); // Friday, 30 January 1970
    let grid = vec![fix, d.add_days(365)];
    let tenors = vec![Period::Years(1), Period::Years(2)];
    let matrix = DatedSwaptionVolMatrix::new(
        d,
        Dc::Act365Fixed,
        grid.clone(),
        tenors.clone(),
        vec![vec![0.2; 2]; 2],
        SwaptionMatrixRegime::Normal,
        false,
    )
    .unwrap();
    let t = matrix.times()[0];
    let cube = DatedSwaptionSmileCube::new(
        matrix,
        grid,
        tenors,
        vec![-0.1, 0.1],
        vec![vec![vec![-0.1; 2]; 2], vec![vec![0.1; 2]; 2]],
    )
    .unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let ibor = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let si = DatedSwapIndex::new(
        index(ibor.clone(), true, &cal).terms().clone(),
        vec![(Period::Years(1), fix, 0.04)],
    )
    .unwrap();
    let li = index(ibor.clone(), false, &cal);
    let h = IndexFixings::empty(&ibor);
    let curve = FlatForwardCurve::new(refdate(), 0.04);
    let short = market(&si, &curve, &h, &curve);
    let long = market(&li, &curve, &h, &curve);
    let smile = cube
        .smile(fix, Period::Years(1), &short, &long, false)
        .unwrap();
    let timed = cube
        .quote_at_time(t, 1., smile.atm_forward, &short, &long, false)
        .unwrap();
    close(timed.volatility, 0.2, 1e-14);
}

#[test]
fn failed_cube_lookups_restore_active_atm_and_wing_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let v = TapeVar::from_f64;
    let bump = TapeScope::with_active(|t| t.input(0.0));
    let c = cube(false, bump, bump - 0.10, bump);
    let cal = Arc::new(BitsetCalendar::target());
    let ibor = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let (si, li) = (
        index(ibor.clone(), true, &cal),
        index(ibor.clone(), false, &cal),
    );
    let h = IndexFixings::empty(&ibor);
    let curve = FlatForwardCurve::new(refdate(), bump + 0.04);
    let (short, long) = (
        market(&si, &curve, &h, &curve),
        market(&li, &curve, &h, &curve),
    );
    let date = Date::from_ymd(2025, 8, 28).unwrap();
    let tenor = Period::Years(2);
    let section = c.smile(date, tenor, &short, &long, true).unwrap();
    let len = || TapeScope::with_active(|t| t.len());
    let before = len();
    assert!(matches!(
        section.quote(v(2.0)),
        Err(SwaptionCubeError::InvalidVolatility)
    ));
    assert_eq!(len(), before);
    assert!(matches!(
        c.smile(date.add_days(2), tenor, &short, &long, true),
        Err(SwaptionCubeError::Index(SwapIndexError::InvalidFixingDate(
            _
        )))
    ));
    assert_eq!(len(), before);
    assert!(matches!(
        c.quote_at_time(1.5, 2.0, v(2.0), &short, &long, true),
        Err(SwaptionCubeError::InvalidVolatility)
    ));
    assert_eq!(len(), before);
    let atm = section.quote(section.atm_forward).unwrap().volatility;
    assert!(TapeScope::gradient_from(atm).gradient(bump) > 0.0);
}

#[test]
fn negative_extrapolated_swaption_volatility_does_not_record_ops() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let low = TapeScope::with_active(|t| t.input(0.02));
    let vols = vec![vec![TapeVar::from_f64(0.1), low]; 2];
    let matrix = DatedSwaptionVolMatrix::new(
        refdate(),
        Dc::Act365Fixed,
        vec![refdate().add_days(365), refdate().add_days(730)],
        vec![Period::Years(1), Period::Years(2)],
        vols,
        SwaptionMatrixRegime::Normal,
        false,
    )
    .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        matrix.quote_at_time(1.5, 3.0, TapeVar::zero(), true),
        Err(SwaptionMatrixError::InvalidValue)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn the_reference_date_is_time_zero_on_the_atm_and_spread_grids() {
    let d = refdate();
    let expiries = vec![d.add_days(7), d.add_days(14)];
    let tenors = vec![Period::Years(1), Period::Years(2)];
    let rows = |x, y| vec![vec![x; 2], vec![y; 2]];
    let matrix = DatedSwaptionVolMatrix::new(
        d,
        Dc::Act360IncludeLast,
        expiries.clone(),
        tenors.clone(),
        rows(0.020, 0.027),
        SwaptionMatrixRegime::ShiftedLognormal {
            shifts: rows(0.010, 0.017),
        },
        false,
    )
    .unwrap();
    let cube = DatedSwaptionSmileCube::new(
        matrix,
        expiries,
        tenors,
        vec![-0.1, 0.1],
        vec![rows(0.001, 0.0017); 2],
    )
    .unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let ibor = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let si = index(ibor.clone(), true, &cal);
    let li = index(ibor.clone(), false, &cal);
    let h = IndexFixings::empty(&ibor);
    let curve = FlatForwardCurve::new(d, 0.04);
    let short = market(&si, &curve, &h, &curve);
    let long = market(&li, &curve, &h, &curve);
    // Wednesday origin, Thursday next day, and the first weekly pillar.
    // Inclusive day count still applies to every positive period.
    for (days, count) in [(0, 0.), (1, 2.), (7, 8.)] {
        let q = SwaptionVolQuery {
            exercise: d.add_days(days),
            swap_length: 1.,
            strike: 0.04,
            forward: 0.04,
        };
        let atm = cube
            .atm_surface()
            .quote(q.exercise, 1., q.strike, false)
            .unwrap();
        close(atm.volatility, 0.012 + 0.001 * count, 1e-14);
        let OptionletModel::ShiftedLognormal { shift } = atm.model else {
            panic!()
        };
        close(shift, 0.002 + 0.001 * count, 1e-14);
        let section = cube
            .smile(q.exercise, Period::Years(1), &short, &long, false)
            .unwrap();
        let via_date = cube.quote_for_swaption(q, &short, &long, false).unwrap();
        let via_time = cube
            .quote_at_time(count / 360., 1., q.strike, &short, &long, false)
            .unwrap();
        close(
            section.annual_vols()[0],
            atm.volatility + 0.0002 + count * 0.0001,
            1e-14,
        );
        assert_eq!(via_date.model, atm.model);
        assert_eq!(via_date, via_time);
        close(via_time.volatility, section.annual_vols()[0], 1e-14);
    }
    assert!(
        cube.atm_surface()
            .quote(d.add_days(-1), 1., 0.04, true)
            .is_err()
    );
}
