use ql_curves::{DiscountCurve, FlatForwardCurve, IndexFixings, RateIndex, YieldTermStructure};
use ql_instruments::{IndexMarket, OvernightCoupon, SwapValuationDates};
use ql_rates::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention::ModifiedFollowing as Roll, Date, DateGenerationRule,
    DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn origin() -> Date {
    d(2024, 6, 28)
}
fn reference() -> Date {
    d(2024, 7, 2)
}
fn discount_nodes() -> DiscountCurve {
    let times =
        [d(2024, 12, 31), d(2025, 10, 1), d(2027, 7, 8)].map(|v| f64::from(v - origin()) / 365.);
    DiscountCurve::new(origin(), times.to_vec(), vec![0.982, 0.949, 0.883])
}
fn terms(maturities: [i32; 3], normal: bool, bump: bool) -> CapTermVolSurface {
    let data = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| {
                    (if normal { 0.010 } else { 0.31 })
                        + (if normal { 0.00045 } else { 0.014 }) * i as f64
                        + (if normal { 0.0003 } else { 0.009 }) * (j as f64 - 1.).abs()
                        + (if bump && i == 1 && j == 1 { 0.0001 } else { 0. })
                })
                .collect()
        })
        .collect();
    CapTermVolSurface::from_tenors(
        reference(),
        DayCounter::Act365Fixed,
        &BitsetCalendar::target(),
        Roll,
        &maturities.map(Period::Months),
        vec![0.021, 0.035, 0.048],
        data,
    )
    .unwrap()
}
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() < tol, "{x} != {y}");
}

#[test]
fn strips_the_first_quarter_and_reprices_market_and_off_grid_ois_caps() {
    let f = discount_nodes();
    let ext = FlatForwardCurve::new(origin(), 0.012);
    let idx = Arc::new(RateIndex::sofr());
    let history = IndexFixings::empty(&idx);
    let cal = Arc::new(BitsetCalendar::target());
    let dc = DayCounter::Act365Fixed;
    let ladder = OvernightCapLadder::new(
        reference(),
        idx.clone(),
        cal.clone(),
        Roll,
        Period::Months(3),
        12,
        2,
    )
    .unwrap();
    let m = IndexMarket {
        as_of: origin(),
        history: &history,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let first = &ladder.coupons()[0];
    assert_eq!(
        (
            first.accrual_start(),
            first.accrual_end(),
            first.resets().last().unwrap().observation.fixing_date,
            first.payment_date()
        ),
        (reference(), d(2024, 10, 2), d(2024, 10, 1), d(2024, 10, 4))
    );
    near(
        first.value(&m, 1., 1., 0.).unwrap().rate,
        0.035314473071700374,
        1e-14,
    );
    let end = cal
        .try_advance(reference(), Period::Months(20), Roll, false)
        .unwrap();
    let stub: Vec<_> = ScheduleBuilder::new(reference(), end, Period::Months(3), cal.clone())
        .convention(Roll)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap()
        .dates()
        .windows(2)
        .map(|w| {
            OvernightCoupon::resolve(
                idx.clone(),
                w[0],
                w[1],
                cal.try_advance(w[1], Period::Days(2), Roll, false).unwrap(),
                DayCounter::Act360,
                Default::default(),
            )
            .unwrap()
        })
        .collect();
    assert_eq!(stub.len(), 7);
    // QuantLib deb55dc: first/last .035 fixing vols, 6m .035 cap, held-out
    // 20m .04 cap, quoted 3y .048 floor; each PV is per unit notional.
    for (normal, external, bump, want) in [
        (
            true,
            true,
            false,
            [
                0.009879521414524714,
                0.011343778925564482,
                0.0013328834914890066,
                0.008185995803750953,
                0.0301134368935169,
            ],
        ),
        (
            true,
            true,
            true,
            [
                0.009846426274723624,
                0.0111449365696037,
                0.001332883491489007,
                0.008225406090407004,
                0.0301134368935169,
            ],
        ),
        (
            false,
            false,
            false,
            [
                0.30625177734087927,
                0.35372373889318626,
                0.002551356432435662,
                0.015161714046441444,
                0.04684181765610535,
            ],
        ),
    ] {
        let discount: &dyn YieldTermStructure<f64> = if external { &ext } else { &f };
        let model = if normal {
            OptionletModel::Normal
        } else {
            OptionletModel::ShiftedLognormal { shift: 0.03 }
        };
        let dd = if external {
            DayCounter::Act360
        } else {
            dc.clone()
        };
        let term = terms([6, 18, 36], normal, bump);
        let out = ladder.calibrate(&m, discount, &dd, &term, model).unwrap();
        for (i, y) in [(0, want[0]), (11, want[1])] {
            near(
                out.volatility(out.dates()[i], 0.035, false).unwrap(),
                y,
                4e-13,
            );
        }
        let pv = |coupons: &[OvernightCoupon], strike, cap, flat: Option<f64>| {
            coupons.iter().map(|c|
          DatedOvernightOption::new(c.clone(),1.,1.,0.,if cap{DatedCapFloorStrike::Cap(strike)}else{DatedCapFloorStrike::Floor(strike)},
          OvernightOptionPosition::Naked).unwrap().price(&m,discount,&dd,SwapValuationDates::at(origin()),OvernightOptionVol{
              model,reference_date:reference(),clock:&dc,input:OvernightVolInput::Effective
          },|date,k|Ok(flat.unwrap_or_else(||out.volatility(date,k,true).unwrap()))).unwrap().npv).sum::<f64>()
        };
        near(
            pv(&ladder.coupons()[..2], 0.035, true, None),
            want[2],
            3e-14,
        );
        near(pv(&stub, 0.04, true, None), want[3], 3e-14);
        near(pv(ladder.coupons(), 0.048, false, None), want[4], 3e-14);
        if normal && !bump {
            near(
                pv(&ladder.coupons()[1..2], 0.035, true, None),
                0.0007905261242157105,
                3e-14,
            );
            near(
                pv(
                    &stub,
                    0.04,
                    true,
                    Some(term.volatility(end, 0.04, true).unwrap()),
                ),
                0.008154918958087898,
                3e-14,
            );
        }
    }
}

#[test]
fn market_calendar_payment_lag_and_live_pillar_guards() {
    let idx = Arc::new(RateIndex::sofr());
    let cal = Arc::new(BitsetCalendar::target());
    let make = |ref_date, freq, n, lag| {
        OvernightCapLadder::new(ref_date, idx.clone(), cal.clone(), Roll, freq, n, lag)
    };
    let short = make(d(2024, 1, 30), Period::Months(3), 2, 2).unwrap();
    assert_eq!(short.coupons()[0].payment_date(), d(2024, 5, 3)); // TARGET closed May 1, SOFR open.
    assert!(make(reference(), Period::Weeks(2), 2, 0).is_ok());
    assert!(make(d(2024, 7, 5), Period::Days(2), 2, 0).is_err());
    let h = IndexFixings::empty(&idx);
    let f = discount_nodes();
    let dc = DayCounter::Act365Fixed;
    let market = IndexMarket {
        as_of: origin(),
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let grid = terms([6, 18, 36], true, false);
    let l = make(reference(), Period::Months(3), 12, 2).unwrap();
    assert!(
        short
            .calibrate(&market, &f, &dc, &grid, OptionletModel::Normal)
            .is_err()
    );
    let deadline = d(2024, 10, 4);
    for (start, live) in [(deadline.add_days(-1), true), (deadline, false)] {
        let dis = FlatForwardCurve::new(start, 0.012);
        assert_eq!(
            l.calibrate(&market, &dis, &dc, &grid, OptionletModel::Normal)
                .is_ok(),
            live
        );
    }
    let stale = IndexMarket {
        as_of: d(2024, 10, 1),
        ..market
    };
    assert!(matches!(
        l.calibrate(&stale, &f, &dc, &grid, OptionletModel::Normal),
        Err(MarketCapStripError::InvalidMarket)
    ));
    // Off-grid quoted lengths are sampled, not dropped or forced to equal
    // quarterly coupon maturities. 37 months supports a final 36-month cap.
    let offgrid = terms([7, 17, 37], true, false);
    let surface = l
        .calibrate(
            &market,
            &FlatForwardCurve::new(origin(), 0.012),
            &DayCounter::Act360,
            &offgrid,
            OptionletModel::Normal,
        )
        .unwrap();
    near(
        surface.volatility(d(2024, 10, 1), 0.035, false).unwrap(),
        0.009802402682665334,
        2e-14,
    );
    let inconsistent = CapTermVolSurface::new(
        reference(),
        dc.clone(),
        grid.dates().to_vec(),
        vec![0.02, 0.035],
        vec![vec![0.02, 0.02], vec![0.0001, 0.0001], vec![0.02, 0.02]],
    )
    .unwrap();
    assert!(
        l.calibrate(&market, &f, &dc, &inconsistent, OptionletModel::Normal)
            .is_err()
    );
}
