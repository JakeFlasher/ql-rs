mod common;

use common::{close as near, d};
use ql_ad::{Dual, Real};
use ql_curves::{DiscountCurve, IndexFixings, RateIndex, TodayFixing};
use ql_instruments::{IborCouponForecast, IndexMarket};
use ql_rates::{DatedSwapIndex, DatedSwapIndexMarket, DatedSwapIndexTerms, SwapIndexError};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter as Dc, Period, Thirty360Convention,
};
use std::sync::Arc;
fn eval() -> Date {
    d(2024, 5, 15)
}
fn terms(long: bool) -> DatedSwapIndexTerms {
    let ibor = Arc::new(RateIndex::euribor(Period::Months(if long { 6 } else { 3 })).unwrap());
    DatedSwapIndexTerms {
        family_name: if long { "LONG" } else { "SHORT" }.into(),
        tenor: Period::Years(if long { 5 } else { 1 }),
        fixing_days: if long { 2 } else { 1 },
        fixing_calendar: Arc::new(if long {
            BitsetCalendar::target()
        } else {
            BitsetCalendar::uk_settlement()
        }),
        fixed_leg_tenor: Period::Months(if long { 12 } else { 6 }),
        fixed_leg_convention: if long {
            B::ModifiedFollowing
        } else {
            B::Unadjusted
        },
        fixed_leg_clock: if long {
            Dc::Thirty360(Thirty360Convention::BondBasis)
        } else {
            Dc::Act365Fixed
        },
        ibor_index: ibor,
        forecast: IborCouponForecast::AtPar,
    }
}
fn family(long: bool, prints: Vec<(Period, Date, f64)>) -> (DatedSwapIndex, Arc<RateIndex>) {
    let terms = terms(long);
    let ibor = terms.ibor_index.clone();
    (DatedSwapIndex::new(terms, prints).unwrap(), ibor)
}
fn curves<T: Real>(long: bool, fr: T, dr: T) -> (DiscountCurve<T>, DiscountCurve<T>) {
    let mk = |ref_date, dc: Dc, dfs: [f64; 3], shift: T| {
        let ts =
            [180, 460, 1400].map(|n| dc.year_fraction(ref_date, ref_date.add_days(n), None, None));
        DiscountCurve::new(
            ref_date,
            ts.to_vec(),
            dfs.into_iter()
                .zip(ts)
                .map(|(df, t)| (-shift * t).exp() * df)
                .collect(),
        )
    };
    (
        mk(
            eval(),
            Dc::Act360,
            if long {
                [0.979, 0.932, 0.840]
            } else {
                [0.991, 0.943, 0.889]
            },
            fr,
        ),
        mk(
            eval().add_days(2),
            Dc::Act365Fixed,
            if long {
                [0.982, 0.940, 0.889]
            } else {
                [0.993, 0.968, 0.920]
            },
            dr,
        ),
    )
}
#[test]
fn tenor_clone_uses_market_family_cash_and_curves() {
    let fixing = d(2024, 5, 24);
    // Actual QuantLib SwapIndex::clone(n*Months)->fixing(). May 27 is an
    // English bank holiday. The short family's fixed schedule is unadjusted:
    // the June 28 maturity (Saturday) still pays on June 30 using the Ibor BDC.
    for (long, n, expected, shock) in [
        (false, 12, 0.04376675290935498, 0.043869567541293765),
        (false, 13, 0.04577225167570459, 0.04587563204642626),
        (true, 13, 0.05673159542018618, 0.05683723039280014),
    ] {
        let tenor = Period::Months(n);
        let (index, ibor) = family(long, vec![(tenor, fixing, 0.95)]);
        let swap = index.underlying_swap(fixing, tenor).unwrap();
        assert_eq!(
            swap.fixed_unit_leg()
                .next()
                .unwrap()
                .coupon
                .unwrap()
                .accrual_start,
            d(2024, 5, 28)
        );
        assert_eq!(
            swap.fixed_unit_leg().last().unwrap().payment_date,
            if n == 13 {
                d(2025, 6, 30)
            } else {
                d(2025, 5, 28)
            }
        );
        let h = IndexFixings::empty(&ibor);
        let calc = |fr, dr| {
            let (f, disc) = curves(long, fr, dr);
            DatedSwapIndexMarket {
                index: &index,
                ibor: IndexMarket {
                    as_of: eval(),
                    history: &h,
                    forward: &f,
                    policy: Default::default(),
                    curve_clock: &Dc::Act360,
                },
                discount: &disc,
                discount_clock: &Dc::Act365Fixed,
                today: TodayFixing::Require,
            }
            .rate(fixing, tenor)
            .unwrap()
        };
        near(calc(0., 0.), expected, 2e-14);
        near(calc(0.0001, 0.), shock, 2e-14);
        let (f, disc) = curves(long, Dual::<2>::variable(0., 0), Dual::variable(0., 1));
        let r = DatedSwapIndexMarket {
            index: &index,
            ibor: IndexMarket {
                as_of: eval(),
                history: &h,
                forward: &f,
                curve_clock: &Dc::Act360,
                policy: Default::default(),
            },
            discount: &disc,
            discount_clock: &Dc::Act365Fixed,
            today: TodayFixing::UseIfKnown,
        }
        .rate(fixing, tenor)
        .unwrap();
        let e = 1e-5;
        near(r.d[0], (calc(e, 0.) - calc(-e, 0.)) / (2. * e), 2e-10);
        near(r.d[1], (calc(0., e) - calc(0., -e)) / (2. * e), 2e-10);
        if long {
            near(calc(0., 0.0001), 0.05673266337765646, 2e-14);
        }
    }
}

#[test]
fn todays_swap_print_policy_does_not_change_ibor_fixing_policy() {
    let today = eval();
    let old = d(2024, 5, 14);
    let y = Period::Years(1);
    let (index, ibor) = family(
        false,
        vec![
            (Period::Months(12), today, 0.0722),
            (Period::Months(13), old, 0.8),
        ],
    );
    let no_history = IndexFixings::empty(&ibor);
    let history = IndexFixings::try_new(&ibor, vec![(old, 0.014)]).unwrap();
    let (f, disc) = curves(false, Dual::<1>::variable(0., 0), Dual::from_value(0.));
    let run = |hist, policy, d, p| {
        DatedSwapIndexMarket {
            index: &index,
            ibor: IndexMarket {
                as_of: today,
                history: hist,
                forward: &f,
                policy: Default::default(),
                curve_clock: &Dc::Act360,
            },
            discount: &disc,
            discount_clock: &Dc::Act365Fixed,
            today: policy,
        }
        .rate(d, p)
    };
    for policy in [TodayFixing::Require, TodayFixing::UseIfKnown] {
        assert_eq!(
            run(&no_history, policy, today, y).unwrap().into_parts(),
            Dual::from_value(0.0722).into_parts()
        );
    }
    near(
        run(&history, TodayFixing::Forecast, today, y).unwrap().val,
        0.041152649138072164,
        2e-14,
    );
    // The underlying's first Euribor fixing is May 14 even though the swap
    // fixing is today. If forecasting, that mandatory print must be available.
    assert!(matches!(
        run(&no_history, TodayFixing::Forecast, today, y),
        Err(SwapIndexError::Underlying(_))
    ));
    assert!(matches!(
        run(&history, TodayFixing::Forecast, old, y),
        Err(SwapIndexError::MissingFixing { months: 12, .. })
    ));
    assert_eq!(
        run(&no_history, TodayFixing::Require, old, Period::Months(13))
            .unwrap()
            .val,
        0.8
    );
    assert!(matches!(
        run(&history, TodayFixing::Require, today, Period::Months(13)),
        Err(SwapIndexError::MissingFixing { .. })
    ));
    assert!(matches!(
        run(&history, TodayFixing::Forecast, d(2024, 5, 27), y),
        Err(SwapIndexError::InvalidFixingDate(_))
    ));
    assert!(run(&history, TodayFixing::Forecast, today, Period::Days(12)).is_err());
}

#[test]
fn month_tenor_aliases_cannot_hold_conflicting_fixings() {
    let date = eval();
    assert!(
        matches!(DatedSwapIndex::new(terms(true),vec![(Period::Months(12),date,0.013),(Period::Years(1),date,0.019)]),
        Err(SwapIndexError::DuplicateFixing{months:12,fixing}) if fixing==date)
    );
    assert!(matches!(
        DatedSwapIndex::new(
            terms(false),
            vec![(Period::Months(12), d(2024, 5, 27), 0.01)]
        ),
        Err(SwapIndexError::InvalidFixingDate(_))
    ));
}

#[test]
fn an_unidentified_swap_index_does_not_leave_discount_nodes_on_the_tape() {
    use ql_ad::TapeScope;
    use ql_curves::FlatForwardCurve;
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(0.02));
    let (index, ibor) = family(false, vec![]);
    let history = IndexFixings::empty(&ibor);
    let f = FlatForwardCurve::new(eval(), rate);
    let expired = FlatForwardCurve::new(d(2027, 1, 1), rate);
    let market = DatedSwapIndexMarket {
        index: &index,
        ibor: IndexMarket {
            as_of: eval(),
            history: &history,
            forward: &f,
            policy: Default::default(),
            curve_clock: &Dc::Act360,
        },
        discount: &expired,
        discount_clock: &Dc::Act365Fixed,
        today: TodayFixing::Forecast,
    };
    let before = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert_eq!(
        market.rate(d(2024, 5, 24), Period::Years(1)),
        Err(SwapIndexError::NoParRate)
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), before);
}
