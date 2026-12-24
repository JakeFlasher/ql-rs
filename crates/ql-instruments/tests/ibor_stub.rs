use ql_ad::Dual;
use ql_curves::{DiscountCurve, FixingPolicy, IndexFixings, RateIndex, RateIndexError};
use ql_instruments::{
    IborCouponValue, IndexMarket, StubIborCandidate, StubIborConvention, StubIborCoupon,
    StubIborError,
    StubIndexSelection::{self, Closest, Interpolated},
};
use ql_time::{BusinessDayConvention, Date, DayCounter as Dc, Period};
use std::sync::Arc;

fn d(m: u8, day: u8) -> Date {
    Date::from_ymd(2024, m, day).unwrap()
}
fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}
fn eur(months: i32) -> StubIborCandidate {
    StubIborCandidate {
        index: Arc::new(RateIndex::euribor(Period::Months(months)).unwrap()),
        currency: *b"EUR",
    }
}
fn resolve(
    candidates: &[StubIborCandidate],
    end: Date,
    selection: StubIndexSelection,
) -> Result<StubIborCoupon, StubIborError> {
    StubIborCoupon::resolve(
        candidates,
        d(1, 10),
        end,
        end.add_days(5),
        Dc::Act365Fixed,
        None,
        StubIborConvention {
            selection,
            ..Default::default()
        },
    )
}
// Distinct log-linear discount curves on ACT/365F and ACT/360. Each AD lane
// moves a different node of a different curve; stored future prints are inert.
fn value(
    state: u8,
    selection: StubIndexSelection,
    end: Date,
    bump_s: f64,
    bump_l: f64,
) -> Result<IborCouponValue<Dual<2>>, StubIborError> {
    let s = eur(1);
    let l = eur(3);
    let cp = resolve(&[l.clone(), s.clone()], end, selection)?;
    let fix = cp.fixing_date();
    let origin = d(1, 2);
    let as_of = match state {
        0 => d(1, 5),
        1 | 2 => fix,
        _ => d(1, 10),
    };
    let sh = IndexFixings::try_new(
        &s.index,
        if state != 2 {
            vec![(fix, 0.011)]
        } else {
            vec![]
        },
    )?;
    let lh = IndexFixings::try_new(
        &l.index,
        if matches!(state, 0 | 2 | 3) {
            vec![(fix, 0.083)]
        } else {
            vec![]
        },
    )?;
    let times = |dc: Dc| {
        [d(2, 6), d(5, 2)]
            .map(|x| dc.year_fraction(origin, x, None, None))
            .to_vec()
    };
    let const_ = Dual::from_value;
    let sc = DiscountCurve::new(
        origin,
        times(Dc::Act365Fixed),
        vec![Dual::variable(0.997 + bump_s, 0), const_(0.977)],
    );
    let lc = DiscountCurve::new(
        origin,
        times(Dc::Act360),
        vec![const_(0.992), Dual::variable(0.951 + bump_l, 1)],
    );
    let markets = cp
        .components()
        .iter()
        .rev()
        .map(|c| {
            let (history, forward, curve_clock) = if c.index == s.index {
                (&sh, &sc, &Dc::Act365Fixed)
            } else {
                (&lh, &lc, &Dc::Act360)
            };
            IndexMarket {
                as_of,
                policy: FixingPolicy::default(),
                history,
                forward,
                curve_clock,
            }
        })
        .collect::<Vec<_>>();
    cp.value(&markets, 1e6, const_(1.2), const_(0.0015))
}

#[test]
fn independent_component_curves_and_histories_match_compiled_quantlib() {
    let end = d(3, 22);
    // Four dates/states: before fixing, today with either print, after fixing.
    // Risk is also compared with compiled central differences (+/-1e-6 DF).
    for (state, fixing, discounted, gradients) in [
        (
            0,
            0.11530513132193448,
            27391.57639927601,
            [-2.524451406784, -2.161381915902],
        ),
        (
            1,
            0.10554838486039267,
            25098.64718132922,
            [0., -2.161381915902],
        ),
        (
            2,
            0.0691705395649901,
            16549.503807299647,
            [-2.524451406791, 0.],
        ),
        (3, 0.059413793103448284, 14256.57458935286, [0., 0.]),
    ] {
        let x = value(state, Interpolated, end, 0., 0.).unwrap();
        near(x.fixing.val, fixing, 3e-14);
        near(
            x.amount.val * (-0.031 * f64::from(end.add_days(5) - d(1, 2)) / 365.).exp(),
            discounted,
            1e-8,
        );
        for (g, expected) in x.fixing.d.into_iter().zip(gradients) {
            near(g, expected, 2e-9);
        }
    }
    assert!(matches!(
        value(4, Interpolated, end, 0., 0.),
        Err(StubIborError::Index(RateIndexError::MissingFixing(_)))
    ));
}

#[test]
fn maturity_selection_tie_endpoints_unbracketed_and_conventions() {
    let s = eur(1);
    let l = eur(3);
    let candidates = [l.clone(), s.clone()];
    let cp = resolve(&candidates, d(3, 12), Closest).unwrap(); // Feb 12 + 29d; Apr 10 - 29d
    assert_eq!(cp.fixing_date(), d(1, 8));
    assert_eq!(cp.components().len(), 1);
    assert_eq!(cp.components()[0].index, s.index);
    let cp = resolve(&candidates, d(3, 22), Interpolated).unwrap();
    let h = IndexFixings::empty(&s.index);
    let curve = ql_curves::FlatForwardCurve::new(d(1, 2), 0.02);
    let market = |as_of| IndexMarket {
        history: &h,
        policy: FixingPolicy::default(),
        curve_clock: &Dc::Act365Fixed,
        forward: &curve,
        as_of,
    };
    // A duplicated snapshot cannot substitute for the other index's history.
    assert_eq!(
        cp.value(&[market(d(1, 5)), market(d(1, 5))], 1., 1., 0.),
        Err(StubIborError::InvalidMarkets)
    );
    assert_eq!(
        cp.value(&[market(d(1, 5)), market(d(1, 6))], 1., 1., 0.),
        Err(StubIborError::InvalidMarkets)
    );
    assert_eq!(
        StubIborCoupon::resolve(
            &candidates,
            d(2, 28),
            d(2, 29),
            d(3, 1),
            Dc::Act365NoLeap,
            None,
            Default::default()
        ),
        Err(StubIborError::InvalidPeriod)
    );
    assert_eq!(cp.components()[0].maturity_date, d(2, 12));
    near(cp.components()[1].weight, 39. / 58., 1e-15);
    for (end, index) in [(d(2, 12), &s.index), (d(4, 10), &l.index)] {
        let c = resolve(&candidates, end, Interpolated).unwrap();
        assert_eq!(c.components().len(), 1);
        assert_eq!(&c.components()[0].index, index);
        assert_eq!(c.components()[0].weight, 1.);
    }
    // Missing long print is irrelevant at a selected short endpoint.
    assert_eq!(
        value(4, Interpolated, d(2, 12), 0., 0.).unwrap().fixing.val,
        0.011
    );
    for end in [d(2, 1), d(4, 25)] {
        assert_eq!(
            resolve(&candidates, end, Interpolated),
            Err(StubIborError::Unbracketed)
        );
        assert!(resolve(&candidates, end, Closest).is_ok());
    }
    assert_eq!(
        resolve(&[s.clone(), s.clone()], d(3, 12), Closest),
        Err(StubIborError::DuplicateMaturity)
    );
    assert_eq!(
        resolve(
            &[
                StubIborCandidate {
                    currency: *b"USD",
                    ..s.clone()
                },
                l.clone()
            ],
            d(3, 12),
            Interpolated
        ),
        Err(StubIborError::InvalidCandidates)
    );
    assert_eq!(
        resolve(&[], d(3, 12), Closest),
        Err(StubIborError::InvalidCandidates)
    );
    assert_eq!(
        StubIborCoupon::resolve(
            &candidates,
            d(1, 10),
            d(3, 12),
            d(3, 12),
            Dc::Act360,
            None,
            StubIborConvention {
                fixing_days: Some(0),
                fixing_convention: BusinessDayConvention::Following,
                ..Default::default()
            }
        ),
        Err(StubIborError::ValueDateMismatch)
    );

    // TapeScope rollback when StubIborCoupon::value fails mid-evaluation.
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings};
    use ql_instruments::IndexMarket;

    let stub = resolve(&candidates, d(3, 12), Interpolated).unwrap();
    let guard = TapeScope::guard();
    let r = TapeScope::with_active(|t| t.input(0.035));
    let before = TapeScope::with_active(|t| t.len());
    let yc = FlatForwardCurve::new(d(1, 2), r);
    let h_short = IndexFixings::empty(&s.index);
    let h_long = IndexFixings::empty(&l.index);
    let mkts = [
        IndexMarket {
            as_of: d(1, 2),
            policy: FixingPolicy::default(),
            history: &h_short,
            forward: &yc,
            curve_clock: &Dc::Act365Fixed,
        },
        IndexMarket {
            as_of: d(1, 2),
            policy: FixingPolicy::default(),
            history: &h_long,
            forward: &yc,
            curve_clock: &Dc::Act365Fixed,
        },
    ];
    // Overflow gearing causes nonfinite amount after reading forward curve tape ops.
    let err = stub.value(
        &mkts,
        1e308,
        TapeVar::from_f64(1e10),
        TapeVar::from_f64(0.0),
    );
    assert!(err.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}
