mod common;
use common::{d, near};
use ql_ad::Dual;
use ql_inflation::{
    CpiInterpolation::{Flat, Linear},
    CpiObservation, DatedCpiError as E, MonthlyCpiHistory as History, MonthlyCpiIndex as Index,
    QuarterlyCpiObservation, cpi_month_offset,
};

#[test]
fn observation_identity_uses_only_required_fixings_and_weights() {
    let first = d(2025, 1, 1);
    let last = d(2025, 1, 31);
    let month = |date, style| CpiObservation::resolve(date, 3, style).unwrap();
    assert_eq!(month(first, Linear), month(last, Flat));
    assert_ne!(month(first, Flat), month(last, Linear));
    let quarter = |date, style| QuarterlyCpiObservation::resolve(date, 3, style).unwrap();
    assert_eq!(quarter(first, Linear), quarter(d(2025, 3, 31), Flat));
    assert_ne!(quarter(first, Flat), quarter(last, Linear));
}

#[test]
fn mandatory_optional_and_forbidden_depend_on_one_publication_month() {
    let idx = Index::new("three-month lag", 3).unwrap();
    let now = d(2024, 6, 30);
    let feb = d(2024, 2, 1);
    let mar = d(2024, 3, 1);
    let apr = d(2024, 4, 1);
    let empty = History::empty(&idx);
    assert_eq!(idx.availability_month(now).unwrap(), mar);
    assert_eq!(
        idx.historical_level(feb, now, &empty),
        Err(E::MissingFixing(feb))
    );
    let projected = |month| -> Result<f64, E> {
        assert_eq!(month, mar);
        Ok(123.)
    };
    assert_eq!(
        idx.monthly_level(d(2024, 3, 30), now, &empty, projected)
            .unwrap(),
        123.
    );
    let prints =
        History::try_new(&idx, vec![(d(2024, 4, 17), 999.), (d(2024, 3, 31), 104.)]).unwrap();
    assert_eq!(idx.historical_level(mar, now, &prints).unwrap(), Some(104.));
    assert_eq!(idx.historical_level(apr, now, &prints).unwrap(), None);
    assert_eq!(
        idx.historical_level(apr, d(2024, 7, 1), &prints).unwrap(),
        Some(999.)
    );
    assert_eq!(
        idx.historical_level(mar, now, &History::empty(&Index::us_cpi())),
        Err(E::WrongHistory)
    );
}

#[test]
fn unlagged_interpolation_weight_and_lazy_fixing_demand_match_compiled_ukrpi() {
    let idx = Index::uk_rpi();
    let now = d(2024, 3, 15);
    let h = History::try_new(
        &idx,
        vec![
            (d(2023, 12, 31), 123.54),
            (d(2024, 2, 27), 133.7),
            (d(2024, 3, 2), 999.),
        ],
    )
    .unwrap();
    let obs = CpiObservation::resolve(d(2024, 5, 31), 3, Linear).unwrap();
    assert_eq!(obs.first_month(), d(2024, 2, 1));
    assert_eq!(obs.second_month(), Some((d(2024, 3, 1), 30. / 31.)));
    let f = 124. * 1.027f64.powf(60. / 365.);
    let x = obs
        .level(&idx, now, &h, |m| {
            assert_eq!(m, d(2024, 3, 1));
            Ok::<_, E>(Dual::<1>::variable(f, 0))
        })
        .unwrap();
    near(x.val, 124.83959516623426, 1e-12);
    near(x.d[0], 30. / 31., 1e-15);
    for style in [Flat, Linear] {
        let o = CpiObservation::resolve(d(2024, 3, 1), 3, style).unwrap();
        assert_eq!(o.latest_month(), d(2023, 12, 1));
        let x = o
            .level(&idx, now, &h, |_| -> Result<Dual<1>, E> {
                panic!("no curve or adjacent month required")
            })
            .unwrap();
        assert_eq!(x.val, 123.54);
        assert_eq!(x.d, [0.]);
    }
    let leap = CpiObservation::resolve(d(2024, 2, 29), 3, Linear).unwrap();
    assert_eq!(leap.second_month(), Some((d(2023, 12, 1), 28. / 29.)));
}

#[test]
fn rejected_forecasts_discard_all_interpolation_tape_nodes() {
    use ql_ad::TapeScope;
    use ql_inflation::{
        DatedYoyError, MonthlyYoyHistory, QuarterlyCpiHistory, QuarterlyCpiIndex,
        QuarterlyCpiObservation, YoyHistory, YoyObservation,
    };

    let idx = Index::uk_rpi();
    let qidx = QuarterlyCpiIndex::au_cpi();
    let as_of = d(2024, 1, 1);
    let date = d(2024, 10, 15);
    let history = History::empty(&idx);
    let _guard = TapeScope::guard();
    let input = TapeScope::with_active(|t| t.input(0.02));
    let len = || TapeScope::with_active(|t| t.len());
    let before = len();
    let forecast = |month| {
        if month == d(2024, 10, 1) {
            Ok(input * 2.)
        } else {
            Err(E::MissingFixing(month))
        }
    };

    let monthly = CpiObservation::resolve(date, 0, Linear).unwrap();
    assert_eq!(
        monthly.level(&idx, as_of, &history, forecast),
        Err(E::MissingFixing(d(2024, 11, 1)))
    );
    assert_eq!(len(), before);
    let quarterly = QuarterlyCpiObservation::resolve(date, 0, Linear).unwrap();
    assert_eq!(
        quarterly.level(&qidx, as_of, &QuarterlyCpiHistory::empty(&qidx), forecast),
        Err(E::MissingFixing(d(2025, 1, 1)))
    );
    assert_eq!(len(), before);
    let yoy = YoyObservation::resolve(date, 0, Linear).unwrap();
    let quoted = MonthlyYoyHistory::empty(&idx);
    assert_eq!(
        yoy.rate(as_of, YoyHistory::Quoted(&quoted), |m| forecast(m)
            .map_err(DatedYoyError::from)),
        Err(DatedYoyError::Cpi(E::MissingFixing(d(2024, 11, 1))))
    );
    assert_eq!(len(), before);
    assert_eq!(
        idx.monthly_level(date, as_of, &history, |_| Ok::<_, E>(-input)),
        Err(E::InvalidLevel)
    );
    assert_eq!(len(), before);
    let valid = monthly
        .level(&idx, as_of, &history, |_| Ok::<_, E>(input * 2.))
        .unwrap();
    near(TapeScope::gradient_from(valid).gradient(input), 2., 1e-14);
}

#[test]
fn invalid_dates_aliases_and_levels_are_rejected_without_releasing_future_data() {
    let idx = Index::eu_hicpxt();
    let t = d(2024, 2, 1);
    assert_eq!(
        History::try_new(&idx, vec![(t, 100.), (d(2024, 2, 29), 100.)]),
        Err(E::DuplicateMonth(t))
    );
    assert!(History::try_new(&idx, vec![(t, 0.)]).is_err());
    assert!(Index::new("", 1).is_err());
    assert!(Index::new("x", u32::MAX).is_err());
    assert!(cpi_month_offset(t, i32::MAX).is_err());
    let h = History::empty(&idx);
    let bad = idx.monthly_level(t, t, &h, |_| {
        Ok::<_, E>(Dual {
            val: 1.,
            d: [f64::NAN],
        })
    });
    assert_eq!(bad, Err(E::InvalidLevel));
    assert_eq!(idx.name(), "EU HICPXT");
    assert_eq!(Index::us_cpi().name(), "USA CPI");
}

#[test]
fn dated_cpi_preserves_publication_snapshots_and_balanced_endpoint_risk() {
    // CPI-U all items NSA, January and February 2025, BLS vintages
    // of February 12 and March 12. April 16 is exactly halfway.
    let index = Index::us_cpi();
    let jan = d(2025, 1, 1);
    let feb = d(2025, 2, 1);
    let first = History::try_new(&index, vec![(jan, 317.671)]).unwrap();
    let second = History::try_new(&index, vec![(jan, 317.671), (feb, 319.082)]).unwrap();
    let obs = CpiObservation::resolve(d(2025, 4, 16), 3, Linear).unwrap();
    let rate = |as_of, history: &History| {
        obs.level(&index, as_of, history, |month| {
            assert_eq!(month, feb);
            Ok::<_, E>(Dual::<1>::variable(318., 0))
        })
        .unwrap()
    };
    assert_eq!(
        rate(d(2025, 2, 12), &second).into_parts(),
        rate(d(2025, 3, 11), &first).into_parts()
    );
    assert_eq!(rate(d(2025, 3, 11), &first).d, [0.5]);
    let printed = rate(d(2025, 3, 12), &second);
    near(printed.val, 318.3765, 6e-14);
    assert_eq!(printed.d, [0.]);
    let midpoint = obs
        .level(&index, d(2024, 12, 15), &first, |m| {
            Ok::<_, E>(Dual {
                val: 300.,
                d: [if m == jan { 1e308 } else { -1e308 }],
            })
        })
        .unwrap();
    assert_eq!(midpoint.into_parts(), Dual::from_value(300.).into_parts());
}

#[test]
fn quarterly_observation_needs_only_representable_fixings() {
    use ql_time::{Date, days_in_month};
    let date = Date::MAX;
    let (year, month, day) = date.ymd();
    let start = month - (month - 1) % 3;
    let days = |end: u8| {
        (start..end)
            .map(|m| u16::from(days_in_month(year, m)))
            .sum::<u16>()
    };
    let elapsed = days(month) + u16::from(day) - 1;
    let flat = QuarterlyCpiObservation::resolve(date, 6, Flat).unwrap();
    let linear = QuarterlyCpiObservation::resolve(date, 6, Linear).unwrap();
    assert_eq!(flat.first_quarter(), linear.first_quarter());
    assert_eq!(
        linear.second_quarter().unwrap().1,
        f64::from(elapsed) / f64::from(days(start + 3))
    );
}

#[test]
fn australian_quarter_uses_the_available_vintage_and_calendar_weights() {
    use ql_inflation::{QuarterlyCpiHistory, QuarterlyCpiIndex};
    // ABS released the September 2025 quarter on 29 October.
    // 143.6 uses the original 2011-12 index basis.
    let index = QuarterlyCpiIndex::au_cpi();
    let empty = QuarterlyCpiHistory::empty(&index);
    let print = QuarterlyCpiHistory::try_new(
        &index,
        vec![(d(2025, 9, 30), 143.6), (d(2025, 12, 31), 999.)],
    )
    .unwrap();
    let first = QuarterlyCpiObservation::resolve(d(2025, 10, 1), 3, Linear).unwrap();
    assert_eq!(first.second_quarter(), None);
    let level = |as_of, history: &QuarterlyCpiHistory| {
        first.level(&index, as_of, history, |_| Ok::<_, E>(143.5))
    };
    assert_eq!(level(d(2025, 10, 28), &empty), Ok(143.5));
    assert_eq!(level(d(2025, 10, 29), &print), Ok(143.6));
    assert_eq!(
        level(d(2025, 12, 1), &empty),
        Err(E::MissingFixing(d(2025, 7, 1)))
    );
    let mid = QuarterlyCpiObservation::resolve(d(2025, 11, 15), 3, Linear).unwrap();
    let v = mid
        .level(&index, d(2025, 10, 29), &print, |m| {
            assert_eq!(m, d(2025, 10, 1));
            Ok::<_, E>(Dual::<1>::variable(145., 0))
        })
        .unwrap();
    near(v.val, 143.6 + (145. - 143.6) * 45. / 92., 3e-14);
    near(v.d[0], 45. / 92., 1e-16);
}
