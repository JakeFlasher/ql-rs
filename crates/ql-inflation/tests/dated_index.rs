mod common;
use common::{d, near};
use ql_ad::Dual;
use ql_inflation::{
    CpiInterpolation::{Flat, Linear},
    CpiObservation, DatedCpiError as E, MonthlyCpiHistory as History, MonthlyCpiIndex as Index,
    cpi_month_offset,
};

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
