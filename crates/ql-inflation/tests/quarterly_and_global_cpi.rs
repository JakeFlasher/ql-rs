use ql_ad::Dual;
use ql_inflation::{
    CpiInterpolation::{Flat, Linear},
    DatedCpiError, MonthlyCpiIndex, QuarterlyCpiHistory, QuarterlyCpiIndex,
    QuarterlyCpiObservation, cpi_quarter_offset, cpi_quarter_period, cpi_quarter_start,
};
use ql_time::Date;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol={tol})");
}

#[test]
fn global_monthly_cpi_presets_match_quantlib_region_names_and_lags() {
    let cases = [
        (MonthlyCpiIndex::uk_rpi(), "UK RPI", 1),
        (MonthlyCpiIndex::uk_hicp(), "UK HICP", 1),
        (MonthlyCpiIndex::eu_hicp(), "EU HICP", 1),
        (MonthlyCpiIndex::eu_hicpxt(), "EU HICPXT", 1),
        (MonthlyCpiIndex::fr_hicp(), "France HICP", 1),
        (MonthlyCpiIndex::us_cpi(), "USA CPI", 1),
        (MonthlyCpiIndex::za_cpi(), "South Africa CPI", 1),
    ];
    for (idx, expected_name, expected_lag) in cases {
        assert_eq!(idx.name(), expected_name);
        assert_eq!(idx.availability_lag_months(), expected_lag);
        assert_eq!(
            idx.availability_month(d(2024, 5, 18)).unwrap(),
            d(2024, 4, 1)
        );
    }
}

#[test]
fn quarterly_au_cpi_matches_quantlib_publication_period_and_linear_interpolation() {
    let au = QuarterlyCpiIndex::au_cpi();
    assert_eq!(au.name(), "Australia CPI");
    assert_eq!(au.availability_lag_months(), 2);

    // QuantLib test-suite/inflation.cpp:311-319: fixing at 2007-12-15 attributes to 2007-10-01.
    let h_2007 = QuarterlyCpiHistory::try_new(&au, vec![(d(2007, 12, 15), 100.0)]).unwrap();
    assert_eq!(h_2007.last_fixing_date(), Some(d(2007, 10, 1)));
    assert_eq!(
        QuarterlyCpiHistory::try_new(&au, vec![(d(2007, 10, 2), 100.0), (d(2007, 12, 31), 101.0)]),
        Err(DatedCpiError::DuplicateMonth(d(2007, 10, 1)))
    );

    // Check quarter period boundaries in leap and non-leap years.
    assert_eq!(
        cpi_quarter_period(d(2024, 2, 19)).unwrap(),
        (d(2024, 1, 1), d(2024, 3, 31))
    );
    assert_eq!(
        cpi_quarter_period(d(2023, 2, 19)).unwrap(),
        (d(2023, 1, 1), d(2023, 3, 31))
    );
    assert_eq!(cpi_quarter_start(d(2024, 8, 22)).unwrap(), d(2024, 7, 1));
    assert_eq!(
        cpi_quarter_offset(d(2024, 8, 22), -3).unwrap(),
        d(2023, 10, 1)
    );

    // Availability lag = 2 months: on 2024-05-15, lagged date is 2024-03-01 -> Q1 (2024-01-01).
    let as_of = d(2024, 5, 15);
    assert_eq!(au.availability_quarter(as_of).unwrap(), d(2024, 1, 1));

    // Missing mandatory historical quarter (< 2024-01-01) is rejected;
    // unprinted boundary quarter (2024-01-01) falls back to forecast;
    // prematurely stored future quarter (2024-04-01) is ignored in favor of forecast.
    let history = QuarterlyCpiHistory::try_new(
        &au,
        vec![
            (d(2023, 11, 10), 135.2), // Q4 2023
            (d(2024, 4, 20), 999.0),  // Q2 2024 (future wrt 2024-05-15!)
        ],
    )
    .unwrap();
    assert_eq!(
        au.historical_level(d(2023, 8, 1), as_of, &history),
        Err(DatedCpiError::MissingFixing(d(2023, 7, 1)))
    );
    assert_eq!(
        au.historical_level(d(2023, 12, 31), as_of, &history)
            .unwrap(),
        Some(135.2)
    );
    assert_eq!(
        au.historical_level(d(2024, 2, 14), as_of, &history)
            .unwrap(),
        None
    );
    assert_eq!(
        au.historical_level(d(2024, 4, 1), as_of, &history).unwrap(),
        None
    );

    // Linear quarterly observation on 2024-02-15 (leap Q1: 91 days from Jan 1..Mar 31, elapsed = 45 days)
    // with 3-month lag -> first quarter = Q4 2023 (2023-10-01, known = 135.2),
    // second quarter = Q1 2024 (2024-01-01, projected via Dual).
    let obs_lin = QuarterlyCpiObservation::resolve(d(2024, 2, 15), 3, Linear).unwrap();
    assert_eq!(obs_lin.first_quarter(), d(2023, 10, 1));
    assert_eq!(obs_lin.second_quarter(), Some((d(2024, 1, 1), 45.0 / 91.0)));

    let q1_proj = 136.8;
    let val = obs_lin
        .level(&au, as_of, &history, |q| {
            assert_eq!(q, d(2024, 1, 1));
            Ok::<_, DatedCpiError>(Dual::<1>::variable(q1_proj, 0))
        })
        .unwrap();
    near(val.val, 135.2 + (136.8 - 135.2) * (45.0 / 91.0), 1e-14);
    near(val.d[0], 45.0 / 91.0, 1e-15);

    // Exact quarter-start contract date (2024-01-01) under Linear does NOT request Q1 2024 forecast!
    for style in [Flat, Linear] {
        let obs_start = QuarterlyCpiObservation::resolve(d(2024, 1, 1), 3, style).unwrap();
        assert_eq!(obs_start.second_quarter(), None);
        assert_eq!(obs_start.latest_quarter(), d(2023, 10, 1));
        let exact = obs_start
            .level(
                &au,
                as_of,
                &history,
                |_| -> Result<Dual<1>, DatedCpiError> {
                    panic!("quarter-start must not query adjacent quarter forecast")
                },
            )
            .unwrap();
        assert_eq!(exact.val, 135.2);
        assert_eq!(exact.d, [0.0]);
    }
}
