mod common;
use common::d;
use ql_ad::Dual;
use ql_inflation::{
    CpiInterpolation::{Flat, Linear},
    DatedCpiError, DatedYoyError as Error, MonthlyCpiHistory, MonthlyCpiIndex, MonthlyYoyHistory,
    YoyHistory, YoyObservation,
};
use ql_time::Date;
fn near(a: f64, b: f64) {
    common::near(a, b, 2e-14);
}
fn yoy(m: Date) -> f64 {
    0.01 + 0.03 * f64::from(m - d(2023, 1, 1)) / 1096.
}

#[test]
fn unlagged_date_selects_which_ratio_to_interpolate() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let mut levels = vec![];
    for m in 1..=5 {
        levels.extend([
            (d(2023, m, 8), 100. + 2. * f64::from(m)),
            (d(2024, m, 6), 115. + 0.3 * f64::from(m)),
        ]);
    }
    let h = MonthlyCpiHistory::try_new(&idx, levels.clone()).unwrap();
    // Real UKRPI CPI::laggedYoYRate. Exactly the same lagged Feb/Mar prints;
    // only the availability of the *May* observation changes the convention.
    let obs = YoyObservation::resolve(d(2024, 5, 15), 3, Linear).unwrap();
    let price = |t, h| {
        obs.rate::<f64, Error>(t, YoyHistory::Ratio(h), |_| {
            panic!("only Feb/Mar historical prints needed")
        })
        .unwrap()
    };
    near(price(d(2024, 4, 15), &h), 0.10334519406339257);
    near(price(d(2024, 6, 15), &h), 0.10325953259532583);
    // No May print needed when its month is strictly before the boundary.
    levels.retain(|(date, _)| date.month() != 5);
    near(
        price(
            d(2024, 8, 15),
            &MonthlyCpiHistory::try_new(&idx, levels.clone()).unwrap(),
        ),
        0.10325953259532583,
    );
    let leap = YoyObservation::resolve(d(2024, 2, 29), 0, Linear).unwrap();
    near(
        leap.rate::<f64, Error>(d(2024, 6, 15), YoyHistory::Ratio(&h), |_| panic!())
            .unwrap(),
        0.09403585462831643,
    );
    levels.retain(|(date, _)| !(date.year() == 2023 && date.month() == 2));
    let missing = MonthlyCpiHistory::try_new(&idx, levels).unwrap();
    assert_eq!(
        obs.rate::<f64, Error>(d(2024, 6, 15), YoyHistory::Ratio(&missing), |_| panic!()),
        Err(Error::Cpi(DatedCpiError::MissingFixing(d(2023, 2, 1))))
    );
}

#[test]
fn publication_boundary_can_need_a_separate_cpi_endpoint_not_a_yoy_projection() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let as_of = d(2024, 6, 15);
    let obs = YoyObservation::resolve(d(2024, 5, 15), 0, Linear).unwrap();
    let h = MonthlyCpiHistory::try_new(
        &idx,
        vec![
            (d(2024, 5, 27), 116.5),
            (d(2024, 6, 5), 999.),
            (d(2023, 5, 1), 110.),
            (d(2023, 6, 1), 112.),
        ],
    )
    .unwrap();
    assert_eq!(
        obs.rate::<f64, Error>(as_of, YoyHistory::Ratio(&h), |_| panic!()),
        Err(Error::MissingCpiProjection(d(2024, 6, 1)))
    );
    let pv = obs
        .rate_with_cpi_forecast::<Dual<1>, Error>(
            as_of,
            YoyHistory::Ratio(&h),
            |_| panic!(),
            |month| {
                assert_eq!(month, d(2024, 6, 1));
                Ok(Dual::variable(
                    102. * 1.023_f64.powf(f64::from(month - d(2023, 1, 1)) / 365.),
                    0,
                ))
            },
        )
        .unwrap();
    near(pv.val, 0.005015505221046324);
    let w = 14. / 31.;
    near(pv.d[0], w / (110. + 2. * w));
}

#[test]
fn genuine_rates_obey_publication_history_negative_rates_and_exact_risk() {
    let idx = MonthlyCpiIndex::new("UK YY_RPI", 1).unwrap();
    let as_of = d(2024, 4, 15);
    let obs = YoyObservation::resolve(d(2024, 3, 15), 0, Linear).unwrap();
    let march = d(2024, 3, 1);
    let april = d(2024, 4, 1);
    let market = |known: bool| {
        let mut r = vec![(april, 8.5)];
        if known {
            r.push((march.add_days(26), -0.0008));
        }
        MonthlyYoyHistory::try_new(&idx, r).unwrap()
    };
    for (known, expected) in [(false, 0.022016423357664232), (true, 0.009714339533788556)] {
        let h = market(known);
        let q = obs
            .rate::<Dual<2>, Error>(as_of, YoyHistory::Quoted(&h), |m| {
                Ok(Dual::variable(yoy(m), usize::from(m == april)))
            })
            .unwrap();
        near(q.val, expected);
        near(q.d[0], if known { 0. } else { 17. / 31. });
        near(q.d[1], 14. / 31.);
    }
    let h = market(true);
    for convention in [Flat, Linear] {
        let o = YoyObservation::resolve(march, 0, convention).unwrap();
        assert_eq!(o.latest_month(), march);
        assert_eq!(
            o.rate::<f64, Error>(as_of, YoyHistory::Quoted(&h), |_| panic!())
                .unwrap(),
            -0.0008
        );
    }
    let old = YoyObservation::resolve(d(2024, 2, 20), 0, Flat).unwrap();
    assert_eq!(
        old.rate::<f64, Error>(as_of, YoyHistory::Quoted(&h), |_| panic!()),
        Err(Error::MissingFixing(d(2024, 2, 1)))
    );
    assert!(
        MonthlyYoyHistory::try_new(&idx, vec![(march, 0.), (march.add_days(10), 0.1)]).is_err()
    );
    assert!(MonthlyYoyHistory::try_new(&idx, vec![(march, -1.)]).is_err());
    let bad = YoyObservation::resolve(april, 0, Flat)
        .unwrap()
        .rate::<Dual<1>, Error>(as_of, YoyHistory::Quoted(&h), |_| {
            Ok(Dual {
                val: 0.02,
                d: [f64::NAN],
            })
        });
    assert_eq!(bad, Err(Error::InvalidRate));
}
#[test]
fn historical_level_interpolation_keeps_fractional_cpi_changes() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let h = MonthlyCpiHistory::try_new(
        &idx,
        vec![
            (d(2023, 10, 1), 100.),
            (d(2023, 11, 1), 100.),
            (d(2024, 10, 1), 100.),
            (d(2024, 11, 1), 100_f64.next_up()),
        ],
    )
    .unwrap();
    let obs = YoyObservation::resolve(d(2025, 1, 16), 3, Linear).unwrap();
    let v = obs
        .rate::<f64, Error>(d(2025, 5, 1), YoyHistory::Ratio(&h), |_| panic!())
        .unwrap();
    let change = (100_f64.next_up() - 100.) * 15. / 31. / 100.;
    near(v / change, 1.);
}

#[test]
fn printed_ratios_retain_the_representable_rate_above_minus_one() {
    let idx = MonthlyCpiIndex::us_cpi();
    let now = d(2025, 4, 1);
    let h = MonthlyCpiHistory::try_new(
        &idx,
        vec![
            (d(2023, 1, 1), 3.),
            (d(2023, 2, 1), 3.),
            (d(2024, 1, 1), 2e-16),
            (d(2024, 2, 1), 2e-16),
        ],
    )
    .unwrap();
    for style in [Flat, Linear] {
        let q = YoyObservation::resolve(d(2024, 1, 16), 0, style).unwrap();
        let r = q
            .rate(now, YoyHistory::Ratio(&h), |_| {
                Err::<f64, _>(Error::InvalidRate)
            })
            .unwrap();
        assert_eq!(r, (-1_f64).next_up());
    }
}

#[test]
fn interpolated_quoted_rates_can_have_offsetting_high_risks() {
    let idx = MonthlyCpiIndex::us_cpi();
    let h = MonthlyYoyHistory::empty(&idx);
    let obs = YoyObservation::resolve(d(2026, 4, 16), 3, Linear).unwrap();
    let q = obs
        .rate(d(2025, 1, 1), YoyHistory::Quoted(&h), |m| {
            Ok::<_, Error>(Dual {
                val: 0.03,
                d: [if m.month() == 1 { 1e308 } else { -1e308 }],
            })
        })
        .unwrap();
    assert_eq!(q.into_parts(), Dual::from_value(0.03).into_parts());
}
