use ql_ad::Dual2;
use ql_curves::{
    BmaIndex, FixingBasis, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex,
    RateIndexError as E, TodayFixing,
};
use ql_time::{
    BitsetCalendar as Cal, BusinessDayConvention as Bdc, Date, DayCounter as Dc, Period,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

#[test]
fn aonia_resets_on_rba_cash_market_days_including_local_sydney_holidays() {
    let aonia = RateIndex::aonia();
    let sydney = Cal::australia_settlement();
    for monday in [
        d(1999, 4, 26),
        d(2004, 4, 26),
        d(2025, 8, 4),
        d(2025, 10, 6),
        d(2026, 4, 27),
        d(2026, 8, 3),
        d(2026, 10, 5),
        d(2027, 4, 26),
    ] {
        assert!(!sydney.is_business_day(monday));
        let friday = aonia.resolve(monday.add_days(-3)).unwrap();
        assert_eq!(
            (friday.maturity_date, friday.publication_date),
            (monday, monday)
        );
        assert_eq!(friday.year_fraction, 3. / 365.);
        let fix = aonia.resolve(monday).unwrap();
        assert_eq!(fix.value_date, monday);
        assert_eq!(fix.maturity_date, monday.add_days(1));
        assert_eq!(fix.publication_date, fix.maturity_date);
        assert_eq!(fix.year_fraction, 1. / 365.);
    }
    for day in [
        d(2007, 9, 7),
        d(2010, 4, 26),
        d(2011, 4, 26),
        d(2022, 9, 22),
    ] {
        assert!(matches!(aonia.resolve(day),Err(E::InvalidFixingDate(x)) if x == day));
    }
}

#[test]
fn cpp_quantlib_global_overnight_rfr_catalog() {
    let curve_2024 = FlatForwardCurve::new(d(2024, 1, 2), 0.041);

    for (idx, fix, mat, pub_day, yf, want) in [
        // AONIA across Australia Day on Friday 2024-01-26
        (
            RateIndex::aonia(),
            d(2024, 1, 25),
            d(2024, 1, 29),
            d(2024, 1, 29),
            4.0 / 365.0,
            0.04100921233860383,
        ),
        // CORRA across Canada Day Monday 2024-07-01
        (
            RateIndex::corra(),
            d(2024, 6, 28),
            d(2024, 7, 2),
            d(2024, 7, 2),
            4.0 / 365.0,
            0.04100921233860383,
        ),
        // KOFR across leap day 2024-02-29
        (
            RateIndex::kofr(),
            d(2024, 2, 28),
            d(2024, 2, 29),
            d(2024, 2, 29),
            1.0 / 365.0,
            0.04100230282597095,
        ),
        // SWESTR across Sweden National Day Thursday 2024-06-06
        (
            RateIndex::swestr(),
            d(2024, 6, 5),
            d(2024, 6, 7),
            d(2024, 6, 7),
            2.0 / 360.0,
            0.04044289889522101,
        ),
        // DESTR across Denmark Constitution Day Wednesday 2024-06-05
        (
            RateIndex::destr(),
            d(2024, 6, 4),
            d(2024, 6, 6),
            d(2024, 6, 6),
            2.0 / 360.0,
            0.04044289889526098,
        ),
        // EONIA across Good Friday + Easter Monday (same-day publication)
        (
            RateIndex::eonia(),
            d(2024, 3, 28),
            d(2024, 4, 2),
            d(2024, 3, 28),
            5.0 / 360.0,
            0.0404497142674316,
        ),
    ] {
        assert!(idx.is_overnight());
        let obs = idx.resolve(fix).unwrap();
        assert_eq!(
            (
                obs.fixing_date,
                obs.value_date,
                obs.maturity_date,
                obs.publication_date
            ),
            (fix, fix, mat, pub_day),
            "date mismatch for {}",
            idx.name()
        );
        assert!((obs.year_fraction - yf).abs() < 1e-15);
        let rate = idx
            .forecast_fixing(fix, &curve_2024, &Dc::Act365Fixed)
            .unwrap();
        assert!(
            (rate - want).abs() < 1e-13,
            "{}: got {rate}, want {want}",
            idx.name()
        );
    }

    // SORA across Good Friday 2024-03-29 (Singapore holiday)
    let sora = RateIndex::sora();
    assert_eq!(
        sora.resolve(d(2024, 3, 29)),
        Err(E::InvalidFixingDate(d(2024, 3, 29)))
    );
    let sora_obs = sora.resolve(d(2024, 3, 28)).unwrap();
    assert_eq!(
        (
            sora_obs.value_date,
            sora_obs.maturity_date,
            sora_obs.publication_date
        ),
        (d(2024, 3, 28), d(2024, 4, 1), d(2024, 4, 1))
    );
    assert!((sora_obs.year_fraction - 4.0 / 365.0).abs() < 1e-15);

    // BRL CDI: exponential annual compounding on Business/252 matching QuantLib::Cdi::forecastFixing
    let cdi = RateIndex::cdi();
    let br_dc = Dc::Business252(Arc::new(Cal::brazil_settlement()));
    let br_curve = FlatForwardCurve::with_day_counter(d(2024, 7, 1), 0.05, br_dc.clone());
    let cdi_obs = cdi.resolve(d(2024, 8, 2)).unwrap();
    assert_eq!(
        (
            cdi_obs.value_date,
            cdi_obs.maturity_date,
            cdi_obs.publication_date
        ),
        (d(2024, 8, 2), d(2024, 8, 5), d(2024, 8, 5))
    );
    assert!((cdi_obs.year_fraction - 1.0 / 252.0).abs() < 1e-16);
    let cdi_rate = cdi
        .forecast_fixing(d(2024, 8, 2), &br_curve, &br_dc)
        .unwrap();
    assert!((cdi_rate - 0.05127109637595928).abs() < 1e-13);
    // Tiradentes / Independence / Carnival holiday rejection on Brazilian settlement calendar
    assert!(cdi.resolve(d(2024, 2, 12)).is_err()); // Carnival Monday
}

#[test]
fn cpp_quantlib_global_ibor_and_libor_catalog() {
    let curve = FlatForwardCurve::new(d(2024, 1, 2), 0.041);

    for (idx, fix, val, mat, yf, want) in [
        // BBSW: HalfMonthModifiedFollowing (15th rolls backward if 15th/next crosses half-month; EOM preserved)
        (
            RateIndex::bbsw(Period::Months(1)).unwrap(),
            d(2024, 3, 15),
            d(2024, 3, 15),
            d(2024, 4, 15),
            31.0 / 365.0,
            0.04107146786236012,
        ),
        (
            RateIndex::bbsw(Period::Months(3)).unwrap(),
            d(2024, 2, 29),
            d(2024, 2, 29),
            d(2024, 5, 31),
            92.0 / 365.0,
            0.04121258372124537,
        ),
        // CAD LIBOR: T+0 London fixing, joint London+Canada EOM roll (2024-09-30 is Truth & Reconciliation Day in Canada!)
        (
            RateIndex::cad_libor(Period::Months(3)).unwrap(),
            d(2024, 6, 28),
            d(2024, 6, 28),
            d(2024, 9, 27),
            91.0 / 365.0,
            0.0412102651420392,
        ),
        // CDOR: T+0 Canada, no EOM (Feb 29 -> May 29, unlike BBSW/CAD-LIBOR!)
        (
            RateIndex::cdor(Period::Months(3)).unwrap(),
            d(2024, 2, 29),
            d(2024, 2, 29),
            d(2024, 5, 29),
            90.0 / 365.0,
            0.04120794673660184,
        ),
        // SHIBOR O/N (T+0) and 3M (T+1) across May 1-5 Labour Day Golden Week
        (
            RateIndex::shibor(Period::Days(1)).unwrap(),
            d(2024, 4, 30),
            d(2024, 4, 30),
            d(2024, 5, 6),
            6.0 / 360.0,
            0.04045198639842429,
        ),
        (
            RateIndex::shibor(Period::Months(3)).unwrap(),
            d(2024, 4, 30),
            d(2024, 5, 6),
            d(2024, 8, 6),
            92.0 / 360.0,
            0.04064802777985932,
        ),
        // TIBOR: T+2 Japan, no EOM
        (
            RateIndex::tibor(Period::Months(3)).unwrap(),
            d(2024, 4, 30),
            d(2024, 5, 2),
            d(2024, 8, 2),
            92.0 / 365.0,
            0.04121258372124625,
        ),
        // THBFIX & BIBOR
        (
            RateIndex::thbfix(Period::Months(3)).unwrap(),
            d(2024, 2, 27),
            d(2024, 2, 29),
            d(2024, 5, 31),
            92.0 / 365.0,
            0.04121258372124537,
        ),
        (
            RateIndex::bibor(Period::Weeks(1)).unwrap(),
            d(2024, 4, 9),
            d(2024, 4, 11),
            d(2024, 4, 18),
            7.0 / 365.0,
            0.04101612340375347,
        ),
        (
            RateIndex::bibor(Period::Months(3)).unwrap(),
            d(2024, 2, 27),
            d(2024, 2, 29),
            d(2024, 5, 31),
            92.0 / 365.0,
            0.04121258372124537,
        ),
        // WIBOR, PRIBOR, ROBOR (across May 1 + Orthodox Easter!), NIBOR (across May 17 Constitution Day)
        (
            RateIndex::wibor(Period::Months(3)).unwrap(),
            d(2024, 4, 29),
            d(2024, 5, 2),
            d(2024, 8, 2),
            92.0 / 365.0,
            0.04121258372124625,
        ),
        (
            RateIndex::pribor(Period::Months(3)).unwrap(),
            d(2024, 4, 29),
            d(2024, 5, 2),
            d(2024, 8, 2),
            92.0 / 360.0,
            0.04064802777985932,
        ),
        (
            RateIndex::robor(Period::Months(3)).unwrap(),
            d(2024, 4, 30),
            d(2024, 5, 7),
            d(2024, 8, 7),
            92.0 / 360.0,
            0.04064802777986019,
        ),
        (
            RateIndex::nibor(Period::Months(3)).unwrap(),
            d(2024, 5, 14),
            d(2024, 5, 16),
            d(2024, 8, 16),
            92.0 / 360.0,
            0.04064802777986019,
        ),
        // GBP, CHF (across Aug 1 Swiss National Day), JPY LIBOR
        (
            RateIndex::gbp_libor(Period::Months(3)).unwrap(),
            d(2024, 2, 29),
            d(2024, 2, 29),
            d(2024, 5, 31),
            92.0 / 365.0,
            0.04121258372124537,
        ),
        (
            RateIndex::chf_libor(Period::Months(3)).unwrap(),
            d(2024, 7, 30),
            d(2024, 8, 2),
            d(2024, 11, 4),
            94.0 / 360.0,
            0.04065260192978198,
        ),
        (
            RateIndex::jpy_libor(Period::Months(3)).unwrap(),
            d(2024, 4, 30),
            d(2024, 5, 2),
            d(2024, 8, 2),
            92.0 / 360.0,
            0.04064802777985932,
        ),
    ] {
        let obs = idx.resolve(fix).unwrap();
        assert_eq!(
            (obs.fixing_date, obs.value_date, obs.maturity_date),
            (fix, val, mat),
            "date mismatch for {}",
            idx.name()
        );
        assert!((obs.year_fraction - yf).abs() < 1e-15);
        let rate = idx.forecast_fixing(fix, &curve, &Dc::Act365Fixed).unwrap();
        assert!(
            (rate - want).abs() < 1e-13,
            "{}: got {rate}, want {want}",
            idx.name()
        );
    }

    // BBSW HalfMonthModifiedFollowing check: May 15 -> Jun 15 (Saturday) rolls backward to
    // Friday Jun 14 because Following (Mon Jun 17) crosses day 15.
    let bbsw_1m = RateIndex::bbsw(Period::Months(1)).unwrap();
    assert_eq!(
        bbsw_1m.business_day_convention(),
        Bdc::HalfMonthModifiedFollowing
    );
    let obs_half = bbsw_1m.resolve(d(2024, 5, 15)).unwrap();
    assert_eq!(obs_half.maturity_date, d(2024, 6, 14));

    // SHIBOR designated working Sunday (2024-04-28 is open on China interbank calendar!)
    let shibor_3m = RateIndex::shibor(Period::Months(3)).unwrap();
    assert!(d(2024, 4, 28).is_weekend());
    assert!(shibor_3m.is_valid_fixing_date(d(2024, 4, 28)));
    assert_eq!(
        shibor_3m.value_date(d(2024, 4, 28)).unwrap(),
        d(2024, 4, 29)
    );

    // Regional Asian & European IBORs: HIBOR, SIBOR, KLIBOR, BUBOR, CIBOR, STIBOR
    let hibor = RateIndex::hibor(Period::Months(3)).unwrap();
    let h_obs = hibor.resolve(d(2024, 6, 28)).unwrap();
    assert_eq!(
        (h_obs.value_date, h_obs.maturity_date),
        (d(2024, 6, 28), d(2024, 9, 30))
    );
    assert!(hibor.resolve(d(2024, 7, 1)).is_err()); // HKSAR Establishment Day

    let sibor = RateIndex::sibor(Period::Months(3)).unwrap();
    let s_obs = sibor.resolve(d(2024, 8, 7)).unwrap(); // Aug 9 National Day skipped in T+2
    assert_eq!(
        (s_obs.value_date, s_obs.maturity_date),
        (d(2024, 8, 12), d(2024, 11, 12))
    );

    let klibor = RateIndex::klibor(Period::Months(3)).unwrap();
    let k_obs = klibor.resolve(d(2024, 8, 30)).unwrap();
    assert_eq!(
        (k_obs.value_date, k_obs.maturity_date),
        (d(2024, 8, 30), d(2024, 11, 29))
    );
    assert!(klibor.resolve(d(2024, 9, 16)).is_err()); // Malaysia Day

    let bubor = RateIndex::bubor(Period::Months(3)).unwrap();
    // The MNB VIBER calendar closes both the August 19 bridge day and August 20.
    let b_obs = bubor.resolve(d(2024, 8, 16)).unwrap();
    assert_eq!(
        (b_obs.value_date, b_obs.maturity_date),
        (d(2024, 8, 22), d(2024, 11, 22))
    );

    let cibor = RateIndex::cibor(Period::Months(3)).unwrap();
    let c_obs = cibor.resolve(d(2024, 6, 3)).unwrap(); // Jun 5 Constitution Day skipped in T+2
    assert_eq!(
        (c_obs.value_date, c_obs.maturity_date),
        (d(2024, 6, 6), d(2024, 9, 6))
    );

    let stibor = RateIndex::stibor(Period::Months(3)).unwrap();
    let st_obs = stibor.resolve(d(2024, 6, 4)).unwrap(); // Jun 6 National Day skipped in T+2
    assert_eq!(
        (st_obs.value_date, st_obs.maturity_date),
        (d(2024, 6, 7), d(2024, 9, 9))
    );

    // Overnight variants on domestic IBORs that publish O/N fixings
    for on in [
        RateIndex::wibor(Period::Days(1)).unwrap(),
        RateIndex::pribor(Period::Days(1)).unwrap(),
        RateIndex::robor(Period::Days(1)).unwrap(),
        RateIndex::bubor(Period::Days(1)).unwrap(),
        RateIndex::stibor(Period::Days(1)).unwrap(),
        RateIndex::hibor(Period::Days(1)).unwrap(),
        RateIndex::klibor(Period::Days(1)).unwrap(),
    ] {
        assert!(on.is_overnight());
        assert_eq!(on.fixing_days(), 0);
    }

    // Checked rejections of invalid tenors
    for bad in [
        RateIndex::bbsw(Period::Days(1)),
        RateIndex::bibor(Period::Days(1)),
        RateIndex::gbp_libor(Period::Days(1)),
        RateIndex::chf_libor(Period::Days(1)),
        RateIndex::jpy_libor(Period::Days(1)),
        RateIndex::cad_libor(Period::Days(1)),
        RateIndex::tibor(Period::Months(0)),
        RateIndex::cibor(Period::Months(-3)),
        RateIndex::nibor(Period::Days(1)),
    ] {
        assert_eq!(bad, Err(E::InvalidConvention));
    }
}

#[test]
fn bma_sifma_weekly_wednesday_reset_and_cpp_parity() {
    let bma = BmaIndex::new();
    assert_eq!(bma.name(), "BMA");
    assert_eq!(BmaIndex::sifma().name(), "SIFMA");
    assert_eq!(RateIndex::bma(), bma.clone().into_rate_index());
    assert_eq!(
        RateIndex::bma().with_financial_center(&Cal::target()),
        Err(E::InvalidConvention)
    );

    // Ordinary Wednesday fixing: Wed 2024-07-03 -> value Fri 2024-07-05 (skipping Jul 4) -> mat Thu 2024-07-11
    assert!(bma.is_valid_fixing_date(d(2024, 7, 3)));
    assert!(!bma.is_valid_fixing_date(d(2024, 7, 2))); // Tuesday
    assert!(!bma.is_valid_fixing_date(d(2024, 7, 5))); // Friday when Wednesday was open

    // Holiday Wednesday (Juneteenth 2024-06-19): Wednesday is invalid, Thursday 2024-06-20 IS valid!
    assert!(!bma.is_valid_fixing_date(d(2024, 6, 19)));
    assert!(bma.is_valid_fixing_date(d(2024, 6, 20)));
    assert!(!bma.is_valid_fixing_date(d(2024, 6, 21)));

    // Back-to-back holiday Wednesdays: Christmas Wed 2024-12-25 -> New Year's Wed 2025-01-01
    assert!(!bma.is_valid_fixing_date(d(2024, 12, 25)));
    assert!(bma.is_valid_fixing_date(d(2024, 12, 26)));

    let curve = FlatForwardCurve::new(d(2024, 1, 2), 0.041);
    for (fix, val, mat, yf, want) in [
        (
            d(2024, 7, 3),
            d(2024, 7, 5),
            d(2024, 7, 11),
            6.0 / 366.0,
            0.04112618617173131,
        ),
        (
            d(2024, 6, 20),
            d(2024, 6, 21),
            d(2024, 6, 27),
            6.0 / 366.0,
            0.04112618617173131,
        ),
        (
            d(2024, 12, 26),
            d(2024, 12, 27),
            d(2025, 1, 2),
            5.0 / 366.0 + 1.0 / 365.0,
            0.04110741566228298,
        ),
    ] {
        let obs = bma.resolve(fix).unwrap();
        assert_eq!(
            (obs.fixing_date, obs.value_date, obs.maturity_date),
            (fix, val, mat)
        );
        assert!((obs.year_fraction - yf).abs() < 1e-15);
        let rate = bma.forecast_fixing(fix, &curve, &Dc::Act365Fixed).unwrap();
        assert!((rate - want).abs() < 1e-13, "got {rate}, want {want}");
    }

    // Fixing schedule matches QuantLib::BMAIndex::fixingSchedule
    let sched = bma.fixing_schedule(d(2024, 6, 18), d(2024, 7, 5)).unwrap();
    assert_eq!(
        sched.dates(),
        &[
            d(2024, 6, 12),
            d(2024, 6, 20),
            d(2024, 6, 26),
            d(2024, 7, 3),
            d(2024, 7, 10),
        ]
    );
    for &fix in sched.dates() {
        assert!(bma.is_valid_fixing_date(fix));
    }
    assert!(bma.fixing_schedule(d(2024, 7, 5), d(2024, 6, 18)).is_err());

    // Historical fixing & Dual2 forecast through Deref<Target = RateIndex>
    let hist = IndexFixings::try_new(&bma, vec![(d(2024, 6, 20), 0.0325)]).unwrap();
    assert!(IndexFixings::try_new(&bma, vec![(d(2024, 6, 19), 0.0325)]).is_err());
    let ad_curve = FlatForwardCurve::new(d(2024, 1, 2), Dual2::<1>::variable(0.041, 0));
    let known = bma
        .fixing(
            d(2024, 6, 20),
            d(2024, 6, 25),
            FixingPolicy {
                basis: FixingBasis::FixingDate,
                today: TodayFixing::UseIfKnown,
            },
            &hist,
            &ad_curve,
            &Dc::Act365Fixed,
        )
        .unwrap();
    assert_eq!((known.val, known.d1[0], known.d2[0][0]), (0.0325, 0.0, 0.0));

    let proj = bma
        .forecast_fixing(d(2024, 7, 3), &ad_curve, &Dc::Act365Fixed)
        .unwrap();
    let dt_curve = 6.0_f64 / 365.0;
    let yf_bma = 6.0_f64 / 366.0;
    let exact_d1 = dt_curve * (0.041 * dt_curve).exp() / yf_bma;
    let exact_d2 = dt_curve * dt_curve * (0.041 * dt_curve).exp() / yf_bma;
    assert!((proj.d1[0] - exact_d1).abs() < 1e-14);
    assert!((proj.d2[0][0] - exact_d2).abs() < 1e-14);

    let h = 1e-4;
    let f_plus = bma
        .forecast_fixing(
            d(2024, 7, 3),
            &FlatForwardCurve::new(d(2024, 1, 2), 0.041 + h),
            &Dc::Act365Fixed,
        )
        .unwrap();
    let f_minus = bma
        .forecast_fixing(
            d(2024, 7, 3),
            &FlatForwardCurve::new(d(2024, 1, 2), 0.041 - h),
            &Dc::Act365Fixed,
        )
        .unwrap();
    assert!((proj.d1[0] - (f_plus - f_minus) / (2.0 * h)).abs() < 1e-9);
    assert!((proj.d2[0][0] - (f_plus - 2.0 * proj.val + f_minus) / (h * h)).abs() < 1e-6);
}
