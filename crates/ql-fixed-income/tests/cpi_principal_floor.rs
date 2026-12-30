use ql_ad::Dual;
use ql_curves::FlatForwardCurve;
use ql_fixed_income::{
    CpiBondDates, CpiBondPrincipal, CpiFloorLaw, CpiPrincipalFloorError as E, DatedCpiBond,
    DatedCpiBondTerms,
};
use ql_inflation::{CpiInterpolation, MonthlyCpiHistory, MonthlyCpiIndex};
use ql_instruments::FixedBondPayments;
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, Unadjusted},
    Date, DateGenerationRule, DayCounter as Dc, Period, ScheduleBuilder,
};
use ql_vol::OptionletModel;
use std::sync::Arc;
fn d(m: u8, n: u8) -> Date {
    Date::from_ymd(2025, m, n).unwrap()
}
fn near(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x} vs {y}");
}
fn bond(redemption_per_100: f64, principal: CpiBondPrincipal) -> DatedCpiBond {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let issue = Date::from_ymd(2024, 5, 31).unwrap();
    let schedule = ScheduleBuilder::new(issue, d(5, 31), Period::Months(6), cal.clone())
        .rule(DateGenerationRule::Backward)
        .convention(Unadjusted)
        .termination_convention(Unadjusted)
        .try_build()
        .unwrap();
    DatedCpiBond::from_schedule(
        &schedule,
        Period::Months(6),
        FixedBondPayments {
            calendar: &cal,
            convention: Following,
            payment_lag_days: 0,
            ex_coupon_days: Some((&cal, 7)),
            redemption_per_100,
        },
        DatedCpiBondTerms {
            index: MonthlyCpiIndex::us_cpi(),
            issue_date: issue,
            face: 1e6,
            base_cpi: 100.,
            real_coupon_rate: 0.025,
            accrual_clock: Dc::Act365Fixed,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            principal,
        },
    )
    .unwrap()
}
#[test]
fn partial_linear_ratio_prices_and_risk_match_independent_gaussian_path_integrals() {
    let now = d(4, 8);
    let settle = d(4, 14);
    let dates = CpiBondDates {
        book: d(4, 9),
        settlement: settle,
        include_book_date_cash: false,
    };
    let idx = MonthlyCpiIndex::us_cpi();
    let h = MonthlyCpiHistory::try_new(&idx, vec![(d(2, 27), 124.)]).unwrap();
    type J = Dual<3>;
    let m = J::variable(0.98, 0);
    let disc = FlatForwardCurve::new(now, J::variable(0.037, 2));
    let b = bond(100., CpiBondPrincipal::Full);
    for (model, vol, expected, greeks) in [
        (
            OptionletModel::Normal,
            0.09,
            40656.1736650247,
            [-532506.74685, 380734.36337, -5533.75697],
        ),
        (
            OptionletModel::ShiftedLognormal {
                shift: J::from_value(0.05),
            },
            0.12,
            53726.0545446724,
            [-495468.08332, 395393.91982, -7312.71298],
        ),
    ] {
        let out = b
            .principal_floor(now, &h, &disc, &Dc::Act360, dates, |e| {
                assert_eq!(e.first, (d(3, 1), 1.));
                assert_eq!(e.second, None);
                assert_eq!(e.payment_date, d(6, 2));
                near(e.known_ratio_part, 0.04, 1e-15);
                near(e.remaining_weight, 30. / 31., 1e-15);
                near(e.strike, 0.992, 1e-14);
                Ok(CpiFloorLaw {
                    model,
                    mean_ratio: m,
                    total_std_dev: J::variable(vol, 1),
                })
            })
            .unwrap();
        near(out.settlement_value.val, expected, 1e-6);
        for (a, b) in out.settlement_value.d.into_iter().zip(greeks) {
            near(a, b, 0.001);
        }
        let q = out.nominal_quote.unwrap();
        assert_eq!(q.accrued_per_100.val, 0.);
        assert_eq!(q.clean_per_100.into_parts(), q.dirty_per_100.into_parts());
        assert!(out.book_npv.val < out.settlement_value.val);
    }
    // Par means original face even if the full indexed redemption is 110 per 100.
    let nonpar = bond(110., CpiBondPrincipal::Full)
        .principal_floor(
            now,
            &h,
            &FlatForwardCurve::new(now, 0.037),
            &Dc::Act360,
            dates,
            |_| {
                Ok(CpiFloorLaw {
                    mean_ratio: 0.98,
                    total_std_dev: 0.09,
                    model: OptionletModel::Normal,
                })
            },
        )
        .unwrap();
    near(nonpar.settlement_value, 9391.857322802098, 1e-6);
}
#[test]
fn all_known_growth_deficit_has_no_volatility_or_accrued_and_attaches_to_principal() {
    let b = bond(100., CpiBondPrincipal::Full);
    let idx = MonthlyCpiIndex::us_cpi();
    let now = d(5, 30);
    let pay = d(6, 2);
    let disc = FlatForwardCurve::new(now, 0.);
    let no_model = |_| -> Result<CpiFloorLaw<f64>, E> { panic!("no stochastic CPI is needed") };
    let dates = CpiBondDates {
        book: now,
        settlement: now,
        include_book_date_cash: false,
    };
    for (x, v) in [(80., 200000.), (100., 0.), (102., 0.)] {
        let h = MonthlyCpiHistory::try_new(&idx, vec![(d(2, 3), x), (d(3, 15), x)]).unwrap();
        let floor = b
            .principal_floor(now, &h, &disc, &Dc::Act365Fixed, dates, no_model)
            .unwrap();
        near(floor.settlement_value, v, 1e-8); // final coupon is already detached; principal is not
        let same = b
            .principal_floor(
                now,
                &h,
                &disc,
                &Dc::Act365Fixed,
                CpiBondDates {
                    book: pay,
                    settlement: pay,
                    include_book_date_cash: true,
                },
                no_model,
            )
            .unwrap();
        near(same.book_npv, v, 1e-8);
        assert_eq!(same.nominal_quote, None);
        assert_eq!(same.settlement_value, 0.);
    }
    let empty = MonthlyCpiHistory::empty(&idx);
    let expired = b
        .principal_floor(
            now,
            &empty,
            &disc,
            &Dc::Act365Fixed,
            CpiBondDates {
                book: pay,
                settlement: pay,
                include_book_date_cash: false,
            },
            no_model,
        )
        .unwrap();
    assert_eq!(expired.book_npv, 0.);
    assert_eq!(expired.nominal_quote, None);
    assert!(matches!(
        b.principal_floor(now, &empty, &disc, &Dc::Act365Fixed, dates, no_model),
        Err(E::Cpi(_))
    ));
    assert!(matches!(
        bond(100., CpiBondPrincipal::GrowthOnly).principal_floor(
            now,
            &empty,
            &disc,
            &Dc::Act365Fixed,
            dates,
            no_model
        ),
        Err(E::GrowthOnly)
    ));
}
#[test]
fn two_unknown_months_require_a_basket_law_not_two_marginals_or_a_clipped_mean() {
    let b = bond(100., CpiBondPrincipal::Full);
    let idx = MonthlyCpiIndex::us_cpi();
    let now = d(2, 3);
    // Both stored target months are unavailable under this as-of policy.
    let h = MonthlyCpiHistory::try_new(&idx, vec![(d(2, 3), 999.), (d(3, 3), 999.)]).unwrap();
    let dates = CpiBondDates {
        book: now,
        settlement: now,
        include_book_date_cash: false,
    };
    let yc = FlatForwardCurve::new(now, 0.);
    let premium = |vol| {
        b.principal_floor(now, &h, &yc, &Dc::Act365Fixed, dates, |e| {
            assert_eq!(e.first.0, d(2, 1));
            near(e.first.1, 1. / 31., 1e-15);
            assert_eq!(e.second, Some((d(3, 1), 30. / 31.)));
            assert_eq!(e.known_ratio_part, 0.);
            assert_eq!(e.strike, 1.);
            Ok(CpiFloorLaw {
                model: OptionletModel::Normal,
                mean_ratio: 1.,
                total_std_dev: vol,
            })
        })
        .unwrap()
        .book_npv
    };
    assert_eq!(premium(0.), 0.);
    near(
        premium(0.08),
        1e6 * 0.08 / std::f64::consts::TAU.sqrt(),
        1e-8,
    );
    // Nonzero right derivative with respect to volatility at zero primal: do not skip discounting.
    let dr = FlatForwardCurve::new(now, Dual::<1>::from_value(0.037));
    let kink = b
        .principal_floor(now, &h, &dr, &Dc::Act365Fixed, dates, |_| {
            Ok(CpiFloorLaw {
                model: OptionletModel::Normal,
                mean_ratio: Dual::from_value(1.),
                total_std_dev: Dual::variable(0., 0),
            })
        })
        .unwrap()
        .book_npv;
    assert_eq!(kink.val, 0.);
    near(
        kink.d[0],
        1e6 / std::f64::consts::TAU.sqrt() * (-0.037 * f64::from(d(6, 2) - now) / 365.).exp(),
        1e-7,
    );
    assert!(matches!(
        b.principal_floor(now, &h, &yc, &Dc::Act365Fixed, dates, |_| Err(
            E::MissingLaw
        )),
        Err(E::MissingLaw)
    ));
    assert!(
        b.principal_floor(now, &h, &yc, &Dc::Act365Fixed, dates, |_| Ok(CpiFloorLaw {
            model: OptionletModel::Normal,
            mean_ratio: 1.,
            total_std_dev: -0.1
        }))
        .is_err()
    );
    // A sufficiently large known component alone ensures no floor for positive remaining CPI.
    let h = MonthlyCpiHistory::try_new(&idx, vec![(d(2, 2), 3200.)]).unwrap();
    let now = d(4, 2);
    let zero = b
        .principal_floor(
            now,
            &h,
            &yc,
            &Dc::Act365Fixed,
            CpiBondDates {
                book: now,
                settlement: now,
                include_book_date_cash: false,
            },
            |_| panic!("floor eliminated by known print"),
        )
        .unwrap();
    assert_eq!(zero.book_npv, 0.);
}

#[test]
fn terminal_floor_offsets_growth_only_redemption_through_partial_and_known_months() {
    let full = bond(100., CpiBondPrincipal::Full);
    let growth = bond(100., CpiBondPrincipal::GrowthOnly);
    let index = MonthlyCpiIndex::us_cpi();
    let last = growth.real_cashflows().len() - 1;
    let down = 100.0_f64.next_down();
    for (x, y) in [(down, 100.), (down, down), (70., 101.), (130., 99.)] {
        let history = MonthlyCpiHistory::try_new(&index, vec![(d(2, 1), x), (d(3, 1), y)]).unwrap();
        let now = d(5, 30);
        let dates = CpiBondDates {
            book: now,
            settlement: now,
            include_book_date_cash: false,
        };
        let pv = full
            .principal_floor(
                now,
                &history,
                &FlatForwardCurve::new(now, 0.),
                &Dc::Act365Fixed,
                dates,
                |_| panic!("both prints known"),
            )
            .unwrap()
            .book_npv;
        let cash = growth
            .cashflow(
                last,
                now,
                &history,
                |_| -> Result<f64, ql_fixed_income::DatedCpiBondError> {
                    panic!("both prints known")
                },
            )
            .unwrap()
            .amount;
        // May 31 interpolates 1 day of February and 30 days of March.
        let growth_amount = ((x - 100.) + 30. * (y - 100.)) / 31. * 1e4;
        near(cash, growth_amount, growth_amount.abs() * 1e-14);
        near(pv, (-growth_amount).max(0.), growth_amount.abs() * 1e-14);
    }

    // Only the first print is known. Its loss is smaller than one ulp of
    // the remaining basket's strike, but is still a positive intrinsic put.
    let now = d(4, 8);
    let dates = CpiBondDates {
        book: now,
        settlement: now,
        include_book_date_cash: false,
    };
    let history = MonthlyCpiHistory::try_new(&index, vec![(d(2, 1), down)]).unwrap();
    let mu = Dual::<1>::variable(1., 0);
    for model in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal {
            shift: Dual::from_value(1.),
        },
    ] {
        let pv = full
            .principal_floor(
                now,
                &history,
                &FlatForwardCurve::new(now, Dual::from_value(0.)),
                &Dc::Act365Fixed,
                dates,
                |e| {
                    assert_eq!(e.strike, 1.);
                    Ok(CpiFloorLaw {
                        model,
                        mean_ratio: mu,
                        total_std_dev: Dual::from_value(0.),
                    })
                },
            )
            .unwrap()
            .book_npv;
        near(pv.val, (100. - down) / 31. * 1e4, 1e-25);
        near(pv.d[0], -1e6 * 30. / 31., 1e-9);
    }
}
