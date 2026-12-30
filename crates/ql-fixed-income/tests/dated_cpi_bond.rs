use ql_ad::{Dual, Real};
use ql_curves::{Compounding, FlatForwardCurve, InterestRate};
use ql_fixed_income::{
    CpiBondDates, CpiBondPrincipal, DatedCpiBond, DatedCpiBondError as E, DatedCpiBondTerms,
};
use ql_inflation::{
    CpiInterpolation::{self, Flat, Linear},
    MonthlyCpiHistory, MonthlyCpiIndex, cpi_month_offset,
};
use ql_instruments::{DatedBondPrice, FixedBondPayments};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, Unadjusted},
    Date, DateGenerationRule, DayCounter as Dc, Frequency, Period, ScheduleBuilder,
};
use std::sync::Arc;
fn d(y: i32, m: u8, n: u8) -> Date {
    Date::from_ymd(y, m, n).unwrap()
}
fn near(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x} vs {y}");
}
fn bond(style: CpiInterpolation, deflate: bool, principal: CpiBondPrincipal) -> DatedCpiBond {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let issue = d(2023, 12, 15);
    let schedule = ScheduleBuilder::new(issue, d(2025, 6, 15), Period::Months(6), cal.clone())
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
            redemption_per_100: 100.,
        },
        DatedCpiBondTerms {
            index: MonthlyCpiIndex::uk_rpi(),
            issue_date: issue,
            face: 1e6,
            base_cpi: if deflate { 170. } else { 105. },
            real_coupon_rate: 0.025,
            accrual_clock: Dc::Act365Fixed,
            observation_lag_months: 3,
            interpolation: style,
            principal,
        },
    )
    .unwrap()
}
fn history(t: Date) -> MonthlyCpiHistory {
    let idx = MonthlyCpiIndex::uk_rpi();
    let cutoff = idx.availability_month(t).unwrap();
    let mut prints = vec![];
    for j in 0..60 {
        let m = cpi_month_offset(d(2022, 1, 1), j).unwrap();
        if m > cutoff {
            break;
        }
        prints.push((
            m,
            100. + 0.5 * f64::from(j) + 0.06 * f64::from((j % 4) * (j % 4)),
        ));
    }
    prints.push((cpi_month_offset(t, 0).unwrap(), 999.));
    MonthlyCpiHistory::try_new(&idx, prints).unwrap()
}
fn level<T: Real>(z: T, month: Date) -> Result<T, E> {
    Ok((z.ln_1p() * (f64::from(month - d(2023, 1, 1)) / 365.)).exp() * 106.)
}
#[test]
fn ex_date_changes_settlement_not_book_pv_and_real_conversion_uses_settlement_ratio() {
    let b = bond(Linear, true, CpiBondPrincipal::Full);
    let today = d(2024, 6, 4);
    let h = history(today);
    let settle = b
        .settlement_date(today, &BitsetCalendar::weekend_only(), 2)
        .unwrap();
    assert_eq!(settle, d(2024, 6, 6));
    let z = Dual::<2>::variable(-0.014, 0);
    let disc = FlatForwardCurve::new(today, Dual::<2>::variable(0.037, 1));
    let dates = CpiBondDates {
        book: today,
        settlement: settle,
        include_book_date_cash: false,
    };
    let v = b
        .price(today, &h, &disc, &Dc::Act365Fixed, dates, |m| level(z, m))
        .unwrap();
    near(v.book_npv.val, 604886.2081012519, 1e-7);
    near(v.settlement_value.val, 596641.3814826423, 1e-7);
    let quote = v.nominal_quote.unwrap();
    near(quote.accrued_per_100.val, -0.041110394842868665, 1e-12);
    near(quote.clean_per_100.val, 59.705248543107096, 1e-11);
    assert_eq!(quote.accrued_per_100.d, [0.; 2]);
    let projected = b
        .project_settlement(today, settle, &h, |m| level(z, m))
        .unwrap();
    // The zero detached row preserves its yield interval. The coupon/terminal principal share a pay date.
    assert_eq!(projected.cashflows()[0].amount.val, 0.);
    assert!(v.settlement_value.d[0] > 0. && v.settlement_value.d[1] < 0.);
    let pv = |infl, discount| {
        b.price(
            today,
            &h,
            &FlatForwardCurve::new(today, discount),
            &Dc::Act365Fixed,
            dates,
            |m| level(infl, m),
        )
        .unwrap()
        .settlement_value
    };
    let eps = 1e-6;
    near(
        v.settlement_value.d[0],
        (pv(z.val + eps, 0.037) - pv(z.val - eps, 0.037)) / (2. * eps),
        0.001,
    );
    near(
        v.settlement_value.d[1],
        (pv(z.val, 0.037 + eps) - pv(z.val, 0.037 - eps)) / (2. * eps),
        0.001,
    );
    let ratio = b.index_ratio(settle, today, &h, |m| level(z, m)).unwrap();
    near(
        quote.to_real(ratio).unwrap().clean_per_100.val,
        quote.clean_per_100.val / 0.6669019607843137,
        1e-11,
    );
    // Replay the nominal yield inversion on the frozen clean price; not a real yield.
    let p = b
        .project_settlement(today, settle, &h, |m| level(z.val, m))
        .unwrap();
    let comp = Compounding::Compounded(Frequency::Semiannual);
    let y = InterestRate::try_new(0.041, Dc::Act365Fixed, comp).unwrap();
    let px = p.price_at_nominal_yield(&y).unwrap().clean_per_100;
    near(
        p.nominal_yield_from_price(
            DatedBondPrice::Clean(px),
            Dc::Act365Fixed,
            comp,
            (-0.7, 0.7),
        )
        .unwrap(),
        0.041,
        1e-12,
    );
}

#[test]
fn growth_only_is_not_a_deflation_floor_and_no_quote_after_repayment() {
    let full = bond(Linear, true, CpiBondPrincipal::Full);
    let growth = bond(Linear, true, CpiBondPrincipal::GrowthOnly);
    let t = d(2025, 6, 10);
    let h = history(t);
    let curve = FlatForwardCurve::new(t, 0.037);
    let absent = |_| -> Result<f64, E> { panic!("all owned CPI levels are historical") };
    let ii = full.real_cashflows().len() - 1;
    let principal = full.cashflow(ii, t, &h, absent).unwrap().amount;
    near(principal, 703607.8431372549, 1e-7);
    near(
        growth.cashflow(ii, t, &h, absent).unwrap().amount,
        principal - 1e6,
        1e-7,
    );
    let v = full
        .price(
            t,
            &h,
            &curve,
            &Dc::Act365Fixed,
            CpiBondDates {
                book: t,
                settlement: d(2025, 6, 17),
                include_book_date_cash: false,
            },
            absent,
        )
        .unwrap();
    assert!(v.book_npv > 0.);
    assert_eq!(v.settlement_value, 0.);
    assert_eq!(v.nominal_quote, None);
    let proj = growth
        .project_settlement(t, d(2025, 6, 12), &h, absent)
        .unwrap();
    assert!(matches!(
        proj.nominal_yield_from_price(
            DatedBondPrice::Dirty(100.),
            Dc::Act365Fixed,
            Compounding::Continuous,
            (-0.8, 0.8)
        ),
        Err(E::UnidentifiableYield)
    ));
    let pay = d(2025, 6, 16);
    let empty = MonthlyCpiHistory::empty(&MonthlyCpiIndex::uk_rpi());
    let dates = CpiBondDates {
        book: pay,
        settlement: pay,
        include_book_date_cash: false,
    };
    let expired = full
        .price(t, &empty, &curve, &Dc::Act365Fixed, dates, absent)
        .unwrap();
    assert_eq!(expired.book_npv, 0.);
    // Book can own the same-day principal, settlement cannot.
    assert!(
        full.price(
            t,
            &empty,
            &curve,
            &Dc::Act365Fixed,
            CpiBondDates {
                include_book_date_cash: true,
                ..dates
            },
            absent
        )
        .is_err()
    );
}
#[test]
fn preissue_settlement_and_leap_month_observations_are_contractual() {
    let b = bond(Flat, false, CpiBondPrincipal::Full);
    let before = d(2023, 12, 1);
    let settlement = b
        .settlement_date(before, &BitsetCalendar::weekend_only(), 2)
        .unwrap();
    assert_eq!(settlement, d(2023, 12, 15));
    assert_eq!(b.observations()[0].first_month(), d(2024, 3, 1));
    let h = history(before);
    let v = b
        .price(
            before,
            &h,
            &FlatForwardCurve::new(before, 0.037),
            &Dc::Act365Fixed,
            CpiBondDates {
                book: before,
                settlement,
                include_book_date_cash: false,
            },
            |m| level(0.027, m),
        )
        .unwrap();
    near(
        v.nominal_quote.unwrap().dirty_per_100,
        104.97216148252629,
        1e-11,
    );
    assert!(
        b.project_settlement(before, d(2023, 12, 5), &h, |m| level(0.027, m))
            .is_err()
    );
}

#[test]
fn dated_cpi_bond_and_principal_floor_tape_rollback_on_err_zero_leak() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_fixed_income::{CpiFloorLaw, CpiPrincipalFloorError};
    use ql_vol::OptionletModel;

    let guard = TapeScope::guard();
    let b = bond(Linear, false, CpiBondPrincipal::Full);
    let today = d(2024, 6, 4);
    let h = history(today);
    let settle = d(2024, 6, 6);
    let z = TapeScope::with_active(|t| t.input(0.025));
    let r = TapeScope::with_active(|t| t.input(0.037));
    let disc = FlatForwardCurve::new(today, r);
    let dates = CpiBondDates {
        book: today,
        settlement: settle,
        include_book_date_cash: false,
    };

    // Fail on the 2nd distinct forecast month after the 1st coupon has recorded TapeVar ops.
    let mut seen_price = 0usize;
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        b.price(today, &h, &disc, &Dc::Act365Fixed, dates, |m| {
            seen_price += 1;
            if seen_price >= 2 {
                Err(E::InvalidValue)
            } else {
                level(z, m)
            }
        })
        .is_err()
    );
    assert!(seen_price >= 2);
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // project_settlement fails mid-loop after earlier coupon records TapeVar ops.
    let mut seen_proj = 0usize;
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        b.project_settlement(today, settle, &h, |m| {
            seen_proj += 1;
            if seen_proj >= 2 {
                Err(E::InvalidValue)
            } else {
                level(z, m)
            }
        })
        .is_err()
    );
    assert!(seen_proj >= 2);
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // price_at_nominal_yield fails on overflow/non-finite after recording discount ops.
    let projected = b
        .project_settlement(today, settle, &h, |m| level(z, m))
        .unwrap();
    let extreme_y = InterestRate::try_new(
        TapeScope::with_active(|t| t.input(1e300)),
        Dc::Act365Fixed,
        Compounding::Continuous,
    )
    .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(projected.price_at_nominal_yield(&extreme_y).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // principal_floor fails on positive-CPI put bound violation (unit > strike) after unit_price ops.
    let mean = TapeScope::with_active(|t| t.input(0.01));
    let vol = TapeScope::with_active(|t| t.input(5.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        b.principal_floor(today, &h, &disc, &Dc::Act365Fixed, dates, |_| {
            Ok(CpiFloorLaw {
                mean_ratio: mean,
                total_std_dev: vol,
                model: OptionletModel::Normal,
            })
        }),
        Err(CpiPrincipalFloorError::InvalidValue)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // cashflow & index_ratio fail on negative forecasted CPI after recording ops.
    let neg = TapeScope::with_active(|t| t.input(-10.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        b.index_ratio(d(2025, 6, 15), today, &h, |_| Ok::<TapeVar<f64>, E>(
            neg * 1.0
        ))
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn projected_nominal_yield_is_certified_against_the_frozen_price() {
    let b = bond(Flat, false, CpiBondPrincipal::Full);
    let settle = d(2024, 12, 16);
    let projected = b
        .project_settlement(settle, settle, &history(settle), |_| Ok::<_, E>(105.))
        .unwrap();
    let comp = Compounding::Compounded(Frequency::Semiannual);
    let bracket = ((-2_f64).next_up(), 0.05);
    let price = |y| {
        projected
            .price_at_nominal_yield(&InterestRate::try_new(y, Dc::Act365Fixed, comp).unwrap())
            .unwrap()
            .dirty_per_100
    };
    let solve = |p| {
        projected.nominal_yield_from_price(DatedBondPrice::Dirty(p), Dc::Act365Fixed, comp, bracket)
    };
    let y = -2. + 6. * 2_f64.powi(-52);
    assert_eq!(solve(price(y)), Ok(y));
    assert_eq!(
        solve(price(y).midpoint(price(y.next_up()))),
        Err(E::UnidentifiableYield)
    );
}
