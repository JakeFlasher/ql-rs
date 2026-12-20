use ql_ad::Dual2;
use ql_fixed_income::{CpiBondPrincipal, DatedCpiBond, DatedCpiBondError, DatedCpiBondTerms};
use ql_inflation::{CpiInterpolation, MonthlyCpiHistory, MonthlyCpiIndex};
use ql_instruments::{BondIncomeKind, BondIncomeSource, FixedBondPayments};
use ql_time::{BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, Schedule};
use std::cell::Cell;
use std::sync::Arc;
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn close(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:.17e} vs {b:.17e}, tol {e:e}");
}
fn fixture(k: f64, principal: CpiBondPrincipal) -> (DatedCpiBond, MonthlyCpiHistory) {
    fixture_face(k, principal, 240.)
}
fn fixture_face(
    k: f64,
    principal: CpiBondPrincipal,
    face: f64,
) -> (DatedCpiBond, MonthlyCpiHistory) {
    let cal = Arc::new(BitsetCalendar::target());
    let dates = [
        d(2023, 12, 17),
        d(2024, 6, 17),
        d(2024, 12, 17),
        d(2025, 6, 17),
        d(2025, 12, 17),
    ];
    let s = Schedule {
        dates: dates.into_iter().collect(),
        is_regular: [true; 4].into_iter().collect(),
        convention: B::Unadjusted,
        end_of_month: false,
        calendar: cal.clone(),
    };
    let cpi = MonthlyCpiIndex::new("source RPI", 1).unwrap();
    let hist = MonthlyCpiHistory::try_new(
        &cpi,
        (0..17)
            .map(|j| {
                (
                    d(2023 + j / 12, (1 + j % 12) as u8, 1),
                    180. + 0.7 * j as f64 + 0.08 * ((j % 4) * (j % 4)) as f64,
                )
            })
            .collect(),
    )
    .unwrap();
    let bond = DatedCpiBond::from_schedule(
        &s,
        Period::Months(6),
        FixedBondPayments {
            calendar: &cal,
            convention: B::Following,
            payment_lag_days: 0,
            ex_coupon_days: Some((&cal, 7)),
            redemption_per_100: 100.,
        },
        DatedCpiBondTerms {
            index: cpi,
            issue_date: dates[0],
            face,
            base_cpi: 153.2,
            real_coupon_rate: k,
            accrual_clock: DayCounter::Act365Fixed,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Linear,
            principal,
        },
    )
    .unwrap();
    (bond, hist)
}

#[test]
fn original_face_nominal_clean_scale_and_live_cpi_redemption() {
    let (b, h) = fixture(0.04, CpiBondPrincipal::Full);
    let t = d(2024, 6, 3);
    let u = d(2024, 6, 12);
    let calls = Cell::new(0);
    let get = |rate: f64| {
        b.income_source(t, &h, move |m| {
            Ok::<_, DatedCpiBondError>(
                191.2 * (1. + rate).powf(f64::from(m.days() - d(2024, 5, 1).days()) / 365.),
            )
        })
    };
    let mut lazy = b.income_source(t, &h, |_| {
        calls.set(calls.get() + 1);
        Err::<f64, _>(DatedCpiBondError::InvalidValue)
    });
    let ds = lazy.cash_dates();
    assert_eq!(ds.len(), 5);
    assert_eq!(
        ds[0].kind,
        BondIncomeKind::Coupon {
            accrual_end: d(2024, 6, 17),
            ex_coupon_date: Some(d(2024, 6, 6))
        }
    );
    assert_eq!(ds[4].kind, BondIncomeKind::Principal { face_repaid: 240. });
    assert_eq!(lazy.valuation_date(), Some(t));
    assert_eq!(lazy.outstanding_face(u).unwrap(), 240.);
    close(
        lazy.accrued_per_100(u).unwrap(),
        -0.06814382965532864,
        3e-15,
    );
    close(
        lazy.nominal_per_real(u).unwrap().unwrap() * 98.4,
        122.3726892950392,
        4e-14,
    );
    close(lazy.cash_at(0).unwrap().amount, 5.991513859580101, 2e-14);
    assert_eq!(calls.get(), 0);
    assert!(lazy.cash_at(1).is_err());
    assert!(lazy.cash_at(20).is_err());
    let mut normal = get(0.034);
    let mut shocked = get(0.112);
    close(normal.cash_at(1).unwrap().amount, 6.083705703667189, 2e-14);
    close(
        normal.cash_at(1).unwrap().coupon_bps,
        6.083705703667189 * 0.0001 / 0.04,
        9e-17,
    );
    close(normal.cash_at(4).unwrap().amount, 313.66821989358385, 8e-14);
    close(
        shocked.cash_at(4).unwrap().amount,
        346.77022393851723,
        8e-14,
    );
    assert_eq!(normal.cash_at(4).unwrap().coupon_bps, 0.);
}

#[test]
fn zero_real_coupon_still_marks_real_rate_bps_and_deflation_reduces_principal() {
    let (b, h) = fixture(0., CpiBondPrincipal::GrowthOnly);
    let mut s = b.income_source(d(2024, 6, 3), &h, |_| {
        Ok::<_, DatedCpiBondError>(Dual2::<1>::new(120., 0))
    });
    let c = s.cash_at(1).unwrap();
    assert_eq!(c.amount.val, 0.);
    assert_eq!(c.amount.d1[0], 0.);
    let unit = 240. * 183. / 365. * 1e-4 / 153.2;
    close(c.coupon_bps.val, 120. * unit, 3e-17);
    close(c.coupon_bps.d1[0], unit, 2e-18);
    let red = s.cash_at(4).unwrap();
    close(red.amount.val, 240. * (120. - 153.2) / 153.2, 3e-14);
    close(red.amount.d1[0], 240. / 153.2, 3e-15);
    assert_eq!(red.coupon_bps.d1[0], 0.);
}

#[test]
fn income_marks_and_cashflows_reject_an_underflowed_index_ratio() {
    let (b, h) = fixture(0.04, CpiBondPrincipal::Full);
    let mut source = b.income_source(d(2024, 6, 3), &h, |_| {
        Ok::<_, DatedCpiBondError>(f64::from_bits(1))
    });
    for i in [1, 4] {
        assert_eq!(source.amount_at(i), Err(DatedCpiBondError::InvalidValue));
        assert_eq!(source.cash_at(i), Err(DatedCpiBondError::InvalidValue));
    }
}

#[test]
fn failed_indexed_accrual_rewinds_the_income_source_tape() {
    use ql_ad::{Real, TapeScope};
    let (b, h) = fixture(10., CpiBondPrincipal::Full);
    let _guard = TapeScope::guard();
    let level = TapeScope::with_active(|t| t.input(1e308));
    let date = d(2024, 11, 17);
    let mut source = b.income_source(d(2024, 6, 3), &h, |_| Ok::<_, DatedCpiBondError>(level));
    assert!(
        source
            .nominal_per_real(date)
            .unwrap()
            .unwrap()
            .val()
            .is_finite()
    );
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        source.accrued_per_100(date),
        Err(DatedCpiBondError::InvalidValue)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn dirty_forward_does_not_need_the_unknown_real_coupon_unit_rate_mark() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::{
        BondForwardQuote as Q, BondForwardSide, DatedBondPrice::Dirty, ProjectedBondForward,
    };
    let (b, _) = fixture(0., CpiBondPrincipal::Full);
    let h = MonthlyCpiHistory::empty(&MonthlyCpiIndex::new("source RPI", 1).unwrap());
    let t = d(2024, 6, 3);
    let u = d(2024, 6, 12);
    let f = ProjectedBondForward::try_new(t, u, None).unwrap();
    let mut source = b.income_source(t, &h, |_| Err::<f64, _>(DatedCpiBondError::InvalidValue));
    // The coupon detaches on June 6. Its actual payment is known to be
    // zero; only its hypothetical bond coupon BPS would require missing CPI.
    assert!(source.cash_at(0).is_err());
    assert_eq!(source.amount_at(0).unwrap(), 0.);
    let flat = FlatForwardCurve::new(t, 0.);
    let dc = DayCounter::Act365Fixed;
    let out = f
        .price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            Q::Nominal(Dirty(99.)),
            Q::BookedCash(240.),
            &flat,
            &dc,
            &flat,
            &dc,
            None,
        )
        .unwrap();
    close(out.forward_value, 240., 1e-14);
    close(out.npv, 2.4, 2e-14);
}

#[test]
fn repo_sensitivity_tracks_projected_indexed_income_not_a_frozen_f64_ledger() {
    use ql_ad::Real;
    use ql_curves::Compounding;
    use ql_instruments::{BondForwardQuote as Q, ProjectedBondForward};
    let (b, h) = fixture(0.04, CpiBondPrincipal::Full);
    let t = d(2024, 6, 3);
    let m = d(2025, 2, 13);
    let base = d(2024, 5, 1);
    let f = ProjectedBondForward::try_new(t, m, None).unwrap();
    let dc = DayCounter::Act365Fixed;
    let rate = Dual2::<1>::new(0.034, 0);
    let mut src = b.income_source(t, &h, |at| {
        Ok::<_, DatedCpiBondError>(
            (rate + 1.).powf(f64::from(at.days() - base.days()) / 365.) * 191.2,
        )
    });
    let cash = Dual2::from_value(300.);
    let r = f
        .implied_repo_rate(
            &mut src,
            Q::BookedCash(cash),
            Q::BookedCash(cash),
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap();
    let disc = |at: Date| (-r * (f64::from(at.days() - t.days()) / 365.)).exp();
    let v = cash * disc(m)
        + src.amount_at(0).unwrap() * disc(d(2024, 6, 17))
        + src.amount_at(1).unwrap() * disc(d(2024, 12, 17))
        - cash;
    close(v.val, 0., 1e-13);
    close(v.d1[0], 0., 1e-13);
    close(v.d2[0][0], 0., 1e-13);
    assert!(r.d1[0] > 0.);
    let bump = |z: f64| {
        let mut b = b.income_source(t, &h, |at| {
            Ok::<_, DatedCpiBondError>(
                191.2 * (1. + z).powf(f64::from(at.days() - base.days()) / 365.),
            )
        });
        f.implied_repo_rate(
            &mut b,
            Q::BookedCash(300.),
            Q::BookedCash(300.),
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap()
    };
    close((bump(0.03401) - bump(0.03399)) / 0.00002, r.d1[0], 2e-10);
}

#[test]
fn matching_real_principals_do_not_erase_the_smaller_live_cpi_accrual() {
    use ql_curves::{Compounding, FlatForwardCurve};
    use ql_instruments::{
        BondForwardQuote::Real, BondForwardSide::Short, DatedBondPrice::Clean, ProjectedBondForward,
    };
    let (b, h) = fixture_face(1e-18, CpiBondPrincipal::Full, 1e20);
    let at = d(2024, 6, 3);
    let s = d(2024, 12, 17);
    let t = d(2025, 3, 17);
    let dc = DayCounter::Act365Fixed;
    let f = ProjectedBondForward::try_new(s, t, None).unwrap();
    let k = Dual2::<1>::variable(1., 0);
    let q = Real(Clean(Dual2::from_value(100.)));
    let z = FlatForwardCurve::new(at, Dual2::from_value(0.));
    let mut src = b.income_source(at, &h, |_| Ok::<_, DatedCpiBondError>(153.2 * k));
    let pv = f
        .price_from_spot_quote(&mut src, Short, q, q, &z, &dc, &z, &dc, None)
        .unwrap()
        .npv;
    let target = 100. * dc.year_fraction(s, t, None, None);
    close(pv.val, target, 1e-12);
    close(pv.d1[0], target, 1e-12);
    close(pv.d2[0][0], 0., 1e-12);
    // Both consideration and the remaining accrued amount scale with CPI:
    // the annualized repo rate is unchanged by that common scale.
    for y in [
        f.implied_repo_rate(&mut src, q, q, dc.clone(), Compounding::Continuous)
            .unwrap(),
        f.implied_yield_with_income(&mut src, q, q, &z, &dc, dc.clone(), Compounding::Continuous)
            .unwrap(),
    ] {
        close(y.val, 1e-18, 4e-32);
        close(y.d1[0], 0., 1e-32);
        close(y.d2[0][0], 0., 1e-32);
    }
}
