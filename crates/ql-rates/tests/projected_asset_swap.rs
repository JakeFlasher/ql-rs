use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapValuationDates};
use ql_instruments::{
    BondIncomeDate, BondIncomeKind as Kind, BondIncomeMark, BondIncomeSource, IndexMarket,
};
use ql_rates::{
    AssetSwapBasis as Basis, AssetSwapFair as Fair, AssetSwapIncome as Income,
    AssetSwapInvoice as Invoice, AssetSwapQuote as Quote, AssetSwapRepayment as Rep,
    AssetSwapSide as Side, AssetSwapTerms, ProjectedAssetSwap,
};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter as DC, Period, Schedule};
use std::sync::Arc;
fn d(n: i32) -> Date {
    Date::from_ymd(2025, 3, 3).unwrap().add_days(n)
}
fn trade(b: Basis, own: Income, cut: Option<Date>) -> (ProjectedAssetSwap, Arc<RateIndex>) {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let sched = Schedule {
        dates: vec![d(2), d(9), d(16)].into_iter().collect(),
        is_regular: [true, true].into_iter().collect(),
        convention: BusinessDayConvention::Following,
        end_of_month: false,
        calendar: Arc::new(BitsetCalendar::target()),
    };
    (
        ProjectedAssetSwap::from_schedule(
            &sched,
            AssetSwapTerms {
                index: idx.clone(),
                float_tenor: Period::Weeks(1),
                float_clock: DC::Act360,
                coupon_convention: Default::default(),
                side: Side::PayBond,
                basis: b,
                income: own,
                break_date: cut,
            },
        )
        .unwrap(),
        idx,
    )
}

#[test]
fn ibor_stub_reference_uses_the_schedule_roll_before_payment_adjustment() {
    let dt = |m, d| Date::from_ymd(2025, m, d).unwrap();
    let sched = Schedule {
        dates: [dt(4, 30), dt(6, 30), dt(9, 30)].into_iter().collect(),
        is_regular: [false, true].into_iter().collect(),
        convention: BusinessDayConvention::Preceding,
        end_of_month: false,
        calendar: Arc::new(BitsetCalendar::target()),
    };
    let swap = ProjectedAssetSwap::from_schedule(
        &sched,
        AssetSwapTerms {
            index: Arc::new(RateIndex::euribor(Period::Months(3)).unwrap()),
            float_tenor: Period::Months(3),
            float_clock: DC::ActActIsma,
            coupon_convention: Default::default(),
            side: Side::PayBond,
            basis: Basis::Par,
            income: Income::Scheduled,
            break_date: None,
        },
    )
    .unwrap();
    let ql_rates::AssetSwapFundingLeg::Ibor(leg) = swap.funding_leg() else {
        unreachable!()
    };
    // Sunday 30 March rolls back to Friday 28 March. The 61-day
    // short first period sits in a 94-day reference quarter.
    assert_eq!(leg[0].accrual_fraction(), 0.25 * 61. / 94.);
    assert_eq!(leg[1].accrual_fraction(), 0.25);
}
fn root<T: Real>(f: Fair<T>) -> T {
    if let Fair::Value(x) = f {
        x
    } else {
        panic!("unidentified fair term")
    }
}
struct Nominal<T> {
    face: f64,
    accrued: T,
    conversion: T,
    marks: Vec<T>,
    dates: Vec<BondIncomeDate>,
    calls: Vec<usize>,
    allow_accrued: bool,
}
impl<T: Real> BondIncomeSource<T> for Nominal<T> {
    type Error = &'static str;
    fn cash_dates(&self) -> Vec<BondIncomeDate> {
        self.dates.clone()
    }
    fn outstanding_face(&self, _: Date) -> Result<f64, Self::Error> {
        Ok(self.face)
    }
    fn accrued_per_100(&mut self, _: Date) -> Result<T, Self::Error> {
        if self.allow_accrued {
            Ok(self.accrued)
        } else {
            Err("unexpected accrued request")
        }
    }
    fn nominal_per_real(&mut self, _: Date) -> Result<Option<T>, Self::Error> {
        Ok(Some(self.conversion))
    }
    fn cash_at(&mut self, i: usize) -> Result<BondIncomeMark<T>, Self::Error> {
        self.calls.push(i);
        let v = self.marks.get(i).copied().ok_or("mark")?;
        Ok(BondIncomeMark {
            amount: v,
            coupon_bps: T::zero(),
        })
    }
}
fn book<T: Real>(n: f64) -> Nominal<T> {
    Nominal {
        face: n,
        accrued: T::zero(),
        conversion: T::one(),
        marks: [1.5, -0.5, n].map(T::from_f64).to_vec(),
        dates: vec![
            BondIncomeDate {
                payment_date: d(5),
                kind: Kind::Coupon {
                    accrual_end: d(5),
                    ex_coupon_date: Some(d(1)),
                },
            },
            BondIncomeDate {
                payment_date: d(16),
                kind: Kind::Coupon {
                    accrual_end: d(16),
                    ex_coupon_date: None,
                },
            },
            BondIncomeDate {
                payment_date: d(16),
                kind: Kind::Principal { face_repaid: n },
            },
        ],
        calls: vec![],
        allow_accrued: true,
    }
}
fn pv<T: Real>(
    t: &ProjectedAssetSwap,
    index: &RateIndex,
    s: &mut Nominal<T>,
    x: Quote<T>,
    v: Invoice<T>,
    dates: SwapValuationDates,
) -> ql_rates::DatedAssetSwapValue<T> {
    let h = IndexFixings::try_new(index, vec![]).unwrap();
    let f = FlatForwardCurve::new(d(0), T::zero());
    let m = IndexMarket {
        as_of: d(0),
        history: &h,
        policy: FixingPolicy::default(),
        forward: &f,
        curve_clock: &DC::Act365Fixed,
    };
    t.price(s, &m, &f, &DC::Act365Fixed, dates, x, v).unwrap()
}
fn quote<T: Real>(p: T, r: Rep<T>) -> Quote<T> {
    Quote {
        clean_price: p,
        gearing: T::zero(),
        spread: T::zero(),
        repayment: r,
    }
}
#[test]
fn forward_ex_ownership_booked_cash_and_final_redemption_are_lazy() {
    let (a, ix) = trade(Basis::Market, Income::BondHolder, None);
    let mut s = book::<f64>(240.);
    s.allow_accrued = false;
    let inv = Invoice::Booked {
        nominal_per_quote: 1.2,
        accrued_per_100: -0.75,
    };
    let q = quote(95., Rep::Cash(230.));
    let dates = SwapValuationDates::at(d(0));
    let v = pv(&a, &ix, &mut s, q, inv, dates);
    assert_eq!(s.calls, vec![1]);
    assert_eq!(v.dirty_price, 113.25);
    assert_eq!(v.float_notional, 271.8);
    assert!((v.npv - (271.8 - 229.5)).abs() < 1e-13);
    for qt in [
        Quote {
            clean_price: root(v.fair_clean_price),
            ..q
        },
        Quote {
            spread: root(v.fair_spread),
            ..q
        },
        Quote {
            repayment: Rep::Cash(root(v.fair_final_cash)),
            ..q
        },
    ] {
        assert!(pv(&a, &ix, &mut s, qt, inv, dates).npv.abs() < 6e-14);
    }
    s.calls.clear();
    let expired = pv(
        &a,
        &ix,
        &mut s,
        quote(95., Rep::LastScheduled),
        inv,
        SwapValuationDates::at(d(16)),
    );
    assert!(s.calls.is_empty());
    assert_eq!(expired.npv, 0.);
    assert_eq!(expired.fair_final_cash, Fair::Unidentifiable);
    let (sw, ix) = trade(Basis::Market, Income::Scheduled, None);
    s.calls.clear();
    assert!((pv(&sw, &ix, &mut s, q, inv, dates).npv - v.npv + 1.5).abs() < 4e-14);
    assert_eq!(s.calls, vec![0, 1]);
}
#[test]
fn the_real_clean_quote_and_the_indexed_bond_have_distinct_market_risks() {
    type J = Dual2<3>;
    let (sw, ix) = trade(Basis::Market, Income::Scheduled, None);
    let mut s = book::<J>(100.);
    s.conversion = J::variable(1.3, 1);
    s.marks[2] = J::variable(138., 2);
    s.accrued = J::from_value(-1.);
    let p = J::variable(95., 0);
    let q = quote(p, Rep::LastScheduled);
    let v = pv(
        &sw,
        &ix,
        &mut s,
        q,
        Invoice::RealClean,
        SwapValuationDates::at(d(0)),
    );
    assert_eq!(v.clean_price_slope.val, 1.3);
    assert_eq!(v.npv.d1, [1.3, 95., -1.]);
    assert_eq!(v.npv.d2[0][1], 1.);
    let fair = root(v.fair_clean_price);
    assert!((fair.val - 140. / 1.3).abs() < 3e-14);
    assert!((fair.d1[2] - 1. / 1.3).abs() < 2e-15);
    let rebuilt = pv(
        &sw,
        &ix,
        &mut s,
        Quote {
            clean_price: fair,
            ..q
        },
        Invoice::RealClean,
        SwapValuationDates::at(d(0)),
    );
    assert!(rebuilt.npv.val.abs() < 4e-14 && rebuilt.npv.d1.iter().all(|v| v.abs() < 4e-14));
}
#[test]
fn net_income_and_original_invoice_survive_large_matching_principals() {
    let n = 1e16;
    let q = quote(100., Rep::LastScheduled);
    for basis in [Basis::Par, Basis::Market] {
        let (sw, ix) = trade(basis, Income::Scheduled, None);
        let mut s = book(n);
        let v = pv(
            &sw,
            &ix,
            &mut s,
            q,
            Invoice::NominalClean,
            SwapValuationDates::at(d(0)),
        );
        assert_eq!(v.npv, -1.);
        s.accrued = 1e-14;
        let x = pv(
            &sw,
            &ix,
            &mut s,
            q,
            Invoice::NominalClean,
            SwapValuationDates::at(d(0)),
        );
        assert!(x.npv.abs() < 2e-15, "{:?}: {}", basis, x.npv); // 1 currency unit accrued at entry
    }
}

#[test]
fn overnight_daily_spread_reprices_the_positive_product_including_its_root_jet() {
    use ql_curves::SwapPayment;
    use ql_instruments::OvernightConvention;
    use ql_rates::OvernightAssetSwapTerms;
    type J = Dual2<2>;
    let ix = Arc::new(RateIndex::sofr());
    let cal = Arc::new(BitsetCalendar::target());
    let s = Schedule {
        is_regular: [true].into_iter().collect(),
        dates: [d(0), d(2)].into_iter().collect(),
        convention: BusinessDayConvention::Following,
        end_of_month: false,
        calendar: cal.clone(),
    };
    let build = |daily| {
        ProjectedAssetSwap::from_overnight_schedule(
            &s,
            OvernightAssetSwapTerms {
                index: ix.clone(),
                tenor: Period::Days(2),
                accrual_clock: DC::Act365Fixed,
                convention: OvernightConvention {
                    daily_spread: daily,
                    ..Default::default()
                },
                payment: SwapPayment {
                    calendar: &cal,
                    lag_business_days: 0,
                    convention: BusinessDayConvention::Following,
                },
                side: Side::PayBond,
                basis: Basis::Par,
                income: Income::Scheduled,
                break_date: None,
            },
        )
        .unwrap()
    };
    let sw = build(true);
    let n = 100.;
    let g = 1.3;
    let (a, b) = (0.10, -0.05);
    // Daily index time is ACT/360, paid annual rate ACT/365F.
    let scale = n * g * (360. / 365.);
    let amount = |r: f64| scale * ((a + b + 2. * r) / 360. + (a + r) * (b + r) / (360. * 360.));
    let slope = |r| scale * (2. / 360. + (a + b + 2. * r) / (360. * 360.));
    let want = 0.37;
    let mut src = Nominal {
        face: n,
        accrued: J::from_value(0.),
        conversion: J::from_value(1.),
        dates: vec![
            BondIncomeDate {
                payment_date: d(2),
                kind: Kind::Coupon {
                    accrual_end: d(2),
                    ex_coupon_date: None,
                },
            },
            BondIncomeDate {
                payment_date: d(2),
                kind: Kind::Principal { face_repaid: n },
            },
        ],
        marks: vec![J::variable(amount(want), 0), J::from_value(n)],
        calls: vec![],
        allow_accrued: true,
    };
    let fix = IndexFixings::try_new(&ix, vec![(d(0), a), (d(1), b)]).unwrap();
    let zero = FlatForwardCurve::new(d(2), J::from_value(0.));
    let m = IndexMarket {
        as_of: d(2),
        forward: &zero,
        history: &fix,
        policy: FixingPolicy::default(),
        curve_clock: &DC::Act365Fixed,
    };
    let dates = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(d(2))
    };
    let s0 = 0.01;
    let q = Quote {
        clean_price: J::from_value(100.),
        spread: J::variable(s0, 1),
        gearing: J::from_value(g),
        repayment: Rep::LastScheduled,
    };
    let v = sw
        .price(
            &mut src,
            &m,
            &zero,
            &DC::Act365Fixed,
            dates,
            q,
            Invoice::NominalClean,
        )
        .unwrap();
    let fs = root(v.fair_spread);
    assert!((v.npv.val - (amount(s0) - amount(want))).abs() < 1e-14);
    assert!((v.floating_leg_bps.val - (amount(s0 + 0.0001) - amount(s0))).abs() < 2e-16);
    assert!((fs.val - want).abs() < 2e-14);
    assert!((fs.d1[0] - 1. / slope(want)).abs() < 2e-14 && fs.d1[1].abs() < 1e-15);
    assert!((fs.d2[0][0] + 2. * scale / (360. * 360.) / slope(want).powi(3)).abs() < 5e-14);
    let at_root = sw
        .price(
            &mut src,
            &m,
            &zero,
            &DC::Act365Fixed,
            dates,
            Quote { spread: fs, ..q },
            Invoice::NominalClean,
        )
        .unwrap();
    assert!(at_root.npv.val.abs() < 2e-14 && at_root.npv.d1.iter().all(|v| v.abs() < 2e-14));
    let linearized = s0 - v.npv.val / slope(s0);
    assert!((amount(linearized) - amount(want)).abs() > 1e-5);
    src.marks[0] = J::from_value(-300.);
    let no_root = sw
        .price(
            &mut src,
            &m,
            &zero,
            &DC::Act365Fixed,
            dates,
            q,
            Invoice::NominalClean,
        )
        .unwrap();
    assert_eq!(no_root.fair_spread, Fair::Inadmissible);
    let no_fix = IndexFixings::try_new(&ix, vec![]).unwrap();
    let missing = IndexMarket {
        as_of: d(2),
        forward: &zero,
        history: &no_fix,
        policy: FixingPolicy::default(),
        curve_clock: &DC::Act365Fixed,
    };
    let q = Quote {
        gearing: J::from_value(0.),
        ..q
    };
    let inactive = sw
        .price(
            &mut src,
            &missing,
            &zero,
            &DC::Act365Fixed,
            dates,
            q,
            Invoice::NominalClean,
        )
        .unwrap();
    assert_eq!(inactive.fair_spread, Fair::Unidentifiable);
    assert_eq!(inactive.floating_leg_bps.val, 0.);
    let fixed = build(false)
        .price(
            &mut src,
            &missing,
            &zero,
            &DC::Act365Fixed,
            dates,
            q,
            Invoice::NominalClean,
        )
        .unwrap();
    assert!(fixed.floating_leg_bps.val > 0. && root(fixed.fair_spread).val < 0.);

    // Keep the daily product and its inverse in the geared currency units.
    src.face = 1e300;
    src.dates[1].kind = Kind::Principal {
        face_repaid: src.face,
    };
    src.marks[1] = J::from_value(src.face);
    for gearing in [f64::from_bits(1), -f64::from_bits(1)] {
        let ratio = src.face * gearing / (n * g);
        src.marks[0] = J::from_value(amount(want) * ratio);
        let v = sw
            .price(
                &mut src,
                &m,
                &zero,
                &DC::Act365Fixed,
                dates,
                Quote {
                    gearing: J::from_value(gearing),
                    ..q
                },
                Invoice::NominalClean,
            )
            .unwrap();
        assert!((v.npv.val / ratio - (amount(s0) - amount(want))).abs() < 1e-14);
        assert!((v.npv.d1[1] / ratio - slope(s0)).abs() < 1e-14);
        assert!(
            (v.floating_leg_bps.val / ratio - (amount(s0 + 0.0001) - amount(s0))).abs() < 2e-16
        );
        assert!((root(v.fair_spread).val - want).abs() < 2e-14);
    }
}

#[test]
fn a_settled_index_coupon_never_requests_its_missing_overnight_fixing() {
    use ql_curves::SwapPayment;
    use ql_rates::{AssetSwapFundingLeg, OvernightAssetSwapTerms};
    let cal = Arc::new(BitsetCalendar::target());
    let ix = Arc::new(RateIndex::sofr());
    let sched = Schedule {
        calendar: cal.clone(),
        dates: [d(0), d(2), d(4)].into_iter().collect(),
        is_regular: [true; 2].into_iter().collect(),
        convention: BusinessDayConvention::Following,
        end_of_month: false,
    };
    let sw = ProjectedAssetSwap::from_overnight_schedule(
        &sched,
        OvernightAssetSwapTerms {
            index: ix.clone(),
            tenor: Period::Days(2),
            accrual_clock: DC::Act360,
            convention: Default::default(),
            payment: SwapPayment {
                calendar: &cal,
                convention: BusinessDayConvention::Following,
                lag_business_days: 0,
            },
            side: Side::PayBond,
            basis: Basis::Par,
            income: Income::BondHolder,
            break_date: None,
        },
    )
    .unwrap();
    assert!(matches!(sw.funding_leg(),AssetSwapFundingLeg::Overnight(c) if c.len()==2));
    let h = IndexFixings::try_new(&ix, vec![]).unwrap();
    let c = FlatForwardCurve::new(d(2), 0.018);
    let m = IndexMarket {
        as_of: d(2),
        forward: &c,
        history: &h,
        policy: FixingPolicy::default(),
        curve_clock: &DC::Act365Fixed,
    };
    let mut src = book(240.);
    let q = Quote {
        clean_price: 99.,
        spread: 0.005,
        gearing: 1.13,
        repayment: Rep::RemainingFace,
    };
    let dates = SwapValuationDates::at(d(2));
    assert!(
        sw.price(
            &mut src,
            &m,
            &c,
            &DC::Act365Fixed,
            dates,
            q,
            Invoice::NominalClean
        )
        .unwrap()
        .npv
        .is_finite()
    );
    assert!(
        sw.price(
            &mut src,
            &m,
            &c,
            &DC::Act365Fixed,
            SwapValuationDates {
                include_settlement_payments: true,
                ..dates
            },
            q,
            Invoice::NominalClean
        )
        .is_err()
    );
}

#[test]
fn tiny_currency_pv_does_not_make_an_original_price_root_unidentifiable() {
    let n = f64::from_bits(1);
    let (sw, ix) = trade(Basis::Market, Income::Scheduled, None);
    let mut s = book(n);
    s.marks[0] = 0.;
    s.marks[1] = 0.;
    let v = pv(
        &sw,
        &ix,
        &mut s,
        quote(200., Rep::LastScheduled),
        Invoice::NominalClean,
        SwapValuationDates::at(d(0)),
    );
    assert_eq!(v.float_notional, 2. * n);
    assert_eq!(v.npv, n);
    assert_eq!(v.clean_price_slope, 0.); // N/100 cannot be displayed in binary64
    assert_eq!(v.fair_clean_price, Fair::Value(100.));
    assert_eq!(v.fair_final_cash, Fair::Value(2. * n));
}

#[test]
fn interim_income_and_multiple_terminal_redemptions_net_before_rounding() {
    for basis in [Basis::Par, Basis::Market] {
        let (sw, ix) = trade(basis, Income::Scheduled, None);
        let dts = SwapValuationDates::at(d(0));
        let p = |day, face| BondIncomeDate {
            payment_date: d(day),
            kind: Kind::Principal { face_repaid: face },
        };
        let q = quote(100., Rep::LastScheduled);
        let mut b = book(2f64.powi(54));
        let half = b.face / 2.;
        b.dates = vec![
            p(9, half),
            BondIncomeDate {
                payment_date: d(10),
                kind: Kind::Coupon {
                    accrual_end: d(10),
                    ex_coupon_date: None,
                },
            },
            p(16, half),
        ];
        b.marks = vec![half, 0.5, half];
        assert_eq!(
            pv(&sw, &ix, &mut b, q, Invoice::NominalClean, dts).npv,
            -0.5
        );
        let mut b = book(2f64.powi(53));
        let half = b.face / 2.;
        b.dates = vec![p(16, half), p(16, half)];
        b.marks = vec![half, half + 1.];
        assert_eq!(pv(&sw, &ix, &mut b, q, Invoice::NominalClean, dts).npv, -1.);
    }
}
#[test]
fn each_fair_term_is_solved_from_its_own_cash_not_the_rounded_trial_npv() {
    let n = 100.;
    let mut b = book(n);
    b.marks = vec![0., 0., 3e-16];
    let dates = SwapValuationDates::at(d(0));
    for basis in [Basis::Par, Basis::Market] {
        let (s, ix) = trade(basis, Income::Scheduled, None);
        let q = quote(100., Rep::LastScheduled);
        let v = pv(&s, &ix, &mut b, q, Invoice::NominalClean, dates);
        let x = root(v.fair_clean_price);
        assert!((x / 3e-16 - 1.).abs() < 1e-14);
        assert!(
            pv(
                &s,
                &ix,
                &mut b,
                Quote {
                    clean_price: x,
                    ..q
                },
                Invoice::NominalClean,
                dates
            )
            .npv
            .abs()
                < 2e-30
        );
        let v = pv(
            &s,
            &ix,
            &mut b,
            quote(100., Rep::Cash(1e18)),
            Invoice::NominalClean,
            dates,
        );
        assert_eq!(v.fair_final_cash, Fair::Value(100.));
    }
    let (s, ix) = trade(Basis::Market, Income::Scheduled, None);
    let n = 1e16;
    let mut tiny = book(n);
    tiny.marks = vec![0.; 3];
    let ann = 14. / 360.;
    let sp = -1. / ann;
    let q = Quote {
        clean_price: 100.,
        gearing: 0.,
        spread: sp,
        repayment: Rep::Cash(0.),
    };
    let v = pv(&s, &ix, &mut tiny, q, Invoice::NominalClean, dates);
    let z = sp.mul_add(ann, 1.);
    assert_eq!(v.npv, n * z);
    assert_eq!(v.clean_price_slope, (n / 100.) * z);
}

#[test]
fn the_discounted_last_coupon_and_principal_share_a_curve_factor() {
    let n = 1e16;
    let (sw, ix) = trade(Basis::Market, Income::Scheduled, None);
    let mut b = book(n);
    b.marks = vec![0.; 3];
    let h = IndexFixings::try_new(&ix, vec![]).unwrap();
    let discount = FlatForwardCurve::new(d(0), -0.047);
    let market = IndexMarket {
        as_of: d(0),
        forward: &discount,
        history: &h,
        policy: FixingPolicy::default(),
        curve_clock: &DC::Act365Fixed,
    };
    let ann = 7. / 360.;
    let sp = -1. / ann;
    let q = Quote {
        clean_price: 100.,
        gearing: 0.,
        spread: sp,
        repayment: Rep::Cash(0.),
    };
    let dates = SwapValuationDates {
        include_settlement_payments: false,
        settlement: d(9),
        npv_date: d(0),
    };
    let v = sw
        .price(
            &mut b,
            &market,
            &discount,
            &DC::Act365Fixed,
            dates,
            q,
            Invoice::NominalClean,
        )
        .unwrap();
    let df = (0.047_f64 * 16. / 365.).exp();
    let target = n * df * sp.mul_add(ann, 1.);
    assert!((target - v.npv).abs() < 2e-15, "{target} vs {}", v.npv);
}

#[test]
fn large_principal_cancellation_lifts_exact_primal_and_derivatives_across_ad_modes() {
    let n = 1e16;
    let r0 = -0.047_f64;
    let p0 = 100.0_f64;
    let ann = 7. / 360.;
    let sp = -1. / ann;
    let t = 16. / 365.;
    let df = (-r0 * t).exp();
    let z = sp.mul_add(ann, 1.);
    let dates = SwapValuationDates {
        include_settlement_payments: false,
        settlement: d(9),
        npv_date: d(0),
    };

    fn eval_cancel<T: Real>(
        sw: &ProjectedAssetSwap,
        h: &IndexFixings,
        dates: SwapValuationDates,
        n: f64,
        r: T,
        p: T,
        s: T,
    ) -> ql_rates::DatedAssetSwapValue<T> {
        let mut b = book(n);
        b.marks = vec![T::zero(); 3];
        let discount = FlatForwardCurve::new(d(0), r);
        let market = IndexMarket {
            as_of: d(0),
            forward: &discount,
            history: h,
            policy: FixingPolicy::default(),
            curve_clock: &DC::Act365Fixed,
        };
        let q = Quote {
            clean_price: p,
            gearing: T::zero(),
            spread: s,
            repayment: Rep::Cash(T::zero()),
        };
        sw.price(
            &mut b,
            &market,
            &discount,
            &DC::Act365Fixed,
            dates,
            q,
            Invoice::NominalClean,
        )
        .unwrap()
    }

    for basis in [Basis::Market, Basis::Par] {
        let (sw, ix) = trade(basis, Income::Scheduled, None);
        let h = IndexFixings::try_new(&ix, vec![]).unwrap();

        let base = eval_cancel(&sw, &h, dates, n, r0, p0, sp);
        let expected_npv = n * df * z;
        assert!((base.npv - expected_npv).abs() < 2e-15);

        let scale_p = if basis == Basis::Market { n / 100. } else { 0. };
        let expected_grad = [-t * n * df * z, scale_p * df * z, n * df * ann];
        let expected_hess = [
            [t * t * n * df * z, -t * scale_p * df * z, -t * n * df * ann],
            [-t * scale_p * df * z, 0., scale_p * df * ann],
            [-t * n * df * ann, scale_p * df * ann, 0.],
        ];

        // Dual<1> per input coordinate.
        let d_r = eval_cancel(
            &sw,
            &h,
            dates,
            n,
            Dual::<1>::variable(r0, 0),
            Dual::from_f64(p0),
            Dual::from_f64(sp),
        );
        let d_p = eval_cancel(
            &sw,
            &h,
            dates,
            n,
            Dual::from_f64(r0),
            Dual::<1>::variable(p0, 0),
            Dual::from_f64(sp),
        );
        let d_s = eval_cancel(
            &sw,
            &h,
            dates,
            n,
            Dual::from_f64(r0),
            Dual::from_f64(p0),
            Dual::<1>::variable(sp, 0),
        );
        for v in [d_r, d_p, d_s] {
            assert_eq!(v.npv.val(), base.npv);
            assert_eq!(v.clean_price_slope.val(), base.clean_price_slope);
        }
        assert!((d_r.npv.d[0] - expected_grad[0]).abs() < 1e-15);
        assert!((d_p.npv.d[0] - expected_grad[1]).abs() < 1e-16);
        assert!((d_s.npv.d[0] - expected_grad[2]).abs() <= 1e-15 * expected_grad[2].abs());

        // Dual2<1> and Dual2<3> joint second-order jet.
        let d2_r = eval_cancel(
            &sw,
            &h,
            dates,
            n,
            Dual2::<1>::variable(r0, 0),
            Dual2::from_f64(p0),
            Dual2::from_f64(sp),
        );
        assert_eq!(d2_r.npv.val(), base.npv);
        assert!((d2_r.npv.d1[0] - expected_grad[0]).abs() < 1e-15);
        assert!((d2_r.npv.d2[0][0] - expected_hess[0][0]).abs() < 1e-16);

        let d2 = eval_cancel(
            &sw,
            &h,
            dates,
            n,
            Dual2::<3>::variable(r0, 0),
            Dual2::<3>::variable(p0, 1),
            Dual2::<3>::variable(sp, 2),
        );
        assert_eq!(d2.npv.val(), base.npv);
        assert_eq!(d2.clean_price_slope.val(), base.clean_price_slope);
        for i in 0..3 {
            let tol = 1e-15_f64.max(1e-15 * expected_grad[i].abs());
            assert!(
                (d2.npv.d1[i] - expected_grad[i]).abs() <= tol,
                "Dual2 grad[{i}] {:?}: {} vs {}",
                basis,
                d2.npv.d1[i],
                expected_grad[i]
            );
            for j in 0..3 {
                let htol = 1e-16_f64.max(1e-15 * expected_hess[i][j].abs());
                assert!(
                    (d2.npv.d2[i][j] - expected_hess[i][j]).abs() <= htol,
                    "Dual2 hess[{i}][{j}] {:?}: {} vs {}",
                    basis,
                    d2.npv.d2[i][j],
                    expected_hess[i][j]
                );
            }
        }

        // TapeVar<f64> first-order reverse sweep and second-order Hessian sweep.
        {
            let _guard = TapeScope::guard();
            let [tr, tp, ts] =
                TapeScope::with_active(|tape| [tape.input(r0), tape.input(p0), tape.input(sp)]);
            let tv = eval_cancel(&sw, &h, dates, n, tr, tp, ts);
            assert_eq!(tv.npv.val(), base.npv);
            assert_eq!(tv.clean_price_slope.val(), base.clean_price_slope);
            let adj = TapeScope::gradient_from(tv.npv);
            for (i, v) in [tr, tp, ts].into_iter().enumerate() {
                let tol = 1e-15_f64.max(1e-15 * expected_grad[i].abs());
                assert!(
                    (adj.gradient(v) - expected_grad[i]).abs() <= tol,
                    "TapeVar grad[{i}] {:?}: {} vs {}",
                    basis,
                    adj.gradient(v),
                    expected_grad[i]
                );
            }
        }
        {
            let guard = TapeScope::guard_with_hessian();
            let vars =
                TapeScope::with_active(|tape| [tape.input(r0), tape.input(p0), tape.input(sp)]);
            let tv = eval_cancel(&sw, &h, dates, n, vars[0], vars[1], vars[2]);
            assert_eq!(tv.npv.val(), base.npv);
            let tape = guard.stop().unwrap();
            let (val, grad, hess) = tape.value_grad_and_hessian(&tv.npv, &vars);
            assert_eq!(val, base.npv);
            for i in 0..3 {
                let tol = 1e-15_f64.max(1e-15 * expected_grad[i].abs());
                assert!((grad[i] - expected_grad[i]).abs() <= tol);
                for j in 0..3 {
                    let htol = 1e-16_f64.max(1e-15 * expected_hess[i][j].abs());
                    assert!((hess[i][j] - expected_hess[i][j]).abs() <= htol);
                }
            }
        }
    }

    // Opposing primal vs derivative magnitudes in TwoSum: |a.val()| < |b.val()| while |da| >> |db|.
    let (sw, ix) = trade(Basis::Par, Income::Scheduled, None);
    let d0 = SwapValuationDates::at(d(0));
    let mut b_d1 = book::<Dual<1>>(100.);
    b_d1.marks = vec![
        Dual { val: 0., d: [1e16] },
        Dual { val: 1., d: [1.5] },
        Dual {
            val: 100.,
            d: [-1e16],
        },
    ];
    let v_d1 = pv(
        &sw,
        &ix,
        &mut b_d1,
        quote(Dual::from_f64(100.), Rep::LastScheduled),
        Invoice::NominalClean,
        d0,
    );
    assert_eq!(v_d1.npv.val(), -1.);
    assert_eq!(v_d1.npv.d[0], -1.5);

    let mut b_d2 = book::<Dual2<1>>(100.);
    b_d2.marks = vec![
        Dual2 {
            val: 0.,
            d1: [1e16],
            d2: [[2e16]],
        },
        Dual2 {
            val: 1.,
            d1: [1.5],
            d2: [[0.75]],
        },
        Dual2 {
            val: 100.,
            d1: [-1e16],
            d2: [[-2e16]],
        },
    ];
    let v_d2 = pv(
        &sw,
        &ix,
        &mut b_d2,
        quote(Dual2::from_f64(100.), Rep::LastScheduled),
        Invoice::NominalClean,
        d0,
    );
    assert_eq!(v_d2.npv.val(), -1.);
    assert_eq!(v_d2.npv.d1[0], -1.5);
    assert_eq!(v_d2.npv.d2[0][0], -0.75);

    {
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.));
        let mut b_tv = book::<TapeVar<f64>>(100.);
        b_tv.marks = vec![
            x * 1e16 + x * x * 1e16,
            TapeVar::from_f64(1.) + x * 1.5 + x * x * 0.375,
            TapeVar::from_f64(100.) - x * 1e16 - x * x * 1e16,
        ];
        let v_tv = pv(
            &sw,
            &ix,
            &mut b_tv,
            quote(TapeVar::from_f64(100.), Rep::LastScheduled),
            Invoice::NominalClean,
            d0,
        );
        let tape = guard.stop().unwrap();
        let (val, grad, hess) = tape.value_grad_and_hessian(&v_tv.npv, &[x]);
        assert_eq!(val, -1.);
        assert_eq!(grad[0], -1.5);
        assert_eq!(hess[0][0], -0.75);
    }
}

#[test]
fn failing_asset_swap_and_market_model_calls_preserve_arena_tape_length() {
    use ql_rates::{ForwardDynamics, ForwardScheme, ForwardStep, MarketModelPath};

    let guard = TapeScope::guard_with_hessian();
    let [r, p, s] = TapeScope::with_active(|t| [t.input(-0.047), t.input(100.0), t.input(0.012)]);
    let anchor = r * p + s;
    // 1. Failing ProjectedAssetSwap::price after recording discount, invoice, and Jet2 nodes.
    let (sw, ix) = trade(Basis::Market, Income::Scheduled, None);
    let h = IndexFixings::try_new(&ix, vec![]).unwrap();
    let curve = FlatForwardCurve::new(d(0), r);
    let market = IndexMarket {
        as_of: d(0),
        forward: &curve,
        history: &h,
        policy: FixingPolicy::default(),
        curve_clock: &DC::Act365Fixed,
    };
    let mut bad_book = book::<TapeVar<f64>>(100.);
    bad_book.marks = vec![p * 1e307, p, TapeVar::from_f64(100.)];
    let q = Quote {
        clean_price: p,
        gearing: TapeVar::one(),
        spread: s,
        repayment: Rep::LastScheduled,
    };
    TapeScope::set_mark();
    let before = TapeScope::with_active(|t| t.ops.len());
    let mark_before = TapeScope::with_active(|t| t.mark());
    assert!(
        sw.price(
            &mut bad_book,
            &market,
            &curve,
            &DC::Act365Fixed,
            SwapValuationDates::at(d(0)),
            q,
            Invoice::NominalClean,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before);

    // Also check failing ProjectedAssetSwap::price on a missing historical fixing.
    let late_market = IndexMarket {
        as_of: d(9),
        forward: &FlatForwardCurve::new(d(9), r),
        history: &h,
        policy: FixingPolicy::default(),
        curve_clock: &DC::Act365Fixed,
    };
    let mut ok_book = book::<TapeVar<f64>>(100.);
    ok_book.marks = vec![p, s, TapeVar::from_f64(100.)];
    assert!(
        sw.price(
            &mut ok_book,
            &late_market,
            &FlatForwardCurve::new(d(9), r),
            &DC::Act365Fixed,
            SwapValuationDates::at(d(9)),
            q,
            Invoice::NominalClean,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before);

    // 2. Failing MarketModelPath::advance after recording discount_ratio and drift ops.
    let times = [0.0, 0.5, 1.0];
    let tau = [0.6, 0.4];
    let fwds = [s, s + 0.01];
    let mut path = MarketModelPath::new(&times, &tau, &fwds, TapeVar::one()).unwrap();
    let bad_step = ForwardStep::new(
        &tau,
        ForwardDynamics::Normal,
        1,
        &[TapeVar::zero(), p * 0.03],
        1,
        2,
    )
    .unwrap();
    let after_path = TapeScope::with_active(|t| t.ops.len());
    assert!(
        path.advance(0.5, &bad_step, &[-1.0], ForwardScheme::PredictorCorrector)
            .is_err()
    );
    assert_eq!(path.time(), 0.0);
    assert_eq!(path.forwards().len(), fwds.len());
    for (now, original) in path.forwards().iter().zip(fwds) {
        assert!(now.shares_recorded_node(&original));
    }
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), after_path);

    // Subsequent valid evaluation on the same tape remains uncorrupted.
    let good_step = ForwardStep::new(
        &tau,
        ForwardDynamics::Normal,
        1,
        &[TapeVar::zero(), p * 0.0001],
        1,
        2,
    )
    .unwrap();
    path.advance(0.5, &good_step, &[1.0], ForwardScheme::PredictorCorrector)
        .unwrap();
    let pv_out = anchor + path.cashflow_pv(2, TapeVar::one()).unwrap();
    let tape = guard.stop().unwrap();
    let (val, grad, hess) = tape.value_grad_and_hessian(&pv_out, &[r, p, s]);
    assert!(val.is_finite());
    assert!((grad[0] - 100.0).abs() < 1e-12);
    assert!((hess[0][1] - 1.0).abs() < 1e-12);
}

#[test]
fn the_annual_funding_spread_is_applied_in_currency_before_rounding() {
    type J = Dual<1>;
    let face = 1e300;
    for basis in [Basis::Par, Basis::Market] {
        let (swap, index) = trade(basis, Income::Scheduled, None);
        let mut bond = book::<J>(face);
        bond.marks[0] = J::zero();
        bond.marks[1] = J::zero();
        let tiny = f64::from_bits(1);
        for spread in [tiny, -tiny] {
            let quote = Quote {
                clean_price: J::from_value(100.),
                spread: J::new(spread, 0),
                gearing: J::zero(),
                repayment: Rep::LastScheduled,
            };
            let v = pv(
                &swap,
                &index,
                &mut bond,
                quote,
                Invoice::NominalClean,
                SwapValuationDates::at(d(0)),
            );
            let ann = face * (14. / 360.);
            assert!((v.npv.val / (ann * spread) - 1.).abs() < 1e-14, "{v:?}");
            assert!((v.npv.d[0] / ann - 1.).abs() < 1e-14);
        }
    }
}

#[test]
fn signed_ibor_gearing_preserves_coupon_and_delta_on_a_large_principal() {
    type J = Dual<1>;
    let face = 1e300;
    for basis in [Basis::Par, Basis::Market] {
        let (swap, index) = trade(basis, Income::Scheduled, None);
        let fixings = IndexFixings::empty(&index);
        let forward = FlatForwardCurve::new(d(0), J::from_value(0.04));
        let market = IndexMarket {
            as_of: d(0),
            history: &fixings,
            policy: Default::default(),
            forward: &forward,
            curve_clock: &DC::Act365Fixed,
        };
        let discount = FlatForwardCurve::new(d(0), J::zero());
        let mut bond = book::<J>(face);
        bond.marks[..2].fill(J::zero());
        let delta = face * 2. * (0.04_f64 * 7. / 365.).exp_m1();
        for gearing in [f64::from_bits(1), -f64::from_bits(1)] {
            let v = swap
                .price(
                    &mut bond,
                    &market,
                    &discount,
                    &DC::Act365Fixed,
                    SwapValuationDates::at(d(0)),
                    Quote {
                        gearing: J::new(gearing, 0),
                        ..quote(J::from_value(100.), Rep::LastScheduled)
                    },
                    Invoice::NominalClean,
                )
                .unwrap();
            assert!((v.npv.val / (gearing * delta) - 1.).abs() < 1e-13);
            assert!((v.npv.d[0] / delta - 1.).abs() < 1e-13);
        }
    }
}

#[test]
fn lagged_funding_coupon_after_principal_settlement_keeps_market_price_exposure() {
    use ql_curves::SwapPayment;
    use ql_rates::OvernightAssetSwapTerms;
    let cal = Arc::new(BitsetCalendar::target());
    let index = Arc::new(RateIndex::sofr());
    let schedule = Schedule {
        is_regular: [true].into_iter().collect(),
        dates: [d(0), d(2)].into_iter().collect(),
        convention: BusinessDayConvention::Following,
        end_of_month: false,
        calendar: cal.clone(),
    };
    let face = 1e300;
    let mut bond = book(face);
    bond.dates = vec![BondIncomeDate {
        payment_date: d(2),
        kind: Kind::Principal { face_repaid: face },
    }];
    bond.marks = vec![face];
    for basis in [Basis::Market, Basis::Par] {
        let swap = ProjectedAssetSwap::from_overnight_schedule(
            &schedule,
            OvernightAssetSwapTerms {
                index: index.clone(),
                tenor: Period::Days(2),
                accrual_clock: DC::Act365Fixed,
                convention: Default::default(),
                payment: SwapPayment {
                    calendar: &cal,
                    lag_business_days: 2,
                    convention: BusinessDayConvention::Following,
                },
                side: Side::PayBond,
                basis,
                income: Income::Scheduled,
                break_date: None,
            },
        )
        .unwrap();
        let spread = f64::from_bits(1);
        let v = pv(
            &swap,
            &index,
            &mut bond,
            Quote {
                spread,
                ..quote(100., Rep::LastScheduled)
            },
            Invoice::NominalClean,
            SwapValuationDates::at(d(2)),
        );
        let expected = face * spread * 2. / 365.;
        assert!((v.npv / expected - 1.).abs() < 1e-14);
        assert_eq!((v.bond_leg_npv, v.floating_leg_npv), (0., v.npv));
        assert_eq!(v.fair_final_cash, Fair::Unidentifiable);
        assert_eq!(root(v.fair_spread), 0.);
        if basis == Basis::Market {
            assert!((v.clean_price_slope / (expected / 100.) - 1.).abs() < 1e-14);
            assert_eq!(v.fair_clean_price, Fair::Inadmissible);
        } else {
            assert_eq!(v.clean_price_slope, 0.);
            assert_eq!(v.fair_clean_price, Fair::Unidentifiable);
        }
    }
}

#[test]
fn historical_rate_and_spread_net_before_currency_rounding() {
    let flat = FlatForwardCurve::new(d(8), 0.);
    for basis in [Basis::Par, Basis::Market] {
        let (swap, index) = trade(basis, Income::Scheduled, None);
        for (face, gearing, rate, spread) in [
            (1e307, 1e6, 1., -1e6),
            (100., 1e300, f64::from_bits(1), 0.),
            (1e300, 1., f64::from_bits(1), 0.),
        ] {
            let history = IndexFixings::try_new(&index, vec![(d(0), rate), (d(7), rate)]).unwrap();
            let market = IndexMarket {
                as_of: d(8),
                history: &history,
                forward: &flat,
                policy: Default::default(),
                curve_clock: &DC::Act365Fixed,
            };
            let mut bond = book(face);
            bond.marks[..2].fill(0.);
            let v = swap
                .price(
                    &mut bond,
                    &market,
                    &flat,
                    &DC::Act365Fixed,
                    SwapValuationDates::at(d(8)),
                    Quote {
                        gearing,
                        spread,
                        ..quote(100., Rep::LastScheduled)
                    },
                    Invoice::NominalClean,
                )
                .unwrap();
            let expected = face * (gearing * rate + spread) * (14. / 360.);
            assert!((v.npv - expected).abs() <= 1e-13 * expected.abs());
            assert_eq!(root(v.fair_spread), -gearing * rate);
        }
    }
}
