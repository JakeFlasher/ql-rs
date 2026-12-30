use ql_ad::{Dual2, Real};
use ql_curves::{Compounding, FlatForwardCurve};
use ql_instruments::{
    BondForwardQuote as Q, BondForwardSide, BondIncomeDate, BondIncomeKind, BondIncomeMark,
    BondIncomeSource, DatedBondForwardError as Error,
    DatedBondPrice::{Clean, Dirty},
    ProjectedBondForward as Forward, ProjectedBondForwardError as PError,
};
use ql_time::{Date, DayCounter};
fn d(n: i32) -> Date {
    Date::from_days(n)
}
fn near(x: f64, y: f64, e: f64) {
    assert!((x - y).abs() <= e, "{x:.17e} vs {y:.17e}, tolerance {e:e}");
}
fn coupon(pay: i32, ex: Option<i32>) -> BondIncomeDate {
    BondIncomeDate {
        payment_date: d(pay),
        kind: BondIncomeKind::Coupon {
            accrual_end: d(pay),
            ex_coupon_date: ex.map(d),
        },
    }
}
fn principal(pay: i32, face: f64) -> BondIncomeDate {
    BondIncomeDate {
        payment_date: d(pay),
        kind: BondIncomeKind::Principal { face_repaid: face },
    }
}
struct Asset<T: Real> {
    rows: Vec<(BondIncomeDate, Option<T>)>,
    as_of: Date,
    reads: Vec<usize>,
    accrued: Vec<Date>,
    ratios: Vec<Date>,
    real: bool,
}
impl<T: Real> BondIncomeSource<T> for Asset<T> {
    type Error = &'static str;
    fn valuation_date(&self) -> Option<Date> {
        Some(self.as_of)
    }
    fn cash_dates(&self) -> Vec<BondIncomeDate> {
        self.rows.iter().map(|r| r.0).collect()
    }
    fn outstanding_face(&self, a: Date) -> Result<f64, Self::Error> {
        Ok(if a < d(33) { 200. } else { 140. })
    }
    fn accrued_per_100(&mut self, at: Date) -> Result<T, Self::Error> {
        self.accrued.push(at);
        Ok(T::from_f64(if at == d(10) { 0.75 } else { -0.35 }))
    }
    fn cash_at(&mut self, _: usize) -> Result<BondIncomeMark<T>, Self::Error> {
        panic!("a forward must not price a hypothetical coupon bump")
    }
    fn amount_at(&mut self, i: usize) -> Result<T, Self::Error> {
        self.reads.push(i);
        self.rows[i].1.ok_or("missing cash")
    }
    fn nominal_per_real(&mut self, at: Date) -> Result<Option<T>, Self::Error> {
        self.ratios.push(at);
        Ok(self
            .real
            .then(|| T::from_f64(if at == d(10) { 1.06 } else { 1.21 })))
    }
}
fn asset<T: Real>(rows: Vec<(BondIncomeDate, Option<T>)>) -> Asset<T> {
    Asset {
        rows,
        as_of: d(0),
        reads: vec![],
        accrued: vec![],
        ratios: vec![],
        real: true,
    }
}
#[test]
fn select_the_original_owned_rows_once_and_quote_the_delivered_face() {
    let forward = Forward::try_new(d(10), d(30), Some(d(35))).unwrap();
    // Source order is not payment order. The coupon paying on 44 has already
    // detached at bond settlement 35; the principal on 33 follows strike cash.
    let mut source = asset(vec![
        (coupon(44, Some(34)), Some(2.2)),
        (coupon(10, None), None),
        (coupon(40, Some(4)), None),
        (principal(33, 60.), Some(63.)),
        (principal(100, 140.), Some(147.)),
        (coupon(50, Some(42)), Some(5.)),
    ]);
    let (b, r, i) = (
        FlatForwardCurve::new(d(0), 0.024),
        FlatForwardCurve::new(d(1), -0.032),
        FlatForwardCurve::new(d(2), 0.011),
    );
    let dc = DayCounter::Act365Fixed;
    let day = |a: f64, b: f64| (b - a) / 365.;
    let df = |z: f64, a: f64, b: f64| (-z * day(a, b)).exp();
    let spot = 63. * df(0.024, 10., 33.)
        + 2.2 * df(0.024, 10., 44.)
        + 5. * df(0.024, 10., 50.)
        + 147. * df(0.024, 10., 100.);
    let income = 63. * df(0.011, 10., 33.) + 2.2 * df(0.011, 10., 44.);
    let f = (spot - income) / df(-0.032, 10., 30.);
    let fair = (100. * f / 140. + 0.35) / 1.21;
    let v = forward
        .price_multi_curve(
            &mut source,
            BondForwardSide::Short,
            Q::Real(Clean(98.4)),
            &b,
            &dc,
            &r,
            &dc,
            &i,
            &dc,
            Some(d(20)),
        )
        .unwrap();
    assert_eq!(source.reads, [3, 0, 5, 4]);
    assert_eq!(source.accrued, [d(35)]);
    assert_eq!(source.ratios, [d(35)]);
    near(v.spot_value, spot * df(-0.032, 20., 10.), 9e-14);
    near(v.spot_income, income * df(-0.032, 20., 10.), 3e-14);
    near(v.forward_value, f, 6e-14);
    near(v.fair_strike, fair, 6e-14);
    near(
        v.npv,
        ((98.4 * 1.21 - 0.35) * 1.4 - f) * df(-0.032, 20., 30.),
        9e-14,
    );
    source.reads.clear();
    source.accrued.clear();
    source.ratios.clear();
    let a = forward
        .price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            Q::BookedCash(f),
            Q::BookedCash(spot),
            &r,
            &dc,
            &i,
            &dc,
            Some(d(20)),
        )
        .unwrap();
    near(a.npv, 0., 6e-14);
    assert_eq!(source.reads, [3, 0]);
    assert!(source.accrued.is_empty() && source.ratios.is_empty());
    source.reads.clear();
    let q = forward
        .price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            Q::Nominal(Dirty(100.)),
            Q::Real(Clean((spot / 2. - 0.75) / 1.06)),
            &r,
            &dc,
            &i,
            &dc,
            Some(d(4)),
        )
        .unwrap();
    near(q.dirty_forward_price, v.dirty_forward_price, 1e-13);
    assert_eq!(source.accrued, [d(10)]);
    assert_eq!(source.ratios, [d(10)]);
    // No implicit conversion of an ordinary note into an inflation quote.
    source.real = false;
    assert!(matches!(
        forward.price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            Q::Real(Dirty(1.)),
            Q::BookedCash(spot),
            &r,
            &dc,
            &i,
            &dc,
            Some(d(20))
        ),
        Err(PError::UnsupportedRealQuote)
    ));
}
#[test]
fn do_not_reconstruct_an_old_unbooked_purchase_or_fetch_unowned_marks() {
    let f = Forward::try_new(d(10), d(30), None).unwrap();
    let mut source = asset(vec![(coupon(40, None), None), (principal(60, 200.), None)]);
    let c = FlatForwardCurve::new(d(0), 0.);
    let dc = DayCounter::Act365Fixed;
    source.as_of = d(15);
    assert!(matches!(
        f.price_multi_curve(
            &mut source,
            BondForwardSide::Long,
            Q::BookedCash(1.),
            &c,
            &dc,
            &c,
            &dc,
            &c,
            &dc,
            None
        ),
        Err(PError::UnbookedSpot)
    ));
    assert!(matches!(
        f.price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            Q::BookedCash(1.),
            Q::Real(Clean(4.)),
            &c,
            &dc,
            &c,
            &dc,
            None
        ),
        Err(PError::UnbookedSpot)
    ));
    let v = f
        .price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            Q::BookedCash(1.),
            Q::Nominal(Dirty(10.)),
            &c,
            &dc,
            &c,
            &dc,
            None,
        )
        .unwrap();
    assert_eq!(v.npv, 19.);
    assert!(source.reads.is_empty() && source.ratios.is_empty() && source.accrued.is_empty());
    source.as_of = d(0);
    assert!(matches!(
        f.price_multi_curve(
            &mut source,
            BondForwardSide::Long,
            Q::Nominal(Dirty(0.)),
            &c,
            &dc,
            &c,
            &dc,
            &c,
            &dc,
            None
        ),
        Err(PError::Source("missing cash"))
    ));
    assert!(Forward::try_new(d(20), d(10), None).is_err());
    assert!(Forward::try_new(d(10), d(30), Some(d(20))).is_err());
}
#[test]
fn nested_repo_round_trip_keeps_the_retained_coupon_on_its_payment_date() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let y = J::variable(Dual2::variable(0.06, 0));
    let f = Forward::try_new(d(0), d(365), None).unwrap();
    let mut source = asset(vec![
        (coupon(182, None), Some(c(2.))),
        (principal(731, 140.), None),
    ]);
    let spot = (-y).exp() * 100. + (-y * (182. / 365.)).exp() * 2.;
    let quote = f
        .implied_repo_rate(
            &mut source,
            Q::BookedCash(spot),
            Q::BookedCash(c(100.)),
            DayCounter::Act365Fixed,
            Compounding::Continuous,
        )
        .unwrap();
    assert_eq!(source.reads, [0]);
    near(quote.val(), y.val(), 1e-14);
    near(quote.dv.val, 1., 1e-13);
    near(quote.dv.d1[0], 0., 1e-13);
    near(quote.dv.d2[0][0], 0., 1e-12);
}

#[test]
fn both_repo_inverses_keep_projected_income_and_quote_risk_on_their_own_clocks() {
    type J = Dual2<2>;
    let c = J::from_value;
    let dc = DayCounter::Act365Fixed;
    let f = Forward::try_new(d(0), d(365), None).unwrap();
    let alpha = 182. / 365.;
    let r = 0.018f64;
    let dt = (-r).exp();
    let di = (-r * alpha).exp();
    let spot = 100. * dt + 2. * di;
    let mut s = asset(vec![
        (coupon(182, None), Some(J::new(2., 0))),
        (principal(731, 140.), None),
    ]);
    let y = f
        .implied_repo_rate(
            &mut s,
            Q::BookedCash(c(spot)),
            Q::BookedCash(J::new(100., 1)),
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap();
    near(y.val, r, 3e-15);
    assert_eq!(s.reads, [0]);
    assert!(s.accrued.is_empty() && s.ratios.is_empty());
    let slope = -100. * dt - 2. * alpha * di;
    let curve = 100. * dt + 2. * alpha * alpha * di;
    let (g0, g1) = (-di / slope, -dt / slope);
    near(y.d1[0], g0, 2e-16);
    near(y.d1[1], g1, 2e-16);
    near(
        y.d2[0][1],
        -(curve * g0 * g1 - alpha * di * g1 - dt * g0) / slope,
        3e-16,
    );
    let held_curve = FlatForwardCurve::new(d(0), c(-0.025));
    let held = f
        .implied_yield_with_income(
            &mut s,
            Q::BookedCash(c(spot)),
            Q::BookedCash(J::new(100., 1)),
            &held_curve,
            &dc,
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap();
    let held_df = (0.025 * alpha).exp();
    let net = spot - 2. * held_df;
    near(held.val, (100. / net).ln(), 3e-15);
    near(held.d1[0], held_df / net, 2e-16);
    near(held.d1[1], 0.01, 2e-16);
    near(held.d2[0][1], 0., 2e-16);
    assert!((y.val - held.val).abs() > 1e-4);
    // Zero-priced intermediate cash still carries genuine risk.
    s.rows[0].1 = Some(J::new(0., 0));
    let zero = f
        .implied_repo_rate(
            &mut s,
            Q::BookedCash(c(1.)),
            Q::BookedCash(c(1.)),
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap();
    assert_eq!(zero.val, 0.);
    near(zero.d1[0], 1., 1e-14);
    s.rows[0].1 = Some(c(-0.02));
    assert!(matches!(
        f.implied_repo_rate(
            &mut s,
            Q::BookedCash(c(1.)),
            Q::BookedCash(c(1.)),
            dc.clone(),
            Compounding::Continuous
        ),
        Err(PError::Forward(Error::InvalidRepoTarget))
    ));
}

#[test]
fn a_live_tiny_coupon_is_not_lost_against_matching_principal() {
    let f = Forward::try_new(d(0), d(365), None).unwrap();
    let x = 2f64.powi(-60);
    let mut source = asset(vec![
        (coupon(100, None), Some(x)),
        (principal(400, 200.), None),
    ]);
    let flat = FlatForwardCurve::new(d(0), 0.);
    let dc = DayCounter::Act365Fixed;
    let z = f
        .price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            Q::BookedCash(1.),
            Q::BookedCash(1.),
            &flat,
            &dc,
            &flat,
            &dc,
            None,
        )
        .unwrap();
    assert_eq!(z.forward_value, 1.);
    assert_eq!(z.npv, -x);
    let held = f
        .implied_yield_with_income(
            &mut source,
            Q::BookedCash(1.),
            Q::BookedCash(1.),
            &flat,
            &dc,
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap();
    // Both continuous roots are x+O(x²); both quoted principals round to 1.
    near(held, x, 5e-15 * x);
    let same = f
        .implied_repo_rate(
            &mut source,
            Q::BookedCash(1.),
            Q::BookedCash(1.),
            dc,
            Compounding::Continuous,
        )
        .unwrap();
    near(same, x, 5e-15 * x);
}

#[test]
fn an_unrounded_real_invoice_can_differ_from_its_rounded_nominal_strike() {
    let f = Forward::try_new(d(10), d(30), None).unwrap();
    let mut source = asset(vec![]);
    let dc = DayCounter::Act365Fixed;
    let flat = FlatForwardCurve::new(d(0), 0.);
    let ratio = 1.21_f64;
    let price = 1. / ratio;
    let residual = (-price).mul_add(ratio, 1.) * 2.; // 200 outstanding, contracted real quote per 100
    assert_eq!(price * ratio, 1.);
    assert_ne!(residual, 0.);
    let strike = Q::Real(Dirty(price));
    let spot = Q::BookedCash(2.);
    let pv = f
        .price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            strike,
            spot,
            &flat,
            &dc,
            &flat,
            &dc,
            None,
        )
        .unwrap();
    near(pv.npv, residual, 1e-30);
    let tau = 20. / 365.;
    let y = (-residual / 2.).ln_1p() / tau;
    let one = f
        .implied_repo_rate(
            &mut source,
            spot,
            strike,
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap();
    let held = f
        .implied_yield_with_income(
            &mut source,
            spot,
            strike,
            &flat,
            &dc,
            dc.clone(),
            Compounding::Continuous,
        )
        .unwrap();
    for r in [one, held] {
        near(r, y, y.abs() * 5e-14);
    }
}

#[test]
fn a_representable_compounding_endpoint_is_not_a_missing_repo_root() {
    let f = Forward::try_new(d(10), d(375), None).unwrap();
    let dc = DayCounter::Act365Fixed;
    let z = FlatForwardCurve::new(d(0), 0.);
    let convention = Compounding::Compounded(ql_time::Frequency::Semiannual);
    let mut s = asset(vec![]);
    let spot = Q::BookedCash(100.);
    for (n, expected) in [(-106, Some((-2_f64).next_up())), (-300, None)] {
        let forward = Q::BookedCash(100. * 2_f64.powi(n));
        let one = f.implied_repo_rate(&mut s, spot, forward, dc.clone(), convention);
        let held =
            f.implied_yield_with_income(&mut s, spot, forward, &z, &dc, dc.clone(), convention);
        for r in [one, held] {
            match expected {
                Some(y) => assert_eq!(r.unwrap(), y),
                None => assert!(matches!(r, Err(PError::Forward(Error::NoImpliedRepoRate)))),
            }
        }
    }
}

#[test]
fn projected_bond_forward_tape_rollback_on_err_zero_leak() {
    use ql_ad::TapeScope;

    let guard = TapeScope::guard();
    let f = Forward::try_new(d(10), d(375), Some(d(375))).unwrap();
    let dc = DayCounter::Act365Fixed;
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let curve = FlatForwardCurve::new(d(0), r_tv);
    let spot_px = TapeScope::with_active(|t| t.input(100.0));
    let strike_px = TapeScope::with_active(|t| t.input(101.0));
    let cpn_tv = TapeScope::with_active(|t| t.input(2.5));

    // 1. price_multi_curve & price_from_spot_quote fail on UnsupportedRealQuote after spot/marks ops.
    let mut s = asset(vec![
        (coupon(180, None), Some(cpn_tv * 1.0)),
        (
            principal(500, 140.),
            Some(TapeScope::with_active(|t| t.input(140.0))),
        ),
    ]);
    s.real = false;
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        f.price_multi_curve(
            &mut s,
            BondForwardSide::Long,
            Q::Real(Clean(strike_px)),
            &curve,
            &dc,
            &curve,
            &dc,
            &curve,
            &dc,
            None,
        ),
        Err(PError::UnsupportedRealQuote)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        f.price_from_spot_quote(
            &mut s,
            BondForwardSide::Long,
            Q::Real(Clean(strike_px)),
            Q::Nominal(Dirty(spot_px)),
            &curve,
            &dc,
            &curve,
            &dc,
            None,
        ),
        Err(PError::UnsupportedRealQuote)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. implied_repo_rate & implied_yield_with_income fail after recording invoice/pv ops.
    let mut s_repo_empty = asset(vec![]);
    let tiny_fwd = TapeScope::with_active(|t| t.input(100.0 * 2_f64.powi(-300)));
    let conv = Compounding::Compounded(ql_time::Frequency::Semiannual);
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        f.implied_repo_rate(
            &mut s_repo_empty,
            Q::Nominal(Dirty(spot_px)),
            Q::BookedCash(tiny_fwd),
            dc.clone(),
            conv,
        ),
        Err(PError::Forward(Error::NoImpliedRepoRate))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        f.implied_yield_with_income(
            &mut s_repo_empty,
            Q::Nominal(Dirty(spot_px)),
            Q::BookedCash(tiny_fwd),
            &curve,
            &dc,
            dc.clone(),
            conv,
        ),
        Err(PError::Forward(Error::NoImpliedRepoRate))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let huge_cpn = TapeScope::with_active(|t| t.input(250.0));
    let neg_cpn = TapeScope::with_active(|t| t.input(-1.0));
    let mut s_neg_cpn = asset(vec![(coupon(180, None), Some(neg_cpn))]);
    let mut s_huge_cpn = asset(vec![(coupon(180, None), Some(huge_cpn))]);
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        f.implied_repo_rate(
            &mut s_neg_cpn,
            Q::Nominal(Dirty(spot_px)),
            Q::Nominal(Dirty(strike_px)),
            dc.clone(),
            conv,
        ),
        Err(PError::Forward(Error::InvalidRepoTarget))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(matches!(
        f.implied_yield_with_income(
            &mut s_huge_cpn,
            Q::Nominal(Dirty(spot_px)),
            Q::Nominal(Dirty(strike_px)),
            &curve,
            &dc,
            dc.clone(),
            conv,
        ),
        Err(PError::Forward(Error::InvalidRepoTarget))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn retained_cash_cancels_the_same_cash_in_a_curve_priced_purchase() {
    type J = Dual2<1>;
    let c = J::from_value;
    let curve = FlatForwardCurve::new(d(0), c(0.));
    let dc = DayCounter::Act365Fixed;
    let contract = Forward::try_new(d(0), d(30), None).unwrap();
    for (retained, delivered) in [(0.01, 1e18), (1e18, 0.01)] {
        let mut source = asset(vec![
            (coupon(35, Some(30)), Some(J::variable(retained, 0))),
            (principal(40, 200.), Some(c(delivered))),
        ]);
        let price = contract
            .price_multi_curve(
                &mut source,
                BondForwardSide::Long,
                Q::BookedCash(c(delivered)),
                &curve,
                &dc,
                &curve,
                &dc,
                &curve,
                &dc,
                None,
            )
            .unwrap();
        assert_eq!(source.reads, [0, 1]);
        assert_eq!(price.spot_income.val, retained);
        assert_eq!(price.forward_value.val, delivered);
        assert_eq!(price.npv.val, 0.);
        assert_eq!(price.npv.d1, [0.]);
    }
}

#[test]
fn quoted_forward_rejects_missing_retained_income_before_reading_delivery_marks() {
    let f = Forward::try_new(d(10), d(30), None).unwrap();
    let mut source = asset(vec![(coupon(20, None), None)]);
    let curve = FlatForwardCurve::new(d(0), 0.);
    let dc = DayCounter::Act365Fixed;
    let spot = Q::Nominal(Clean(100.));
    let strike = Q::Real(Clean(100.));
    assert_eq!(
        f.price_from_spot_quote(
            &mut source,
            BondForwardSide::Long,
            strike,
            spot,
            &curve,
            &dc,
            &curve,
            &dc,
            None
        ),
        Err(PError::Source("missing cash"))
    );
    assert_eq!(source.reads, [0]);
    assert_eq!(source.accrued, [d(10)]);
    assert!(source.ratios.is_empty());
    source.reads.clear();
    assert_eq!(
        f.implied_repo_rate(
            &mut source,
            spot,
            Q::BookedCash(0.),
            dc,
            Compounding::Simple
        ),
        Err(PError::Forward(Error::InvalidRepoTarget))
    );
    assert!(source.reads.is_empty());
}
