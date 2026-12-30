mod common;
use common::{d, near as close};
use ql_ad::{Dual, Dual2, Real};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment, SwapValuationDates,
    TodayFixing,
};
use ql_fx::*;
use ql_instruments::{IborCouponConvention, IndexMarket, OvernightAveraging, OvernightConvention};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, ModifiedFollowing},
    Date,
    DateGenerationRule::Backward,
    DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;
struct Fixture {
    swap: DatedXccySwap,
    base: Arc<RateIndex>,
    quote: Arc<RateIndex>,
    cal: Arc<BitsetCalendar>,
}
fn trade(form: usize, kind: usize, inside: bool, gearing: [f64; 2]) -> Fixture {
    let cal = Arc::new(BitsetCalendar::target());
    let on = [form != 2, form != 1];
    let years = [Period::Months(3), Period::Months(6)];
    let ix = |i: usize| {
        let nm = ["EUR-study", "USD-study"][i];
        Arc::new(
            if on[i] {
                RateIndex::overnight(nm, cal.clone(), 0, 0, DayCounter::Act360)
            } else {
                RateIndex::ibor(
                    nm,
                    years[i],
                    cal.clone(),
                    2,
                    ModifiedFollowing,
                    false,
                    DayCounter::Act360,
                )
            }
            .unwrap(),
        )
    };
    let base = ix(0);
    let quote = ix(1);
    let roll = |lag| SwapPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: lag,
    };
    let leg = |i: usize, idx: &Arc<RateIndex>| DatedXccyLegTerms {
        index: idx.clone(),
        tenor: years[i],
        accrual_clock: DayCounter::Act360,
        coupon_convention: if on[i] {
            XccyCouponConvention::Overnight(OvernightConvention {
                averaging: if form == 3 {
                    OvernightAveraging::Arithmetic
                } else {
                    OvernightAveraging::Compounded
                },
                lookback_days: Some(if form == 3 { 0 } else { [2, 1][i] }),
                lockout_days: if form == 3 { 0 } else { [2, 1][i] },
                observation_shift: form != 3 && i == 0,
                daily_spread: inside,
            })
        } else {
            XccyCouponConvention::Ibor(IborCouponConvention::default())
        },
        coupon_payment: roll([2, 1][i]),
        principal_payment: roll(0),
        gearing: gearing[i],
    };
    let sch = |i: usize| {
        ScheduleBuilder::new(d(2024, 7, 8), d(2025, 7, 8), years[i], cal.clone())
            .rule(Backward)
            .convention(ModifiedFollowing)
            .termination_convention(ModifiedFollowing)
            .try_build()
            .unwrap()
    };
    let notionals = match kind {
        0 => XccyNotionals::Constant {
            base: 1e6,
            quote: 1.12e6,
        },
        k => XccyNotionals::Reset {
            leg: if k == 1 {
                XccyLeg::Base
            } else {
                XccyLeg::Quote
            },
            constant_notional: if k == 1 { 1.12e6 } else { 1e6 },
            fixing_days: 2,
            fixing_calendar: &cal,
        },
    };
    let swap = DatedXccySwap::from_mixed_schedules(
        &sch(0),
        &sch(1),
        DatedXccyTerms {
            pair: FxPair::new("EUR", "USD").unwrap(),
            receive: XccyLeg::Quote,
            notionals,
            base: leg(0, &base),
            quote: leg(1, &quote),
        },
    )
    .unwrap();
    Fixture {
        swap,
        base,
        quote,
        cal,
    }
}
impl Fixture {
    fn price<T: Real>(
        &self,
        asof: Date,
        curves: [T; 4],
        spreads: [T; 2],
    ) -> Result<DatedXccyValue<T>, DatedXccyError> {
        self.price_without(asof, curves, spreads, None)
    }
    fn price_without<T: Real>(
        &self,
        asof: Date,
        curves: [T; 4],
        spreads: [T; 2],
        missing: Option<Date>,
    ) -> Result<DatedXccyValue<T>, DatedXccyError> {
        self.with_market(asof, curves, missing, |market| {
            self.swap
                .price(market, SwapValuationDates::at(asof), spreads[0], spreads[1])
        })
    }
    fn with_market<T: Real, V>(
        &self,
        asof: Date,
        curves: [T; 4],
        missing: Option<Date>,
        f: impl FnOnce(&DatedXccyMarket<'_, T>) -> V,
    ) -> V {
        let cal = &self.cal;
        let clock = DayCounter::Act365Fixed;
        let s = d(2024, 7, 8);
        let known: Vec<_> = (s.days() - 14..asof.days())
            .map(Date::from_days)
            .filter(|x| cal.is_business_day(*x))
            .collect();
        let fixes = |i: usize| {
            known
                .iter()
                .filter(|&&d| Some(d) != missing)
                .map(|&x| {
                    let j = f64::from((x.days() - d(2024, 7, 1).days() + 70) % 11);
                    (x, [0.009 + 0.001 * j, 0.072 - 0.001 * j][i])
                })
                .collect()
        };
        let bh = IndexFixings::try_new(&self.base, fixes(0)).unwrap();
        let qh = IndexFixings::try_new(&self.quote, fixes(1)).unwrap();
        let fx = FxFixings::new(
            self.swap.pair().clone(),
            known.into_iter().map(|x| (x, 1.165)).collect(),
        )
        .unwrap();
        let [bf, qf, bd, qd] = curves.map(|r| FlatForwardCurve::new(asof, r));
        let market = DatedXccyMarket {
            base_rates: IndexMarket {
                as_of: asof,
                history: &bh,
                policy: FixingPolicy::default(),
                forward: &bf,
                curve_clock: &clock,
            },
            quote_rates: IndexMarket {
                as_of: asof,
                history: &qh,
                policy: FixingPolicy::default(),
                forward: &qf,
                curve_clock: &clock,
            },
            base_discount: &bd,
            quote_discount: &qd,
            base_discount_clock: &clock,
            quote_discount_clock: &clock,
            spot: T::from_f64(1.12),
            spot_date: cal
                .try_advance(asof, Period::Days(2), Following, false)
                .unwrap(),
            fx_history: &fx,
            fx_today: TodayFixing::UseIfKnown,
        };
        f(&market)
    }
}
const R: [f64; 4] = [0.029, 0.053, 0.021, 0.044];
const S: [f64; 2] = [-0.014, 0.009];

#[test]
fn overnight_and_mixed_trades_match_cpp_cashflows_and_true_replacement_spreads() {
    // QuantLib deb55dc, independent full trade bisection of each quote. Form = ON/ON,
    // ON/IBOR, IBOR/ON; each uses constant, base-reset or quote-reset principal.
    #[rustfmt::skip]
 let expected=[
  (0, 0, false, false, [20521.824343363493, 0.0043222988610541095, -0.00969530719802485]),
  (0, 0, false, true, [21959.82953035758, 0.0037202833108413097, -0.011526087280997997]),
  (0, 0, true, false, [25683.36793624051, 0.00888450021386937, -0.01429894453741163]),
  (0, 0, true, true, [27123.92285872507, 0.007839486157767438, -0.01626073661836038]),
  (0, 1, false, false, [20490.207627341624, 0.004457269998706082, -0.009666504484935598]),
  (0, 1, false, true, [21913.534919807586, 0.0038403994958141384, -0.011482592175613957]),
  (0, 1, true, false, [68884.69037912949, 0.04843600429061716, -0.053489490654200375]),
  (0, 1, true, true, [70297.26570245787, 0.04332352868373911, -0.057140530541797935]),
  (0, 2, false, false, [20624.111182413228, 0.004413622614891111, -0.009675755953412236]),
  (0, 2, false, true, [22060.75782631814, 0.0038015468354441143, -0.011496574252149474]),
  (0, 2, true, false, [71317.66603035154, 0.049545760337035116, -0.054102868263133166]),
  (0, 2, true, true, [72752.84424546524, 0.04431377566162133, -0.05777454898056114]),
  (1, 0, false, false, [20524.24843746763, 0.004324463141184154, -0.009697515538920596]),
  (1, 0, false, true, [22185.06164855169, 0.0039016291693844338, -0.01121051032243621]),
  (1, 0, true, false, [30798.96251709317, 0.013442618353601783, -0.01893961139664349]),
  (1, 0, true, true, [32457.325918521266, 0.012119914623869833, -0.020444013662289613]),
  (1, 1, false, false, [20492.63172144576, 0.004459453586114036, -0.00966871282583135]),
  (1, 1, false, true, [22138.7670380017, 0.004023357515748315, -0.011168336100917386]),
  (1, 1, true, false, [74000.28495998215, 0.05307269908362962, -0.0581301575134322]),
  (1, 1, true, true, [75630.66876225406, 0.04763952699293804, -0.05960917778359692]),
  (1, 2, false, false, [20626.551060871323, 0.004415800987611718, -0.009677965337091973]),
  (1, 2, false, true, [22287.364271955383, 0.003983995530610328, -0.011181881890881231]),
  (1, 2, true, false, [76638.75855036196, 0.054286982096366274, -0.0588110453389671]),
  (1, 2, true, true, [78297.12195179006, 0.04872328457344145, -0.06027838846834363]),
  (2, 0, false, false, [20521.83595702095, 0.004322309229963041, -0.009695317778024657]),
  (2, 0, false, true, [20299.027932930978, 0.004123381730257235, -0.009966310157988899]),
  (2, 0, true, false, [28010.13888657, 0.010957709243255565, -0.016409699928120244]),
  (2, 0, true, true, [27792.33040762646, 0.010763636635824626, -0.01688728884526149]),
  (2, 1, false, false, [20490.223144847147, 0.004457283976640624, -0.009666518621326857]),
  (2, 1, false, true, [20267.415120757174, 0.004256581868915888, -0.00993663214524822]),
  (2, 1, true, false, [71121.590452248, 0.050463495476165215, -0.055518718708272616]),
  (2, 1, true, true, [70903.78197330446, 0.050266077282788424, -0.05772083989135729]),
  (2, 2, false, false, [20624.122796070686, 0.004413632983800041, -0.009675766469932158]),
  (2, 2, false, true, [20399.956228891537, 0.004213492549411412, -0.009946173778566342]),
  (2, 2, true, false, [73644.43698068103, 0.0516189693664213, -0.05616162773928543]),
  (2, 2, true, true, [73421.25179436663, 0.05142010598305867, -0.058398521338450485]),
  (3, 0, false, false, [19928.418644155685, 0.003792494279122493, -0.009154716768336967]),
  (3, 0, true, false, [24886.475482583046, 0.008174449819722793, -0.013576034943695348]),
  (3, 2, false, false, [20026.40359785521, 0.0038799772229150863, -0.009134513672377054]),
  (3, 2, true, false, [70501.31046154257, 0.04881836783791406, -0.05338054543932422]),
 ];
    for (form, kind, seasoned, inside, ev) in expected {
        let t = trade(form, kind, inside, [1.1, 0.95]);
        let asof = if seasoned {
            d(2024, 8, 5)
        } else {
            d(2024, 7, 1)
        };
        let v = t.price(asof, R, S).unwrap();
        close(v.npv, ev[0], 3e-6);
        let (b, q) = (v.fair_base_spread.unwrap(), v.fair_quote_spread.unwrap());
        close(b, ev[1], 4e-12);
        close(q, ev[2], 4e-12);
        close(t.price(asof, R, [b, S[1]]).unwrap().npv, 0., 5e-7);
        close(t.price(asof, R, [S[0], q]).unwrap().npv, 0., 5e-7);
    }
}

#[test]
fn daily_spread_risk_is_an_implicit_root_including_mixed_second_derivatives() {
    let t = trade(0, 2, true, [1.1, 0.95]);
    let today = d(2024, 8, 5);
    let q = |r: [f64; 4]| t.price(today, r, S).unwrap().fair_base_spread.unwrap();
    let mut r = R.map(Dual2::<2>::from_value);
    r[1] = Dual2::variable(R[1], 0);
    r[2] = Dual2::variable(R[2], 1);
    let v = t
        .price(today, r, S.map(Dual2::from_value))
        .unwrap()
        .fair_base_spread
        .unwrap();
    let bump = |a: f64, b: f64| {
        let mut r = R;
        r[1] += a;
        r[2] += b;
        q(r)
    };
    let h = 0.0002;
    close(v.d1[0], (bump(h, 0.) - bump(-h, 0.)) / (2. * h), 2e-7);
    close(v.d1[1], (bump(0., h) - bump(0., -h)) / (2. * h), 2e-7);
    close(
        v.d2[0][1],
        (bump(h, h) - bump(h, -h) - bump(-h, h) + bump(-h, -h)) / (4. * h * h),
        1e-6,
    );
    close(
        v.d2[0][0],
        (bump(h, 0.) - 2. * v.val + bump(-h, 0.)) / (h * h),
        2e-6,
    );
    // A fair spread is independent of the current spread on that leg even when it already reprices.
    let at = t
        .price(
            today,
            R.map(Dual::from_value),
            [Dual::<1>::variable(v.val, 0), Dual::from_value(S[1])],
        )
        .unwrap();
    close(at.fair_base_spread.unwrap().d[0], 0., 1e-10);
    assert!(v.d1[0].abs() > 0.1 && v.d2[0][1].abs() > 0.01);
}

#[test]
fn nested_curve_risk_cancels_at_the_fair_daily_spread() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    let t = trade(0, 2, true, [1.1, 0.95]);
    let today = d(2024, 8, 5);
    let mut curves = R.map(J::from_f64);
    curves[1] = J::variable(Dual2::variable(R[1], 0));
    let mut spreads = S.map(J::from_f64);
    let value = t.price(today, curves, spreads).unwrap();
    spreads[0] = value.fair_base_spread.unwrap();
    let repriced = t.price(today, curves, spreads).unwrap();
    close(repriced.npv.dv.d2[0][0], 0., 1e-6);
}

#[test]
fn daily_spread_domain_past_reset_and_zero_gearing_are_not_affine_fallbacks() {
    let now = d(2024, 8, 5);
    let mixed = trade(1, 0, true, [1.1, 0.95]);
    assert!(matches!(
        mixed.price(now, R, [-1000., 0.009]),
        Err(DatedXccyError::Overnight(_))
    ));
    assert!(matches!(
        mixed.price_without(now, R, S, Some(d(2024, 7, 5))),
        Err(DatedXccyError::Overnight(_))
    ));
    // Even all daily growth factors tending to zero cannot offset a huge negative opposite leg.
    let impossible = mixed.price(now, R, [S[0], -100.]).unwrap();
    assert!(impossible.npv.is_finite());
    assert!(impossible.fair_base_spread.is_none());
    let n = trade(0, 2, true, [0., 0.]);
    let p = n.price_without(now, R, S, Some(d(2024, 7, 4))).unwrap();
    assert_eq!((p.fair_base_spread, p.fair_quote_spread), (None, None));
    let n = trade(0, 2, false, [0., 0.]);
    let p = n.price_without(now, R, S, Some(d(2024, 7, 4))).unwrap();
    assert!(p.fair_base_spread.is_some() && p.fair_quote_spread.is_some());
    let t = trade(0, 1, true, [-1.1, 0.95]);
    let root = t.price(now, R, S).unwrap().fair_base_spread.unwrap();
    close(t.price(now, R, [root, S[1]]).unwrap().npv, 0., 1e-6);
}

#[test]
fn published_lockouts_before_final_maturity_have_no_overnight_forward_delta() {
    // Before the last interest day, shifted/locked fixing anchors are already historical.
    let asof = d(2025, 7, 7);
    for (kind, inside, pv, base, quote) in [
        (
            1,
            false,
            84244.93063743971,
            0.29561675808140575,
            -0.14064230420954366,
        ),
        (
            1,
            true,
            84553.41721863928,
            0.2590722423122433,
            -0.14932593410667355,
        ),
        (
            2,
            false,
            87629.7716005512,
            0.29561675808140575,
            -0.14064230420954366,
        ),
        (
            2,
            true,
            87950.652731888,
            0.2590722423122433,
            -0.14932593410667144,
        ),
    ] {
        let t = trade(0, kind, inside, [1.1, 0.95]);
        let mut r = R.map(Dual::<2>::from_value);
        r[0] = Dual::variable(R[0], 0);
        r[1] = Dual::variable(R[1], 1);
        let result = t.price(asof, r, S.map(Dual::from_value)).unwrap();
        close(result.npv.val, pv, 3e-6);
        assert_eq!(result.npv.d, [0., 0.]);
        let (b, q) = (
            result.fair_base_spread.unwrap(),
            result.fair_quote_spread.unwrap(),
        );
        close(b.val, base, 4e-12);
        close(q.val, quote, 4e-12);
        assert_eq!(b.d, [0., 0.]);
        assert_eq!(q.d, [0., 0.]);
    }
}

#[test]
fn booked_pv_does_not_depend_on_solving_for_an_alternative_spread() {
    let today = d(2024, 7, 1);
    let dates = SwapValuationDates::at(today);
    let t = trade(0, 2, true, [1.1, 0.95]);
    let mut r = R.map(Dual::<1>::from_value);
    r[1] = Dual::variable(R[1], 0);
    t.with_market(today, r, None, |m| {
        let (b, q) = (Dual::from_value(S[0]), Dual::from_value(S[1]));
        let value = t.swap.price(m, dates, b, q).unwrap();
        let marked = t.swap.npv(m, dates, b, q).unwrap();
        assert_eq!(marked.val, value.npv.val);
        assert_eq!(marked.d, value.npv.d);
    });
    // The booked coupons are finite but the daily spread derivative underflows
    // at this gearing. Failure to invert that quote must not discard today's PV.
    let tiny = trade(1, 0, true, [f64::from_bits(1), 0.95]);
    let control = trade(1, 0, true, [0., 0.95])
        .price(today, R, S)
        .unwrap()
        .npv;
    tiny.with_market(today, R, None, |m| {
        assert!(matches!(
            tiny.swap.price(m, dates, S[0], S[1]),
            Err(DatedXccyError::FairSpread)
        ));
        assert_eq!(tiny.swap.npv(m, dates, S[0], S[1]).unwrap(), control);
        assert!(tiny.swap.npv(m, dates, -1000., S[1]).is_err());
    });
}
