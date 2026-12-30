mod common;

use common::{Curve, d, near};
use ql_curves::{RateIndex, YieldTermStructure};
use ql_models::HullWhite1F;
use ql_rates::{
    HwCalibrationHelper, HwFitError, HwFitObjective as Obj, HwHelperConvention, HwHelperQuote,
    HwReversionFit as Rev, OptionletModel, calibrate_dated_hull_white,
};
use ql_time::{DayCounter, Period};
use std::sync::Arc;
fn curve(r: f64) -> Curve {
    Curve::new(d(2023, 6, 14), r, -0.0012)
}
fn convention() -> HwHelperConvention {
    HwHelperConvention {
        index: Arc::new(RateIndex::euribor(Period::Months(6)).unwrap()),
        fixed_tenor: Period::Years(1),
        fixed_clock: DayCounter::Thirty360Us,
        float_clock: DayCounter::Act360,
        quote_model: OptionletModel::ShiftedLognormal { shift: 0. },
    }
}
fn helper(
    curve: &Curve,
    expiry: i32,
    tenor: i32,
    volatility: f64,
    strike: Option<f64>,
) -> HwCalibrationHelper {
    HwCalibrationHelper::resolve(
        &convention(),
        HwHelperQuote {
            expiry: Period::Years(expiry),
            tenor: Period::Years(tenor),
            strike,
            volatility,
        },
        curve,
        &DayCounter::Act365Fixed,
    )
    .unwrap()
}
fn basket(r: f64) -> Vec<HwCalibrationHelper> {
    [0.3643, 0.3887, 0.3906, 0.3862, 0.3697]
        .into_iter()
        .enumerate()
        .map(|(i, v)| helper(&curve(r), i as i32 + 1, 5 - i as i32, v, None))
        .collect()
}

#[test]
fn published_diagonal_resolves_dated_otm_market_quotes_and_checked_cashflows() {
    let market = curve(0.029);
    let b = basket(market.r);
    let first = &b[0];
    assert_eq!(first.expiry(), d(2024, 6, 14));
    assert_eq!(first.start(), d(2024, 6, 18));
    assert_eq!(first.end(), d(2029, 6, 18));
    near(first.forward(), 0.025166218719237715, 1e-13);
    assert!(!first.is_payer());
    near(first.annuity(), 4.50175943679468, 1e-12);
    near(first.market_value(), 0.01639686439657726, 1e-13);
    let high = helper(
        &market,
        1,
        5,
        first.volatility(),
        Some(first.strike() + 0.006),
    );
    assert!(high.is_payer());
    near(high.market_value(), 0.007863473756865665, 1e-13);
    let mut wrong = convention();
    wrong.float_clock = DayCounter::Act365Fixed;
    assert!(matches!(
        HwCalibrationHelper::resolve(
            &wrong,
            HwHelperQuote {
                expiry: Period::Years(1),
                tenor: Period::Years(5),
                strike: None,
                volatility: 0.3643
            },
            &market,
            &DayCounter::Act365Fixed
        ),
        Err(HwFitError::NonEquivalentSwap)
    ));
}

#[test]
fn dated_fits_distinguish_loss_and_match_heldout_quantlib_values() {
    let b = basket(0.029);
    let hold = helper(&curve(0.029), 3, 7, 0.36, Some(0.025));
    for (obj, a, sg, held) in [
        (
            Obj::RelativePrice,
            0.01457620819,
            0.009038503081,
            0.02604785216933,
        ),
        (
            Obj::AbsolutePrice,
            0.01542134469,
            0.009308661284,
            0.02693193269402,
        ),
        (
            Obj::ImpliedVolatility,
            0.01423193668,
            0.009025321808,
            0.02605487363566,
        ),
    ] {
        let f = calibrate_dated_hull_white(&b, Rev::Free { initial: 0.08 }, 0.009, obj).unwrap();
        near(f.model.a, a, 3e-5);
        near(f.model.sigma, sg, 1e-6);
        near(hold.model_value(&f.model).unwrap(), held, 2e-7);
        assert!(f.condition_number > 4000. && f.condition_number < 8000.);
        assert!(f.sum_squared_error > 0.);
    }
}

#[test]
fn quote_risk_is_a_refit_and_duplicate_exposures_do_not_identify_two_parameters() {
    let mut b = basket(0.029);
    let vol = b[2].volatility();
    let eps = 1e-5;
    for rev in [Rev::Fixed(0.05), Rev::Free { initial: 0.03 }] {
        let fit = |h: &[HwCalibrationHelper]| {
            calibrate_dated_hull_white(h, rev, 0.0095, Obj::RelativePrice).unwrap()
        };
        let base = fit(&b);
        b[2] = b[2].with_volatility(vol + eps).unwrap();
        let hi = fit(&b);
        b[2] = b[2].with_volatility(vol - eps).unwrap();
        let lo = fit(&b);
        b[2] = b[2].with_volatility(vol).unwrap();
        near(
            base.quote_risk[2][0],
            (hi.model.a - lo.model.a) / (2. * eps),
            0.002,
        );
        near(
            base.quote_risk[2][1],
            (hi.model.sigma - lo.model.sigma) / (2. * eps),
            8e-5,
        );
    }
    assert!(matches!(
        calibrate_dated_hull_white(
            &[b[0].clone(), b[0].clone()],
            Rev::Free { initial: 0.05 },
            0.01,
            Obj::AbsolutePrice
        ),
        Err(HwFitError::RankDeficient)
    ));
    let exact = HwCalibrationHelper::resolve(
        &convention(),
        HwHelperQuote {
            expiry: Period::Years(1),
            tenor: Period::Years(5),
            strike: None,
            volatility: 0.0,
        },
        &curve(0.029),
        &DayCounter::Act365Fixed,
    );
    assert!(exact.is_err());
    let a0 = calibrate_dated_hull_white(&b, Rev::Fixed(0.), 0.01, Obj::RelativePrice).unwrap();
    assert_eq!(a0.model.a, 0.);
    assert!(a0.model.sigma > 0.);
    let old = HullWhite1F {
        a: 0.05,
        sigma: 0.010016428686,
    };
    near(b[0].model_value(&old).unwrap(), 0.016013392456, 3e-9);
}
#[test]
fn normal_and_shifted_quote_inverses_recover_a_well_identified_synthetic_model() {
    let c = curve(-0.004);
    let target = HullWhite1F {
        a: 0.12,
        sigma: 0.008,
    };
    for style in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: 0.025 },
    ] {
        let mut conv = convention();
        conv.quote_model = style;
        let mut h = vec![];
        for (e, l) in [(1, 2), (2, 7), (5, 1)] {
            let x = HwCalibrationHelper::resolve(
                &conv,
                HwHelperQuote {
                    expiry: Period::Years(e),
                    tenor: Period::Years(l),
                    strike: Some(0.001),
                    volatility: if matches!(style, OptionletModel::Normal) {
                        0.012
                    } else {
                        0.4
                    },
                },
                &c,
                &DayCounter::Act365Fixed,
            )
            .unwrap();
            assert!(x.is_payer());
            assert!(x.forward() < 0.);
            let time = f64::from(x.expiry() - c.reference_date()) / 365.;
            let vol = style
                .implied_vol(
                    x.forward(),
                    x.strike(),
                    time,
                    x.model_value(&target).unwrap() / x.annuity(),
                    true,
                )
                .unwrap();
            h.push(x.with_volatility(vol).unwrap());
        }
        let fit = calibrate_dated_hull_white(
            &h,
            Rev::Free { initial: 0.08 },
            0.01,
            Obj::ImpliedVolatility,
        )
        .unwrap();
        near(fit.model.a, target.a, 2e-8);
        near(fit.model.sigma, target.sigma, 1e-9);
        assert!(fit.sum_squared_error < 1e-18);
    }
}
#[test]
fn heldout_reprices_after_a_vol_quote_or_nominal_curve_shock() {
    let mark = |r: f64, bump: bool| {
        let mut b = basket(r);
        if bump {
            b[2] = b[2].with_volatility(b[2].volatility() + 0.0001).unwrap();
        }
        let f =
            calibrate_dated_hull_white(&b, Rev::Free { initial: 0.08 }, 0.009, Obj::RelativePrice)
                .unwrap();
        // Hold the off-market contractual strike fixed; the basket's ATM strikes re-resolve on the curve.
        helper(&curve(r), 3, 7, 0.36, Some(0.025))
            .model_value(&f.model)
            .unwrap()
            * 1e6
    };
    let base = mark(0.029, false);
    near(mark(0.029, true) - base, 2.301302906, 0.03);
    near(mark(0.0291, false) - base, 374.468023684, 0.03);
}

fn heldout_bermudan<T: ql_ad::Real>(curve: &Curve, model: &HullWhite1F<T>, points: usize) -> T {
    use ql_curves::{FrozenDiscount, IndexFixings, SwapPayment};
    use ql_instruments::{DatedIborSwap, DatedIborSwapTerms, IndexMarket, SwapType};
    use ql_rates::{DatedBermudanSwaption, HwExerciseRight, HwSwaptionGrid};
    use ql_time::{
        BitsetCalendar, BusinessDayConvention as B, DateGenerationRule, ScheduleBuilder,
    };
    let idx = convention().index;
    let cal = Arc::new(BitsetCalendar::target());
    let sc = |months| {
        ScheduleBuilder::new(
            d(2024, 6, 18),
            d(2029, 6, 18),
            Period::Months(months),
            cal.clone(),
        )
        .rule(DateGenerationRule::Forward)
        .convention(B::ModifiedFollowing)
        .try_build()
        .unwrap()
    };
    let fixed = sc(12);
    let float = sc(6);
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::ModifiedFollowing,
        lag_business_days: 0,
    };
    let rights = fixed.dates()[..4]
        .iter()
        .map(|&effective| HwExerciseRight {
            notice: idx.fixing_date(effective).unwrap(),
            effective,
        })
        .collect();
    let swap = DatedIborSwap::from_schedules(
        &fixed,
        &float,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            index: idx.clone(),
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: convention().fixed_clock,
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )
    .unwrap();
    let trade = DatedBermudanSwaption::new(
        swap,
        rights,
        T::from_f64(0.032),
        T::one(),
        T::from_f64(0.0007),
    )
    .unwrap();
    let dc = DayCounter::Act365Fixed;
    let projection = FrozenDiscount(curve);
    trade
        .price(
            model,
            &IndexMarket {
                as_of: curve.reference_date(),
                forward: &projection,
                history: &IndexFixings::empty(&idx),
                policy: Default::default(),
                curve_clock: &dc,
            },
            &projection,
            &dc,
            &dc,
            HwSwaptionGrid {
                points,
                std_devs: 8.,
            },
        )
        .unwrap()
}
#[test]
fn diagonal_quotes_propagate_to_a_noncalibrating_four_notice_swaption() {
    let r = 0.029;
    let mut quotes = basket(r);
    let fit = |q: &[_]| {
        calibrate_dated_hull_white(q, Rev::Fixed(0.05), 0.01, Obj::RelativePrice).unwrap()
    };
    let model = fit(&quotes);
    let risk = model
        .with_quote_seeds(&[[0.], [0.], [1.], [0.], [0.]])
        .unwrap();
    let pv = heldout_bermudan(&curve(r), &risk, 401);
    let vol = quotes[2].volatility();
    let mut bumped = |h| {
        quotes[2] = quotes[2].with_volatility(vol + h).unwrap();
        heldout_bermudan(&curve(r), &fit(&quotes).model, 401)
    };
    let h = 1e-5;
    let fd = (bumped(h) - bumped(-h)) / (2. * h);
    assert!(pv.d[0] > 8e3);
    near(pv.d[0], fd, 0.5);
    // Independent QuantLib FD at 192 time steps / 385 space nodes.
    near(pv.val, 12_126.234_417_797_25, 10.);
}

#[test]
fn a_tiny_flat_forward_remains_visible_to_the_hull_white_helper() {
    let mut c = convention();
    c.quote_model = OptionletModel::Normal;
    let quote = HwHelperQuote {
        expiry: Period::Years(1),
        tenor: Period::Years(1),
        strike: None,
        volatility: 0.01,
    };
    let now = d(2023, 6, 14);
    for r in [-1e-18, 1e-18] {
        let f = ql_curves::FlatForwardCurve::new(now, r);
        let h = HwCalibrationHelper::resolve(&c, quote, &f, &DayCounter::Act365Fixed).unwrap();
        let dt = f64::from(h.end() - h.start()) / 365.;
        near(h.forward() / (r * dt).exp_m1() * h.annuity(), 1., 1e-14);
    }
}

fn fixed_option_control(rate: f64, strike: Option<f64>, sigma: f64) {
    use ql_ad::Dual2;
    use ql_rates::{DatedGsrModel, GsrSwaptionHelper};
    use ql_time::{BitsetCalendar, BusinessDayConvention};
    type J = Dual2<1>;
    let at = d(2021, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let c = J::from_value;
    let index = Arc::new(
        RateIndex::ibor(
            "annual",
            Period::Years(1),
            Arc::new(BitsetCalendar::null_calendar()),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let terms = HwHelperConvention {
        index,
        fixed_tenor: Period::Years(1),
        fixed_clock: dc.clone(),
        float_clock: dc.clone(),
        quote_model: OptionletModel::Normal,
    };
    let quote = HwHelperQuote {
        expiry: Period::Years(1),
        tenor: Period::Years(3),
        strike,
        volatility: 0.01,
    };
    let curve = ql_curves::FlatForwardCurve::new(at, rate);
    let h = HwCalibrationHelper::resolve(&terms, quote, &curve, &dc).unwrap();
    let m = HullWhite1F {
        a: c(0.),
        sigma: J::variable(sigma, 0),
    };
    let times = [2., 3., 4. + 1. / 365.];
    let accrual = [1., 1., 366. / 365.];
    let expected = ql_models::hull_white::price_fixed_swaption(
        &ql_curves::FlatForwardCurve::new(at, c(rate)),
        1.,
        &times,
        &accrual,
        c(h.strike()),
        h.is_payer(),
        |s, e| m.sigma * (e - s),
    )
    .unwrap();
    let g = DatedGsrModel::from_hull_white(at, dc.clone(), &m, 5.).unwrap();
    let converted = GsrSwaptionHelper::from(&h)
        .lift_with_vol(c(quote.volatility))
        .unwrap();
    for pv in [
        h.model_value(&m).unwrap(),
        converted.model_value(&g).unwrap(),
    ] {
        near(pv.val / expected.val, 1., 2e-12);
        near(pv.d1[0], expected.d1[0], 2e-12);
        near(pv.d2[0][0] * sigma, expected.d2[0][0] * sigma, 2e-11);
    }
}

#[test]
fn negative_strike_helpers_keep_the_telescoping_floating_leg() {
    for k in [None, Some(-0.025), Some(-0.015)] {
        fixed_option_control(-0.02, k, 0.01);
    }
}

#[test]
fn tiny_helper_moneyness_survives_the_redemption_amount() {
    fixed_option_control(1e-18, Some(0.), 1e-18);
}
