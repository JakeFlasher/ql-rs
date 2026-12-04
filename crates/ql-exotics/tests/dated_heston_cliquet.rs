use ql_exotics::{
    CliquetBounds, CliquetMonteCarlo, DatedHestonCliquet, HestonCliquetError, HestonEquityMarket,
};
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, OptionType};
use ql_models::{ForwardStartIntegration, ForwardStartUnits, HestonParams};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn d(i: i32) -> Date {
    Date::from_ymd(2024, 1, 2).unwrap().add_days(i)
}
fn index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("X", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn curve(r: f64) -> EquityDiscountCurve {
    EquityDiscountCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        vec![(d(251), (-r * 251. / 365.).exp())],
    )
    .unwrap()
}
fn params() -> HestonParams<f64> {
    HestonParams {
        v0: 0.065,
        kappa: 2.1,
        theta: 0.045,
        sigma_v: 0.39,
        rho: -0.75,
    }
}
fn trade(side: OptionType, u: ForwardStartUnits, global: Option<(f64, f64)>) -> DatedHestonCliquet {
    DatedHestonCliquet::new(
        index(),
        [43, 143, 238].map(d).to_vec(),
        d(251),
        side,
        u,
        CliquetBounds {
            local: (-0.065, 0.12),
            global,
        },
        2.,
    )
    .unwrap()
}

#[test]
fn same_draw_cliquets_match_quantlib_qe_paths_and_pair_standard_errors() {
    let (df, dq) = (curve(0.034), curve(0.013));
    let fix = EquityFixings::empty(&index());
    let m = HestonEquityMarket {
        spot: 93.4,
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
        params: params(),
    };
    for (side, units, bounds, pv, se) in [
        (
            OptionType::Call,
            ForwardStartUnits::Ratio,
            (-0.02, 0.07),
            0.05502423675417631,
            0.0018590655648070369,
        ),
        (
            OptionType::Put,
            ForwardStartUnits::Currency,
            (-2., 7.),
            4.293070721953987,
            0.2929448345896216,
        ),
    ] {
        let c = trade(side, units, Some(bounds));
        let quote = c
            .price_mc(
                d(0),
                &m,
                &fix,
                true,
                CliquetMonteCarlo {
                    steps_per_interval: 5,
                    pairs: 96,
                    seed: 117,
                },
            )
            .unwrap();
        assert_eq!(quote.pairs, 96);
        assert!((quote.price - pv).abs() < 4e-12);
        assert!((quote.standard_error - se).abs() < 5e-13);
        assert!(matches!(
            c.price_local(d(0), &m, &fix, true, ForwardStartIntegration::default()),
            Err(HestonCliquetError::GlobalClip)
        ));
    }
}
#[test]
fn accrued_returns_freeze_and_settle_on_the_deal_date() {
    let (df, dq) = (curve(0.034), curve(0.013));
    let m = HestonEquityMarket {
        spot: f64::NAN,
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
        params: params(),
    };
    let h = EquityFixings::try_new(&index(), vec![(d(43), 100.), (d(143), 120.), (d(238), 80.)])
        .unwrap();
    // First call coupon caps at .12, second floors at -.065, on different reset spots.
    let c = trade(OptionType::Call, ForwardStartUnits::Currency, None);
    let expected =
        2. * (0.12 * 100. - 0.065 * 120.) * df.relative_discount(d(240), d(251)).unwrap();
    let v = c
        .price_local(d(240), &m, &h, true, ForwardStartIntegration::default())
        .unwrap();
    assert!((v.price - expected).abs() < 1e-14);
    let mc = c
        .price_mc(
            d(240),
            &m,
            &h,
            true,
            CliquetMonteCarlo {
                steps_per_interval: 0,
                pairs: 0,
                seed: 0,
            },
        )
        .unwrap();
    assert_eq!(mc.pairs, 0);
    assert_eq!(mc.price, v.price);
    let empty = EquityFixings::empty(&index());
    assert!(
        c.price_mc(
            d(240),
            &m,
            &empty,
            true,
            CliquetMonteCarlo {
                steps_per_interval: 1,
                pairs: 2,
                seed: 0
            }
        )
        .is_err()
    );
    assert_eq!(
        c.price_mc(
            d(251),
            &m,
            &empty,
            false,
            CliquetMonteCarlo {
                steps_per_interval: 0,
                pairs: 0,
                seed: 0
            }
        )
        .unwrap()
        .price,
        0.
    );
}
#[test]
fn local_spread_and_joint_path_agree_with_seasoned_return_anchor() {
    let (df, dq) = (curve(0.034), curve(0.013));
    let h = EquityFixings::try_new(&index(), vec![(d(43), 100.), (d(143), 112.)]).unwrap();
    let m = HestonEquityMarket {
        spot: 97.,
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
        params: params(),
    };
    let c = trade(OptionType::Put, ForwardStartUnits::Ratio, None);
    let exact = c
        .price_local(d(150), &m, &h, true, ForwardStartIntegration::default())
        .unwrap();
    let sample = c
        .price_mc(
            d(150),
            &m,
            &h,
            true,
            CliquetMonteCarlo {
                steps_per_interval: 12,
                pairs: 4096,
                seed: 283,
            },
        )
        .unwrap();
    assert!(exact.evaluations > 0 && sample.standard_error > 0.);
    assert!((exact.price - sample.price).abs() < 4. * sample.standard_error);
    let fixed = DatedHestonCliquet::new(
        index(),
        [43, 143, 238].map(d).to_vec(),
        d(251),
        OptionType::Put,
        ForwardStartUnits::Ratio,
        CliquetBounds {
            local: (1.2, 1.3),
            global: None,
        },
        2.,
    )
    .unwrap();
    let v = fixed
        .price_local(d(150), &m, &h, true, ForwardStartIntegration::default())
        .unwrap();
    assert_eq!(v.evaluations, 0);
    assert!((v.price - 4.8 * df.relative_discount(d(150), d(251)).unwrap()).abs() < 2e-15);
}

#[test]
fn contractual_cash_needs_no_spot_fixings_or_mc_budget() {
    let (df, dq) = (curve(0.034), curve(0.013));
    let m = HestonEquityMarket {
        spot: f64::NAN,
        model_clock: &DayCounter::Act365Fixed,
        funding: &df,
        dividends: &dq,
        params: params(),
    };
    let fix = EquityFixings::empty(&index());
    for (bounds, amount, units) in [
        (
            CliquetBounds {
                local: (-0.1, 0.1),
                global: Some((0.07, 0.07)),
            },
            0.07,
            ForwardStartUnits::Currency,
        ),
        (
            CliquetBounds {
                local: (0.025, 0.025),
                global: None,
            },
            0.05,
            ForwardStartUnits::Ratio,
        ),
    ] {
        let c = DatedHestonCliquet::new(
            index(),
            [43, 143, 238].map(d).to_vec(),
            d(251),
            OptionType::Call,
            units,
            bounds,
            2.,
        )
        .unwrap();
        let pv = 2. * df.relative_discount(d(150), d(251)).unwrap() * amount;
        let analytic = c
            .price_local(d(150), &m, &fix, true, ForwardStartIntegration::default())
            .unwrap();
        let mc = c
            .price_mc(
                d(150),
                &m,
                &fix,
                true,
                CliquetMonteCarlo {
                    steps_per_interval: 0,
                    pairs: 0,
                    seed: 0,
                },
            )
            .unwrap();
        assert_eq!(mc.pairs, 0);
        assert_eq!(analytic.evaluations, 0);
        assert!((mc.price - pv).abs() < 2e-16);
        assert_eq!(mc.price, analytic.price);
    }

    let wrong_index =
        DatedEquityIndex::price_index("OTHER", Arc::new(BitsetCalendar::null_calendar())).unwrap();
    let wrong_fix = EquityFixings::empty(&wrong_index);
    let known = DatedHestonCliquet::new(
        index(),
        [43, 143, 238].map(d).to_vec(),
        d(251),
        OptionType::Call,
        ForwardStartUnits::Currency,
        CliquetBounds {
            local: (-0.1, 0.1),
            global: Some((0.07, 0.07)),
        },
        2.,
    )
    .unwrap();
    assert!(matches!(
        known.price_local(
            d(150),
            &m,
            &wrong_fix,
            true,
            ForwardStartIntegration::default()
        ),
        Err(HestonCliquetError::Invalid)
    ));
    assert!(matches!(
        known.price_mc(
            d(150),
            &m,
            &wrong_fix,
            true,
            CliquetMonteCarlo {
                steps_per_interval: 0,
                pairs: 0,
                seed: 0,
            }
        ),
        Err(HestonCliquetError::Invalid)
    ));
}

#[test]
fn tight_positive_width_coupons_survive_unrepresentable_strike_difference() {
    use ql_ad::Real;
    let flat = curve(0.);
    let fix = EquityFixings::try_new(&index(), vec![(d(43), 100.)]).unwrap();
    let (l, u) = (2.0_f64.powi(-55), 2.0_f64.powi(-54));
    assert_eq!(1. + l, 1. + u);
    for v0 in [0., 0.04] {
        let m = HestonEquityMarket {
            spot: 105.,
            funding: &flat,
            dividends: &flat,
            model_clock: &DayCounter::Act365Fixed,
            params: HestonParams {
                v0,
                theta: v0,
                sigma_v: 0.,
                ..params()
            },
        };
        let sd = (0.04_f64 * 88. / 365.).sqrt();
        // Width times mean digital probability; the strikes differ from 1
        // by <1 binary64 ulp, immaterial to the probability, not to the coupon.
        let prob = if v0 == 0. {
            1.
        } else {
            ((1.05_f64.ln() - 0.5 * sd * sd) / sd).norm_cdf()
        };
        for units in [ForwardStartUnits::Currency, ForwardStartUnits::Ratio] {
            let tr = DatedHestonCliquet::new(
                index(),
                [43, 238].map(d).to_vec(),
                d(251),
                OptionType::Call,
                units,
                CliquetBounds {
                    local: (l, u),
                    global: None,
                },
                1e18,
            )
            .unwrap();
            let price = tr
                .price_local(d(150), &m, &fix, true, ForwardStartIntegration::default())
                .unwrap();
            let want = (l + (u - l) * prob)
                * 1e18
                * if units == ForwardStartUnits::Currency {
                    100.
                } else {
                    1.
                };
            assert!(
                (price.price - want).abs() < 2e-8,
                "{} vs {want}",
                price.price
            );
        }
    }
}
