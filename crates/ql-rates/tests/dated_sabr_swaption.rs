mod common;

use common::close as near;
use ql_curves::{FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::IndexMarket;
use ql_rates::*;
use ql_time::{BitsetCalendar as Cal, BusinessDayConvention as B, Date, DayCounter as Dc, Period};
use std::sync::Arc;

fn reference() -> Date {
    Date::from_ymd(2024, 2, 28).unwrap()
}
#[test]
fn dated_quotes_keep_pre_shift_differences_and_normal_cash_units() {
    let shifted = DatedSabrSection {
        alpha: 1e-16,
        beta: 1.,
        rho: -0.35,
        nu: 0.4,
        expiry_time: 1.,
        forward: 0.,
        model: OptionletModel::ShiftedLognormal { shift: 1e16 },
    };
    for (strike, expected) in [(-1., 1.0996086072728993), (1., 0.9655173118924518)] {
        near(
            shifted.quote(strike).unwrap().volatility * 1e16,
            expected,
            3e-14,
        );
    }
    // Scale F and K by x, alpha by sqrt(x). Normal volatility scales by x.
    for f in [1e-180_f64, 1., 1e200] {
        let section = DatedSabrSection {
            alpha: 0.2 * f.sqrt(),
            beta: 0.5,
            forward: f,
            model: OptionletModel::Normal,
            ..shifted
        };
        for (m, expected) in [
            (0.8, 0.2083378531532692),
            (1., 0.20122666666666666),
            (1.3, 0.20522827446803804),
        ] {
            let vol = section.quote(m * f).unwrap().volatility;
            near(vol / f, expected, 3e-13);
        }
    }
}
fn expiries() -> Vec<Date> {
    [
        Date::from_ymd(2024, 8, 28).unwrap(),
        Date::from_ymd(2026, 2, 27).unwrap(),
    ]
    .to_vec()
}
fn tenors() -> Vec<Period> {
    vec![Period::Years(1), Period::Years(4)]
}
// Nodes from the pinned C++ SABR oracle, before any calibration. Ordered by
// [model][expiry][tenor][strike offset]; 5 quotes determine 3 free parameters.
#[rustfmt::skip]
const QUOTES:[[[[f64;5];2];2];2]=[
 [
  [[0.232929132858925,0.2145158502014247,0.2039695030816286,0.1939723923073107,0.1882481596839585],[0.1931799982009401,0.1874170666877636,0.1843443810124063,0.1819448978550098,0.1825731456608228]],
  [[0.2501204018268832,0.2327965609052429,0.2234110176972631,0.2154431870859485,0.2132940374261578],[0.2096244011730038,0.2049239924954982,0.2028538763960189,0.202073378705853,0.2055730414721154]],
 ],
 [
  [[0.004806655463270396,0.004929863003124897,0.005073180068908442,0.005434207493082362,0.006457088836179976],[0.00998927174627353,0.01013261520585547,0.01033562430696765,0.01078276930842986,0.0119433195531572]],
  [[0.005263139938534498,0.005446756438871512,0.005667572587192216,0.006185501199034341,0.007521142330387592],[0.01094846172523609,0.01119589784737844,0.01150519033361539,0.01213594040849233,0.01365339721607905]],
 ],
];
fn grid(normal: bool, shock: i32) -> DatedSwaptionSmileCube {
    let q = QUOTES[usize::from(normal)];
    let regime = if normal {
        SwaptionMatrixRegime::Normal
    } else {
        SwaptionMatrixRegime::ShiftedLognormal {
            shifts: vec![vec![0.02, 0.023], vec![0.022, 0.025]],
        }
    };
    let atm = DatedSwaptionVolMatrix::new(
        reference(),
        Dc::Act365Fixed,
        expiries(),
        tenors(),
        q.iter().map(|v| v.iter().map(|s| s[2]).collect()).collect(),
        regime,
        false,
    )
    .unwrap();
    let planes = (0..5)
        .map(|k| {
            (0..2)
                .map(|i| {
                    (0..2)
                        .map(|j| {
                            q[i][j][k] - q[i][j][2]
                                + if shock == 1 && i == 1 && j == 0 && k == 3 {
                                    if normal { 0.00001 } else { 0.0001 }
                                } else {
                                    0.
                                }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    DatedSwaptionSmileCube::new(
        atm,
        expiries(),
        tenors(),
        vec![-0.009, -0.004, 0., 0.006, 0.017],
        planes,
    )
    .unwrap()
}
fn dense_grid(normal: bool, shock: i32) -> DatedSwaptionSmileCube {
    let q = QUOTES[usize::from(normal)];
    let atm_vol = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| {
                    (if normal { 0.005 } else { 0.185 })
                        + (if normal { 0.0006 } else { 0.012 }) * i as f64
                        + (if normal { 0.0008 } else { 0.009 }) * j as f64
                        + if shock == 1 && i == 1 && j == 1 {
                            if normal { 0.00015 } else { 0.003 }
                        } else {
                            0.
                        }
                })
                .collect()
        })
        .collect();
    let regime = if normal {
        SwaptionMatrixRegime::Normal
    } else {
        SwaptionMatrixRegime::ShiftedLognormal {
            shifts: (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| 0.021 + 0.0015 * i as f64 + 0.002 * j as f64)
                        .collect()
                })
                .collect(),
        }
    };
    let atm = DatedSwaptionVolMatrix::from_tenors(
        reference(),
        Dc::Act365Fixed,
        &Cal::target(),
        B::ModifiedFollowing,
        &[3, 12, 24].map(Period::Months),
        vec![Period::Months(6), Period::Years(2), Period::Years(4)],
        atm_vol,
        regime,
        false,
    )
    .unwrap();
    let planes = (0..5)
        .map(|k| {
            (0..2)
                .map(|i| (0..2).map(|j| q[i][j][k] - q[i][j][2]).collect())
                .collect()
        })
        .collect();
    DatedSwaptionSmileCube::new(
        atm,
        expiries(),
        tenors(),
        vec![-0.009, -0.004, 0., 0.006, 0.017],
        planes,
    )
    .unwrap()
}
fn markets<R>(
    shock: i32,
    run: impl FnOnce(&DatedSwapIndexMarket, &DatedSwapIndexMarket) -> R,
) -> R {
    let mk = |long| {
        let ib = Arc::new(RateIndex::euribor(Period::Months(if long { 6 } else { 3 })).unwrap());
        let h = IndexFixings::empty(&ib);
        let x = DatedSwapIndex::new(
            DatedSwapIndexTerms {
                family_name: if long { "Long" } else { "Short" }.into(),
                tenor: Period::Years(if long { 10 } else { 1 }),
                fixing_days: 2,
                fixing_calendar: Arc::new(Cal::target()),
                fixed_leg_tenor: Period::Months(if long { 12 } else { 6 }),
                fixed_leg_convention: B::ModifiedFollowing,
                fixed_leg_clock: if long { Dc::Act365Fixed } else { Dc::Act360 },
                ibor_index: ib,
                forecast: Default::default(),
            },
            vec![],
        )
        .unwrap();
        (
            x,
            h,
            FlatForwardCurve::new(
                reference(),
                (if long { 0.045 } else { 0.017 })
                    + (if shock != 2 {
                        0.
                    } else if long {
                        -0.003
                    } else {
                        0.002
                    }),
            ),
        )
    };
    let (a, ha, fa) = mk(false);
    let (b, hb, fb) = mk(true);
    let d = FlatForwardCurve::new(reference(), 0.024);
    let map = |ix, h, f| DatedSwapIndexMarket {
        index: ix,
        ibor: IndexMarket {
            as_of: reference(),
            history: h,
            forward: f,
            policy: Default::default(),
            curve_clock: &Dc::Act365Fixed,
        },
        discount: &d,
        discount_clock: &Dc::Act365Fixed,
        today: Default::default(),
    };
    run(&map(&a, &ha, &fa), &map(&b, &hb, &fb))
}
#[test]
fn cpp_fitted_parameters_and_held_out_smiles_move_on_independent_shocks() {
    for (normal, shock, vol) in [
        (false, 0, 0.19505655784288778),
        (false, 1, 0.1950698634819746),
        (false, 2, 0.19600701210242338),
        (true, 0, 0.006291994373140116),
        (true, 1, 0.00629327725604062),
    ] {
        markets(shock, |short, long| {
            let quotes = grid(normal, shock);
            let cfg = SabrCubeFit {
                guesses: vec![
                    SabrCubeGuess {
                        alpha: 0.075,
                        nu: 0.7,
                        rho: -0.3,
                    },
                    SabrCubeGuess {
                        alpha: 0.04,
                        nu: 0.4,
                        rho: 0.,
                    },
                ],
                ..Default::default()
            };
            let c = DatedSabrSwaptionCube::fit(&quotes, short, long, &cfg).unwrap();
            let section = c.smile_at_time(0.91, 1.1, true).unwrap();
            near(section.quote(0.029).unwrap().volatility, vol, 4e-8);
            // The 13m clone belongs to the *long* swap family, whereas the
            // calibrated cube interpolates already fitted 1y and 4y forwards.
            assert!(
                (section.forward - long.rate(expiries()[0], Period::Months(13)).unwrap()).abs()
                    > 0.02
            );
            if shock == 0 {
                let h = c.smile(expiries()[0], tenors()[0], true).unwrap();
                near(h.alpha, 0.039, 2e-8);
                near(h.nu, 0.34, 2e-7);
                near(h.rho, -0.18, 2e-7);
                for (&k, &q) in quotes
                    .strike_offsets()
                    .iter()
                    .zip(&QUOTES[usize::from(normal)][0][0])
                {
                    near(h.quote(h.forward + k).unwrap().volatility, q, 2e-10);
                }
            }
            if !normal && shock == 0 {
                let ex = Date::from_ymd(2025, 1, 28).unwrap();
                let swap = long.index.underlying_swap(ex, Period::Months(13)).unwrap();
                let o = DatedEuropeanSwaption::new(
                    swap,
                    ex,
                    0.038,
                    0.0015,
                    DatedSwaptionSettlement::ParYield(CashAnnuityModel::DiscountCurve),
                )
                .unwrap();
                let pv = o
                    .price(
                        &long.ibor,
                        long.discount,
                        long.discount_clock,
                        reference(),
                        &Dc::Act365Fixed,
                        false,
                        |q| {
                            c.quote_for_swaption(q, true)
                                .map_err(|_| DatedSwaptionError::InvalidValue)
                        },
                    )
                    .unwrap();
                near(pv.npv, 0.010694725069836706, 2e-10);
            }
            let wing = section.quote(ql_ad::Dual::<1>::variable(0.029, 0)).unwrap();
            let bump = 1e-6;
            near(
                wing.volatility.d[0],
                (section.quote(0.029 + bump).unwrap().volatility
                    - section.quote(0.029 - bump).unwrap().volatility)
                    / (2. * bump),
                3e-7,
            );
        });
    }
}
#[test]
fn cutoff_fit_quality_and_rank_are_checked() {
    markets(0, |s, l| {
        let quotes = grid(false, 1);
        let bad = SabrCubeFit {
            max_quote_error: 1e-9,
            ..Default::default()
        };
        assert!(matches!(
            DatedSabrSwaptionCube::fit(&quotes, s, l, &bad),
            Err(SabrCubeError::Calibration)
        ));
        let cut = SabrCubeFit {
            cutoff_shifted_strike: 0.05,
            ..Default::default()
        };
        assert!(matches!(
            DatedSabrSwaptionCube::fit(&quotes, s, l, &cut),
            Err(SabrCubeError::Unidentified)
        ));
        let x = DatedSwaptionSmileCube::new(
            quotes.atm_surface().clone(),
            expiries(),
            tenors(),
            vec![-0.009, 0., 0.015],
            vec![vec![vec![0.; 2]; 2]; 3],
        )
        .unwrap();
        assert!(matches!(
            DatedSabrSwaptionCube::fit(
                &x,
                s,
                l,
                &SabrCubeFit {
                    beta: 1.,
                    ..Default::default()
                }
            ),
            Err(SabrCubeError::Unidentified)
        ));
    });
}

#[test]
fn dense_sabr_keeps_sub_ulp_offsets_and_accepts_an_exact_atm_bracket_endpoint() {
    let shift = 1e16;
    let seed = SabrCubeGuess {
        alpha: 1e-16,
        nu: 0.4,
        rho: -0.35,
    };
    let cfg = SabrCubeFit {
        beta: 1.,
        guesses: vec![seed],
        optimizer_tolerance: 1e-27,
        max_quote_error: 2e-17,
        max_iterations: 1,
        ..Default::default()
    };
    let offsets = [-0.75, -0.5, 0., 0.5, 0.75];
    let vol = |d, k: f64, alpha| {
        DatedSabrSection {
            expiry_time: Dc::Act365Fixed.year_fraction(reference(), d, None, None),
            forward: 0.,
            alpha,
            beta: cfg.beta,
            nu: seed.nu,
            rho: seed.rho,
            model: OptionletModel::ShiftedLognormal { shift },
        }
        .quote(k)
        .unwrap()
        .volatility
    };
    // The raw smile uses the seed. Pick a separate ATM mark exactly
    // at the lower end of the first log-alpha bracket.
    let anchor = (seed.alpha.ln() - 0.1).exp();
    let mid = Period::Years(2);
    let atm = DatedSwaptionVolMatrix::new(
        reference(),
        Dc::Act365Fixed,
        expiries(),
        vec![tenors()[0], mid, tenors()[1]],
        expiries()
            .into_iter()
            .map(|d| vec![vol(d, 0., anchor); 3])
            .collect(),
        SwaptionMatrixRegime::ShiftedLognormal {
            shifts: vec![vec![shift; 3]; 2],
        },
        false,
    )
    .unwrap();
    let spreads = offsets
        .iter()
        .map(|&k| {
            expiries()
                .into_iter()
                .map(|d| vec![vol(d, k, seed.alpha) - vol(d, 0., anchor); 2])
                .collect()
        })
        .collect();
    let quotes =
        DatedSwaptionSmileCube::new(atm, expiries(), tenors(), offsets.to_vec(), spreads).unwrap();
    markets(0, |s, l| {
        for (mode, alpha) in [
            (
                SabrDenseFill::MarketSpreads { anchor_atm: false },
                seed.alpha,
            ),
            (SabrDenseFill::FittedSmiles, seed.alpha),
            (SabrDenseFill::MarketSpreads { anchor_atm: true }, anchor),
        ] {
            let dense = DatedSabrSwaptionCube::fit_dense(&quotes, s, l, &cfg, mode).unwrap();
            for d in expiries() {
                let node = dense.smile(d, mid, false).unwrap();
                for k in [-0.6, 0., 0.6] {
                    let q = node.quote(node.forward + k).unwrap().volatility;
                    near(q / vol(d, k, alpha), 1., 1e-11);
                }
            }
        }
    });
}

#[test]
fn dense_refinement_and_single_pass_atm_lock_are_distinct_quote_conventions() {
    markets(0, |s, l| {
        let quotes = dense_grid(false, 0);
        let date = Date::from_ymd(2025, 2, 28).unwrap();
        let cfg = SabrCubeFit {
            max_quote_error: 0.0006,
            ..Default::default()
        };
        let market = quotes.atm_surface().quote(date, 2., 0.029, false).unwrap();
        near(market.volatility, 0.206, 1e-15);
        for (mode, atm, off) in [
            (
                SabrDenseFill::FittedSmiles,
                0.20603120612195153,
                0.18691140584103638,
            ),
            (
                SabrDenseFill::MarketSpreads { anchor_atm: false },
                0.20623174544529735,
                0.18702112193794498,
            ),
            (
                SabrDenseFill::MarketSpreads { anchor_atm: true },
                0.206,
                0.18692729728437055,
            ),
        ] {
            let dense = DatedSabrSwaptionCube::fit_dense(&quotes, s, l, &cfg, mode).unwrap();
            assert_eq!(dense.expiries().len() * dense.tenors().len(), 16);
            let node = dense.smile(date, Period::Years(2), false).unwrap();
            near(node.forward, 0.04578480201650841, 1e-14);
            near(node.quote(node.forward).unwrap().volatility, atm, 2e-8);
            near(
                dense
                    .smile_at_time(0.91, 1.1, false)
                    .unwrap()
                    .quote(0.029)
                    .unwrap()
                    .volatility,
                off,
                2e-8,
            );
        }
    });
}

#[test]
fn dense_normal_wings_recalibrate_on_market_or_discounted_forward_changes() {
    for (shock, vol) in [
        (0, 0.006729520671833432),
        (1, 0.006779802519822412),
        (2, 0.00653246593657365),
    ] {
        markets(shock, |s, l| {
            let cube = dense_grid(true, shock);
            let model = DatedSabrSwaptionCube::fit_dense(
                &cube,
                s,
                l,
                &SabrCubeFit::default(),
                SabrDenseFill::MarketSpreads { anchor_atm: true },
            )
            .unwrap();
            near(
                model
                    .smile_at_time(0.91, 1.1, true)
                    .unwrap()
                    .quote(0.029)
                    .unwrap()
                    .volatility,
                vol,
                1e-9,
            );
        });
    }
    markets(0, |s, l| {
        let q = dense_grid(false, 0);
        let unsupported = DatedSwaptionSmileCube::new(
            q.atm_surface().clone(),
            expiries(),
            vec![Period::Years(1), Period::Years(3)],
            vec![-0.01, 0., 0.01],
            vec![vec![vec![0.; 2]; 2]; 3],
        )
        .unwrap();
        assert!(matches!(
            DatedSabrSwaptionCube::fit_dense(
                &unsupported,
                s,
                l,
                &SabrCubeFit::default(),
                SabrDenseFill::FittedSmiles
            ),
            Err(SabrCubeError::InvalidInput)
        ));
    });
}

#[test]
fn dated_sabr_section_and_cube_quote_roll_back_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let bad_k = TapeScope::with_active(|t| t.input(-0.05));
    let before = TapeScope::with_active(|t| t.len());
    let sec = DatedSabrSection {
        expiry_time: 1.0,
        forward: 0.03,
        alpha: 0.2,
        beta: 0.5,
        nu: 0.4,
        rho: -0.2,
        model: OptionletModel::ShiftedLognormal { shift: 0.01 },
    };
    assert!(matches!(sec.quote(bad_k), Err(SabrCubeError::InvalidInput)));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    markets(0, |s, l| {
        let q = dense_grid(false, 0);
        let cfg = SabrCubeFit {
            max_quote_error: 0.0006,
            ..Default::default()
        };
        let cube =
            DatedSabrSwaptionCube::fit_dense(&q, s, l, &cfg, SabrDenseFill::FittedSmiles).unwrap();
        let before_cube = TapeScope::with_active(|t| t.len());
        let query = SwaptionVolQuery {
            exercise: expiries()[0],
            forward: TapeVar::from_f64(0.03),
            swap_length: 2.0,
            strike: bad_k,
        };
        assert!(matches!(
            cube.quote_for_swaption(query, false),
            Err(SabrCubeError::InvalidInput)
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before_cube);
    });
    drop(guard.stop());
}
