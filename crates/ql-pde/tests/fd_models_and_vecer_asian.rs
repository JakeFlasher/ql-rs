use ql_models::{BatesParams, CosHestonEngine, HestonParams};
use ql_pde::{
    AdiScheme, AsianAveragingSchedule, AsianStrikeType, Basket2dPayoff, Fd1dScheme,
    Fd2dBlackScholesSpec, FdBatesVanillaSpec, FdCevVanillaSpec, FdCirVanillaSpec, FdExerciseStyle,
    FdSabrVanillaSpec, FdShoutSpec, PdeError, VecerAsianSpec, analytic_2d_max_rainbow,
    analytic_2d_min_rainbow, analytic_cev_vanilla, analytic_margrabe_exchange,
    price_fd_2d_black_scholes, price_fd_bates_vanilla, price_fd_black_scholes_asian,
    price_fd_black_scholes_shout, price_fd_cev_vanilla, price_fd_cir_vanilla,
    price_fd_sabr_vanilla, price_vecer_asian,
};
use ql_vol::{
    TwoAssetIntegration, TwoAssetLaw, TwoAssetModel, black_scholes_price, implied_black_vol,
};

#[test]
fn fd_engines_reject_unrepresentable_grids_and_fixing_counts() {
    let large = usize::MAX;
    for result in [
        price_fd_cev_vanilla(&FdCevVanillaSpec {
            nx: large,
            ..Default::default()
        }),
        price_fd_cir_vanilla(&FdCirVanillaSpec {
            nr: large,
            ..Default::default()
        }),
        price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            nf: large,
            ..Default::default()
        }),
        price_fd_bates_vanilla(&FdBatesVanillaSpec {
            nv: large,
            ..Default::default()
        }),
        price_fd_bates_vanilla(&FdBatesVanillaSpec {
            gh_order: large,
            ..Default::default()
        }),
        price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
            nx2: large,
            ..Default::default()
        }),
        price_fd_black_scholes_shout(&FdShoutSpec {
            nt: large,
            ..Default::default()
        }),
    ] {
        assert_eq!(result, Err(PdeError::InvalidGrid));
    }
    assert_eq!(
        price_vecer_asian(&VecerAsianSpec {
            nz: large,
            ..Default::default()
        }),
        Err(PdeError::InvalidGrid)
    );
    assert!(matches!(
        price_vecer_asian(&VecerAsianSpec {
            averaging: AsianAveragingSchedule::Discrete {
                fixing_times: vec![0.5],
                running_accumulator: 100.0,
                past_fixings: large,
            },
            ..Default::default()
        }),
        Err(PdeError::InvalidParameters(_))
    ));
}

#[test]
fn fd_vanilla_deltas_at_expiry_match_signed_intrinsic() {
    for (strike, is_call, delta) in [(90., true, 1.), (110., false, -1.), (100., true, 0.)] {
        let expected = price_fd_cev_vanilla(&FdCevVanillaSpec {
            f0: 100.,
            strike,
            is_call,
            expiry: 0.,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(expected.delta, delta);
        for value in [
            price_fd_cir_vanilla(&FdCirVanillaSpec {
                spot: 100.,
                strike,
                is_call,
                expiry: 0.,
                ..Default::default()
            }),
            price_fd_sabr_vanilla(&FdSabrVanillaSpec {
                f0: 100.,
                strike,
                is_call,
                expiry: 0.,
                ..Default::default()
            }),
            price_fd_bates_vanilla(&FdBatesVanillaSpec {
                spot: 100.,
                strike,
                is_call,
                expiry: 0.,
                ..Default::default()
            }),
            price_fd_black_scholes_shout(&FdShoutSpec {
                spot: 100.,
                strike,
                is_call,
                expiry: 0.,
                ..Default::default()
            }),
        ] {
            assert_eq!(value, Ok(expected));
        }
    }
}

#[test]
fn fd_prices_scale_with_the_units_of_spot_and_strike() {
    let normalized_prices = |spot| {
        let cev = price_fd_cev_vanilla(&FdCevVanillaSpec {
            f0: spot,
            strike: spot,
            beta: 1.0,
            nx: 81,
            nt: 40,
            ..Default::default()
        })
        .unwrap();
        let sabr = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            f0: spot,
            strike: spot,
            beta: 1.0,
            alpha: 0.25,
            nu: 0.0,
            nf: 81,
            na: 11,
            nt: 40,
            ..Default::default()
        })
        .unwrap();
        let asian = price_vecer_asian(&VecerAsianSpec {
            spot,
            strike_type: AsianStrikeType::AveragePrice { strike: spot },
            exercise: FdExerciseStyle::American,
            nz: 61,
            nt: 60,
            ..Default::default()
        })
        .unwrap();
        [cev.price / spot, sabr.price / spot, asian.price / spot]
    };
    for (small, reference) in normalized_prices(1e-15)
        .into_iter()
        .zip(normalized_prices(100.0))
    {
        assert!(
            reference > 0.0 && (small - reference).abs() < 1e-10,
            "{small} vs {reference}"
        );
    }
}

#[test]
fn vecer_expiry_uses_the_fixing_today_and_reports_the_signed_state() {
    let spec = VecerAsianSpec {
        expiry: 0.,
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: vec![0.],
            running_accumulator: 80.,
            past_fixings: 1,
        },
        ..Default::default()
    };
    for (strike, is_call, price, delta, z0) in [
        (80., true, 10., 0.5, 0.1),
        (100., false, 10., -0.5, -0.1),
        (90., true, 0., 0., 0.),
    ] {
        let value = price_vecer_asian(&VecerAsianSpec {
            strike_type: AsianStrikeType::AveragePrice { strike },
            is_call,
            ..spec.clone()
        })
        .unwrap();
        assert_eq!((value.price, value.delta, value.gamma), (price, delta, 0.));
        assert_eq!((value.vecer_z0, value.expected_average), (z0, 90.));
    }
    let floating = price_fd_black_scholes_asian(&VecerAsianSpec {
        strike_type: AsianStrikeType::AverageStrike { strike_gearing: 1. },
        ..spec
    })
    .unwrap();
    assert_eq!(
        (floating.price, floating.delta, floating.gamma),
        (10., 0.5, 0.)
    );
    assert_eq!(floating.vecer_z0, 0.9);
}

#[test]
fn vecer_checked_report_rejects_nonfinite_outputs() {
    for rate in [-750., 750.] {
        let value = price_vecer_asian(&VecerAsianSpec {
            rate,
            div: rate,
            ..Default::default()
        });
        assert!(matches!(value, Err(PdeError::SolverFailed(_))), "{value:?}");
    }
}

#[test]
fn vecer_preserves_the_requested_rollback_in_narrow_and_wide_markets() {
    for scheme in [
        Fd1dScheme::TrBdf2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    ] {
        let spec = VecerAsianSpec {
            rate: 0.,
            div: 0.,
            scheme,
            ..Default::default()
        };
        for sigma in [1e-6, 1e-12] {
            let value = price_vecer_asian(&VecerAsianSpec {
                sigma,
                ..spec.clone()
            })
            .unwrap();
            let expected = 100. * sigma / (6. * std::f64::consts::PI).sqrt();
            let gamma = (3. / std::f64::consts::TAU).sqrt() / (100. * sigma);
            assert!((value.price / expected - 1.).abs() < 5e-4, "{value:?}");
            assert!((value.gamma / gamma - 1.).abs() < 5e-3);
            assert!((value.delta - 0.5).abs() < 5e-4);
        }
        let wide = VecerAsianSpec { sigma: 16., ..spec };
        let call = price_vecer_asian(&wide).unwrap();
        let put = price_vecer_asian(&VecerAsianSpec {
            is_call: false,
            ..wide
        })
        .unwrap();
        // Dufresne limit, finite-horizon residual below 2e-13 in price.
        assert!((call.price - 95.87600330517965).abs() < 0.005, "{call:?}");
        assert!((put.price - call.price).abs() < 1e-12);
        assert!((call.delta - put.delta - 1.).abs() < 1e-12);
        assert!((call.gamma - put.gamma).abs() < 1e-12);
        // By convexity the price is bounded by the integrated vanilla
        // calls with payment deferred to expiry (0.0012057094555).
        let far = price_vecer_asian(&VecerAsianSpec {
            rate: -0.8,
            sigma: 1.8,
            strike_type: AsianStrikeType::AveragePrice { strike: 100_000. },
            scheme,
            ..Default::default()
        })
        .unwrap();
        assert!(far.price > 0. && far.price < 0.001206, "{far:?}");
    }
}

#[test]
fn vecer_uses_each_fixing_once_near_a_grid_knot() {
    let near_today = price_vecer_asian(&VecerAsianSpec {
        rate: 0.,
        nz: 61,
        nt: 60,
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: vec![4e-14, 1.],
            running_accumulator: 0.,
            past_fixings: 0,
        },
        ..Default::default()
    })
    .unwrap();
    assert_eq!(near_today.expected_average, 100.);
    for exercise in [
        FdExerciseStyle::European,
        FdExerciseStyle::Bermudan(vec![1.0]),
    ] {
        let price = |offset| {
            price_vecer_asian(&VecerAsianSpec {
                rate: 0.02,
                sigma: 0.2,
                nz: 61,
                nt: 60,
                exercise: exercise.clone(),
                averaging: AsianAveragingSchedule::Discrete {
                    fixing_times: vec![0.5 + offset, 1.0],
                    running_accumulator: 130.0,
                    past_fixings: 1,
                },
                ..Default::default()
            })
            .unwrap()
            .price
        };
        let reference = price(0.0);
        for offset in [5e-13, 5e-12] {
            let actual = price(offset);
            assert!(
                (actual - reference).abs() < 1e-7,
                "{exercise:?} {actual} vs {reference}"
            );
        }
    }
}

#[test]
fn bermudan_exercise_cannot_see_a_later_asian_fixing() {
    let price = |exercise| {
        price_vecer_asian(&VecerAsianSpec {
            rate: 0.1,
            sigma: 0.2,
            is_call: false,
            nz: 61,
            nt: 60,
            strike_type: AsianStrikeType::AveragePrice { strike: 120. },
            exercise: FdExerciseStyle::Bermudan(vec![exercise]),
            averaging: AsianAveragingSchedule::Discrete {
                fixing_times: vec![0.5, 1.],
                running_accumulator: 0.,
                past_fixings: 0,
            },
            ..Default::default()
        })
        .unwrap()
        .price
    };
    let before = price(0.5 - 1e-8);
    let at = price(0.5);
    assert!(at > before + 1.);
    for gap in [1e-11, 5e-13, f64::EPSILON] {
        assert!((price(0.5 - gap) - before).abs() < 1e-7);
        assert!((price(0.5 + gap) - at).abs() < 1e-7);
    }
}

#[test]
fn vecer_single_fixing_on_a_short_step_matches_black_scholes() {
    let expiry = 1.0 / 365.0;
    for scheme in [
        Fd1dScheme::TrBdf2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    ] {
        for fixing in [0.5 * expiry, expiry] {
            let spec = VecerAsianSpec {
                rate: 0.0,
                expiry,
                scheme,
                nz: 501,
                nt: 120,
                averaging: AsianAveragingSchedule::Discrete {
                    fixing_times: vec![fixing],
                    running_accumulator: 0.0,
                    past_fixings: 0,
                },
                ..Default::default()
            };
            let price = price_vecer_asian(&spec).unwrap().price;
            let exact = black_scholes_price(spec.spot, 100.0, spec.sigma, fixing, 0.0, 0.0, true);
            assert!(
                (price - exact).abs() < 1e-4,
                "{scheme:?} fixing={fixing}, {price} vs {exact}"
            );
        }
    }
}

#[test]
fn fd_cev_matches_analytic_cev_and_bsm_and_respects_early_exercise() {
    // QuantLib fdcev.cpp testFdmCevOp across negative, sub-linear, lognormal, and super-linear beta!
    let f0 = 2.1;
    let strike = 2.3;
    let alpha = 0.75;
    let rate = 0.15;
    let expiry = 1.0;

    for &beta in &[-2.0, -0.5, 0.45, 0.6, 0.9, 1.0, 1.45] {
        for &is_call in &[true, false] {
            let exact =
                analytic_cev_vanilla(f0, strike, alpha, beta, rate, expiry, is_call).unwrap();
            let fd_trbdf2 = price_fd_cev_vanilla(&FdCevVanillaSpec {
                f0,
                strike,
                alpha,
                beta,
                rate,
                carry_rate: 0.0,
                expiry,
                is_call,
                exercise: FdExerciseStyle::European,
                scheme: Fd1dScheme::TrBdf2,
                nx: 501,
                nt: 100,
            })
            .unwrap();
            assert!(
                (fd_trbdf2.price - exact).abs() < 4e-3,
                "beta={beta}, call={is_call}: fd={}, exact={exact}",
                fd_trbdf2.price
            );

            let eps = 1e-4 * f0;
            let exact_delta =
                (analytic_cev_vanilla(f0 + eps, strike, alpha, beta, rate, expiry, is_call)
                    .unwrap()
                    - analytic_cev_vanilla(f0 - eps, strike, alpha, beta, rate, expiry, is_call)
                        .unwrap())
                    / (2.0 * eps);
            assert!(
                (fd_trbdf2.delta - exact_delta).abs() < 6e-3,
                "beta={beta}, call={is_call}: fd_delta={}, exact_delta={exact_delta}",
                fd_trbdf2.delta
            );
        }
    }

    // Crank-Nicolson + Rannacher also matches TrBDF2 & Black-Scholes at beta = 1:
    let cn_bsm = price_fd_cev_vanilla(&FdCevVanillaSpec {
        f0: 100.0,
        strike: 100.0,
        alpha: 0.25,
        beta: 1.0,
        rate: 0.05,
        carry_rate: 0.03,
        expiry: 1.0,
        is_call: false,
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        nx: 351,
        nt: 100,
    })
    .unwrap();
    let bs_put = black_scholes_price(100.0, 100.0, 0.25, 1.0, 0.05, 0.02, false);
    assert!((cn_bsm.price - bs_put).abs() < 2e-3);

    // American >= Bermudan >= European under CEV put (rate = 0.10):
    let base = FdCevVanillaSpec {
        f0: 100.0,
        strike: 105.0,
        alpha: 2.0,
        beta: 0.5,
        rate: 0.10,
        carry_rate: 0.0,
        expiry: 1.0,
        is_call: false,
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nx: 301,
        nt: 100,
    };
    let eur = price_fd_cev_vanilla(&base).unwrap().price;
    let berm = price_fd_cev_vanilla(&FdCevVanillaSpec {
        exercise: FdExerciseStyle::Bermudan(vec![0.25, 0.5, 0.75, 1.0]),
        ..base.clone()
    })
    .unwrap()
    .price;
    let amer = price_fd_cev_vanilla(&FdCevVanillaSpec {
        exercise: FdExerciseStyle::American,
        ..base
    })
    .unwrap()
    .price;
    assert!(amer >= berm - 1e-10 && berm > eur + 0.1);
}

#[test]
fn fd_cir_prices_the_quantlib_fixture_with_the_cir_diffusion() {
    // Same inputs as QuantLib fdcir.cpp. Its 4.275 uses sigma_r² r Vrr
    // and 2 rho sigma_s sigma_r Vxr in fdmcirop.cpp. The CIR law has
    // half that rate diffusion and rho sigma_s sigma_r sqrt(r) Vxr.
    let spec = FdCirVanillaSpec {
        spot: 36.0,
        strike: 40.0,
        sigma_s: 0.20,
        div: 0.0,
        r0: 0.06,
        kappa_r: 1.2188 + 0.02438 * (-0.5726),
        theta_r: (0.0183 * 1.2188) / (1.2188 + 0.02438 * (-0.5726)),
        sigma_r: 0.02438,
        rho: 0.00789,
        expiry: 1.0,
        is_call: false,
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::HundsdorferVerwer,
        nx: 121,
        nr: 41,
        nt: 60,
        rannacher_steps: 2,
    };
    let eur = price_fd_cir_vanilla(&spec).unwrap();
    // Discounted stock Fourier inversion with an independent rate PDE.
    // 680 -> 920 rate nodes gave 4.27017275 -> 4.27017413.
    let target = 4.270174;
    let refined = price_fd_cir_vanilla(&FdCirVanillaSpec {
        nx: 221,
        nr: 91,
        nt: 120,
        ..spec.clone()
    })
    .unwrap();
    assert!((eur.price - target).abs() < 6e-4, "{eur:?}");
    assert!((refined.price - target).abs() < 1.5e-4, "{refined:?}");
    assert!((refined.price - target).abs() < (eur.price - target).abs());

    let amer = price_fd_cir_vanilla(&FdCirVanillaSpec {
        exercise: FdExerciseStyle::American,
        ..spec
    })
    .unwrap();
    assert!(amer.price > eur.price + 0.15);
}

#[test]
fn fd_sabr_matches_cev_limit_hagan_sabr_and_benchop_slv() {
    // 1. Trivial nu -> 0 SABR matches AnalyticCEVEngine to < 5e-5 (QuantLib fdsabr.cpp testFdmSabrCevPricing):
    for &beta in &[0.1, 0.9] {
        for &strike in &[0.9, 1.5] {
            for &is_call in &[true, false] {
                let sabr = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
                    f0: 1.2,
                    strike,
                    alpha: 0.35,
                    beta,
                    nu: 1e-4,
                    rho: 0.25,
                    rate: 0.05,
                    expiry: 1.0,
                    is_call,
                    exercise: FdExerciseStyle::European,
                    scheme: AdiScheme::HundsdorferVerwer,
                    nf: 401,
                    na: 5,
                    nt: 80,
                    rannacher_steps: 2,
                })
                .unwrap();
                let cev =
                    analytic_cev_vanilla(1.2, strike, 0.35, beta, 0.05, 1.0, is_call).unwrap();
                assert!(
                    (sabr.price - cev).abs() < 6e-5,
                    "beta={beta}, K={strike}, call={is_call}: sabr={}, cev={cev}",
                    sabr.price
                );
            }
        }
    }

    // 2. Hagan lognormal SABR implied volatility agreement (QuantLib fdsabr.cpp testFdmSabrVsVolApproximation):
    let f0 = 100.0;
    let alpha = 0.35;
    let beta = 0.85;
    let nu = 0.75;
    let rho = 0.85;
    let t = 0.5;
    let r = 0.05;
    let hagan_iv = |k: f64| -> f64 {
        let fk = (f0 * k).powf(0.5 * (1.0 - beta));
        let log_fk = (f0 / k).ln();
        let z = (nu / alpha) * fk * log_fk;
        let z_over_x = if z.abs() < 1e-7 {
            1.0
        } else {
            let x = (((1.0 - 2.0 * rho * z + z * z).sqrt() + z - rho) / (1.0 - rho)).ln();
            z / x
        };
        let omb = 1.0 - beta;
        let denom =
            fk * (1.0 + omb * omb / 24.0 * log_fk * log_fk + omb.powi(4) / 1920.0 * log_fk.powi(4));
        let corr = 1.0
            + t * (omb * omb / 24.0 * alpha * alpha / (fk * fk)
                + 0.25 * rho * beta * nu * alpha / fk
                + (2.0 - 3.0 * rho * rho) / 24.0 * nu * nu);
        (alpha / denom) * z_over_x * corr
    };
    for &k in &[90.0, 100.0, 110.0] {
        let call = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            f0,
            strike: k,
            alpha,
            beta,
            nu,
            rho,
            rate: r,
            expiry: t,
            is_call: true,
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::HundsdorferVerwer,
            nf: 221,
            na: 51,
            nt: 40,
            rannacher_steps: 2,
        })
        .unwrap();
        let put = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            f0,
            strike: k,
            alpha,
            beta,
            nu,
            rho,
            rate: r,
            expiry: t,
            is_call: false,
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::HundsdorferVerwer,
            nf: 221,
            na: 51,
            nt: 40,
            rannacher_steps: 2,
        })
        .unwrap();
        // Forward put-call parity:
        let parity_err = ((call.price - put.price) - (-r * t).exp() * (f0 - k)).abs();
        assert!(parity_err < 2e-3, "SABR parity err at K={k}: {parity_err}");

        let fdm_iv = implied_black_vol(f0, k, t, call.price * (r * t).exp(), true).unwrap();
        let h_iv = hagan_iv(k);
        assert!(
            (fdm_iv - h_iv).abs() < 2.5e-3,
            "K={k}: fdm_iv={fdm_iv}, hagan_iv={h_iv}"
        );
    }

    // 3. BENCHOP-SLV exact reference problem (QuantLib fdsabr.cpp testBenchOpSabrCase):
    let t_bench = 2.0_f64;
    let f0_b = 0.5;
    let expected_b = [
        0.221_383_196_830_866,
        0.193_836_689_413_803,
        0.166_240_814_653_231,
    ];
    let strikes_b = [
        f0_b * (-0.1 * t_bench.sqrt()).exp(),
        f0_b,
        f0_b * (0.1 * t_bench.sqrt()).exp(),
    ];
    for (k, exp_px) in strikes_b.into_iter().zip(expected_b) {
        let val = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            f0: f0_b,
            strike: k,
            alpha: 0.5,
            beta: 0.5,
            nu: 0.4,
            rho: 0.0,
            rate: 0.0,
            expiry: t_bench,
            is_call: true,
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::HundsdorferVerwer,
            nf: 501,
            na: 35,
            nt: 30,
            rannacher_steps: 2,
        })
        .unwrap();
        assert!(
            (val.price - exp_px).abs() < 2.5e-4,
            "BENCHOP SABR K={k}: got {}, expected {exp_px}",
            val.price
        );
    }

    // 4. American SABR >= European SABR (with positive discounting r = 0.06):
    let eur_put = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
        f0: 100.0,
        strike: 105.0,
        alpha: 2.2,
        beta: 0.5,
        nu: 0.5,
        rho: -0.4,
        rate: 0.06,
        expiry: 1.0,
        is_call: false,
        exercise: FdExerciseStyle::European,
        nf: 201,
        na: 35,
        nt: 40,
        ..FdSabrVanillaSpec::default()
    })
    .unwrap();
    let am_put = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
        f0: 100.0,
        strike: 105.0,
        alpha: 2.2,
        beta: 0.5,
        nu: 0.5,
        rho: -0.4,
        rate: 0.06,
        expiry: 1.0,
        is_call: false,
        exercise: FdExerciseStyle::American,
        nf: 201,
        na: 35,
        nt: 40,
        ..FdSabrVanillaSpec::default()
    })
    .unwrap();
    assert!(am_put.price > eur_put.price + 0.15);
}

#[test]
fn fd_bates_matches_bates_cos_and_american_exceeds_european() {
    let bates = BatesParams {
        heston: HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.30,
            rho: -0.65,
        },
        lambda: 0.8,
        mu_j: -0.12,
        sigma_j: 0.18,
    };
    let cos = CosHestonEngine {
        n_terms: 256,
        l_trunc: 14.0,
    };

    for &(strike, is_call) in &[(85.0, false), (100.0, true), (100.0, false), (115.0, true)] {
        let fd = price_fd_bates_vanilla(&FdBatesVanillaSpec {
            spot: 100.0,
            strike,
            rate: 0.05,
            div: 0.01,
            params: bates,
            expiry: 1.0,
            is_call,
            exercise: FdExerciseStyle::European,
            scheme: AdiScheme::ModifiedCraigSneyd,
            nx: 161,
            nv: 45,
            nt: 70,
            rannacher_steps: 2,
            gh_order: 28,
            pide_iters: 2,
        })
        .unwrap();
        let exact = cos.price_bates(&bates, 100.0, strike, 0.05, 0.01, 1.0, is_call);
        assert!(
            (fd.price - exact).abs() < 2.5e-2,
            "Bates K={strike}, call={is_call}: fd={}, cos={exact}",
            fd.price
        );
    }

    // American >= Bermudan >= European for Bates Put:
    let base_put = FdBatesVanillaSpec {
        spot: 100.0,
        strike: 105.0,
        rate: 0.06,
        div: 0.01,
        params: bates,
        expiry: 1.0,
        is_call: false,
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::ModifiedCraigSneyd,
        nx: 131,
        nv: 35,
        nt: 60,
        rannacher_steps: 2,
        gh_order: 24,
        pide_iters: 2,
    };
    let eur = price_fd_bates_vanilla(&base_put).unwrap().price;
    let berm = price_fd_bates_vanilla(&FdBatesVanillaSpec {
        exercise: FdExerciseStyle::Bermudan(vec![0.25, 0.5, 0.75, 1.0]),
        ..base_put.clone()
    })
    .unwrap()
    .price;
    let amer = price_fd_bates_vanilla(&FdBatesVanillaSpec {
        exercise: FdExerciseStyle::American,
        ..base_put
    })
    .unwrap()
    .price;
    assert!(
        amer >= berm - 1e-10 && berm > eur + 0.25,
        "Bates early exercise ordering failed: amer={amer}, berm={berm}, eur={eur}"
    );
}

#[test]
fn fd_2d_black_scholes_matches_stulz_margrabe_two_asset_and_quantlib() {
    let (s1, s2) = (100.0, 95.0);
    let (r, q1, q2) = (0.05, 0.02, 0.01);
    let (sig1, sig2, rho) = (0.20, 0.25, 0.50);
    let t = 1.0;

    // 1. Margrabe Exchange Option:
    let exch_exact =
        analytic_margrabe_exchange(s1, s2, 1.0, 1.0, q1, q2, sig1, sig2, rho, t).unwrap();
    let exch_fd = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        spot1: s1,
        spot2: s2,
        q1,
        q2,
        sigma1: sig1,
        sigma2: sig2,
        rho,
        rate: r,
        expiry: t,
        payoff: Basket2dPayoff::Exchange { a1: 1.0, a2: 1.0 },
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::HundsdorferVerwer,
        nx1: 111,
        nx2: 111,
        nt: 60,
        rannacher_steps: 2,
    })
    .unwrap();
    assert!((exch_fd.price - exch_exact).abs() < 1.5e-2);

    // 2. Spread Call (K = 5.0) vs exact TwoAssetLaw & C++ QuantLib Fd2dBlackScholesVanillaEngine (8.284195):
    let law = TwoAssetLaw {
        means: [s1 * ((r - q1) * t).exp(), s2 * ((r - q2) * t).exp()],
        annual_vols: [sig1, sig2],
        weights: [1.0, -1.0],
        spread: 0.0,
        expiry: t,
        correlation: rho,
        model: TwoAssetModel::ShiftedLognormal { shifts: [0.0, 0.0] },
    };
    let spread_exact = (-r * t).exp()
        * law
            .price(5.0, true, true, TwoAssetIntegration::default())
            .unwrap()
            .option_rate;
    let spread_fd = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        spot1: s1,
        spot2: s2,
        q1,
        q2,
        sigma1: sig1,
        sigma2: sig2,
        rho,
        rate: r,
        expiry: t,
        payoff: Basket2dPayoff::Spread {
            strike: 5.0,
            is_call: true,
        },
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::HundsdorferVerwer,
        nx1: 111,
        nx2: 111,
        nt: 60,
        rannacher_steps: 2,
    })
    .unwrap();
    assert!((spread_fd.price - spread_exact).abs() < 1.5e-2);
    assert!((spread_fd.price - 8.284_195_040_029).abs() < 2e-2);

    // 3. Stulz Max-Rainbow Call & Min-Rainbow Put (European + American vs C++ QuantLib 13.877088 / 12.217590 / 12.661566):
    let max_call_exact =
        analytic_2d_max_rainbow(s1, s2, 100.0, r, q1, q2, sig1, sig2, rho, t, true).unwrap();
    let max_call_fd = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        spot1: s1,
        spot2: s2,
        q1,
        q2,
        sigma1: sig1,
        sigma2: sig2,
        rho,
        rate: r,
        expiry: t,
        payoff: Basket2dPayoff::MaxRainbow {
            strike: 100.0,
            is_call: true,
        },
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::HundsdorferVerwer,
        nx1: 111,
        nx2: 111,
        nt: 60,
        rannacher_steps: 2,
    })
    .unwrap();
    assert!(
        (max_call_fd.price - max_call_exact).abs() < 1.5e-2,
        "max_call_fd={} vs max_call_exact={max_call_exact}",
        max_call_fd.price
    );

    let min_put_exact =
        analytic_2d_min_rainbow(s1, s2, 100.0, r, q1, q2, sig1, sig2, rho, t, false).unwrap();
    let min_put_eur = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        spot1: s1,
        spot2: s2,
        q1,
        q2,
        sigma1: sig1,
        sigma2: sig2,
        rho,
        rate: r,
        expiry: t,
        payoff: Basket2dPayoff::MinRainbow {
            strike: 100.0,
            is_call: false,
        },
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::HundsdorferVerwer,
        nx1: 111,
        nx2: 111,
        nt: 60,
        rannacher_steps: 2,
    })
    .unwrap();
    let min_put_am = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        spot1: s1,
        spot2: s2,
        q1,
        q2,
        sigma1: sig1,
        sigma2: sig2,
        rho,
        rate: r,
        expiry: t,
        payoff: Basket2dPayoff::MinRainbow {
            strike: 100.0,
            is_call: false,
        },
        exercise: FdExerciseStyle::American,
        scheme: AdiScheme::HundsdorferVerwer,
        nx1: 111,
        nx2: 111,
        nt: 60,
        rannacher_steps: 2,
    })
    .unwrap();
    assert!((min_put_eur.price - min_put_exact).abs() < 1.5e-2);
    assert!((min_put_am.price - 12.661_566_308_246).abs() < 2.5e-2);
    assert!(min_put_am.price > min_put_eur.price + 0.40);

    // 4. Arithmetic Basket Call vs exact TwoAssetLaw:
    let basket_law = TwoAssetLaw {
        means: [s1 * ((r - q1) * t).exp(), s2 * ((r - q2) * t).exp()],
        annual_vols: [sig1, sig2],
        weights: [0.5, 0.5],
        spread: 0.0,
        expiry: t,
        correlation: rho,
        model: TwoAssetModel::ShiftedLognormal { shifts: [0.0, 0.0] },
    };
    let basket_exact = (-r * t).exp()
        * basket_law
            .price(98.0, true, true, TwoAssetIntegration::default())
            .unwrap()
            .option_rate;
    let basket_fd = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        spot1: s1,
        spot2: s2,
        q1,
        q2,
        sigma1: sig1,
        sigma2: sig2,
        rho,
        rate: r,
        expiry: t,
        payoff: Basket2dPayoff::ArithmeticBasket {
            w1: 0.5,
            w2: 0.5,
            strike: 98.0,
            is_call: true,
        },
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::HundsdorferVerwer,
        nx1: 101,
        nx2: 101,
        nt: 60,
        rannacher_steps: 2,
    })
    .unwrap();
    assert!((basket_fd.price - basket_exact).abs() < 1.5e-2);
}

#[test]
fn fd_shout_can_lock_the_cum_dividend_spot_at_expiry() {
    let spec = FdShoutSpec {
        spot: 110.,
        strike: 100.,
        rate: 0.07,
        div: 0.03,
        sigma: 0.20,
        expiry: 1.,
        exercise: FdExerciseStyle::Bermudan(vec![1.]),
        cash_dividends: vec![(1., 15.)],
        ..Default::default()
    };
    let residual = spec.spot - 15. * (-0.04_f64).exp();
    for (is_call, strike) in [(true, 85.), (false, 100.)] {
        let value = price_fd_black_scholes_shout(&FdShoutSpec {
            is_call,
            ..spec.clone()
        })
        .unwrap();
        // A call can lock residual + 15 immediately before the dividend.
        // A put can retain the ordinary ex-dividend payoff.
        let expected = black_scholes_price(residual, strike, 0.20, 1., 0.07, 0.03, is_call);
        assert!(
            (value.price - expected).abs() < 0.01,
            "{value:?} vs {expected}"
        );
        let now = price_fd_black_scholes_shout(&FdShoutSpec {
            is_call,
            expiry: 0.,
            exercise: FdExerciseStyle::Bermudan(vec![0.]),
            cash_dividends: vec![(0., 15.)],
            ..spec.clone()
        })
        .unwrap();
        assert_eq!(now.price, if is_call { 10. } else { 5. });
        assert_eq!(now.delta, if is_call { 1. } else { -1. });
    }
}

#[test]
fn fd_shout_matches_quantlib_benchmarks_dividends_and_dominates_american() {
    // 1. QuantLib americanoption.cpp testFDShoutNPV (S0=100, q=0.03, r=0.06, vol=0.25, T=5):
    // Note: in QuantLib Actual365Fixed, 5 years from 2021-02-04 to 2026-02-04 includes leap day 2024-02-29 -> 1826/365.0!
    let t_ql = 1826.0 / 365.0;
    let cases = [
        (105.0, false, 19.136),
        (105.0, true, 28.211),
        (120.0, false, 28.020),
        (80.0, true, 40.785),
    ];
    for (strike, is_call, expected) in cases {
        let res = price_fd_black_scholes_shout(&FdShoutSpec {
            spot: 100.0,
            strike,
            rate: 0.06,
            div: 0.03,
            sigma: 0.25,
            expiry: t_ql,
            is_call,
            exercise: FdExerciseStyle::American,
            cash_dividends: Vec::new(),
            scheme: Fd1dScheme::TrBdf2,
            nx: 251,
            nt: 300,
        })
        .unwrap();
        assert!(
            (res.price - expected).abs() < 2e-2,
            "Shout K={strike}, call={is_call}: got {}, expected {expected}",
            res.price
        );
    }

    // 2. FdShout >= American >= European (strictly > on Call with q=0, r=0.05):
    let eur_call = black_scholes_price(100.0, 100.0, 0.25, 1.0, 0.05, 0.0, true);
    let am_call = price_fd_cev_vanilla(&FdCevVanillaSpec {
        f0: 100.0,
        strike: 100.0,
        alpha: 0.25,
        beta: 1.0,
        rate: 0.05,
        carry_rate: 0.05,
        expiry: 1.0,
        is_call: true,
        exercise: FdExerciseStyle::American,
        scheme: Fd1dScheme::TrBdf2,
        nx: 301,
        nt: 120,
    })
    .unwrap()
    .price;
    let shout_call = price_fd_black_scholes_shout(&FdShoutSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.05,
        div: 0.0,
        sigma: 0.25,
        expiry: 1.0,
        is_call: true,
        exercise: FdExerciseStyle::American,
        cash_dividends: Vec::new(),
        scheme: Fd1dScheme::TrBdf2,
        nx: 251,
        nt: 200,
    })
    .unwrap()
    .price;
    assert!(
        shout_call > am_call + 1.0 && (am_call - eur_call).abs() < 3e-3,
        "shout={shout_call}, american={am_call}, european={eur_call}"
    );

    // 3. Zero-volatility cash-dividend identity (QuantLib testZeroVolFDShoutNPV):
    let shout_div = price_fd_black_scholes_shout(&FdShoutSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.07,
        div: 0.03,
        sigma: 1e-5,
        expiry: 1.0,
        is_call: false,
        exercise: FdExerciseStyle::American,
        cash_dividends: vec![(0.25, 10.0)],
        scheme: Fd1dScheme::TrBdf2,
        nx: 151,
        nt: 120,
    })
    .unwrap();
    // At t = 0.25^+, ex-dividend spot is 100 * e^{0.01} - 10 = 91.0050167, so put intrinsic = 8.994983;
    // shouting locks in that intrinsic discounted from T = 1.0, whereas an American put exercises at t = 0.25^+.
    let s_ex = 100.0 * (0.04 * 0.25_f64).exp() - 10.0;
    let am_put_zero_vol = (100.0 - s_ex) * (-0.07 * 0.25_f64).exp();
    let df_rem = (-0.07 * 0.75_f64).exp();
    assert!((shout_div.price / df_rem - am_put_zero_vol).abs() < 2e-3);
}

#[test]
fn vecer_1d_pde_asian_matches_vecer_choi_quantlib_to_sub_1e4() {
    // 1. All 7 Vecer (2001) / QuantLib testVecerEngine continuous arithmetic Asian benchmarks to < 1e-4!
    let vecer_cases = [
        (1.9, 0.05, 0.50, 2.0, 1.0, 0.193_174),
        (2.0, 0.05, 0.50, 2.0, 1.0, 0.246_416),
        (2.1, 0.05, 0.50, 2.0, 1.0, 0.306_220),
        (2.0, 0.02, 0.10, 2.0, 1.0, 0.055_986),
        (2.0, 0.18, 0.30, 2.0, 1.0, 0.218_388),
        (2.0, 0.0125, 0.25, 2.0, 2.0, 0.172_269),
        (2.0, 0.05, 0.50, 2.0, 2.0, 0.350_095),
    ];
    for (spot, r, sig, strike, len, expected) in vecer_cases {
        let res = price_vecer_asian(&VecerAsianSpec {
            spot,
            rate: r,
            div: 0.0,
            sigma: sig,
            expiry: len,
            is_call: true,
            strike_type: AsianStrikeType::AveragePrice { strike },
            averaging: AsianAveragingSchedule::Continuous {
                start_time: 0.0,
                end_time: len,
                current_average: 0.0,
            },
            exercise: FdExerciseStyle::European,
            scheme: Fd1dScheme::TrBdf2,
            nz: 601,
            nt: 400,
        })
        .unwrap();
        let err = (res.price - expected).abs();
        assert!(
            err < 5e-5,
            "Vecer (2001) K={strike}, r={r}, sig={sig}, T={len}: got {:.6}, expected {:.6}, err={err:.2e}",
            res.price,
            expected
        );
    }

    // 2. Exact C++ QuantLib 2bcbddf ChoiAsianEngine discrete arithmetic Asian benchmarks (newly started & seasoned!) to < 1e-4!
    let fixings_12m: Vec<f64> = (1..=12).map(|k| (k * 30) as f64 / 360.0).collect();
    let t_12m = *fixings_12m.last().unwrap();

    let disc_call = price_fd_black_scholes_asian(&VecerAsianSpec {
        spot: 100.0,
        rate: 0.06,
        div: 0.02,
        sigma: 0.25,
        expiry: t_12m,
        is_call: true,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: fixings_12m.clone(),
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 851,
        nt: 540,
    })
    .unwrap();
    assert!(
        (disc_call.price - 6.923_515_270_005).abs() < 9e-5,
        "Discrete 12m Asian Call: got {:.7}, Choi={:.7}, err={:.2e}",
        disc_call.price,
        6.923_515_270_005,
        (disc_call.price - 6.923_515_270_005).abs()
    );

    let disc_put = price_vecer_asian(&VecerAsianSpec {
        spot: 100.0,
        rate: 0.06,
        div: 0.02,
        sigma: 0.25,
        expiry: t_12m,
        is_call: false,
        strike_type: AsianStrikeType::AveragePrice { strike: 105.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: fixings_12m,
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 851,
        nt: 540,
    })
    .unwrap();
    assert!(
        (disc_put.price - 7.409_244_571_333).abs() < 9e-5,
        "Discrete 12m Asian Put: got {:.7}, Choi={:.7}, err={:.2e}",
        disc_put.price,
        7.409_244_571_333,
        (disc_put.price - 7.409_244_571_333).abs()
    );

    // Seasoned discrete Asian (6 past fixings sum=630.0, 6 future monthly fixings): Choi = 3.991125192315!
    let rem_6m: Vec<f64> = (1..=6).map(|k| (k * 30) as f64 / 360.0).collect();
    let seas_call = price_vecer_asian(&VecerAsianSpec {
        spot: 100.0,
        rate: 0.06,
        div: 0.02,
        sigma: 0.25,
        expiry: *rem_6m.last().unwrap(),
        is_call: true,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: rem_6m,
            running_accumulator: 630.0,
            past_fixings: 6,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 701,
        nt: 360,
    })
    .unwrap();
    assert!(
        (seas_call.price - 3.991_125_192_315).abs() < 8e-5,
        "Seasoned 6p+6f Asian Call: got {:.7}, Choi={:.7}, err={:.2e}",
        seas_call.price,
        3.991_125_192_315,
        (seas_call.price - 3.991_125_192_315).abs()
    );

    // Verify finite-difference Delta & Gamma against analytical 1D Vecer jet:
    let bump = 1e-3;
    let up = price_vecer_asian(&VecerAsianSpec {
        spot: 100.0 + bump,
        rate: 0.06,
        div: 0.02,
        sigma: 0.25,
        expiry: t_12m,
        is_call: true,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: (1..=12).map(|k| (k * 30) as f64 / 360.0).collect(),
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 701,
        nt: 480,
    })
    .unwrap()
    .price;
    let dn = price_vecer_asian(&VecerAsianSpec {
        spot: 100.0 - bump,
        rate: 0.06,
        div: 0.02,
        sigma: 0.25,
        expiry: t_12m,
        is_call: true,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: (1..=12).map(|k| (k * 30) as f64 / 360.0).collect(),
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 701,
        nt: 480,
    })
    .unwrap()
    .price;
    assert!((disc_call.delta - (up - dn) / (2.0 * bump)).abs() < 2e-4);
    assert!(disc_call.gamma > 0.0);

    // 3. Average-Strike (floating-strike) put-call parity + Seasoned Continuous + Early-Exercise ordering!
    let fl_base = VecerAsianSpec {
        spot: 100.0,
        rate: 0.05,
        div: 0.02,
        sigma: 0.30,
        expiry: 1.0,
        is_call: true,
        strike_type: AsianStrikeType::AverageStrike {
            strike_gearing: 1.0,
        },
        averaging: AsianAveragingSchedule::Continuous {
            start_time: -0.5,
            end_time: 1.0,
            current_average: 96.0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 501,
        nt: 300,
    };
    let fl_call = price_vecer_asian(&fl_base).unwrap();
    let fl_put = price_vecer_asian(&VecerAsianSpec {
        is_call: false,
        ..fl_base.clone()
    })
    .unwrap();
    let expected_parity = 100.0 * (-0.02_f64).exp() - (-0.05_f64).exp() * fl_call.expected_average;
    assert!(
        ((fl_call.price - fl_put.price) - expected_parity).abs() < 1e-4,
        "Floating-strike seasoned parity err: {}",
        ((fl_call.price - fl_put.price) - expected_parity).abs()
    );

    // Early-exercise Average-Strike American >= Bermudan >= European:
    let fl_berm = price_vecer_asian(&VecerAsianSpec {
        is_call: false,
        exercise: FdExerciseStyle::Bermudan(vec![0.25, 0.5, 0.75, 1.0]),
        ..fl_base.clone()
    })
    .unwrap();
    let fl_amer = price_vecer_asian(&VecerAsianSpec {
        is_call: false,
        exercise: FdExerciseStyle::American,
        ..fl_base
    })
    .unwrap();
    assert!(fl_amer.price >= fl_berm.price - 1e-10 && fl_berm.price > fl_put.price + 0.15);

    // Early-exercise Fixed-Strike (AveragePrice) American >= Bermudan >= European:
    let fix_put_base = VecerAsianSpec {
        spot: 100.0,
        rate: 0.08,
        div: 0.01,
        sigma: 0.25,
        expiry: 1.0,
        is_call: false,
        strike_type: AsianStrikeType::AveragePrice { strike: 105.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: vec![0.25, 0.50, 0.75, 1.0],
            running_accumulator: 108.0,
            past_fixings: 1,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 121,
        nt: 120,
    };
    let fix_eur = price_vecer_asian(&fix_put_base).unwrap().price;
    let fix_berm = price_vecer_asian(&VecerAsianSpec {
        exercise: FdExerciseStyle::Bermudan(vec![0.50, 0.75, 1.0]),
        ..fix_put_base.clone()
    })
    .unwrap()
    .price;
    let fix_amer = price_vecer_asian(&VecerAsianSpec {
        exercise: FdExerciseStyle::American,
        ..fix_put_base
    })
    .unwrap()
    .price;
    assert!(
        fix_amer >= fix_berm - 1e-6 && fix_berm > fix_eur + 0.05,
        "Fixed-strike early exercise ordering: amer={fix_amer}, berm={fix_berm}, eur={fix_eur}"
    );

    // 4. QuantLib cases4 high-dividend (q = 0.06 > r = 0.025) + t = 0 fixing vs ChoiAsianEngine (< 5e-5!):
    let case4_t0 = price_vecer_asian(&VecerAsianSpec {
        spot: 90.0,
        rate: 0.025,
        div: 0.06,
        sigma: 0.13,
        expiry: 330.0 / 360.0,
        is_call: false,
        strike_type: AsianStrikeType::AveragePrice { strike: 87.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: vec![0.0, 330.0 / 360.0],
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 701,
        nt: 360,
    })
    .unwrap();
    assert!(
        (case4_t0.price - 1.393_980_936_750).abs() < 5e-5,
        "cases4 t=0 fixing Put: got {:.7}, Choi=1.3939809, err={:.2e}",
        case4_t0.price,
        (case4_t0.price - 1.393_980_936_750).abs()
    );

    let case4_12m = price_vecer_asian(&VecerAsianSpec {
        spot: 90.0,
        rate: 0.025,
        div: 0.06,
        sigma: 0.13,
        expiry: 1.0,
        is_call: false,
        strike_type: AsianStrikeType::AveragePrice { strike: 87.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: (1..=12).map(|k| (k * 30) as f64 / 360.0).collect(),
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::TrBdf2,
        nz: 701,
        nt: 480,
    })
    .unwrap();
    assert!(
        (case4_12m.price - 2.111_833_577_627).abs() < 5e-5,
        "cases4 12m high-div Put: got {:.7}, Choi=2.1118336, err={:.2e}",
        case4_12m.price,
        (case4_12m.price - 2.111_833_577_627).abs()
    );

    // 5. Financial input validation guards across all new FD engines:
    assert!(
        price_fd_cev_vanilla(&FdCevVanillaSpec {
            f0: 0.0,
            ..FdCevVanillaSpec::default()
        })
        .is_err()
    );
    assert!(
        price_fd_cir_vanilla(&FdCirVanillaSpec {
            kappa_r: -1.0,
            ..FdCirVanillaSpec::default()
        })
        .is_err()
    );
    assert!(
        price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            beta: 1.2,
            ..FdSabrVanillaSpec::default()
        })
        .is_err()
    );
    assert!(
        price_fd_bates_vanilla(&FdBatesVanillaSpec {
            spot: -5.0,
            ..FdBatesVanillaSpec::default()
        })
        .is_err()
    );
    assert!(
        price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
            rho: 1.5,
            ..Fd2dBlackScholesSpec::default()
        })
        .is_err()
    );
    assert!(
        price_fd_black_scholes_shout(&FdShoutSpec {
            spot: 10.0,
            cash_dividends: vec![(0.1, 15.0)],
            ..FdShoutSpec::default()
        })
        .is_err()
    );
    assert!(
        price_vecer_asian(&VecerAsianSpec {
            averaging: AsianAveragingSchedule::Discrete {
                fixing_times: vec![0.5],
                running_accumulator: 50.0,
                past_fixings: 0,
            },
            ..VecerAsianSpec::default()
        })
        .is_err()
    );
}

#[test]
fn american_bc_and_shout_escrowed_dividend_theta_regressions() {
    use ql_pde::{Fd2dAmericanHestonLcpEngine, Fd2dHestonEngine, HestonPdeParams};

    // 1) Dividend-paying American Call in Fd2dHestonEngine & Fd2dAmericanHestonLcpEngine:
    let hp = HestonParams {
        v0: 0.16,
        kappa: 2.0,
        theta: 0.16,
        sigma_v: 1e-4,
        rho: 0.0,
    };
    let eng_2d = Fd2dHestonEngine {
        nx: 181,
        nv: 21,
        nt: 160,
        theta: 0.5,
        scheme: AdiScheme::ModifiedCraigSneyd,
    };
    let am_150 = eng_2d.price_american(&hp, 150.0, 100.0, 0.02, 0.12, 3.0, true);
    let bates_ref = price_fd_bates_vanilla(&FdBatesVanillaSpec {
        spot: 150.0,
        strike: 100.0,
        rate: 0.02,
        div: 0.12,
        params: BatesParams {
            heston: hp,
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        },
        expiry: 3.0,
        is_call: true,
        exercise: FdExerciseStyle::American,
        nt: 160,
        ..FdBatesVanillaSpec::default()
    })
    .unwrap()
    .price;
    assert!(
        (am_150 - bates_ref).abs() < 3e-2,
        "American dividend Call: heston={am_150}, bates={bates_ref}"
    );
    let am_500 = eng_2d.price_american(&hp, 500.0, 100.0, 0.02, 0.12, 3.0, true);
    assert!(
        am_500 >= 400.0 - 1e-9,
        "Deep ITM American dividend Call fell below intrinsic: {am_500}"
    );
    let lcp = Fd2dAmericanHestonLcpEngine::new(101, 21, 80, 1e-6).unwrap();
    let lcp_500 = lcp
        .price_call(
            &HestonPdeParams {
                spot: 500.0,
                r: 0.02,
                q: 0.12,
                v0: 0.16,
                kappa: 2.0,
                theta: 0.16,
                sigma_v: 1e-4,
                rho: 0.0,
            },
            100.0,
            3.0,
        )
        .unwrap();
    assert!(lcp_500 >= 400.0 - 1e-9);

    // 2) Negative-rate American Put must never drop below European Put:
    let eu_neg = eng_2d.price_european(&hp, 10.0, 100.0, -0.05, 0.0, 2.0, false);
    let am_neg = eng_2d.price_american(&hp, 10.0, 100.0, -0.05, 0.0, 2.0, false);
    assert!(
        am_neg >= eu_neg - 1e-9 && am_neg >= 90.0 - 1e-9,
        "Heston negative-rate Put: am={am_neg}, eu={eu_neg}"
    );

    let sabr_base = FdSabrVanillaSpec {
        f0: 10.0,
        strike: 100.0,
        rate: -0.05,
        alpha: 0.3,
        beta: 0.8,
        nu: 0.25,
        rho: -0.3,
        expiry: 2.0,
        is_call: false,
        exercise: FdExerciseStyle::European,
        scheme: AdiScheme::HundsdorferVerwer,
        nf: 81,
        na: 21,
        nt: 60,
        ..FdSabrVanillaSpec::default()
    };
    let sabr_eu = price_fd_sabr_vanilla(&sabr_base).unwrap().price;
    let sabr_am = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
        exercise: FdExerciseStyle::American,
        ..sabr_base
    })
    .unwrap()
    .price;
    assert!(
        sabr_am >= sabr_eu - 1e-9 && sabr_am >= 90.0 - 1e-9,
        "SABR negative-rate Put: am={sabr_am}, eu={sabr_eu}"
    );

    // 3) Shout option theta includes convective escrowed-dividend drift:
    let shout_spec = FdShoutSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.08,
        div: 0.0,
        sigma: 0.25,
        expiry: 1.0,
        is_call: true,
        exercise: FdExerciseStyle::American,
        scheme: Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        cash_dividends: vec![(0.5, 15.0)],
        nx: 301,
        nt: 400,
    };
    let res = price_fd_black_scholes_shout(&shout_spec).unwrap();
    let dt = 1e-3;
    let p_fwd = price_fd_black_scholes_shout(&FdShoutSpec {
        expiry: 1.0 - dt,
        cash_dividends: vec![(0.5 - dt, 15.0)],
        ..shout_spec.clone()
    })
    .unwrap()
    .price;
    let p_bwd = price_fd_black_scholes_shout(&FdShoutSpec {
        expiry: 1.0 + dt,
        cash_dividends: vec![(0.5 + dt, 15.0)],
        ..shout_spec
    })
    .unwrap()
    .price;
    let fd_theta = (p_fwd - p_bwd) / (2.0 * dt);
    assert!(
        (res.theta - fd_theta).abs() < 5e-2,
        "Shout escrowed-dividend theta: got {}, calendar FD={fd_theta}",
        res.theta
    );
}

#[test]
fn analytic_cev_preserves_absorbing_and_strict_local_martingale_prices() {
    // beta=0 is Brownian motion killed at zero. For beta=2 the
    // reciprocal Bessel law reduces the forward mean by 2 Phi(-5).
    let atm = 0.2 / std::f64::consts::TAU.sqrt();
    for (beta, defect) in [(0., 0.), (2., 2. * ql_math::norm_cdf(-5.))] {
        for s in [1e-180_f64, 1., 1e180] {
            let alpha = 0.2 * s.powf(1. - beta);
            for (call, expected) in [(false, atm), (true, atm - defect)] {
                let value = analytic_cev_vanilla(s, s, alpha, beta, 0., 1., call).unwrap();
                assert!(
                    (value / s - expected).abs() < 2e-12,
                    "{beta} {s:e} {call} {value:e}"
                );
            }
        }
    }
}

#[test]
fn margrabe_resolves_the_exchange_volatility_near_perfect_correlation() {
    // At equal forwards the leading time value is F sigma_ex / sqrt(2 pi).
    for (v2, rho) in [(0.2000000001, 1.), (0.2, 1_f64.next_down())] {
        let v1 = 0.2;
        let sd = f64::hypot(v1 - v2, (2. * (1. - rho) * v1 * v2).sqrt());
        let price =
            analytic_margrabe_exchange(100., 100., 1., 1., 0., 0., v1, v2, rho, 1.).unwrap();
        assert!(
            (price / (100. * sd * ql_math::norm_pdf(0.)) - 1.).abs() < 1e-12,
            "{price} {sd}"
        );
    }
    let deterministic =
        analytic_margrabe_exchange(1., 1., 1., 1., 0., 1e-19, 0.2, 0.2, 1., 1.).unwrap();
    assert!((deterministic / 1e-19 - 1.).abs() < 1e-12);
}

#[test]
fn stulz_rainbows_preserve_the_smaller_asset_and_deep_put_tails() {
    let v = black_scholes_price(1., 1., 0.16, 1., 0.04, 0.01, false);
    for (a, b, sa, sb) in [(1e140, 1., 0.22, 0.16), (1., 1e140, 0.16, 0.22)] {
        let low =
            |k, c| analytic_2d_min_rainbow(a, b, k, 0.04, 0.01, 0.01, sa, sb, 0.3, 1., c).unwrap();
        let high =
            |k, c| analytic_2d_max_rainbow(a, b, k, 0.04, 0.01, 0.01, sa, sb, 0.3, 1., c).unwrap();
        assert!((low(0., true) - (-0.01_f64).exp()).abs() < 1e-14);
        assert!((low(1., false) - v).abs() < 1e-14);
        assert_eq!(high(1., false), 0.);
    }
    // A put on the maximum is no more valuable than either single put.
    let p = analytic_2d_max_rainbow(1., 1., 0.1, 0., 0., 0., 0.2, 0.2, 0., 1., false).unwrap();
    let vanilla = black_scholes_price(1., 0.1, 0.2, 1., 0., 0., false);
    assert!(p > 0. && p < vanilla, "{p} vs {vanilla}");
}

#[test]
fn fd_cev_nonzero_carry_uses_the_minimal_expectation_boundary() {
    // At beta=2, S=1, K=0.5 the reciprocal Bessel law is evaluated at
    // forward exp(carry) and clock (1-exp(-2 carry))/(2 carry).
    let s = FdCevVanillaSpec {
        f0: 1.,
        strike: 0.5,
        alpha: 0.85,
        beta: 2.,
        rate: 0.04,
        carry_rate: 0.1,
        nx: 301,
        nt: 120,
        ..Default::default()
    };
    let v = price_fd_cev_vanilla(&s).unwrap();
    assert!((v.price - 0.3190759806931419).abs() < 4e-4, "{v:?}");
}

#[test]
fn fd_cev_rescales_the_grid_price_and_all_greeks_together() {
    let solve = |spot: f64| {
        price_fd_cev_vanilla(&FdCevVanillaSpec {
            f0: spot,
            strike: 0.96 * spot,
            alpha: 0.22 * spot.powf(0.55),
            beta: 0.45,
            rate: 0.03,
            carry_rate: 0.02,
            nx: 151,
            nt: 90,
            ..Default::default()
        })
        .unwrap()
    };
    let base = solve(1.);
    for s in [1e-150, 1e150] {
        let v = solve(s);
        for (observed, reference) in [
            (v.price / s, base.price),
            (v.delta, base.delta),
            (v.gamma * s, base.gamma),
            (v.theta / s, base.theta),
        ] {
            assert!((observed - reference).abs() < 2e-8, "{s} {v:?} {base:?}");
        }
    }
}

#[test]
fn fd_cev_does_not_smear_a_narrow_at_the_money_payoff() {
    for sigma in [1e-4, 1e-8] {
        let v = price_fd_cev_vanilla(&FdCevVanillaSpec {
            f0: 1.,
            strike: 1.,
            beta: 1.,
            alpha: sigma,
            rate: 0.,
            nx: 201,
            nt: 100,
            ..Default::default()
        })
        .unwrap();
        assert!(
            (v.price / sigma - ql_math::norm_pdf(0.)).abs() < 5e-4,
            "{v:?}"
        );
        assert!(
            (v.gamma * sigma - ql_math::norm_pdf(0.)).abs() < 0.002,
            "{v:?}"
        );
    }
}

#[test]
fn fd_cev_keeps_spot_fixed_for_theta_on_a_narrow_forward_grid() {
    let v = price_fd_cev_vanilla(&FdCevVanillaSpec {
        f0: 1.,
        strike: 0.1_f64.exp(),
        beta: 1.,
        alpha: 1e-8,
        rate: 0.04,
        carry_rate: 0.1,
        nx: 201,
        nt: 100,
        ..Default::default()
    })
    .unwrap();
    // At the forward strike the delta tends to exp((carry - rate) T)/2
    // and both the diffusion term and the option value tend to zero.
    assert!((v.theta + 0.05 * 0.06_f64.exp()).abs() < 1e-6, "{v:?}");
}

#[test]
fn fd_cev_dates_with_carry_match_early_exercise_trees() {
    // Independent 8192-step CRR controls. Bermudan dates include
    // three quarterly opportunities before maturity.
    for (exercise, strike, rate, carry_rate, is_call, target) in [
        (
            FdExerciseStyle::American,
            1.15,
            0.04,
            0.08,
            false,
            0.15249420,
        ),
        (
            FdExerciseStyle::Bermudan(vec![0.75, 0.25, 0.5]),
            0.93,
            -0.04,
            -0.1,
            true,
            0.07959796,
        ),
    ] {
        let v = price_fd_cev_vanilla(&FdCevVanillaSpec {
            f0: 1.,
            strike,
            beta: 1.,
            alpha: 0.2,
            rate,
            carry_rate,
            nx: 321,
            nt: 240,
            is_call,
            exercise,
            ..Default::default()
        })
        .unwrap();
        assert!((v.price - target).abs() < 1e-4, "{v:?}");
    }
}

#[test]
fn fd_sabr_interpolation_preserves_large_values_and_small_curvature() {
    let solve = |unit| {
        price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            f0: unit,
            strike: unit,
            beta: 1.,
            alpha: 0.2,
            nu: 0.25,
            nf: 101,
            na: 31,
            nt: 48,
            ..Default::default()
        })
        .unwrap()
    };
    let base = solve(1.);
    for unit in [1e-130, 1e130] {
        let v = solve(unit);
        assert!((v.price / unit - base.price).abs() < 1e-10, "{v:?}");
        assert!((v.delta - base.delta).abs() < 1e-9, "{v:?}");
        assert!((v.gamma * unit - base.gamma).abs() < 1e-8, "{v:?}");
    }
}

#[test]
fn fd_vanilla_reports_use_consistent_spot_units() {
    let solve = |s: f64| {
        let cir = price_fd_cir_vanilla(&FdCirVanillaSpec {
            spot: s,
            strike: s,
            sigma_r: 0.15,
            rho: -0.65,
            nx: 71,
            nr: 21,
            nt: 32,
            ..Default::default()
        });
        let sabr = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            f0: s,
            strike: s,
            alpha: 0.2 * s.powf(0.55),
            beta: 0.45,
            nf: 71,
            na: 21,
            nt: 32,
            ..Default::default()
        });
        let bates = price_fd_bates_vanilla(&FdBatesVanillaSpec {
            spot: s,
            strike: s,
            nx: 71,
            nv: 21,
            nt: 32,
            ..Default::default()
        });
        let two = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
            spot1: s,
            spot2: 1.1 * s,
            nx1: 71,
            nx2: 51,
            nt: 32,
            payoff: Basket2dPayoff::MaxRainbow {
                strike: s,
                is_call: true,
            },
            ..Default::default()
        });
        let shout = price_fd_black_scholes_shout(&FdShoutSpec {
            spot: s,
            strike: s,
            nx: 141,
            nt: 80,
            cash_dividends: vec![(0.5, 0.1 * s)],
            ..Default::default()
        });
        [cir, sabr, bates, two, shout].map(|result| {
            let v = result.unwrap();
            [v.price / s, v.delta, v.gamma * s, v.theta / s]
        })
    };
    let base = solve(1.);
    for s in [1e-170, 1e170] {
        for (i, (value, target)) in solve(s).into_iter().zip(base).enumerate() {
            for (a, b) in value.into_iter().zip(target) {
                assert!(
                    (a - b).abs() < 1e-8,
                    "engine {i}, spot={s:e}, {value:?} vs {target:?}"
                );
            }
        }
    }
}

#[test]
fn fd_cir_resolves_the_accessible_rate_boundary_with_correlation() {
    // Independent stock Fourier inversion with a discounted CIR solve
    // on a nonuniform rate grid, 680 nodes and 240 frequencies.
    let solve = |nx, nr, nt| {
        price_fd_cir_vanilla(&FdCirVanillaSpec {
            spot: 1.,
            strike: 1.15,
            is_call: true,
            sigma_s: 0.23,
            expiry: 5.,
            div: 0.03,
            r0: 0.04,
            kappa_r: 0.5,
            theta_r: 0.04,
            sigma_r: 0.35,
            rho: -0.65,
            nx,
            nr,
            nt,
            ..Default::default()
        })
        .unwrap()
        .price
    };
    let reference = 0.1211147;
    let coarse = (solve(81, 31, 42) - reference).abs();
    let fine = (solve(161, 65, 84) - reference).abs();
    assert!(fine < coarse && fine < 3e-4, "{coarse} {fine}");
}

#[test]
fn fd_cir_preserves_forward_parity_even_at_zero_initial_rate() {
    let p = ql_models::CirShortRateParams::new(0., 2., 0.09, 0.5);
    let s = FdCirVanillaSpec {
        spot: 1.,
        strike: 1.12,
        r0: p.r0,
        div: 0.03,
        sigma_s: 0.19,
        kappa_r: p.kappa,
        theta_r: p.theta,
        sigma_r: p.sigma,
        rho: 0.55,
        expiry: 3.,
        nx: 121,
        nr: 59,
        nt: 72,
        ..Default::default()
    };
    let put = price_fd_cir_vanilla(&s).unwrap();
    let call = price_fd_cir_vanilla(&FdCirVanillaSpec { is_call: true, ..s }).unwrap();
    let stock = (-0.09_f64).exp();
    let parity = stock - s.strike * p.discount_factor(s.expiry);
    assert!(
        (call.price - put.price - parity).abs() < 2e-10,
        "{call:?} {put:?}"
    );
    assert!((call.delta - put.delta - stock).abs() < 1e-9);
    assert!((call.gamma - put.gamma).abs() < 1e-7);
}

#[test]
fn fd_short_tenor_vanillas_approach_the_diffusion_limit() {
    let t = 1e-8;
    let ref_price = black_scholes_price(1., 1., 0.2, t, 0., 0., true);
    let cir = price_fd_cir_vanilla(&FdCirVanillaSpec {
        spot: 1.,
        strike: 1.,
        expiry: t,
        sigma_r: 0.1,
        r0: 0.04,
        div: 0.04,
        is_call: true,
        nx: 101,
        nr: 21,
        nt: 48,
        ..Default::default()
    });
    let sabr = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
        f0: 1.,
        strike: 1.,
        expiry: t,
        alpha: 0.2,
        nf: 101,
        na: 21,
        nt: 48,
        ..Default::default()
    });
    let bates = price_fd_bates_vanilla(&FdBatesVanillaSpec {
        spot: 1.,
        strike: 1.,
        expiry: t,
        nx: 101,
        nv: 21,
        nt: 48,
        ..Default::default()
    });
    let two = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        spot1: 1.,
        spot2: 1.,
        expiry: t,
        nx1: 101,
        nx2: 41,
        nt: 48,
        payoff: Basket2dPayoff::ArithmeticBasket {
            w1: 1.,
            w2: 0.,
            strike: 1.,
            is_call: true,
        },
        ..Default::default()
    });
    let shout = price_fd_black_scholes_shout(&FdShoutSpec {
        spot: 1.,
        strike: 1.,
        expiry: t,
        sigma: 0.2,
        nx: 101,
        nt: 48,
        exercise: FdExerciseStyle::European,
        ..Default::default()
    });
    for (i, v) in [cir, sabr, bates, two, shout].into_iter().enumerate() {
        let v = v.unwrap();
        assert!(
            (v.price / ref_price - 1.).abs() < 0.005,
            "engine {i}, {v:?}"
        );
        assert!(
            (v.gamma * 0.2 * t.sqrt() - ql_math::norm_pdf(0.)).abs() < 0.01,
            "engine {i}, {v:?}"
        );
    }
}

#[test]
fn fd_sabr_benchop_long_maturity_resolves_the_surviving_mass() {
    // BENCHOP–SLV, Appendix A, parameter set II. On the high-volatility
    // envelope most paths are absorbed at zero, even for an ATM option.
    for (m, target) in [
        (-0.1, 0.052450313614407),
        (0., 0.046585753491306),
        (0.1, 0.039291470612989),
    ] {
        let v = price_fd_sabr_vanilla(&FdSabrVanillaSpec {
            f0: 0.07,
            strike: 0.07 * (m * 10_f64.sqrt()).exp(),
            expiry: 10.,
            alpha: 0.4,
            beta: 0.5,
            nu: 0.8,
            rho: -0.6,
            nf: 401,
            na: 51,
            nt: 60,
            ..Default::default()
        })
        .unwrap();
        assert!((v.price - target).abs() < 2e-4, "{m}: {v:?}");
    }
}

#[test]
fn fd_two_asset_parallel_bump_includes_the_mixed_gamma() {
    // At equal spots a parallel move is a pure rescaling of an
    // exchange option. Its second derivative must vanish.
    let spec = Fd2dBlackScholesSpec {
        spot1: 1.,
        spot2: 1.,
        q1: 0.01,
        q2: 0.01,
        rho: 0.4,
        rate: 0.04,
        nx1: 121,
        nx2: 121,
        nt: 64,
        payoff: Basket2dPayoff::Exchange { a1: 1., a2: 1. },
        ..Default::default()
    };
    let v = price_fd_2d_black_scholes(&spec).unwrap();
    assert!(
        (v.delta - v.price).abs() < 5e-4 && v.gamma.abs() < 0.02,
        "{v:?}"
    );

    let spec = Fd2dBlackScholesSpec {
        spot2: 1.2,
        q2: 0.03,
        sigma2: 0.16,
        payoff: Basket2dPayoff::MaxRainbow {
            strike: 1.,
            is_call: true,
        },
        ..spec
    };
    let v = price_fd_2d_black_scholes(&spec).unwrap();
    let value = |bump| {
        analytic_2d_max_rainbow(
            spec.spot1 + bump,
            spec.spot2 + bump,
            1.,
            spec.rate,
            spec.q1,
            spec.q2,
            spec.sigma1,
            spec.sigma2,
            spec.rho,
            spec.expiry,
            true,
        )
        .unwrap()
    };
    let h = 1e-4;
    let delta = (value(h) - value(-h)) / (2. * h);
    let gamma = (value(h) + value(-h) - 2. * value(0.)) / (h * h);
    assert!((v.delta - delta).abs() < 0.002, "{v:?} vs {delta}");
    assert!((v.gamma - gamma).abs() < 0.02, "{v:?} vs {gamma}");
}

#[test]
fn fd_two_asset_identical_paths_reduce_to_one_stock() {
    let spec = Fd2dBlackScholesSpec {
        spot1: 1.,
        spot2: 1.,
        q1: 0.01,
        q2: 0.01,
        rho: 1.,
        rate: 0.04,
        nx1: 101,
        nx2: 91,
        nt: 60,
        payoff: Basket2dPayoff::Exchange { a1: 1., a2: 1. },
        ..Default::default()
    };
    let v = price_fd_2d_black_scholes(&spec).unwrap();
    assert_eq!((v.price, v.delta, v.gamma), (0., 0., 0.));
    let target = black_scholes_price(1., 1., 0.2, 1., 0.04, 0.01, true);
    for payoff in [
        Basket2dPayoff::MaxRainbow {
            strike: 1.,
            is_call: true,
        },
        Basket2dPayoff::MinRainbow {
            strike: 1.,
            is_call: true,
        },
    ] {
        let v = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
            payoff,
            ..spec.clone()
        })
        .unwrap();
        assert!((v.price - target).abs() < 0.0002, "{v:?} vs {target}");
    }
}

#[test]
fn fd_two_asset_rank_limit_resolves_an_unreachable_maximum_put() {
    // At rho=-1 the geometric mean is deterministic. If it exceeds K
    // with certainty, so does the maximum of the two prices.
    let spec = Fd2dBlackScholesSpec {
        spot1: 1.,
        spot2: 1.,
        q1: 0.01,
        q2: 0.01,
        rho: -1.,
        rate: 0.04,
        nx1: 111,
        nx2: 111,
        nt: 60,
        payoff: Basket2dPayoff::MaxRainbow {
            strike: 1.,
            is_call: false,
        },
        ..Default::default()
    };
    let p = price_fd_2d_black_scholes(&spec).unwrap();
    assert!(
        p.price.abs() < 1e-14 && p.delta.abs() < 1e-12 && p.gamma.abs() < 1e-10,
        "{p:?}"
    );
}

#[test]
fn fd_two_asset_close_correlations_preserve_asymmetry_and_early_exercise() {
    let spec = Fd2dBlackScholesSpec {
        spot1: 1.,
        spot2: 1.04,
        sigma1: 0.2,
        sigma2: 0.2,
        q1: 0.01,
        q2: 0.01,
        rho: 0.999,
        rate: 0.04,
        nx1: 91,
        nx2: 81,
        nt: 60,
        payoff: Basket2dPayoff::MinRainbow {
            strike: 1.08,
            is_call: false,
        },
        ..Default::default()
    };
    let exact =
        analytic_2d_min_rainbow(1., 1.04, 1.08, 0.04, 0.01, 0.01, 0.2, 0.2, 0.999, 1., false)
            .unwrap();
    let euro = price_fd_2d_black_scholes(&spec).unwrap();
    assert!((euro.price - exact).abs() < 2e-6, "{euro:?} vs {exact}");
    let early = price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
        exercise: FdExerciseStyle::American,
        ..spec
    })
    .unwrap();
    assert!(early.price > euro.price + 0.001, "{early:?} vs {euro:?}");
}

#[test]
fn fd_two_asset_transition_is_continuous_in_correlation_and_parallel_risk() {
    let h = 2. * 6_f64.asinh() / 110.;
    let price = |rho, bump| {
        price_fd_2d_black_scholes(&Fd2dBlackScholesSpec {
            spot1: 1. + bump,
            spot2: 1.2 + bump,
            q1: 0.01,
            q2: 0.03,
            sigma1: 0.2,
            sigma2: 0.16,
            rho,
            rate: 0.04,
            nx1: 111,
            nx2: 111,
            nt: 60,
            payoff: Basket2dPayoff::MinRainbow {
                strike: 1.,
                is_call: true,
            },
            ..Default::default()
        })
        .unwrap()
    };
    for rho in [-(1. - 4. * h), 1. - 2. * h] {
        let left = price(rho - 1e-8, 0.);
        let right = price(rho + 1e-8, 0.);
        for (x, y) in [
            (left.price, right.price),
            (left.delta, right.delta),
            (left.gamma, right.gamma),
            (left.theta, right.theta),
        ] {
            assert!((x - y).abs() < 2e-6, "{rho}: {left:?} vs {right:?}");
        }
        let v = price(rho, 0.);
        let bump = 0.001;
        let up = price(rho, bump).price;
        let down = price(rho, -bump).price;
        assert!(((up - down) / (2. * bump) - v.delta).abs() < 0.002, "{v:?}");
        let gamma = (up + down - 2. * v.price) / (bump * bump);
        assert!((gamma - v.gamma).abs() < 0.03, "{v:?} vs {gamma}");
    }
}

#[test]
fn fd_bates_integral_iterations_do_not_repeat_the_stiff_diffusion_step() {
    // Independent Fourier integral on the line Re(z)=1/2.
    let mut s = FdBatesVanillaSpec {
        spot: 1.,
        strike: 1.,
        rate: 0.04,
        div: 0.01,
        nx: 81,
        nv: 31,
        nt: 36,
        params: BatesParams {
            heston: HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: 0.3,
                rho: -0.65,
            },
            lambda: 0.8,
            mu_j: -0.12,
            sigma_j: 0.18,
        },
        ..Default::default()
    };
    for scheme in [
        AdiScheme::Douglas,
        AdiScheme::CraigSneyd,
        AdiScheme::ModifiedCraigSneyd,
        AdiScheme::HundsdorferVerwer,
    ] {
        s.scheme = scheme;
        for iterations in [1, 3] {
            s.pide_iters = iterations;
            let v = price_fd_bates_vanilla(&s).unwrap();
            assert!(
                (v.price - 0.117973437841854).abs() < 0.001,
                "{scheme:?} {iterations}: {v:?}"
            );
            assert!(v.gamma > 1. && v.gamma < 2., "{v:?}");
        }
    }
}

#[test]
fn fd_bates_zero_variance_and_no_jump_preserves_the_terminal_atom() {
    let mut s = FdBatesVanillaSpec {
        spot: 1.,
        strike: 1.,
        div: 0.04,
        rate: 0.04,
        params: BatesParams {
            heston: HestonParams {
                v0: 0.,
                kappa: 1.5,
                theta: 0.,
                sigma_v: 0.3,
                rho: -0.65,
            },
            lambda: 0.,
            mu_j: -0.12,
            sigma_j: 0.18,
        },
        ..Default::default()
    };
    let atm = price_fd_bates_vanilla(&s).unwrap();
    assert_eq!((atm.price, atm.gamma, atm.theta), (0., 0., 0.));
    s.is_call = false;
    s.strike = 1.2;
    s.exercise = FdExerciseStyle::Bermudan(vec![0.5, 0.25]);
    let v = price_fd_bates_vanilla(&s).unwrap();
    let df = (-0.01_f64).exp();
    assert!(
        (v.price - 0.2 * df).abs() < 1e-14 && (v.delta + df).abs() < 1e-14,
        "{v:?}"
    );
}

#[test]
fn fd_bates_deterministic_variance_integrates_mean_reversion() {
    let s = FdBatesVanillaSpec {
        spot: 1.,
        strike: 1.,
        rate: 0.04,
        div: 0.01,
        nx: 121,
        nv: 11,
        nt: 60,
        params: BatesParams {
            heston: HestonParams {
                v0: 0.01,
                kappa: 1.,
                theta: 0.04,
                sigma_v: 0.,
                rho: -0.65,
            },
            lambda: 0.,
            mu_j: -0.12,
            sigma_j: 0.18,
        },
        ..Default::default()
    };
    let v = price_fd_bates_vanilla(&s).unwrap();
    let vol = (0.04 + 0.03 * (-1_f64).exp_m1()).sqrt();
    let target = black_scholes_price(1., 1., vol, 1., 0.04, 0.01, true);
    assert!((v.price - target).abs() < 0.0001, "{v:?} vs {target}");
    let other = price_fd_bates_vanilla(&FdBatesVanillaSpec {
        params: BatesParams {
            mu_j: 0.5,
            sigma_j: 1.,
            ..s.params
        },
        ..s
    })
    .unwrap();
    assert_eq!(v, other);
}

#[test]
fn fd_bates_calendar_theta_holds_initial_variance_fixed() {
    let v = FdBatesVanillaSpec {
        spot: 1.,
        strike: 1.,
        rate: 0.04,
        div: 0.01,
        nx: 201,
        nv: 7,
        nt: 120,
        params: BatesParams {
            heston: HestonParams {
                v0: 0.01,
                kappa: 1.,
                theta: 0.04,
                sigma_v: 0.,
                rho: -0.65,
            },
            lambda: 0.,
            mu_j: 0.,
            sigma_j: 0.,
        },
        ..Default::default()
    };
    let p = price_fd_bates_vanilla(&v).unwrap();
    let exact = |t: f64| {
        let vol = (0.04 + 0.03 * (-t).exp_m1() / t).sqrt();
        black_scholes_price(1., 1., vol, t, 0.04, 0.01, true)
    };
    let h = 1e-5;
    let theta = (exact(1. - h) - exact(1. + h)) / (2. * h);
    assert!((p.theta - theta).abs() < 4e-4, "{p:?} vs {theta}");
}

#[test]
fn fd_bates_absorbed_diffusion_conditions_on_the_jump_count() {
    let spec = FdBatesVanillaSpec {
        spot: 1.,
        strike: 1.,
        rate: 0.03,
        div: 0.02,
        expiry: 2.,
        nx: 81,
        nv: 21,
        nt: 42,
        params: BatesParams {
            heston: HestonParams {
                v0: 0.,
                kappa: 1.5,
                theta: 0.,
                sigma_v: 0.3,
                rho: -0.65,
            },
            lambda: 0.7,
            mu_j: -0.15,
            sigma_j: 0.22,
        },
        ..Default::default()
    };
    let v = price_fd_bates_vanilla(&spec).unwrap();
    // Independent Merton Poisson sum, conditional on 0 through 60 jumps.
    let price = |spot: f64| {
        let mean = -0.15 + 0.5 * 0.22_f64.powi(2);
        let mut p = (-1.4_f64).exp();
        let mut total = 0.;
        for n in 0..=60 {
            let f = spot * (0.02 - 1.4 * mean.exp_m1() + n as f64 * mean).exp();
            total += p * ql_vol::black76_price(
                f,
                1.,
                0.22 * (n as f64).sqrt(),
                1.,
                (-0.06_f64).exp(),
                true,
            );
            p *= 1.4 / (n + 1) as f64;
        }
        total
    };
    let h = 1e-4;
    let gamma = (price(1. + h) + price(1. - h) - 2. * price(1.)) / (h * h);
    assert!((v.price - price(1.)).abs() < 1e-10, "{v:?}");
    assert!((v.gamma - gamma).abs() < 1e-6, "{v:?} vs {gamma}");
}

#[test]
fn fd_shout_preserves_small_atm_volatility_and_affine_locks() {
    let s = FdShoutSpec {
        spot: 1.,
        strike: 1.,
        rate: 0.04,
        div: 0.04,
        sigma: 1e-8,
        exercise: FdExerciseStyle::European,
        nx: 201,
        nt: 120,
        ..Default::default()
    };
    let atm = price_fd_black_scholes_shout(&s).unwrap();
    let expected = (-0.04_f64).exp() * ql_math::norm_pdf(0.);
    assert!((atm.price / s.sigma - expected).abs() < 0.0003, "{atm:?}");
    assert!((atm.gamma * s.sigma - expected).abs() < 0.002, "{atm:?}");

    // Zero strike makes every lock affine. With zero carry, the first
    // shout date has the largest remaining ATM option.
    let locked = price_fd_black_scholes_shout(&FdShoutSpec {
        strike: 0.,
        sigma: 0.22,
        exercise: FdExerciseStyle::Bermudan(vec![0.25, 0.5, 0.75]),
        ..s
    })
    .unwrap();
    let price = (-0.04_f64).exp() * (1. + black_scholes_price(1., 1., 0.22, 0.75, 0., 0., false));
    assert!(
        (locked.price - price).abs() < 1e-10,
        "{locked:?} vs {price}"
    );
    assert!(
        (locked.delta - price).abs() < 1e-9 && locked.gamma.abs() < 1e-8,
        "{locked:?}"
    );
}

#[test]
fn fd_shout_residual_atm_matches_the_multi_dividend_tree() {
    // Independent 4096-step backward CRR exercise on the escrowed stock.
    let v = price_fd_black_scholes_shout(&FdShoutSpec {
        spot: 1.,
        strike: 1.05,
        rate: 0.08,
        div: 0.015,
        sigma: 0.35,
        expiry: 3.,
        exercise: FdExerciseStyle::Bermudan(vec![0.75, 1.5, 2.25]),
        cash_dividends: vec![(0.75, 0.04), (1.5, 0.08), (2.25, 0.03)],
        nx: 241,
        nt: 240,
        ..Default::default()
    })
    .unwrap();
    assert!((v.price - 0.275568065257).abs() < 0.0001, "{v:?}");
}

#[test]
fn vecer_honors_both_sides_of_an_authorized_fixing() {
    for (past, call, expected, delta) in [
        (180., true, 80., 0.),
        (60., false, 40., 0.),
        (80., true, 0., 0.),
    ] {
        for expiry in [0., 1.] {
            let v = price_vecer_asian(&VecerAsianSpec {
                spot: 100.,
                strike_type: AsianStrikeType::AveragePrice { strike: 100. },
                is_call: call,
                expiry,
                rate: 0.04,
                div: 0.01,
                sigma: 0.2,
                exercise: FdExerciseStyle::Bermudan(vec![0.]),
                averaging: AsianAveragingSchedule::Discrete {
                    fixing_times: if expiry > 0. {
                        vec![0., 0.5, 1.]
                    } else {
                        vec![0.]
                    },
                    running_accumulator: past,
                    past_fixings: 1,
                },
                nz: 101,
                nt: 72,
                ..Default::default()
            })
            .unwrap();
            if expected > 0. || expiry == 0. {
                assert!(
                    (v.price - expected).abs() < 1e-10 && (v.delta - delta).abs() < 1e-10,
                    "{v:?}"
                );
            } else {
                assert!(v.price > 0.);
            }
        }
    }
}

#[test]
fn vecer_zero_strike_still_uses_the_exercise_schedule() {
    let s = VecerAsianSpec {
        spot: 1.,
        rate: 0.01,
        div: 0.,
        sigma: 0.2,
        strike_type: AsianStrikeType::AveragePrice { strike: 0. },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: vec![0.5, 1.],
            running_accumulator: 2.,
            past_fixings: 1,
        },
        nz: 161,
        nt: 96,
        ..Default::default()
    };
    let v = price_vecer_asian(&VecerAsianSpec {
        exercise: FdExerciseStyle::American,
        ..s.clone()
    })
    .unwrap();
    assert!(v.price >= 2., "{v:?}");
    let early = price_vecer_asian(&VecerAsianSpec {
        exercise: FdExerciseStyle::Bermudan(vec![0.5]),
        ..s.clone()
    })
    .unwrap();
    let european = price_vecer_asian(&s).unwrap();
    assert!(
        early.price >= 2. * (-0.005_f64).exp() - 1e-4 && european.price < 1.4,
        "{early:?} vs {european:?}"
    );
}

#[test]
fn vecer_floating_terminal_fixing_can_be_exercised_on_the_prior_average() {
    // At T either exercise against the known 80 or include S_T in the
    // average. The latter halves every positive payoff.
    for is_call in [true, false] {
        let v = price_vecer_asian(&VecerAsianSpec {
            spot: 100.,
            rate: 0.03,
            div: 0.01,
            sigma: 0.2,
            expiry: 1.,
            is_call,
            strike_type: AsianStrikeType::AverageStrike { strike_gearing: 1. },
            averaging: AsianAveragingSchedule::Discrete {
                fixing_times: vec![1.],
                running_accumulator: 80.,
                past_fixings: 1,
            },
            exercise: FdExerciseStyle::Bermudan(vec![1.]),
            nz: 401,
            nt: 200,
            ..Default::default()
        })
        .unwrap();
        let exact = black_scholes_price(100., 80., 0.2, 1., 0.03, 0.01, is_call);
        assert!((v.price - exact).abs() < 0.005, "{v:?} vs {exact}");
    }
}

#[test]
fn vecer_continuous_early_rights_resolve_the_small_volatility_limit() {
    let v = 1e-5;
    for scheme in [
        Fd1dScheme::TrBdf2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    ] {
        let solve = |exercise| {
            price_vecer_asian(&VecerAsianSpec {
                spot: 1.,
                rate: 0.,
                div: 0.,
                sigma: v,
                expiry: 1.,
                strike_type: AsianStrikeType::AveragePrice { strike: 1. },
                exercise,
                scheme,
                nz: 161,
                nt: 120,
                ..Default::default()
            })
            .unwrap()
        };
        let euro = solve(FdExerciseStyle::European);
        let at_maturity = solve(FdExerciseStyle::Bermudan(vec![1.]));
        let half = solve(FdExerciseStyle::Bermudan(vec![0.5]));
        let american = solve(FdExerciseStyle::American);
        // Conditional Gaussian integration of the running Brownian
        // average and its terminal conditional mean at the halfway date.
        assert!(
            (half.price / v - 0.24027947099).abs() < 0.0001,
            "{scheme:?} {half:?}"
        );
        assert!((half.delta - 0.54209887).abs() < 0.0001, "{half:?}");
        assert!((half.gamma * v - 0.81257684).abs() < 0.001, "{half:?}");
        assert_eq!(euro, at_maturity);
        assert!(
            american.price >= half.price && american.price < v,
            "{scheme:?} {american:?} vs {half:?}"
        );
    }
}

#[test]
fn bermudan_shout_prices_the_scheduled_cum_quote_and_retains_continuation() {
    // At valuation the holder compares a known lock with an ordinary
    // residual-equity Black option. A put may optimally pick either side.
    for (is_call, strike, rate) in [
        (true, 90., 0.05_f64),
        (false, 110., 0.05),
        (false, 300., 0.35),
    ] {
        let residual = 80.;
        let atm = black_scholes_price(residual, residual, 0.2, 1., rate, 0., is_call);
        let lock = atm
            + (if is_call {
                100. - strike
            } else {
                strike - 100.
            }) * (-rate).exp();
        let hold = black_scholes_price(residual, strike, 0.2, 1., rate, 0., is_call);
        let spec = FdShoutSpec {
            spot: 100.,
            strike,
            rate,
            is_call,
            sigma: 0.2,
            exercise: FdExerciseStyle::Bermudan(vec![0.]),
            cash_dividends: vec![(0., 20.)],
            nx: 401,
            ..Default::default()
        };
        let v = price_fd_black_scholes_shout(&spec).unwrap();
        assert!(
            (v.price - hold.max(lock)).abs() < 0.001,
            "{v:?} vs {lock} or {hold}"
        );
        if !is_call {
            let am = price_fd_black_scholes_shout(&FdShoutSpec {
                exercise: FdExerciseStyle::American,
                ..spec
            })
            .unwrap();
            assert!(am.price >= lock + 20. * (-rate).exp() - 0.001);
        }
    }
}

#[test]
fn bermudan_rights_must_fall_within_the_option_life() {
    let price = |dates| {
        price_fd_black_scholes_shout(&FdShoutSpec {
            expiry: 1.,
            exercise: FdExerciseStyle::Bermudan(dates),
            ..Default::default()
        })
    };
    for bad in [1.0_f64.next_up(), -0.01, f64::NAN] {
        assert!(matches!(
            price(vec![0.5, bad]),
            Err(PdeError::InvalidParameters(_))
        ));
    }
    assert_eq!(
        price(vec![1., 0.5, 0.]).unwrap(),
        price(vec![0., 0.5, 1.]).unwrap()
    );
}
