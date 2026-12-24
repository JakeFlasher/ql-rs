mod fx_suite {
    use ql_ad::Dual;
    use ql_fx::*;

    fn quote() -> FxSmileQuote<f64> {
        FxSmileQuote {
            atm_vol: 0.10,
            rr_25d: 0.01,
            bf_25d: 0.005,
        }
    }

    #[test]
    fn sticky_delta_strikes_and_vanna_volga_pillar_interpolation() {
        let sm = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, quote());
        let dp = garman_kohlhagen_spot_delta(100.0, sm.k1, sm.sigma1, 1.0, 0.03, 0.01, false);
        let dc = garman_kohlhagen_spot_delta(100.0, sm.k3, sm.sigma3, 1.0, 0.03, 0.01, true);
        assert!((dp + 0.25).abs() < 1e-12);
        assert!((dc - 0.25).abs() < 1e-12);
        let atm_call = garman_kohlhagen_spot_delta(100.0, sm.k2, sm.sigma2, 1.0, 0.03, 0.01, true);
        let atm_put = garman_kohlhagen_spot_delta(100.0, sm.k2, sm.sigma2, 1.0, 0.03, 0.01, false);
        assert!((atm_call + atm_put - (-0.0)).abs() < 1e-12);
        assert!((sm.implied_vol(sm.k1) - sm.sigma1).abs() < 1e-12);
        assert!((sm.implied_vol(sm.k2) - sm.sigma2).abs() < 1e-12);
        assert!((sm.implied_vol(sm.k3) - sm.sigma3).abs() < 1e-12);
    }

    #[test]
    fn digital_and_barrier_cash_follow_deterministic_carry() {
        let flat = FxSmileQuote {
            atm_vol: 0.,
            rr_25d: 0.,
            bf_25d: 0.,
        };
        for (rd, rf) in [(0.05_f64, 0.), (0., 0.05)] {
            let sm = FxVannaVolgaSmile::new(1., rd, rf, 1., flat);
            let f = (rd - rf).exp();
            for k in [1.0_f64.midpoint(f), f] {
                let call = sm.price_digital_cash_dom(k, true);
                let put = sm.price_digital_cash_dom(k, false);
                assert_eq!(call, if f > k { (-rd).exp() } else { 0. });
                assert_eq!(call + put, (-rd).exp());
            }
            for atm_vol in [0., 1e-6] {
                let sm = FxVannaVolgaSmile::new(1., rd, rf, 1., FxSmileQuote { atm_vol, ..flat });
                let up = rd > rf;
                let hit = f.sqrt();
                let miss = f * f;
                assert!((sm.price_one_touch(hit, up, false) - (-0.5 * rd).exp()).abs() < 1e-10);
                assert!((sm.price_one_touch(hit, up, true) - (-rd).exp()).abs() < 1e-12);
                assert_eq!(sm.price_one_touch(miss, up, true), 0.);
                assert_eq!(sm.price_knock_out_barrier(1., hit, up, up), 0.);
                let untouched = sm.price_knock_out_barrier(1., miss, up, up);
                assert!((untouched - (-rd).exp() * (f - 1.).abs()).abs() < 1e-14);
            }
        }
        let tiny = FxVannaVolgaSmile::new(
            1.,
            0.,
            0.,
            1.,
            FxSmileQuote {
                atm_vol: 1e-15,
                ..flat
            },
        );
        assert!((tiny.price_digital_cash_dom(1., true) - 0.5).abs() < 1e-14);
    }

    #[test]
    fn touch_cash_with_negative_rates_and_tight_corridors() {
        let flat = FxSmileQuote {
            atm_vol: 0.2,
            rr_25d: 0.,
            bf_25d: 0.,
        };
        let sm = FxVannaVolgaSmile::new(1., -0.02, -0.04, 1., flat);
        // Integrate exp(.02*t) * a * phi(a/sqrt(t)) / t^(3/2), a = ln(1.2)/.2.
        assert!((sm.price_one_touch(1.2, true, false) - 0.3655822970765651).abs() < 1e-12);
        // Symmetric log barriers and zero drift. The second nonzero term is below 1e-120.
        let h = 0.04_f64;
        let sm = FxVannaVolgaSmile::new(1., 0.03, 0.01, 1., flat);
        let lambda = std::f64::consts::PI * 0.2 / (2. * h);
        let expected = 4. / std::f64::consts::PI * (-0.03 - 0.5 * lambda * lambda).exp();
        let value = sm.price_double_no_touch((-h).exp(), h.exp());
        assert!((value / expected - 1.).abs() < 1e-11);
    }

    #[test]
    fn smile_digitals_are_bounded_and_independent_of_quote_scale() {
        let q = FxSmileQuote {
            rr_25d: 0.03,
            ..quote()
        };
        let digital = |s, k, call| {
            FxVannaVolgaSmile::new(s, 0.03, 0.01, 1., q).price_digital_cash_dom(k, call)
        };
        for k in [0.8, 1.] {
            let call = digital(1., k, true);
            let put = digital(1., k, false);
            assert!(call >= 0. && put >= 0.);
            assert!((call + put - (-0.03_f64).exp()).abs() < 1e-14);
            assert!((digital(1e-12, k * 1e-12, true) - call).abs() < 1e-9);
        }
    }

    #[test]
    fn narrow_barrier_prices_agree_with_active_wing_quotes() {
        fn prices<T: ql_ad::Real>(sigma: f64, bf: T) -> [T; 3] {
            let d = T::from_f64;
            let smile = FxVannaVolgaSmile::new(
                d(1.),
                d(0.),
                d(0.),
                d(1.),
                FxSmileQuote {
                    atm_vol: d(sigma),
                    rr_25d: d(0.),
                    bf_25d: bf,
                },
            );
            let upper = d(1. + 1e-10);
            [
                smile.price_one_touch(upper, true, true),
                smile.price_double_no_touch(d(1. - 1e-10), upper),
                smile.price_knock_out_barrier(d(1.), upper, true, true),
            ]
        }
        let cash = prices(1e-10, 0.);
        let risk = prices(1e-10, Dual::<1>::variable(0., 0));
        for (price, jet) in cash.into_iter().zip(risk) {
            assert!(price.is_finite() && jet.d[0].is_finite());
            assert!((price - jet.val).abs() < 1e-14);
        }
        assert!((cash[1] - 0.37077750548465926).abs() < 1e-12);
        // With strike at spot the leading cubic term gains another factor of h.
        let sigma = 1e-8;
        let z = (1_f64 + 1e-10).ln() / sigma;
        let limit = sigma * z.powi(4) / (3. * std::f64::consts::TAU.sqrt());
        assert!((prices(sigma, 0.)[2] / limit - 1.).abs() < 1e-4);
    }

    #[test]
    fn knockout_cash_vanishes_cubically_as_strike_approaches_the_wall() {
        let sigma = 0.2;
        let smile = FxVannaVolgaSmile::new(
            1.,
            0.03,
            0.01,
            1.,
            FxSmileQuote {
                atm_vol: sigma,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        for (up, wall) in [(true, 1.2_f64), (false, 0.8)] {
            let h = wall.ln().abs();
            let density = (-0.5 * (h / sigma).powi(2)).exp() / std::f64::consts::TAU.sqrt();
            for gap in [1e-7, 1e-8, 1e-9] {
                let k = if up { wall - gap } else { wall + gap };
                let width = ((wall - k) / k).ln_1p().abs();
                // The payoff and the killed density vanish linearly at opposite edges.
                let limit = (-0.03_f64).exp() * wall * density * h * (width / sigma).powi(3) / 3.;
                let pv = smile.price_knock_out_barrier(k, wall, up, up);
                assert!(
                    (pv / limit - 1.).abs() < 1e-6,
                    "wall={wall}, gap={gap}, pv={pv}"
                );
            }
        }
    }

    #[test]
    fn simultaneous_kiko_and_double_out_recover_the_single_out() {
        fn kiko<T: ql_ad::Real>(expiry: T, is_call: bool, lower_ko: bool) -> T {
            let d = T::from_f64;
            price_fx_kiko_option(&FxKikoOptionSpec {
                spot: d(1.),
                strike: d(1.),
                lower_barrier: d(0.8),
                upper_barrier: d(1.2),
                vol: d(0.2),
                expiry,
                r_dom: d(0.03),
                r_for: d(0.01),
                is_call,
                lower_is_ko_upper_is_ki: lower_ko,
            })
        }
        let flat = FxVannaVolgaSmile::new(
            1.,
            0.03,
            0.01,
            1.,
            FxSmileQuote {
                atm_vol: 0.2,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        for is_call in [true, false] {
            let double = FxDoubleBarrier {
                side: if is_call {
                    FxOptionSide::Call
                } else {
                    FxOptionSide::Put
                },
                spot: 1.,
                strike: 1.,
                lower: 0.8,
                upper: 1.2,
                time: 1.,
                domestic_df: (-0.03_f64).exp(),
                foreign_df: (-0.01_f64).exp(),
                volatility: 0.2,
                previously_touched: false,
            }
            .price()
            .unwrap()
            .knock_out;
            for (lower_ko, wall) in [(true, 0.8), (false, 1.2)] {
                let single = flat.price_knock_out_barrier(1., wall, !lower_ko, is_call);
                let x = kiko(Dual::<1>::variable(1., 0), is_call, lower_ko);
                assert!((x.val + double - single).abs() < 1e-13);
                let h = 1e-5;
                let fd =
                    (kiko(1. + h, is_call, lower_ko) - kiko(1. - h, is_call, lower_ko)) / (2. * h);
                assert!((x.d[0] - fd).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn window_recognizes_known_touches_on_the_monitored_path() {
        for (rd, rf) in [(0.1_f64, 0.), (0., 0.1)] {
            let up = rd > rf;
            let price = |start, end, vol, barrier| {
                price_fx_window_barrier_option(&FxWindowBarrierSpec {
                    spot: 1.,
                    strike: 1.,
                    barrier,
                    vol,
                    expiry: 1.,
                    r_dom: rd,
                    r_for: rf,
                    window_start: start,
                    window_end: end,
                    is_up_and_out: up,
                    is_call: up,
                })
            };
            let vanilla = ((-rf).exp() - (-rd).exp()).abs();
            let wall = ((rd - rf) * 0.8).exp();
            assert!((price(-1., 0.5, 0., wall) - vanilla).abs() < 1e-14);
            assert_eq!(price(0.5, 0.8, 0., wall), 0.);
            assert_eq!(price(0.9, 2., 0., wall), 0.);
            assert_eq!(price(0., 0.5, 0.2, 1.), 0.);
        }
    }

    #[test]
    fn a_window_including_expiry_excludes_payoffs_beyond_the_wall() {
        for up in [false, true] {
            for start in [0., 0.4, 1.] {
                let wall = if up { 1.1 } else { 0.9 };
                let s = FxWindowBarrierSpec {
                    spot: 1.,
                    strike: wall,
                    barrier: wall,
                    vol: 0.2,
                    expiry: 1.,
                    r_dom: 0.03,
                    r_for: 0.01,
                    window_start: start,
                    window_end: 1.,
                    is_up_and_out: up,
                    is_call: up,
                };
                assert_eq!(price_fx_window_barrier_option(&s), 0.);
            }
        }
    }

    #[test]
    fn window_price_respects_the_observation_times_and_moving_boundary() {
        fn value<T: ql_ad::Real>(start: T, end: T, call: bool) -> T {
            let d = T::from_f64;
            price_fx_window_barrier_option(&FxWindowBarrierSpec {
                spot: d(100.),
                strike: d(100.),
                barrier: d(125.),
                vol: d(0.2),
                expiry: d(1.),
                r_dom: d(0.03),
                r_for: d(0.01),
                window_start: start,
                window_end: end,
                is_up_and_out: true,
                is_call: call,
            })
        }
        // Independent integration over both endpoint normals with conditional
        // bridge survival 1 - exp(-2 log(H/S1) log(H/S2) / (vol² dt)).
        for (start, end, call, expected) in [
            (0., 0.5, true, 5.794503557397833),
            (0.5, 0.5, true, 6.910530757150592),
            (0.1, 0.8, true, 3.326533647456419),
            (0.1, 0.8, false, 6.785657503803097),
        ] {
            assert!((value(start, end, call) - expected).abs() < 1e-11);
        }
        let ad = value(Dual::<2>::variable(0.1, 0), Dual::variable(0.8, 1), true);
        let h = 1e-5;
        for (i, a, b) in [(0, h, 0.), (1, 0., h)] {
            let up = value(0.1 + a, 0.8 + b, true);
            let down = value(0.1 - a, 0.8 - b, true);
            assert!((ad.d[i] - (up - down) / (2. * h)).abs() < 1e-8);
        }
        let s = FxWindowBarrierSpec {
            spot: 100.,
            strike: 100.,
            barrier: 85.,
            vol: 40.,
            expiry: 1.,
            r_dom: 0.03,
            r_for: 0.01,
            window_start: 1.,
            window_end: 1.,
            is_up_and_out: false,
            is_call: true,
        };
        // Every in-the-money path survives this terminal observation.
        let vanilla = garman_kohlhagen_price(100., 100., 40., 1., 0.03, 0.01, true);
        assert!((price_fx_window_barrier_option(&s) - vanilla).abs() < 1e-10);
    }

    #[test]
    fn flat_barrier_expiry_and_butterfly_risk_match_repricing() {
        fn prices<T: ql_ad::Real>(t: T, bf: T) -> [T; 4] {
            let d = T::from_f64;
            let sm = FxVannaVolgaSmile::new(
                d(1.1),
                d(0.03),
                d(0.01),
                t,
                FxSmileQuote {
                    atm_vol: d(0.2),
                    rr_25d: d(0.),
                    bf_25d: bf,
                },
            );
            [
                sm.price_knock_out_barrier(d(1.15), d(1.4), true, true),
                sm.price_one_touch(d(1.4), true, true),
                sm.price_one_touch(d(1.4), true, false),
                sm.price_double_no_touch(d(0.9), d(1.4)),
            ]
        }
        let ad = prices(Dual::<2>::variable(1., 0), Dual::variable(0., 1));
        let h = 1e-6;
        for (i, dt, db) in [(0, h, 0.), (1, 0., h)] {
            let up = prices(1. + dt, db);
            let dn = prices(1. - dt, -db);
            for j in 0..ad.len() {
                let fd = (up[j] - dn[j]) / (2. * h);
                assert!((ad[j].d[i] - fd).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn vanna_volga_dual3_quote_sensitivities_match_fd() {
        let base = quote();
        let strikes = [85.0, 95.0, 100.0, 110.0, 125.0];
        let h = 1e-6;
        for &k in &strikes {
            let q = FxSmileQuote {
                atm_vol: Dual::<3>::variable(base.atm_vol, 0),
                rr_25d: Dual::<3>::variable(base.rr_25d, 1),
                bf_25d: Dual::<3>::variable(base.bf_25d, 2),
            };
            let sm = FxVannaVolgaSmile::new(
                Dual::from_value(100.0),
                Dual::from_value(0.03),
                Dual::from_value(0.01),
                Dual::from_value(1.0),
                q,
            );
            let iv = sm.implied_vol(Dual::from_value(k));
            let pv = sm.price_vanna_volga(Dual::from_value(k), true);
            for j in 0..3 {
                let mut up = base;
                let mut dn = base;
                match j {
                    0 => {
                        up.atm_vol += h;
                        dn.atm_vol -= h;
                    }
                    1 => {
                        up.rr_25d += h;
                        dn.rr_25d -= h;
                    }
                    _ => {
                        up.bf_25d += h;
                        dn.bf_25d -= h;
                    }
                }
                let sup = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, up);
                let sdn = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, dn);
                let fd_iv = (sup.implied_vol(k) - sdn.implied_vol(k)) / (2.0 * h);
                let fd_pv =
                    (sup.price_vanna_volga(k, true) - sdn.price_vanna_volga(k, true)) / (2.0 * h);
                assert!((iv.d[j] - fd_iv).abs() < 1e-6, "iv k={k} j={j}");
                assert!((pv.d[j] - fd_pv).abs() < 1e-6, "pv k={k} j={j}");
            }
        }
    }
}

mod xccs_suite {
    use ql_ad::{Real, TapeVar};
    use ql_curves::{DiscountCurve, YieldTermStructure};
    use ql_fx::*;
    use ql_time::Date;

    fn curves() -> (Date, DiscountCurve<f64>, DiscountCurve<f64>) {
        let reference = Date::from_ymd(2024, 1, 2).unwrap();
        let times: Vec<f64> = (1..=5).map(|i| i as f64).collect();
        let domestic = DiscountCurve::new(
            reference,
            times.clone(),
            times.iter().map(|t| (-0.025 * t).exp()).collect(),
        );
        let foreign = DiscountCurve::new(
            reference,
            times.clone(),
            times.iter().map(|t| (-0.015 * t).exp()).collect(),
        );
        (reference, domestic, foreign)
    }

    fn quotes() -> Vec<XccsQuote> {
        (1..=5)
            .map(|year| XccsQuote {
                maturity_years: year as f64,
                basis_spread: 0.0005 + year as f64 * 0.0001,
            })
            .collect()
    }

    fn calibration_instrument(quote: &XccsQuote, spot: f64) -> ConstNotionalXccs {
        let n = quote.maturity_years.round() as usize;
        ConstNotionalXccs {
            dom_notional: spot,
            for_notional: 1.0,
            spot_fx: spot,
            payment_times: (1..=n).map(|i| i as f64).collect(),
            accrual_fractions: vec![1.0; n],
            for_basis_spread: quote.basis_spread,
            dom_spread: 0.0,
            receive_foreign: true,
        }
    }

    #[test]
    fn fx_forward_points_and_csa_df_round_trip() {
        let spot = 1.10;
        let dom = 0.96;
        let foreign = 0.98;
        let forward = fx_forward_rate(spot, dom, foreign);
        assert!((fx_swap_points(spot, dom, foreign) - (forward - spot)).abs() < 1e-14);
        assert!(
            (implied_foreign_csa_df_from_fx_forward(spot, forward, dom) - foreign).abs() < 1e-14
        );
    }

    #[test]
    fn xccs_bootstrap_reprices_and_zero_basis_degenerates_to_ois() {
        let (reference, domestic, foreign) = curves();
        let spot = 1.10;
        let quotes = quotes();
        let calibrated = CalibratedXccsCurve::bootstrap(
            reference,
            spot,
            domestic.clone(),
            foreign.clone(),
            &quotes,
        )
        .unwrap();
        for quote in &quotes {
            let instrument = calibration_instrument(quote, spot);
            let npv = instrument.npv(&domestic, &foreign, &calibrated.for_csa_curve);
            assert!(npv.abs() < 1e-12, "{}Y NPV={npv}", quote.maturity_years);
            let fair = instrument.fair_foreign_basis_spread(
                &domestic,
                &foreign,
                &calibrated.for_csa_curve,
            );
            assert!((fair - quote.basis_spread).abs() < 1e-12);
        }

        let zero_quotes: Vec<XccsQuote> = quotes
            .iter()
            .map(|q| XccsQuote {
                maturity_years: q.maturity_years,
                basis_spread: 0.0,
            })
            .collect();
        let zero = CalibratedXccsCurve::bootstrap(
            reference,
            spot,
            domestic.clone(),
            foreign.clone(),
            &zero_quotes,
        )
        .unwrap();
        for &t in &zero.for_csa_curve.times {
            assert!(
                (zero.for_csa_curve.discount_factor(t) - foreign.discount_factor(t)).abs() < 1e-12
            );
        }
    }

    #[test]
    fn xccs_ift_basis_dv01_matches_bump_and_rebootstrap() {
        let (reference, domestic, foreign) = curves();
        let spot = 1.10;
        let quotes = quotes();
        let calibrated = CalibratedXccsCurve::bootstrap(
            reference,
            spot,
            domestic.clone(),
            foreign.clone(),
            &quotes,
        )
        .unwrap();
        let portfolio = ConstNotionalXccs {
            dom_notional: 1_000.0,
            for_notional: 900.0,
            spot_fx: spot,
            payment_times: (1..=5).map(|i| i as f64).collect(),
            accrual_fractions: vec![1.0; 5],
            for_basis_spread: 0.0021,
            dom_spread: 0.0003,
            receive_foreign: true,
        };
        let (value, sensitivities) = calibrated.value_and_par_basis_dv01(|foreign_csa| {
            let domestic_ad = domestic.to_ad_curve(
                &domestic
                    .discounts
                    .iter()
                    .map(|&x| TapeVar::from_f64(x))
                    .collect::<Vec<_>>(),
            );
            let foreign_ad = foreign.to_ad_curve(
                &foreign
                    .discounts
                    .iter()
                    .map(|&x| TapeVar::from_f64(x))
                    .collect::<Vec<_>>(),
            );
            portfolio.npv(&domestic_ad, &foreign_ad, foreign_csa)
        });
        assert!(value.is_finite());
        assert_eq!(sensitivities.len(), quotes.len());

        let h = 1e-6;
        for (j, sensitivity) in sensitivities.iter().enumerate() {
            let mut up = quotes.clone();
            let mut down = quotes.clone();
            up[j].basis_spread += h;
            down[j].basis_spread -= h;
            let cup = CalibratedXccsCurve::bootstrap(
                reference,
                spot,
                domestic.clone(),
                foreign.clone(),
                &up,
            )
            .unwrap();
            let cdown = CalibratedXccsCurve::bootstrap(
                reference,
                spot,
                domestic.clone(),
                foreign.clone(),
                &down,
            )
            .unwrap();
            let vp = portfolio.npv(&domestic, &foreign, &cup.for_csa_curve);
            let vm = portfolio.npv(&domestic, &foreign, &cdown.for_csa_curve);
            let fd = (vp - vm) / (2.0 * h);
            assert!(
                (sensitivity - fd).abs() < 1e-6,
                "pillar {j}: {sensitivity} vs {fd}"
            );
        }
    }
}

mod deterministic_delta {
    use ql_ad::{Dual, Dual2};
    use ql_fx::{garman_kohlhagen_price, garman_kohlhagen_spot_delta, garman_kohlhagen_vega};

    #[test]
    fn carried_atm_kink_and_small_positive_volatility_share_the_same_forward() {
        let (rd, rf) = (0.03_f64, 0.01_f64);
        let f = (rd - rf).exp();
        for is_call in [true, false] {
            let delta = garman_kohlhagen_spot_delta(1., f, 0., 1., rd, rf, is_call);
            assert!(delta.is_nan());
            let sigma = 1e-16;
            let price = garman_kohlhagen_price(1., f, sigma, 1., rd, rf, is_call);
            let limit = (-rf).exp() * sigma / std::f64::consts::TAU.sqrt();
            assert!((price / limit - 1.).abs() < 1e-14);
        }
    }

    #[test]
    fn near_atm_greeks_keep_the_full_strike_gap() {
        let spot = 1.5_f64;
        let k = spot.next_up();
        let sigma = (k - spot) / k;
        let vega = garman_kohlhagen_vega(spot, k, sigma, 1., 0., 0.);
        let expected = spot * (-0.5_f64).exp() / std::f64::consts::TAU.sqrt();
        assert!((vega - expected).abs() < 1e-14);
        let delta = garman_kohlhagen_spot_delta(spot, k, sigma, 1., 0., 0., true);
        let smile = ql_fx::FxVannaVolgaSmile::new(
            spot,
            0.,
            0.,
            1.,
            ql_fx::FxSmileQuote {
                atm_vol: sigma,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        // d1 and d2 both tend to -1 along this sequence.
        for value in [delta, smile.price_digital_cash_dom(k, true)] {
            assert!((value - 0.15865525393145705).abs() < 1e-14);
        }
    }

    #[test]
    fn fx_deterministic_delta_matches_price_and_parity() {
        let mut residual = 0.0_f64;
        for (rd, rf) in [(0.03_f64, 0.01_f64), (-0.03, -0.01)] {
            for t in [-1.0_f64, 0.0, 2.0] {
                for vol in [-0.1, 0.0] {
                    for s in [80.0, 120.0] {
                        let carry = if t <= 0.0 { 1.0 } else { (-rf * t).exp() };
                        let m = if t <= 0.0 {
                            s - 100.0
                        } else {
                            s * carry - 100.0 * (-rd * t).exp()
                        };
                        let call = garman_kohlhagen_spot_delta(s, 100.0, vol, t, rd, rf, true);
                        let put = garman_kohlhagen_spot_delta(s, 100.0, vol, t, rd, rf, false);
                        assert_eq!(call, if m > 0.0 { carry } else { 0.0 });
                        assert_eq!(put, if m < 0.0 { -carry } else { 0.0 });
                        assert_eq!(call - put, carry);
                        for is_call in [true, false] {
                            let c = Dual::<1>::from_value;
                            let price = garman_kohlhagen_price(
                                Dual::variable(s, 0),
                                c(100.0),
                                c(vol),
                                c(t),
                                c(rd),
                                c(rf),
                                is_call,
                            );
                            let delta = garman_kohlhagen_spot_delta(
                                Dual::variable(s, 0),
                                c(100.0),
                                c(vol),
                                c(t),
                                c(rd),
                                c(rf),
                                is_call,
                            );
                            residual = residual.max((price.d[0] - delta.val).abs());
                            assert_eq!(delta.d, [0.0]);
                        }
                    }
                }
            }
        }
        for t in [-1.0, 0.0, 1.0] {
            for call in [true, false] {
                assert!(garman_kohlhagen_spot_delta(100.0, 100.0, 0.0, t, 0.0, 0.0, call).is_nan());
            }
        }
        assert!(residual < 5e-16);
        println!("price/delta residual={residual:.17e}; parity residual=0");
    }

    #[test]
    fn fx_discount_first_second_and_mixed_jets() {
        type D = Dual2<2>;
        let c = D::from_value;
        let mut residual = 0.0_f64;
        for rf in [-0.01_f64, 0.01] {
            let t = 2.0_f64;
            let carry = (-rf * t).exp();
            for spot in [80.0, 120.0] {
                let delta = |call| {
                    garman_kohlhagen_spot_delta(
                        c(spot),
                        c(100.0),
                        c(0.0),
                        D::variable(t, 1),
                        c(0.03),
                        D::variable(rf, 0),
                        call,
                    )
                };
                let parity = delta(true) - delta(false);
                assert!(
                    parity
                        .d1
                        .iter()
                        .chain(parity.d2.iter().flatten())
                        .all(|v| v.is_finite())
                );
                let expected = D {
                    val: carry,
                    d1: [-t * carry, -rf * carry],
                    d2: [
                        [t * t * carry, (rf * t - 1.0) * carry],
                        [(rf * t - 1.0) * carry, rf * rf * carry],
                    ],
                };
                residual = residual.max((parity.val - expected.val).abs());
                for i in 0..2 {
                    residual = residual.max((parity.d1[i] - expected.d1[i]).abs());
                    for j in 0..2 {
                        residual = residual.max((parity.d2[i][j] - expected.d2[i][j]).abs());
                    }
                }
                for call in [true, false] {
                    let expired = garman_kohlhagen_spot_delta(
                        c(spot),
                        c(100.0),
                        c(0.0),
                        D::variable(0.0, 1),
                        c(0.03),
                        D::variable(rf, 0),
                        call,
                    );
                    assert_eq!(expired.d1, [0.0; 2]);
                    assert_eq!(expired.d2, [[0.0; 2]; 2]);
                    assert!(
                        garman_kohlhagen_spot_delta(
                            c(100.0),
                            c(100.0),
                            c(0.0),
                            c(1.0),
                            c(0.0),
                            c(0.0),
                            call
                        )
                        .val
                        .is_nan()
                    );
                }
            }
        }
        assert!(residual < 5e-16);
        println!("carried Dual2 maximum residual={residual:.17e}");
    }
}

#[test]
fn zero_volatility_gk_fixed_atm_right_jets_do_not_extend_to_moving_moneyness() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{garman_kohlhagen_price, garman_kohlhagen_vega};
    let expected = 39.89422804014327;
    let c = Dual2::<2>::from_value;
    for call in [true, false] {
        let price = garman_kohlhagen_price(
            c(100.0),
            c(100.0),
            Dual2::variable(0.0, 0),
            Dual2::variable(1.0, 1),
            c(0.0),
            c(0.0),
            call,
        );
        assert_eq!(price.val, 0.0);
        assert!((price.d1[0] - expected).abs() < 1e-13);
        assert_eq!(price.d2[0][0], 0.0);
        assert!((price.d2[0][1] - 0.5 * expected).abs() < 1e-13);
        let first = garman_kohlhagen_price(
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::<1>::variable(0.0, 0),
            Dual::one(),
            Dual::zero(),
            Dual::zero(),
            call,
        );
        assert!((first.d[0] - expected).abs() < 1e-13);
        for curvature_only in [false, true] {
            let mut spot = c(100.0);
            if curvature_only {
                spot.d2[1][1] = 1.0;
            } else {
                spot.d1[1] = 1.0;
            }
            let moving = garman_kohlhagen_price(
                spot,
                c(100.0),
                Dual2::variable(0.0, 0),
                c(1.0),
                c(0.0),
                c(0.0),
                call,
            );
            assert_eq!((moving.d1[0], moving.d2[0][1]), (0.0, 0.0));
        }
    }
    assert!((garman_kohlhagen_vega(100.0, 100.0, 0.0, 1.0, 0.0, 0.0) - expected).abs() < 1e-13);
    for (spot, strike, time) in [(99.0, 100.0, 1.0), (101.0, 100.0, 1.0), (100.0, 100.0, 0.0)] {
        assert_eq!(
            garman_kohlhagen_vega(spot, strike, 0.0, time, 0.0, 0.0),
            0.0
        );
    }
    let f = 100.0 * (0.02_f64).exp();
    let carry_vega = garman_kohlhagen_vega(100.0, f, 0.0, 1.0, 0.03, 0.01);
    assert!((carry_vega - expected * (-0.01_f64).exp()).abs() < 1e-13);
    TapeScope::start_recording();
    let v = TapeScope::with_active(|t| t.input(0.0));
    let price = garman_kohlhagen_price(
        TapeVar::from_f64(100.0),
        TapeVar::from_f64(100.0),
        v,
        TapeVar::one(),
        TapeVar::zero(),
        TapeVar::zero(),
        true,
    );
    assert!((TapeScope::gradient_from(price).gradient(v) - expected).abs() < 1e-13);
    TapeScope::stop_recording();
}

#[test]
fn inverse_normal_extreme_composed_jets_and_endpoints() {
    use ql_ad::{Dual2, Real};
    use ql_fx::{inv_norm_cdf_real, try_inv_norm_cdf_real};
    let p0 = 1e-300;
    let p = Dual2::<1> {
        val: p0,
        d1: [p0],
        d2: [[p0]],
    };
    let q = try_inv_norm_cdf_real(p).unwrap();
    let slope = p0 / q.val.norm_pdf();
    assert!((q.val + 37.047_096_299_361_2).abs() < 1e-13);
    assert!((q.d1[0] - slope).abs() < 2e-14);
    assert!((q.d2[0][0] - (slope + q.val * slope * slope)).abs() < 2e-14);
    assert!(try_inv_norm_cdf_real(0.0).is_err());
    assert!(try_inv_norm_cdf_real(1.0).is_err());
    assert_eq!(inv_norm_cdf_real(0.0), f64::NEG_INFINITY);
    assert_eq!(inv_norm_cdf_real(1.0), f64::INFINITY);
}

#[test]
fn checked_accumulator_rejects_an_overflowing_barrier_and_restores_the_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_fx::{
        FxError, WystupFxStructuredProductSpec, try_evaluate_wystup_fx_accumulator_and_dcd,
    };

    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let spec = WystupFxStructuredProductSpec {
        spot: TapeScope::with_active(|t| t.input(1.1)),
        accumulator_strike: c(1.05),
        knockout_barrier: c(f64::MAX),
        downside_gearing: c(2.0),
        domestic_rate: c(0.04),
        foreign_rate: c(0.02),
        volatility: c(0.18),
        fixing_times: vec![c(0.5), c(1.0)],
        guaranteed_fixings: 2,
        dcd_conversion_strike: c(1.0),
        dcd_tenor: c(1.0),
    };
    TapeScope::set_mark();
    assert!(matches!(
        try_evaluate_wystup_fx_accumulator_and_dcd(&spec),
        Err(FxError::InvalidQuote)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
}

#[test]
fn accumulator_nonlinear_root_annuls_all_mixed_residual_jets() {
    use ql_ad::{Dual2, Real};
    use ql_fx::{
        WystupFxStructuredProductSpec, garman_kohlhagen_price,
        try_evaluate_wystup_fx_accumulator_and_dcd,
    };
    type D = Dual2<2>;
    let c = D::from_value;
    let s = WystupFxStructuredProductSpec {
        spot: D::variable(1.1, 0),
        accumulator_strike: c(1.05),
        knockout_barrier: c(1.5),
        downside_gearing: c(2.0),
        domestic_rate: c(0.04),
        foreign_rate: c(0.02),
        volatility: D::variable(0.18, 1),
        fixing_times: vec![c(0.5), c(1.0)],
        guaranteed_fixings: 2,
        dcd_conversion_strike: c(1.0),
        dcd_tenor: c(1.0),
    };
    let r = try_evaluate_wystup_fx_accumulator_and_dcd(&s).unwrap();
    let mut residual = D::zero();
    for &t in &s.fixing_times {
        residual += garman_kohlhagen_price(
            s.spot,
            r.fair_zero_cost_accumulator_strike,
            s.volatility,
            t,
            s.domestic_rate,
            s.foreign_rate,
            true,
        ) - s.downside_gearing
            * garman_kohlhagen_price(
                s.spot,
                r.fair_zero_cost_accumulator_strike,
                s.volatility,
                t,
                s.domestic_rate,
                s.foreign_rate,
                false,
            );
    }
    assert!(residual.val.abs() < 1e-12);
    for i in 0..2 {
        assert!(residual.d1[i].abs() < 1e-11);
        for j in 0..2 {
            assert!(residual.d2[i][j].abs() < 1e-10, "{residual:?}");
        }
    }
}

fn castagna_spec() -> ql_fx::CastagnaFullVannaVolgaHedgeSpec {
    ql_fx::CastagnaFullVannaVolgaHedgeSpec {
        spot: 1.1,
        r_dom: 0.03,
        r_for: 0.0,
        expiry: 1.0,
        atm_vol: 0.2,
        rr_25d: -0.01,
        bf_25d: 0.005,
        target_strike: 1.15,
        knockout_barrier: 1.4,
        unwind_attenuation_factor: 0.5,
        is_up_and_out: true,
        is_call: true,
    }
}

#[test]
fn castagna_knock_out_respects_support_and_undiscounted_survival() {
    use ql_fx::try_evaluate_castagna_full_vanna_volga_hedge_and_barrier as price;
    let mut s = castagna_spec();
    s.r_for = 0.01;
    s.rr_25d = 0.;
    // Zero log drift gives the reflection-principle probability in either direction.
    for (up, strike, live, unreachable, touched) in
        [(true, 1.25, 1.4, 1.2, 1.09), (false, 0.95, 0.8, 1.0, 1.11)]
    {
        s.is_up_and_out = up;
        s.is_call = up;
        s.target_strike = strike;
        s.knockout_barrier = live;
        let h = (live / s.spot).ln().abs();
        let expected = 2. * ql_math::norm_cdf(h / s.atm_vol) - 1.;
        assert!((price(&s).unwrap().barrier_survival_probability - expected).abs() < 1e-14);
        for b in [unreachable, strike, touched, s.spot] {
            s.knockout_barrier = b;
            let v = price(&s).unwrap();
            assert_eq!(v.castagna_vv_knockout_price, 0.);
            if b == touched || b == s.spot {
                assert_eq!(v.barrier_survival_probability, 0.);
                assert_eq!(v.expected_conditional_hit_time_ratio, 0.);
            }
        }
    }
}

#[test]
fn castagna_preserves_a_small_positive_total_volatility() {
    let sd = 1e-10;
    let wall = 1_f64 + sd;
    let z = wall.ln() / sd;
    let survival = ql_math::norm_cdf(z + 0.5 * sd) - ql_math::norm_cdf(-z + 0.5 * sd) / wall;
    for (atm_vol, expiry) in [(sd, 1.), (0.1, 1e-18)] {
        let spec = ql_fx::CastagnaFullVannaVolgaHedgeSpec {
            spot: 1.,
            target_strike: 1.,
            knockout_barrier: wall,
            r_dom: 0.,
            r_for: 0.,
            atm_vol,
            expiry,
            rr_25d: 0.,
            bf_25d: 0.,
            ..castagna_spec()
        };
        let v = ql_fx::try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&spec).unwrap();
        assert!((v.barrier_survival_probability - survival).abs() < 1e-13);
        assert!((v.exact_vv_vanilla_price / sd - 1. / std::f64::consts::TAU.sqrt()).abs() < 1e-14);
    }
}

#[test]
fn checked_vanna_volga_hedge_rejects_singular_and_zero_spot() {
    use ql_fx::{
        evaluate_castagna_full_vanna_volga_hedge_and_barrier,
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier,
    };
    use ql_math::inv_norm_cdf;

    let mut s = castagna_spec();
    let alpha = -inv_norm_cdf(0.25_f64);
    let v3 = 0.5;
    let v1 = v3 + 2.0 * alpha;
    s.rr_25d = v3 - v1;
    s.bf_25d = 0.5 * (v1 + v3) - s.atm_vol;
    assert_eq!(
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&s).unwrap_err(),
        "singular or ill-conditioned FX vanna-volga hedge",
    );
    s = castagna_spec();
    s.spot = 0.0;
    assert!(try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&s).is_err());
    let checked =
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&castagna_spec()).unwrap();
    assert!(checked.greek_matching_max_residual < 1e-12);
    assert_eq!(
        checked.castagna_vv_knockout_price,
        evaluate_castagna_full_vanna_volga_hedge_and_barrier(&castagna_spec())
            .castagna_vv_knockout_price,
    );
}

#[test]
fn xccs_fractional_pillars_match_rebootstrap_and_unit_par_basis_dv01() {
    use ql_ad::{Real, TapeVar};
    use ql_curves::{DiscountCurve, YieldTermStructure};
    use ql_fx::{CalibratedXccsCurve, ConstNotionalXccs, XccsQuote};
    use ql_time::Date;

    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    let spot = 1.10;
    let maturities = [0.25, 0.5, 0.6, 1.0, 2.0];
    let flat_curve = |rate: f64| {
        DiscountCurve::new(
            reference,
            maturities.to_vec(),
            maturities.iter().map(|&t| (-rate * t).exp()).collect(),
        )
    };
    let domestic = flat_curve(0.025);
    let foreign = flat_curve(0.015);
    let quotes = maturities.map(|maturity_years| XccsQuote {
        maturity_years,
        basis_spread: 0.0005 + maturity_years * 0.0001,
    });
    let bootstrap = |quotes: &[XccsQuote]| {
        CalibratedXccsCurve::bootstrap(reference, spot, domestic.clone(), foreign.clone(), quotes)
            .unwrap()
    };
    let calibrated = bootstrap(&quotes);
    let bump = 1e-6;
    let bumped_curves: Vec<_> = (0..quotes.len())
        .map(|j| {
            let mut up = quotes;
            let mut down = quotes;
            up[j].basis_spread += bump;
            down[j].basis_spread -= bump;
            (bootstrap(&up).for_csa_curve, bootstrap(&down).for_csa_curve)
        })
        .collect();
    let constant_curve = |curve: &DiscountCurve| {
        curve.to_ad_curve(
            &curve
                .discounts
                .iter()
                .map(|&df| TapeVar::from_f64(df))
                .collect::<Vec<_>>(),
        )
    };

    for (i, quote) in quotes.iter().enumerate() {
        let step = if (quote.maturity_years - quote.maturity_years.round()).abs() < 1e-12 {
            1.0
        } else {
            0.25
        };
        let n = (quote.maturity_years / step).ceil().max(1.0) as usize;
        let (mut payment_times, mut accrual_fractions) =
            (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut prev = 0.0;
        for k in 1..=n {
            let t = (k as f64 * step).min(quote.maturity_years);
            payment_times.push(t);
            accrual_fractions.push(t - prev);
            prev = t;
        }
        let swap = ConstNotionalXccs {
            dom_notional: spot,
            for_notional: 1.0,
            spot_fx: spot,
            payment_times,
            accrual_fractions,
            for_basis_spread: quote.basis_spread,
            dom_spread: 0.0,
            receive_foreign: true,
        };
        let (npv, npv_sensitivities) = calibrated.value_and_par_basis_dv01(|curve| {
            swap.npv(&constant_curve(&domestic), &constant_curve(&foreign), curve)
        });
        let (par_basis, par_sensitivities) = calibrated.value_and_par_basis_dv01(|curve| {
            swap.fair_foreign_basis_spread(
                &constant_curve(&domestic),
                &constant_curve(&foreign),
                curve,
            )
        });
        assert!(npv.abs() < 1e-12);
        assert!((par_basis - quote.basis_spread).abs() < 1e-12);
        let annuity = spot
            * swap
                .payment_times
                .iter()
                .zip(&swap.accrual_fractions)
                .map(|(&t, &accrual)| accrual * calibrated.for_csa_curve.discount_factor(t))
                .sum::<f64>();

        for (j, (up, down)) in bumped_curves.iter().enumerate() {
            let npv_fd = (swap.npv(&domestic, &foreign, up) - swap.npv(&domestic, &foreign, down))
                / (2.0 * bump);
            let par_fd = (swap.fair_foreign_basis_spread(&domestic, &foreign, up)
                - swap.fair_foreign_basis_spread(&domestic, &foreign, down))
                / (2.0 * bump);
            assert!(
                (npv_sensitivities[j] - npv_fd).abs() < 1e-8,
                "NPV pillar {i}, quote {j}: {} vs {npv_fd}",
                npv_sensitivities[j],
            );
            assert!(
                (par_sensitivities[j] - par_fd).abs() < 1e-8,
                "par basis pillar {i}, quote {j}: {} vs {par_fd}",
                par_sensitivities[j],
            );
            let unit = if i == j { 1.0 } else { 0.0 };
            assert!(
                (par_sensitivities[j] - unit).abs() < 1e-12,
                "unit par basis sensitivity at pillar {i}, quote {j}",
            );
            assert!(
                (npv_sensitivities[j] + unit * annuity).abs() < 1e-12,
                "par swap annuity sensitivity at pillar {i}, quote {j}",
            );
        }
    }
}

#[test]
fn vanna_volga_smile_degenerate_and_long_dated_em_regimes_are_finite() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_fx::{
        CastagnaFullVannaVolgaHedgeSpec, FxSmileQuote, FxVannaVolgaSmile,
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier,
    };

    // Zero ATM vol and zero expiry produce finite implied vol and option prices.
    let zero_vol = FxVannaVolgaSmile::new(
        1.10,
        0.03,
        0.02,
        1.0,
        FxSmileQuote {
            atm_vol: 0.0,
            rr_25d: 0.0,
            bf_25d: 0.0,
        },
    );
    assert_eq!(zero_vol.implied_vol(1.10), 0.0);
    assert!(zero_vol.price_vanna_volga(1.10, true).is_finite());
    assert!(zero_vol.implied_vol_and_strike_slope(1.10).0.is_finite());

    let zero_exp = FxVannaVolgaSmile::new(
        1.10,
        0.03,
        0.02,
        0.0,
        FxSmileQuote {
            atm_vol: 0.12,
            rr_25d: -0.01,
            bf_25d: 0.005,
        },
    );
    assert_eq!(zero_exp.implied_vol(1.10), 0.12);
    assert!(zero_exp.price_vanna_volga(1.05, true).is_finite());

    // r_for * T = ln(2) does not collapse pillars into 0/0 NaN.
    let ln2_smile = FxVannaVolgaSmile::new(
        1.10,
        0.05,
        2.0_f64.ln() / 5.0,
        5.0,
        FxSmileQuote {
            atm_vol: 0.12,
            rr_25d: 0.0,
            bf_25d: 0.0,
        },
    );
    assert!((ln2_smile.implied_vol(1.12) - 0.12).abs() < 1e-12);
    assert!(ln2_smile.price_vanna_volga(1.12, true).is_finite());

    // Long-dated high-rate EM FX (r_for * T >= ln(4)) stays finite and well-ordered.
    let em_smile = FxVannaVolgaSmile::new(
        1.10,
        0.05,
        0.15,
        10.0,
        FxSmileQuote {
            atm_vol: 0.12,
            rr_25d: -0.01,
            bf_25d: 0.005,
        },
    );
    assert!(em_smile.k1.is_finite() && em_smile.k1 > 0.0);
    assert!(em_smile.k3.is_finite() && em_smile.k3 > em_smile.k2 && em_smile.k2 > em_smile.k1);
    assert!(em_smile.implied_vol(1.10).is_finite());
    assert!(em_smile.price_vanna_volga(1.10, true).is_finite());
    assert!(em_smile.price_digital_cash_dom(1.10, true).is_finite());

    // try_evaluate_castagna_full_vanna_volga_hedge_and_barrier rolls back tape on Err.
    let guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.input(1.10));
    let before = TapeScope::with_active(|t| t.len());
    let singular = CastagnaFullVannaVolgaHedgeSpec {
        spot,
        target_strike: TapeVar::from_f64(1.10),
        knockout_barrier: TapeVar::from_f64(1.25),
        r_dom: TapeVar::from_f64(0.03),
        r_for: TapeVar::from_f64(100.0),
        expiry: TapeVar::from_f64(10.0),
        atm_vol: TapeVar::from_f64(0.15),
        rr_25d: TapeVar::zero(),
        bf_25d: TapeVar::zero(),
        unwind_attenuation_factor: TapeVar::from_f64(0.5),
        is_up_and_out: true,
        is_call: true,
    };
    assert!(try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&singular).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn tarf_exact_cap_knocks_out_before_crash_ad_parity_and_checked_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_fx::{
        FxTarfCapConvention, FxTarfError, FxTarfSpec, price_fx_tarf_mc_ad, try_price_fx_tarf_mc_ad,
    };

    // (a) Low-vol 2-fixing path: fixing-1 gain (~0.2592) > target_profit (0.10),
    // fixing-2 crashes deeply (~0.370 vs strike 1.0, leveraged loss ~1.26).
    let eps = 1e-4;
    let two_fix = FxTarfSpec {
        notional: 1.0,
        spot: 1.50,
        strike: 1.0,
        r_dom: 0.0,
        r_for: 0.35,
        vol: 1e-6,
        fixing_times: vec![0.5, 4.0],
        target_profit: 0.10,
        downside_leverage: 2.0,
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: eps,
    };
    let v_exact = try_price_fx_tarf_mc_ad(&two_fix, 64, 17).unwrap();
    assert!(
        (v_exact.npv - 0.10).abs() < eps,
        "ExactCap failed to knock out before fixing-2 crash: npv={}",
        v_exact.npv
    );
    assert!(
        (v_exact.expected_accumulated_profit - 0.10).abs() < eps,
        "accumulated profit={}",
        v_exact.expected_accumulated_profit
    );
    assert!(
        (v_exact.expected_knockout_time - 0.5).abs() < eps,
        "expected knockout time={}",
        v_exact.expected_knockout_time
    );

    // FullCouponAtKnockOut pays full fixing-1 gain (~0.25918) and knocks out before fixing-2 crash.
    let two_fix_full = FxTarfSpec {
        cap_convention: FxTarfCapConvention::FullCouponAtKnockOut,
        ..two_fix.clone()
    };
    let v_full = try_price_fx_tarf_mc_ad(&two_fix_full, 64, 17).unwrap();
    let expected_gain1 = 1.50 * (-0.35_f64 * 0.5).exp() - 1.0;
    assert!((v_full.npv - expected_gain1).abs() < eps);
    assert!((v_full.expected_accumulated_profit - expected_gain1).abs() < eps);
    assert!((v_full.expected_knockout_time - 0.5).abs() < eps);

    // 3-fixing partial accumulation: fixing 1 accumulates ~0.1424 (< 0.16),
    // fixing 2 crosses 0.16 (raw ~0.1865), fixing 3 crashes deeply and incurs < O(eps) loss.
    let three_fix = FxTarfSpec {
        notional: 1.0,
        spot: 1.25,
        strike: 1.0,
        r_dom: 0.0,
        r_for: 0.18,
        vol: 1e-6,
        fixing_times: vec![0.5, 1.0, 5.0],
        target_profit: 0.16,
        downside_leverage: 2.0,
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: eps,
    };
    let v3 = try_price_fx_tarf_mc_ad(&three_fix, 64, 17).unwrap();
    assert!((v3.npv - 0.16).abs() < eps, "3-fix npv={}", v3.npv);
    assert!((v3.expected_accumulated_profit - 0.16).abs() < eps);
    assert!((v3.expected_knockout_time - 1.0).abs() < eps);

    // (b) Dual<4> and ArenaTape AD match CRN central FD for both cap conventions.
    for conv in [
        FxTarfCapConvention::ExactCap,
        FxTarfCapConvention::FullCouponAtKnockOut,
    ] {
        let mk_f64 = |x: [f64; 4]| FxTarfSpec {
            notional: 10.0,
            spot: x[0],
            strike: 1.0,
            r_dom: x[1],
            r_for: 0.01,
            vol: x[2],
            fixing_times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            target_profit: x[3],
            downside_leverage: 1.5,
            is_exporter_call: true,
            cap_convention: conv,
            smoothing_eps: 1e-3,
        };
        let x0 = [1.05, 0.02, 0.12, 0.15];
        let spec_d = FxTarfSpec {
            notional: Dual::<4>::from_value(10.0),
            spot: Dual::variable(x0[0], 0),
            strike: Dual::from_value(1.0),
            r_dom: Dual::variable(x0[1], 1),
            r_for: Dual::from_value(0.01),
            vol: Dual::variable(x0[2], 2),
            fixing_times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            target_profit: Dual::variable(x0[3], 3),
            downside_leverage: Dual::from_value(1.5),
            is_exporter_call: true,
            cap_convention: conv,
            smoothing_eps: 1e-3,
        };
        let d_val = try_price_fx_tarf_mc_ad(&spec_d, 256, 7).unwrap();

        let guard = TapeScope::guard();
        let vars = TapeScope::with_active(|t| {
            [
                t.input(x0[0]),
                t.input(x0[1]),
                t.input(x0[2]),
                t.input(x0[3]),
            ]
        });
        let spec_tv = FxTarfSpec {
            notional: TapeVar::from_f64(10.0),
            spot: vars[0],
            strike: TapeVar::from_f64(1.0),
            r_dom: vars[1],
            r_for: TapeVar::from_f64(0.01),
            vol: vars[2],
            fixing_times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            target_profit: vars[3],
            downside_leverage: TapeVar::from_f64(1.5),
            is_exporter_call: true,
            cap_convention: conv,
            smoothing_eps: 1e-3,
        };
        let tv_val = try_price_fx_tarf_mc_ad(&spec_tv, 256, 7).unwrap();
        let tape = guard.stop().expect("active tape");
        let grad = tape.gradient_from(tv_val.npv);

        let h = 1e-6;
        for i in 0..4 {
            let mut up = x0;
            let mut dn = x0;
            up[i] += h;
            dn[i] -= h;
            let fd = (price_fx_tarf_mc_ad(&mk_f64(up), 256, 7).npv
                - price_fx_tarf_mc_ad(&mk_f64(dn), 256, 7).npv)
                / (2.0 * h);
            assert!(
                (d_val.npv.d[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "conv={conv:?} lane {i}: dual={} fd={fd}",
                d_val.npv.d[i]
            );
            assert!(
                (grad.gradient(vars[i]) - d_val.npv.d[i]).abs() < 1e-11,
                "conv={conv:?} lane {i}: tape={} dual={}",
                grad.gradient(vars[i]),
                d_val.npv.d[i]
            );
        }
    }

    // (c) Checked boundary rejects invalid inputs and rolls back ArenaTape cleanly.
    assert!(matches!(
        try_price_fx_tarf_mc_ad(&two_fix, 0, 7),
        Err(FxTarfError::InvalidInput(_))
    ));
    let mut bad_spot = two_fix.clone();
    bad_spot.spot = 0.0;
    assert!(try_price_fx_tarf_mc_ad(&bad_spot, 16, 7).is_err());
    let mut bad_strike = two_fix.clone();
    bad_strike.strike = -1.0;
    assert!(try_price_fx_tarf_mc_ad(&bad_strike, 16, 7).is_err());
    let mut bad_tp = two_fix.clone();
    bad_tp.target_profit = 0.0;
    assert!(try_price_fx_tarf_mc_ad(&bad_tp, 16, 7).is_err());
    let mut bad_vol = two_fix.clone();
    bad_vol.vol = -0.05;
    assert!(try_price_fx_tarf_mc_ad(&bad_vol, 16, 7).is_err());
    let mut bad_lev = two_fix.clone();
    bad_lev.downside_leverage = -0.1;
    assert!(try_price_fx_tarf_mc_ad(&bad_lev, 16, 7).is_err());
    let mut bad_eps = two_fix.clone();
    bad_eps.smoothing_eps = -1e-4;
    assert!(try_price_fx_tarf_mc_ad(&bad_eps, 16, 7).is_err());
    for bad_times in [
        vec![],
        vec![0.0, 1.0],
        vec![-0.5, 1.0],
        vec![1.0, 0.5],
        vec![0.5, 0.5],
    ] {
        let mut s = two_fix.clone();
        s.fixing_times = bad_times;
        assert!(try_price_fx_tarf_mc_ad(&s, 16, 7).is_err());
    }
    let bad_nan_lane = FxTarfSpec {
        notional: Dual::<1>::from_value(1.0),
        spot: Dual {
            val: 1.1,
            d: [f64::NAN],
        },
        strike: Dual::from_value(1.0),
        r_dom: Dual::from_value(0.02),
        r_for: Dual::from_value(0.01),
        vol: Dual::from_value(0.1),
        fixing_times: vec![0.5, 1.0],
        target_profit: Dual::from_value(0.1),
        downside_leverage: Dual::from_value(2.0),
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: 1e-4,
    };
    assert!(try_price_fx_tarf_mc_ad(&bad_nan_lane, 16, 7).is_err());

    let guard = TapeScope::guard();
    let spot_tv = TapeScope::with_active(|t| t.input(1.1));
    let before = TapeScope::with_active(|t| t.len());
    let overflow_spec = FxTarfSpec {
        notional: TapeVar::from_f64(1e308),
        spot: spot_tv,
        strike: TapeVar::from_f64(1.0),
        r_dom: TapeVar::from_f64(-1000.0),
        r_for: TapeVar::from_f64(0.0),
        vol: TapeVar::from_f64(0.2),
        fixing_times: vec![1.0, 2.0],
        target_profit: TapeVar::from_f64(0.5),
        downside_leverage: TapeVar::from_f64(1.0),
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: 1e-4,
    };
    assert!(matches!(
        try_price_fx_tarf_mc_ad(&overflow_spec, 16, 7),
        Err(FxTarfError::NonFiniteOutput)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn vanna_volga_analytic_strike_slope_exact_for_dual_dual2_and_tape() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{FxSmileQuote, FxVannaVolgaSmile};

    let quote_f64 = FxSmileQuote {
        atm_vol: 0.14,
        rr_25d: -0.025,
        bf_25d: 0.008,
    };
    let smile_f64 = FxVannaVolgaSmile::new(1.10, 0.03, 0.01, 1.0, quote_f64);
    for &k in &[0.92, 1.05, 1.12, 1.28] {
        let (vol, slope) = smile_f64.implied_vol_and_strike_slope(k);
        assert!((vol - smile_f64.implied_vol(k)).abs() < 1e-15);

        // Exact d(implied_vol)/dk via Dual<1> agrees with analytic slope to machine precision.
        let smile_d = FxVannaVolgaSmile::new(
            Dual::<1>::from_value(1.10),
            Dual::from_value(0.03),
            Dual::from_value(0.01),
            Dual::from_value(1.0),
            FxSmileQuote {
                atm_vol: Dual::from_value(quote_f64.atm_vol),
                rr_25d: Dual::from_value(quote_f64.rr_25d),
                bf_25d: Dual::from_value(quote_f64.bf_25d),
            },
        );
        let iv_d = smile_d.implied_vol(Dual::variable(k, 0));
        assert!(
            (slope - iv_d.d[0]).abs() < 1e-13,
            "k={k}: analytic slope={slope} vs exact Dual={}",
            iv_d.d[0]
        );
    }

    // Dual2<2> second derivatives of (vol, slope) wrt (strike, rr_25d) and TapeVar match exact values.
    let k0 = 1.04;
    let smile_d2 = FxVannaVolgaSmile::new(
        Dual2::<2>::from_value(1.10),
        Dual2::from_value(0.03),
        Dual2::from_value(0.01),
        Dual2::from_value(1.0),
        FxSmileQuote {
            atm_vol: Dual2::from_value(quote_f64.atm_vol),
            rr_25d: Dual2::variable(quote_f64.rr_25d, 1),
            bf_25d: Dual2::from_value(quote_f64.bf_25d),
        },
    );
    let (v_d2, s_d2) = smile_d2.implied_vol_and_strike_slope(Dual2::variable(k0, 0));
    // d(vol)/dk == slope, d^2(vol)/dk^2 == d(slope)/dk, d^2(vol)/(dk drr) == d(slope)/drr!
    assert!((v_d2.d1[0] - s_d2.val).abs() < 1e-14);
    assert!((v_d2.d2[0][0] - s_d2.d1[0]).abs() < 1e-13);
    assert!((v_d2.d2[0][1] - s_d2.d1[1]).abs() < 1e-13);

    // Check d^2(slope)/dk^2 and d^2(slope)/(dk drr) via central FD of analytic slope.
    let hk = 1e-5;
    let hr = 1e-5;
    let slope_at = |k: f64, rr: f64| {
        FxVannaVolgaSmile::new(
            1.10,
            0.03,
            0.01,
            1.0,
            FxSmileQuote {
                rr_25d: rr,
                ..quote_f64
            },
        )
        .implied_vol_and_strike_slope(k)
        .1
    };
    let s0 = slope_at(k0, quote_f64.rr_25d);
    let fd_kk = (slope_at(k0 + hk, quote_f64.rr_25d) - 2.0 * s0
        + slope_at(k0 - hk, quote_f64.rr_25d))
        / (hk * hk);
    let fd_kr = (slope_at(k0 + hk, quote_f64.rr_25d + hr)
        - slope_at(k0 + hk, quote_f64.rr_25d - hr)
        - slope_at(k0 - hk, quote_f64.rr_25d + hr)
        + slope_at(k0 - hk, quote_f64.rr_25d - hr))
        / (4.0 * hk * hr);
    assert!((s_d2.d2[0][0] - fd_kk).abs() < 1e-5);
    assert!((s_d2.d2[0][1] - fd_kr).abs() < 1e-5);

    // ArenaTape matches Dual2 first derivatives to machine precision.
    let guard = TapeScope::guard();
    let (k_tv, rr_tv) = TapeScope::with_active(|t| (t.input(k0), t.input(quote_f64.rr_25d)));
    let smile_tv = FxVannaVolgaSmile::new(
        TapeVar::from_f64(1.10),
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.01),
        TapeVar::from_f64(1.0),
        FxSmileQuote {
            atm_vol: TapeVar::from_f64(quote_f64.atm_vol),
            rr_25d: rr_tv,
            bf_25d: TapeVar::from_f64(quote_f64.bf_25d),
        },
    );
    let (_, s_tv) = smile_tv.implied_vol_and_strike_slope(k_tv);
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(s_tv);
    assert!((grad.gradient(k_tv) - s_d2.d1[0]).abs() < 1e-13);
    assert!((grad.gradient(rr_tv) - s_d2.d1[1]).abs() < 1e-13);
}

#[test]
fn prdc_checked_ko_gating_principal_ad_and_tape_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_fx::{PrdcError, PrdcNoteSpec, price_prdc_note_hybrid, try_price_prdc_note_hybrid};

    let base = PrdcNoteSpec {
        notional: 100.0,
        spot_fx: 150.0,
        r_dom: 0.02,
        r_for: 0.04,
        a_dom: 0.05,
        sigma_dom: 0.008,
        a_for: 0.08,
        sigma_for: 0.01,
        sigma_fx: 0.12,
        rho_fx_dom: 0.3,
        rho_fx_for: -0.2,
        rho_dom_for: 0.25,
        coupon_times: vec![1.0, 2.0, 3.0],
        foreign_gearing: 0.15,
        domestic_gearing: 0.10,
        coupon_cap: 0.08,
        fx_knockout_barrier: Some(180.0),
    };

    // 1. Pre-coupon KO gating when h_ko <= spot_fx: coupon 1 is NOT paid.
    for h_ko in [150.0, 140.0] {
        let knocked = PrdcNoteSpec {
            fx_knockout_barrier: Some(h_ko),
            ..base.clone()
        };
        let legacy = price_prdc_note_hybrid(&knocked);
        assert_eq!(legacy.npv, 0.0);
        assert_eq!(legacy.expected_coupon_pv, 0.0);
        assert_eq!(legacy.survival_probability, 0.0);

        let checked_no_p = try_price_prdc_note_hybrid(&knocked, false).unwrap();
        assert_eq!(checked_no_p.npv, 0.0);
        assert_eq!(checked_no_p.expected_coupon_pv, 0.0);
        assert_eq!(checked_no_p.survival_probability, 0.0);

        let checked_with_p = try_price_prdc_note_hybrid(&knocked, true).unwrap();
        assert_eq!(checked_with_p.npv, 100.0);
        assert_eq!(checked_with_p.expected_coupon_pv, 0.0);
        assert_eq!(checked_with_p.survival_probability, 0.0);
    }

    // 2. Principal PV without KO equals notional * exp(-r_dom * t_last),
    //    and with live KO is strictly between terminal and first-date discounted par.
    let no_ko = PrdcNoteSpec {
        fx_knockout_barrier: None,
        ..base.clone()
    };
    let v_no_ko = try_price_prdc_note_hybrid(&no_ko, true).unwrap();
    let expected_par = 100.0 * (-0.02_f64 * 3.0).exp();
    assert!((v_no_ko.npv - v_no_ko.expected_coupon_pv - expected_par).abs() < 1e-12);
    assert_eq!(v_no_ko.survival_probability, 1.0);

    let v_live = try_price_prdc_note_hybrid(&base, true).unwrap();
    let v_live_no_p = try_price_prdc_note_hybrid(&base, false).unwrap();
    let prin_live = v_live.npv - v_live.expected_coupon_pv;
    assert!((v_live.expected_coupon_pv - v_live_no_p.npv).abs() < 1e-13);
    assert!(prin_live > expected_par && prin_live < 100.0 * (-0.02_f64).exp());
    assert!(v_live.expected_coupon_pv < v_no_ko.expected_coupon_pv);

    // 3. Dual<3> and ArenaTape AD match central FD.
    let eval_f64 = |s: f64, sig_fx: f64, rd: f64, incl: bool| {
        try_price_prdc_note_hybrid(
            &PrdcNoteSpec {
                spot_fx: s,
                sigma_fx: sig_fx,
                r_dom: rd,
                ..base.clone()
            },
            incl,
        )
        .unwrap()
        .npv
    };
    for incl in [false, true] {
        let d_spec = PrdcNoteSpec {
            notional: Dual::<3>::from_value(100.0),
            spot_fx: Dual::variable(150.0, 0),
            r_dom: Dual::variable(0.02, 2),
            r_for: Dual::from_value(0.04),
            a_dom: Dual::from_value(0.05),
            sigma_dom: Dual::from_value(0.008),
            a_for: Dual::from_value(0.08),
            sigma_for: Dual::from_value(0.01),
            sigma_fx: Dual::variable(0.12, 1),
            rho_fx_dom: Dual::from_value(0.3),
            rho_fx_for: Dual::from_value(-0.2),
            rho_dom_for: Dual::from_value(0.25),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: Dual::from_value(0.15),
            domestic_gearing: Dual::from_value(0.10),
            coupon_cap: Dual::from_value(0.08),
            fx_knockout_barrier: Some(Dual::from_value(180.0)),
        };
        let d_val = try_price_prdc_note_hybrid(&d_spec, incl).unwrap();

        let guard = TapeScope::guard();
        let (s_tv, sf_tv, rd_tv) =
            TapeScope::with_active(|t| (t.input(150.0), t.input(0.12), t.input(0.02)));
        let tv_spec = PrdcNoteSpec {
            notional: TapeVar::from_f64(100.0),
            spot_fx: s_tv,
            r_dom: rd_tv,
            r_for: TapeVar::from_f64(0.04),
            a_dom: TapeVar::from_f64(0.05),
            sigma_dom: TapeVar::from_f64(0.008),
            a_for: TapeVar::from_f64(0.08),
            sigma_for: TapeVar::from_f64(0.01),
            sigma_fx: sf_tv,
            rho_fx_dom: TapeVar::from_f64(0.3),
            rho_fx_for: TapeVar::from_f64(-0.2),
            rho_dom_for: TapeVar::from_f64(0.25),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: TapeVar::from_f64(0.15),
            domestic_gearing: TapeVar::from_f64(0.10),
            coupon_cap: TapeVar::from_f64(0.08),
            fx_knockout_barrier: Some(TapeVar::from_f64(180.0)),
        };
        let tv_val = try_price_prdc_note_hybrid(&tv_spec, incl).unwrap();
        let tape = guard.stop().expect("active tape");
        let grad = tape.gradient_from(tv_val.npv);

        let hs = 1e-4;
        let hv = 1e-5;
        let hr = 1e-5;
        let fd_s = (eval_f64(150.0 + hs, 0.12, 0.02, incl)
            - eval_f64(150.0 - hs, 0.12, 0.02, incl))
            / (2.0 * hs);
        let fd_v = (eval_f64(150.0, 0.12 + hv, 0.02, incl)
            - eval_f64(150.0, 0.12 - hv, 0.02, incl))
            / (2.0 * hv);
        let fd_r = (eval_f64(150.0, 0.12, 0.02 + hr, incl)
            - eval_f64(150.0, 0.12, 0.02 - hr, incl))
            / (2.0 * hr);
        assert!((d_val.npv.d[0] - fd_s).abs() < 1e-6);
        assert!((d_val.npv.d[1] - fd_v).abs() < 1e-5);
        assert!((d_val.npv.d[2] - fd_r).abs() < 1e-5);
        assert!((grad.gradient(s_tv) - d_val.npv.d[0]).abs() < 1e-11);
        assert!((grad.gradient(sf_tv) - d_val.npv.d[1]).abs() < 1e-10);
        assert!((grad.gradient(rd_tv) - d_val.npv.d[2]).abs() < 1e-9);
    }

    // 4. Input validation and ArenaTape rollback on Err.
    let mut bad = base.clone();
    bad.spot_fx = 0.0;
    assert!(matches!(
        try_price_prdc_note_hybrid(&bad, false),
        Err(PrdcError::InvalidInput(_))
    ));
    let mut bad_corr = base.clone();
    bad_corr.rho_fx_dom = 0.9;
    bad_corr.rho_fx_for = 0.9;
    bad_corr.rho_dom_for = -0.9;
    assert!(try_price_prdc_note_hybrid(&bad_corr, false).is_err());
    let mut bad_times = base.clone();
    bad_times.coupon_times = vec![2.0, 1.0];
    assert!(try_price_prdc_note_hybrid(&bad_times, false).is_err());
    let mut bad_ko = base.clone();
    bad_ko.fx_knockout_barrier = Some(-10.0);
    assert!(try_price_prdc_note_hybrid(&bad_ko, false).is_err());

    let guard = TapeScope::guard();
    let s_tv = TapeScope::with_active(|t| t.input(150.0));
    let before = TapeScope::with_active(|t| t.len());
    let overflow_spec = PrdcNoteSpec {
        notional: TapeVar::from_f64(1e308),
        spot_fx: s_tv,
        r_dom: TapeVar::from_f64(-1000.0),
        r_for: TapeVar::from_f64(0.04),
        a_dom: TapeVar::from_f64(0.05),
        sigma_dom: TapeVar::from_f64(0.008),
        a_for: TapeVar::from_f64(0.08),
        sigma_for: TapeVar::from_f64(0.01),
        sigma_fx: TapeVar::from_f64(0.12),
        rho_fx_dom: TapeVar::from_f64(0.3),
        rho_fx_for: TapeVar::from_f64(-0.2),
        rho_dom_for: TapeVar::from_f64(0.25),
        coupon_times: vec![1.0, 2.0],
        foreign_gearing: TapeVar::from_f64(0.15),
        domestic_gearing: TapeVar::from_f64(0.10),
        coupon_cap: TapeVar::from_f64(0.08),
        fx_knockout_barrier: None,
    };
    assert!(matches!(
        try_price_prdc_note_hybrid(&overflow_spec, true),
        Err(PrdcError::NonFiniteOutput)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn prdc_ko_truncates_coupon_upside_at_barrier_and_zeroes_unreachable_strikes() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{PrdcNoteSpec, try_price_prdc_note_hybrid};

    // Base parameters where K1 = spot * (g_d / g_f) and K2 = spot * ((g_d + cap) / g_f).
    // With spot = 100, g_f = 0.10, g_d = 0.12, cap = 0.08 => K1 = 120, K2 = 200.
    let base = PrdcNoteSpec {
        notional: 100.0,
        spot_fx: 100.0,
        r_dom: 0.02,
        r_for: 0.04,
        a_dom: 0.05,
        sigma_dom: 0.006,
        a_for: 0.08,
        sigma_for: 0.008,
        sigma_fx: 0.18,
        rho_fx_dom: 0.25,
        rho_fx_for: -0.20,
        rho_dom_for: 0.30,
        coupon_times: vec![1.0, 2.0, 3.0],
        foreign_gearing: 0.10,
        domestic_gearing: 0.12,
        coupon_cap: 0.08,
        fx_knockout_barrier: Some(115.0),
    };

    // 1. K1 = 120 >= H_KO = 115 (and K1 == H_KO = 120):
    //    Any surviving path has S_t < H_KO <= K1, so coupon payoff is identically 0!
    //    Survival probability remains strictly positive (H_KO > spot = 100), so principal is live.
    for h_ko in [115.0, 120.0] {
        let spec = PrdcNoteSpec {
            fx_knockout_barrier: Some(h_ko),
            ..base.clone()
        };
        let no_p = try_price_prdc_note_hybrid(&spec, false).unwrap();
        let with_p = try_price_prdc_note_hybrid(&spec, true).unwrap();
        assert_eq!(no_p.expected_coupon_pv, 0.0);
        assert_eq!(no_p.npv, 0.0);
        assert_eq!(with_p.expected_coupon_pv, 0.0);
        assert!(no_p.survival_probability > 0.0 && no_p.survival_probability < 1.0);
        assert!(with_p.npv > 100.0 * (-0.02_f64 * 3.0).exp());
    }

    // 2. K1 = 120 < H_KO = 150 < K2 = 200:
    //    Payoff is strictly truncated at H_KO = 150 (never exceeding g_f * (H_KO - K1) / S0 = 0.03),
    //    whereas the old unconditional_call_spread * surv leaked upside up to K2 = 200 (0.08).
    let mid_spec = PrdcNoteSpec {
        fx_knockout_barrier: Some(150.0),
        ..base.clone()
    };
    let mid_rep = try_price_prdc_note_hybrid(&mid_spec, false).unwrap();
    // Increasing coupon_cap above (H_KO - K1) * g_f / S0 = 0.03 CANNOT change the KO coupon PV
    // because any path with S_t >= H_KO is already knocked out!
    let higher_cap_spec = PrdcNoteSpec {
        coupon_cap: 0.50,
        ..mid_spec.clone()
    };
    let higher_cap_rep = try_price_prdc_note_hybrid(&higher_cap_spec, false).unwrap();
    assert!(
        (mid_rep.expected_coupon_pv - higher_cap_rep.expected_coupon_pv).abs() < 1e-13,
        "K2 above H_KO must not affect KO coupon PV: {} vs {}",
        mid_rep.expected_coupon_pv,
        higher_cap_rep.expected_coupon_pv
    );
    // Strict upper bound: each coupon cannot exceed notional * g_f * (H_KO - K1) / S0 * dt * df * surv_i.
    assert!(mid_rep.expected_coupon_pv > 0.0);
    let max_per_coupon_sum: f64 = mid_spec
        .coupon_times
        .iter()
        .map(|&t| 100.0 * 0.10 * (150.0 - 120.0) / 100.0 * (-0.02 * t).exp())
        .sum();
    assert!(mid_rep.expected_coupon_pv < max_per_coupon_sum);

    // 3. Monotonicity in H_KO and convergence to no-KO price as H_KO -> infinity.
    let no_ko = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            fx_knockout_barrier: None,
            ..base.clone()
        },
        false,
    )
    .unwrap();
    let far_ko = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            fx_knockout_barrier: Some(1e4),
            ..base.clone()
        },
        false,
    )
    .unwrap();
    assert!(mid_rep.expected_coupon_pv < far_ko.expected_coupon_pv);
    assert!((far_ko.expected_coupon_pv - no_ko.expected_coupon_pv).abs() < 1e-10);

    // 4. Dual<2>, Dual2<2>, and TapeVar AD parity in (spot_fx, fx_knockout_barrier) for K1 < H_KO < K2.
    let eval_sh = |s: f64, h: f64| {
        try_price_prdc_note_hybrid(
            &PrdcNoteSpec {
                spot_fx: s,
                fx_knockout_barrier: Some(h),
                ..mid_spec.clone()
            },
            true,
        )
        .unwrap()
        .npv
    };
    let d1 = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            notional: Dual::<2>::from_value(100.0),
            spot_fx: Dual::variable(100.0, 0),
            r_dom: Dual::from_value(0.02),
            r_for: Dual::from_value(0.04),
            a_dom: Dual::from_value(0.05),
            sigma_dom: Dual::from_value(0.006),
            a_for: Dual::from_value(0.08),
            sigma_for: Dual::from_value(0.008),
            sigma_fx: Dual::from_value(0.18),
            rho_fx_dom: Dual::from_value(0.25),
            rho_fx_for: Dual::from_value(-0.20),
            rho_dom_for: Dual::from_value(0.30),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: Dual::from_value(0.10),
            domestic_gearing: Dual::from_value(0.12),
            coupon_cap: Dual::from_value(0.08),
            fx_knockout_barrier: Some(Dual::variable(150.0, 1)),
        },
        true,
    )
    .unwrap();
    let d2 = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            notional: Dual2::<2>::from_value(100.0),
            spot_fx: Dual2::variable(100.0, 0),
            r_dom: Dual2::from_value(0.02),
            r_for: Dual2::from_value(0.04),
            a_dom: Dual2::from_value(0.05),
            sigma_dom: Dual2::from_value(0.006),
            a_for: Dual2::from_value(0.08),
            sigma_for: Dual2::from_value(0.008),
            sigma_fx: Dual2::from_value(0.18),
            rho_fx_dom: Dual2::from_value(0.25),
            rho_fx_for: Dual2::from_value(-0.20),
            rho_dom_for: Dual2::from_value(0.30),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: Dual2::from_value(0.10),
            domestic_gearing: Dual2::from_value(0.12),
            coupon_cap: Dual2::from_value(0.08),
            fx_knockout_barrier: Some(Dual2::variable(150.0, 1)),
        },
        true,
    )
    .unwrap();
    let hs = 1e-4;
    let hh = 1e-4;
    let p0 = eval_sh(100.0, 150.0);
    let fd_s = (eval_sh(100.0 + hs, 150.0) - eval_sh(100.0 - hs, 150.0)) / (2.0 * hs);
    let fd_h = (eval_sh(100.0, 150.0 + hh) - eval_sh(100.0, 150.0 - hh)) / (2.0 * hh);
    let fd_ss = (eval_sh(100.0 + hs, 150.0) - 2.0 * p0 + eval_sh(100.0 - hs, 150.0)) / (hs * hs);
    let fd_hh = (eval_sh(100.0, 150.0 + hh) - 2.0 * p0 + eval_sh(100.0, 150.0 - hh)) / (hh * hh);
    assert!((d1.npv.d[0] - fd_s).abs() < 1e-6);
    assert!((d1.npv.d[1] - fd_h).abs() < 1e-6);
    assert!((d2.npv.d1[0] - d1.npv.d[0]).abs() < 1e-12);
    assert!((d2.npv.d2[0][0] - fd_ss).abs() < 1e-4);
    assert!((d2.npv.d2[1][1] - fd_hh).abs() < 1e-4);

    let guard = TapeScope::guard();
    let (s_tv, h_tv) = TapeScope::with_active(|t| (t.input(100.0), t.input(150.0)));
    let tv = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            notional: TapeVar::from_f64(100.0),
            spot_fx: s_tv,
            r_dom: TapeVar::from_f64(0.02),
            r_for: TapeVar::from_f64(0.04),
            a_dom: TapeVar::from_f64(0.05),
            sigma_dom: TapeVar::from_f64(0.006),
            a_for: TapeVar::from_f64(0.08),
            sigma_for: TapeVar::from_f64(0.008),
            sigma_fx: TapeVar::from_f64(0.18),
            rho_fx_dom: TapeVar::from_f64(0.25),
            rho_fx_for: TapeVar::from_f64(-0.20),
            rho_dom_for: TapeVar::from_f64(0.30),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: TapeVar::from_f64(0.10),
            domestic_gearing: TapeVar::from_f64(0.12),
            coupon_cap: TapeVar::from_f64(0.08),
            fx_knockout_barrier: Some(h_tv),
        },
        true,
    )
    .unwrap();
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(tv.npv);
    assert!((grad.gradient(s_tv) - d1.npv.d[0]).abs() < 1e-11);
    assert!((grad.gradient(h_tv) - d1.npv.d[1]).abs() < 1e-11);
}

#[test]
fn clark_fx_forward_volatility_agreement_uses_foreign_df_and_pct_of_spot_convention() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{
        ClarkFxForwardVolAgreementSpec, evaluate_clark_fx_forward_volatility_agreement,
        garman_kohlhagen_price,
    };

    let spec = ClarkFxForwardVolAgreementSpec {
        spot_fx: 1.15,
        domestic_rate_rd: 0.05,
        foreign_rate_rf: 0.02,
        front_expiry_t1: 0.5,
        back_expiry_t2: 1.5,
        atm_vol_t1: 0.14,
        atm_vol_t2: 0.18,
        smile_convexity_adj_bps: 25.0,
    };
    let rep = evaluate_clark_fx_forward_volatility_agreement(&spec);
    let tau = spec.back_expiry_t2 - spec.front_expiry_t1;
    let fwd_var = (spec.atm_vol_t2 * spec.atm_vol_t2 * spec.back_expiry_t2
        - spec.atm_vol_t1 * spec.atm_vol_t1 * spec.front_expiry_t1)
        / tau;
    let fwd_vol = fwd_var.sqrt();
    let fva_strike = fwd_vol + spec.smile_convexity_adj_bps * 1e-4;
    let df_f_t2 = (-spec.foreign_rate_rf * spec.back_expiry_t2).exp();
    let s = fva_strike * tau.sqrt();
    let expected_straddle_pct =
        2.0 * df_f_t2 * (ql_math::norm_cdf(0.5 * s) - ql_math::norm_cdf(-0.5 * s));
    assert!((rep.forward_atm_implied_vol - fwd_vol).abs() < 1e-14);
    assert!((rep.fva_fair_vol_strike - fva_strike).abs() < 1e-14);
    assert!((rep.forward_start_atm_straddle_pct - expected_straddle_pct).abs() < 1e-14);

    // Convention check: `% of S0` value is invariant to S0 and r_d, and depends on e^{-r_f T2}.
    let rep_diff_s_rd =
        evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
            spot_fx: 150.0,
            domestic_rate_rd: 0.11,
            ..spec
        });
    assert!(
        (rep.forward_start_atm_straddle_pct - rep_diff_s_rd.forward_start_atm_straddle_pct).abs()
            < 1e-15
    );

    // Exact Garman-Kohlhagen forward-start identity:
    // At T1 with strike set to F(T1, T2) = S_{T1} e^{(r_d - r_f)(T2 - T1)}, the T1 straddle
    // value is linear in S_{T1}, so its t=0 PV / S0 equals e^{-r_f T1} * GK_straddle(1, e^{(r_d-r_f)tau}, sigma, tau)
    // = 2 e^{-r_f T2} (Phi(d1) - Phi(d2)).
    let k_rel = ((spec.domestic_rate_rd - spec.foreign_rate_rf) * tau).exp();
    let gk_rel_straddle = garman_kohlhagen_price(
        1.0,
        k_rel,
        fva_strike,
        tau,
        spec.domestic_rate_rd,
        spec.foreign_rate_rf,
        true,
    ) + garman_kohlhagen_price(
        1.0,
        k_rel,
        fva_strike,
        tau,
        spec.domestic_rate_rd,
        spec.foreign_rate_rf,
        false,
    );
    let expected_from_gk = (-spec.foreign_rate_rf * spec.front_expiry_t1).exp() * gk_rel_straddle;
    assert!((rep.forward_start_atm_straddle_pct - expected_from_gk).abs() < 1e-13);

    // Dual, Dual2, and TapeVar AD wrt foreign_rate_rf and atm_vol_t2 match analytic derivatives.
    let d1 = evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
        spot_fx: Dual::<2>::from_value(1.15),
        domestic_rate_rd: Dual::from_value(0.05),
        foreign_rate_rf: Dual::variable(0.02, 0),
        front_expiry_t1: Dual::from_value(0.5),
        back_expiry_t2: Dual::from_value(1.5),
        atm_vol_t1: Dual::from_value(0.14),
        atm_vol_t2: Dual::variable(0.18, 1),
        smile_convexity_adj_bps: Dual::from_value(25.0),
    });
    let d2 = evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
        spot_fx: Dual2::<2>::from_value(1.15),
        domestic_rate_rd: Dual2::from_value(0.05),
        foreign_rate_rf: Dual2::variable(0.02, 0),
        front_expiry_t1: Dual2::from_value(0.5),
        back_expiry_t2: Dual2::from_value(1.5),
        atm_vol_t1: Dual2::from_value(0.14),
        atm_vol_t2: Dual2::variable(0.18, 1),
        smile_convexity_adj_bps: Dual2::from_value(25.0),
    });
    // d/d(r_f) [straddle_pct] == -T2 * straddle_pct, d^2/d(r_f)^2 == T2^2 * straddle_pct.
    assert!(
        (d1.forward_start_atm_straddle_pct.d[0]
            + spec.back_expiry_t2 * rep.forward_start_atm_straddle_pct)
            .abs()
            < 1e-14
    );
    assert!(
        (d2.forward_start_atm_straddle_pct.d2[0][0]
            - spec.back_expiry_t2 * spec.back_expiry_t2 * rep.forward_start_atm_straddle_pct)
            .abs()
            < 1e-14
    );
    let guard = TapeScope::guard();
    let (rf_tv, v2_tv) = TapeScope::with_active(|t| (t.input(0.02), t.input(0.18)));
    let tv = evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
        spot_fx: TapeVar::from_f64(1.15),
        domestic_rate_rd: TapeVar::from_f64(0.05),
        foreign_rate_rf: rf_tv,
        front_expiry_t1: TapeVar::from_f64(0.5),
        back_expiry_t2: TapeVar::from_f64(1.5),
        atm_vol_t1: TapeVar::from_f64(0.14),
        atm_vol_t2: v2_tv,
        smile_convexity_adj_bps: TapeVar::from_f64(25.0),
    });
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(tv.forward_start_atm_straddle_pct);
    assert!((grad.gradient(rf_tv) - d1.forward_start_atm_straddle_pct.d[0]).abs() < 1e-14);
    assert!((grad.gradient(v2_tv) - d1.forward_start_atm_straddle_pct.d[1]).abs() < 1e-14);
}
