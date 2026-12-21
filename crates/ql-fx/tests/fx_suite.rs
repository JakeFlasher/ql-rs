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
