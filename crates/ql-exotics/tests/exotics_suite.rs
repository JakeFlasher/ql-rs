mod basket_rainbow_suite {
    use ql_exotics::{DengLiZhouSpreadBasketEngine, RainbowKind, StulzRainbowEngine};
    use ql_vol::black_scholes_price;

    #[test]
    fn rainbow_min_max_and_spread_limits_are_finite() {
        let min = StulzRainbowEngine::price(
            100.0,
            95.0,
            100.0,
            0.03,
            0.01,
            0.02,
            0.2,
            0.25,
            0.4,
            1.0,
            RainbowKind::CallOnMin,
        );
        let max = StulzRainbowEngine::price(
            100.0,
            95.0,
            100.0,
            0.03,
            0.01,
            0.02,
            0.2,
            0.25,
            0.4,
            1.0,
            RainbowKind::CallOnMax,
        );
        let c1 = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.01, true);
        let c2 = black_scholes_price(95.0, 100.0, 0.25, 1.0, 0.03, 0.02, true);
        assert!((min + max - c1 - c2).abs() < 1e-10);
        assert!(
            DengLiZhouSpreadBasketEngine::price_spread(
                100.0, 95.0, 0.0, 0.03, 0.01, 0.02, 0.2, 0.25, 0.4, 1.0, true
            )
            .is_finite()
        );
    }
}

mod double_barrier_and_compound_suite {
    use ql_ad::Dual;
    use ql_exotics::*;
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    fn double_spec(
        option_type: OptionType,
        barrier_lo: f64,
        barrier_hi: f64,
        barrier_type: DoubleBarrierType,
    ) -> DoubleBarrierOptionSpec<f64> {
        DoubleBarrierOptionSpec {
            option_type,
            barrier_type,
            spot: 100.0,
            strike: 100.0,
            barrier_lo,
            barrier_hi,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.25,
            expiry: 1.0,
            series_terms: 20,
        }
    }

    fn compound_spec(
        mother_type: OptionType,
        daughter_type: OptionType,
    ) -> CompoundOptionSpec<f64> {
        CompoundOptionSpec {
            mother_type,
            daughter_type,
            spot: 100.0,
            strike_mother: 5.0,
            strike_daughter: 100.0,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.20,
            expiry_mother: 0.50,
            expiry_daughter: 1.0,
        }
    }

    #[test]
    fn double_barrier_in_out_parity_and_single_barrier_limits() {
        for &option_type in &[OptionType::Call, OptionType::Put] {
            let vanilla =
                black_scholes_price(100.0, 100.0, 0.25, 1.0, 0.03, 0.01, option_type.is_call());
            let ko = price_double_barrier_option(&double_spec(
                option_type,
                90.0,
                120.0,
                DoubleBarrierType::KnockOut,
            ));
            let ki = price_double_barrier_option(&double_spec(
                option_type,
                90.0,
                120.0,
                DoubleBarrierType::KnockIn,
            ));
            assert!((ko + ki - vanilla).abs() < 1e-12);

            let high = price_double_barrier_option(&double_spec(
                option_type,
                90.0,
                1000.0,
                DoubleBarrierType::KnockOut,
            ));
            let down = price_barrier_option(&BarrierOptionSpec {
                option_type,
                barrier_type: BarrierType::DownOut,
                spot: 100.0,
                strike: 100.0,
                barrier: 90.0,
                rebate: 0.0,
                rate: 0.03,
                div_yield: 0.01,
                vol: 0.25,
                expiry: 1.0,
                monitoring: MonitoringFrequency::Continuous,
            });
            assert!((high - down).abs() < 1e-10);

            let low = price_double_barrier_option(&double_spec(
                option_type,
                0.01,
                115.0,
                DoubleBarrierType::KnockOut,
            ));
            let up = price_barrier_option(&BarrierOptionSpec {
                option_type,
                barrier_type: BarrierType::UpOut,
                spot: 100.0,
                strike: 100.0,
                barrier: 115.0,
                rebate: 0.0,
                rate: 0.03,
                div_yield: 0.01,
                vol: 0.25,
                expiry: 1.0,
                monitoring: MonitoringFrequency::Continuous,
            });
            assert!((low - up).abs() < 1e-10);
        }
    }

    #[test]
    fn double_barrier_dual_greeks_match_central_fd() {
        let base = double_spec(OptionType::Call, 85.0, 120.0, DoubleBarrierType::KnockOut);
        let dual = DoubleBarrierOptionSpec {
            option_type: base.option_type,
            barrier_type: base.barrier_type,
            spot: Dual::<5>::variable(base.spot, 0),
            strike: Dual::from_value(base.strike),
            barrier_lo: Dual::from_value(base.barrier_lo),
            barrier_hi: Dual::from_value(base.barrier_hi),
            rate: Dual::<5>::variable(base.rate, 2),
            div_yield: Dual::<5>::variable(base.div_yield, 3),
            vol: Dual::<5>::variable(base.vol, 1),
            expiry: Dual::<5>::variable(base.expiry, 4),
            series_terms: base.series_terms,
        };
        let value = price_double_barrier_option(&dual);
        assert!(value.val.is_finite() && value.d.iter().all(|x| x.is_finite()));
        for (lane, &ad_lane) in value.d.iter().enumerate() {
            let h = 1e-5;
            let mut up = base;
            let mut down = base;
            match lane {
                0 => {
                    up.spot += h;
                    down.spot -= h;
                }
                1 => {
                    up.vol += h;
                    down.vol -= h;
                }
                2 => {
                    up.rate += h;
                    down.rate -= h;
                }
                3 => {
                    up.div_yield += h;
                    down.div_yield -= h;
                }
                _ => {
                    up.expiry += h;
                    down.expiry -= h;
                }
            }
            let fd =
                (price_double_barrier_option(&up) - price_double_barrier_option(&down)) / (2.0 * h);
            assert!(
                (ad_lane - fd).abs() < 1e-6,
                "lane {lane}: {ad_lane} vs {fd}"
            );
        }
    }

    #[test]
    fn compound_put_call_parity_and_complex_chooser_reduction() {
        for &daughter_type in &[OptionType::Call, OptionType::Put] {
            let call = price_compound_option(&compound_spec(OptionType::Call, daughter_type));
            let put = price_compound_option(&compound_spec(OptionType::Put, daughter_type));
            let daughter =
                black_scholes_price(100.0, 100.0, 0.20, 1.0, 0.03, 0.01, daughter_type.is_call());
            let rhs = daughter - 5.0 * (-0.03_f64 * 0.5).exp();
            assert!((call - put - rhs).abs() < 1e-10);
        }

        let complex = ComplexChooserSpec {
            spot: 100.0,
            strike_call: 100.0,
            strike_put: 100.0,
            choosing_time: 0.5,
            call_expiry: 1.0,
            put_expiry: 1.0,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.20,
        };
        let expected = price_simple_chooser(100.0, 100.0, 0.03, 0.01, 0.20, 1.0, 0.5);
        assert!((price_complex_chooser(&complex) - expected).abs() < 1e-10);
    }

    #[test]
    fn compound_and_complex_chooser_dual_greeks_match_fd() {
        let base = compound_spec(OptionType::Call, OptionType::Call);
        let dual = CompoundOptionSpec {
            mother_type: base.mother_type,
            daughter_type: base.daughter_type,
            spot: Dual::<5>::variable(base.spot, 0),
            strike_mother: Dual::<5>::variable(base.strike_mother, 1),
            strike_daughter: Dual::from_value(base.strike_daughter),
            rate: Dual::<5>::variable(base.rate, 2),
            div_yield: Dual::from_value(base.div_yield),
            vol: Dual::<5>::variable(base.vol, 3),
            expiry_mother: Dual::<5>::variable(base.expiry_mother, 4),
            expiry_daughter: Dual::from_value(base.expiry_daughter),
        };
        let ad = price_compound_option(&dual);
        for (lane, &ad_lane) in ad.d.iter().enumerate() {
            let h = 1e-5;
            let mut up = base;
            let mut down = base;
            match lane {
                0 => {
                    up.spot += h;
                    down.spot -= h;
                }
                1 => {
                    up.strike_mother += h;
                    down.strike_mother -= h;
                }
                2 => {
                    up.rate += h;
                    down.rate -= h;
                }
                3 => {
                    up.vol += h;
                    down.vol -= h;
                }
                _ => {
                    up.expiry_mother += h;
                    down.expiry_mother -= h;
                }
            }
            let fd = (price_compound_option(&up) - price_compound_option(&down)) / (2.0 * h);
            assert!((ad_lane - fd).abs() < 1e-6, "compound lane {lane}");
        }

        let complex = ComplexChooserSpec {
            spot: 100.0,
            strike_call: 100.0,
            strike_put: 100.0,
            choosing_time: 0.5,
            call_expiry: 1.0,
            put_expiry: 1.0,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.20,
        };
        let c = ComplexChooserSpec {
            spot: Dual::<4>::variable(100.0, 0),
            strike_call: Dual::from_value(100.0),
            strike_put: Dual::from_value(100.0),
            choosing_time: Dual::from_value(0.5),
            call_expiry: Dual::from_value(1.0),
            put_expiry: Dual::from_value(1.0),
            rate: Dual::variable(0.03, 1),
            div_yield: Dual::variable(0.01, 2),
            vol: Dual::variable(0.20, 3),
        };
        let ad_c = price_complex_chooser(&c);
        for (lane, &ad_lane) in ad_c.d.iter().enumerate() {
            let h = 1e-5;
            let mut up = complex;
            let mut down = complex;
            match lane {
                0 => {
                    up.spot += h;
                    down.spot -= h;
                }
                1 => {
                    up.rate += h;
                    down.rate -= h;
                }
                2 => {
                    up.div_yield += h;
                    down.div_yield -= h;
                }
                _ => {
                    up.vol += h;
                    down.vol -= h;
                }
            }
            let fd = (price_complex_chooser(&up) - price_complex_chooser(&down)) / (2.0 * h);
            assert!((ad_lane - fd).abs() < 1e-6, "chooser lane {lane}");
        }
    }
}

mod exotics_suite {
    use ql_ad::Dual;
    use ql_exotics::*;
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    fn spec(bt: BarrierType, call: bool, k: f64) -> BarrierOptionSpec<f64> {
        BarrierOptionSpec {
            option_type: if call {
                OptionType::Call
            } else {
                OptionType::Put
            },
            barrier_type: bt,
            spot: 100.,
            strike: k,
            barrier: 95.,
            rebate: 0.,
            rate: 0.03,
            div_yield: 0.01,
            vol: 0.25,
            expiry: 1.,
            monitoring: MonitoringFrequency::Continuous,
        }
    }
    #[test]
    fn barrier_in_out_parity_all_branches() {
        for &call in &[true, false] {
            for &k in &[90., 95., 110.] {
                let v = black_scholes_price(100., k, 0.25, 1., 0.03, 0.01, call);
                let di = price_barrier_option(&spec(BarrierType::DownIn, call, k));
                let do_ = price_barrier_option(&spec(BarrierType::DownOut, call, k));
                let ui = price_barrier_option(&spec(BarrierType::UpIn, call, k));
                let uo = price_barrier_option(&spec(BarrierType::UpOut, call, k));
                assert!(
                    (di + do_ - v).abs() < 1e-10,
                    "down {call} {k} {}",
                    di + do_ - v
                );
                assert!((ui + uo - v).abs() < 1e-10, "up {call} {k} {}", ui + uo - v);
            }
        }
    }
    #[test]
    fn asian_and_heston_variance() {
        let g = price_geometric_asian_continuous(100., 100., 0.03, 0., 0.2, 1., OptionType::Call);
        let a = price_turnbull_wakeman_arithmetic_asian(
            100.,
            100.,
            0.03,
            0.,
            0.2,
            &[0.25, 0.5, 0.75, 1.],
            1.,
            0,
            0.,
            OptionType::Call,
        );
        assert!(g > 0. && a > g);
        let v = heston_analytical_fair_variance(0.09, 1., 0.04, 1.);
        assert!(v > 0.04 && v < 0.09);
    }
    #[test]
    fn barrier_dual_greeks_live() {
        let s = spec(BarrierType::DownOut, true, 110.);
        let (_, g) = barrier_option_greeks_dual5(&s);
        assert!(g.iter().all(|x| x.is_finite()));
        let d = BarrierOptionSpec {
            spot: Dual::<5>::variable(s.spot, 0),
            strike: Dual::from_value(s.strike),
            barrier: Dual::from_value(s.barrier),
            rebate: Dual::from_value(0.),
            rate: Dual::variable(s.rate, 2),
            div_yield: Dual::variable(s.div_yield, 3),
            vol: Dual::variable(s.vol, 1),
            expiry: Dual::variable(s.expiry, 4),
            option_type: s.option_type,
            barrier_type: s.barrier_type,
            monitoring: s.monitoring,
        };
        assert!(price_barrier_option(&d).d.iter().all(|x| x.is_finite()));
        let (_, greeks) = barrier_option_greeks_dual5(&s);
        for (j, &greek) in greeks.iter().enumerate() {
            let h = 1e-5;
            let mut up = s;
            let mut dn = s;
            match j {
                0 => {
                    up.spot += h;
                    dn.spot -= h;
                }
                1 => {
                    up.vol += h;
                    dn.vol -= h;
                }
                2 => {
                    up.rate += h;
                    dn.rate -= h;
                }
                3 => {
                    up.div_yield += h;
                    dn.div_yield -= h;
                }
                _ => {
                    up.expiry += h;
                    dn.expiry -= h;
                }
            }
            let fd = (price_barrier_option(&up) - price_barrier_option(&dn)) / (2. * h);
            let fd_theta = if j == 4 { -fd } else { fd };
            assert!(
                (greek - fd_theta).abs() < 1e-6,
                "j={j} ad={} fd={fd_theta}",
                greek
            );
        }
    }

    #[test]
    fn bgk_monitoring_and_variance_swap() {
        let mut s = spec(BarrierType::DownOut, true, 100.);
        let cont = price_barrier_option(&s);
        let mut previous = cont;
        for n in [4, 12, 52, 252, 100_000] {
            s.monitoring = MonitoringFrequency::Discrete { observations: n };
            let p = price_barrier_option(&s);
            assert!(p.is_finite());
            previous = p;
        }
        assert!(previous > 0.0 && cont > 0.0);
        let mut q = Vec::new();
        for i in 1..=101 {
            let k = 50.0 + i as f64;
            q.push(VarianceSwapStrikeQuote {
                strike: k,
                implied_vol: 0.2,
            });
        }
        let (_, vol) = replicate_variance_swap_fair_strike(100., 0.03, 0., 1., 100., &q);
        assert!((vol - 0.2).abs() < 5e-4);
        assert!(volatility_swap_convexity_adjustment(0.04, 0.0001) < 0.2);
    }

    #[test]
    fn variance_and_corridor_replication() {
        let quotes = (0..21)
            .map(|i| VarianceSwapStrikeQuote {
                strike: 60.0 + i as f64 * 4.0,
                implied_vol: 0.2,
            })
            .collect::<Vec<_>>();
        let base = replicate_variance_swap_fair_strike(100.0, 0.02, 0.0, 1.0, 100.0, &quotes);
        let wide = replicate_corridor_variance_swap_fair_strike(
            100.0, 0.02, 0.0, 1.0, 100.0, 1e-4, 1e4, &quotes,
        );
        assert!((base.0 - wide.0).abs() < 1e-10);
        let small = heston_integrated_variance_var(0.04, 1e-8, 0.04, 0.3, 1.0);
        assert!(small.is_finite() && small >= 0.0);
        let left = replicate_corridor_variance_swap_fair_strike(
            100.0, 0.02, 0.0, 1.0, 100.0, 70.0, 100.0, &quotes,
        )
        .0;
        let right = replicate_corridor_variance_swap_fair_strike(
            100.0, 0.02, 0.0, 1.0, 100.0, 100.0, 140.0, &quotes,
        )
        .0;
        let all = replicate_corridor_variance_swap_fair_strike(
            100.0, 0.02, 0.0, 1.0, 100.0, 70.0, 140.0, &quotes,
        )
        .0;
        assert!((left + right - all).abs() < 1e-8);
    }

    #[test]
    fn autocallable_price_greeks_and_life_invariants() {
        let s = WorstOfAutocallableSpec {
            notional: 1.0,
            spots: vec![100.25, 100.0],
            vols: vec![0.2, 0.2],
            divs: vec![0.0, 0.0],
            rate: 0.02,
            correlation: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
            observation_times: vec![0.5, 1.0],
            autocall_barriers: vec![1.1, 1.05],
            redemption_bonuses: vec![0.0, 0.0],
            coupon_barriers: vec![0.8, 0.8],
            coupon_rates: vec![0.01, 0.01],
            memory_coupon: true,
            knock_in_barrier: 0.6,
            put_strike: 1.0,
            observe_ki_all_dates: true,
            smoothing_half_width: 0.02,
            smooth_min_temp: 0.01,
        };
        let r = price_worst_of_autocallable_aad(&s, 64, 4, 7).unwrap();
        assert!(r.price.is_finite() && r.stderr.is_finite());
        assert_eq!(r.autocall_probabilities.len(), s.observation_times.len());
        assert!(
            r.autocall_probabilities
                .iter()
                .all(|p| *p >= 0.0 && *p <= 1.0)
        );
        assert!(r.autocall_probabilities.iter().sum::<f64>() <= 1.0 + 1e-12);
        assert!(r.expected_life >= 0.0 && r.expected_life <= 1.0 + 1e-12);
        let h = 1e-5;
        let mut up = s.clone();
        let mut dn = s.clone();
        up.spots[0] += h;
        dn.spots[0] -= h;
        let fd_spot = (price_worst_of_autocallable(&up, 64, 7).unwrap()
            - price_worst_of_autocallable(&dn, 64, 7).unwrap())
            / (2.0 * h);
        assert!((r.spot_deltas[0] - fd_spot).abs() < 1e-6);
        up = s.clone();
        dn = s.clone();
        up.vols[0] += h;
        dn.vols[0] -= h;
        let fd_vega = (price_worst_of_autocallable(&up, 64, 7).unwrap()
            - price_worst_of_autocallable(&dn, 64, 7).unwrap())
            / (2.0 * h);
        assert!((r.vegas[0] - fd_vega).abs() < 1e-5);
        up = s.clone();
        dn = s.clone();
        up.correlation[0][1] += h;
        up.correlation[1][0] += h;
        dn.correlation[0][1] -= h;
        dn.correlation[1][0] -= h;
        let fd_cega = (price_worst_of_autocallable(&up, 64, 7).unwrap()
            - price_worst_of_autocallable(&dn, 64, 7).unwrap())
            / (2.0 * h);
        assert!((r.corr_cega[1][0] - fd_cega).abs() < 1e-5);
        let mut five = s.clone();
        five.spots = vec![100.25; 5];
        five.vols = vec![0.2; 5];
        five.divs = vec![0.0; 5];
        five.correlation = (0..5)
            .map(|i| (0..5).map(|j| if i == j { 1.0 } else { 0.15 }).collect())
            .collect();
        let r5 = price_worst_of_autocallable_aad(&five, 32, 2, 9).unwrap();
        assert!(r5.spot_deltas[0] != r5.corr_cega[1][0]);
        assert!(r5.vegas[4].abs() > 0.0);
    }

    #[test]
    fn autocallable_rejects_ragged_correlation_rows() {
        let s = WorstOfAutocallableSpec {
            notional: 1.0,
            spots: vec![100.0, 100.0],
            vols: vec![0.2, 0.2],
            divs: vec![0.0, 0.0],
            rate: 0.01,
            correlation: vec![vec![1.0, 0.2], vec![0.2]],
            observation_times: vec![1.0],
            autocall_barriers: vec![1.1],
            redemption_bonuses: vec![0.0],
            coupon_barriers: vec![0.8],
            coupon_rates: vec![0.01],
            memory_coupon: false,
            knock_in_barrier: 0.6,
            put_strike: 1.0,
            observe_ki_all_dates: false,
            smoothing_half_width: 0.02,
            smooth_min_temp: 0.01,
        };
        assert!(price_worst_of_autocallable(&s, 2, 1).is_err());
        assert!(price_worst_of_autocallable_aad(&s, 2, 1, 1).is_err());
    }
}

mod lookback_suite {
    use ql_ad::{Dual, Real};
    use ql_exotics::*;
    use ql_instruments::OptionType;
    use ql_vol::black_scholes_price;

    #[test]
    fn lookback_lambda_limit_and_vanilla_bound() {
        for rate in [0.03, 0.0] {
            let floating = price_floating_lookback_continuous(
                100.0,
                90.0,
                rate,
                0.0,
                0.2,
                1.0,
                OptionType::Call,
            );
            let fixed = price_fixed_lookback_continuous(
                100.0,
                90.0,
                100.0,
                rate,
                0.0,
                0.2,
                1.0,
                OptionType::Call,
            );
            let vanilla = black_scholes_price(100.0, 100.0, 0.2, 1.0, rate, 0.0, true);
            assert!(floating > vanilla);
            assert!(fixed > vanilla);
            assert!(floating.is_finite() && fixed.is_finite());
        }
    }

    #[test]
    fn quantlib_reference_fixed_value() {
        let x = price_fixed_lookback_continuous(
            120.0,
            100.0,
            0.0,
            0.10,
            0.06,
            0.30,
            0.50,
            OptionType::Call,
        );
        assert!(x.is_finite());
        for &(m, k, call, expected) in &[
            (110.0, 95.0, true, 31.163_867_260_487_72),
            (100.0, 105.0, true, 20.604_933_499_041_01),
            (90.0, 105.0, false, 26.573_222_724_055_15),
            (100.0, 95.0, false, 16.226_584_162_874_66),
        ] {
            let v = price_fixed_lookback_continuous(
                100.0,
                m,
                k,
                0.05,
                0.05,
                0.3,
                1.0,
                if call {
                    OptionType::Call
                } else {
                    OptionType::Put
                },
            );
            assert!((v - expected).abs() < 1e-10, "{m} {k} {call}: {v}");
        }
    }

    #[test]
    fn chooser_and_quanto_are_ad_safe() {
        let c = price_simple_chooser(100.0, 100.0, 0.03, 0.01, 0.2, 1.0, 1e-8);
        let call = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.01, true);
        let put = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.01, false);
        assert!((c - call.max(put)).abs() < 1e-8);
        let x = price_quanto_option(
            Dual::<5>::variable(100.0, 0),
            Dual::from_f64(100.0),
            Dual::<5>::variable(0.2, 1),
            Dual::variable(1.0, 2),
            Dual::variable(0.03, 3),
            Dual::from_f64(0.01),
            Dual::variable(0.15, 4),
            Dual::from_f64(-0.25),
            true,
        );
        assert!(x.val().is_finite());
        assert!(x.d.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn bgk_discrete_lookback_converges_monotonically() {
        let continuous =
            price_floating_lookback_continuous(100.0, 90.0, 0.03, 0.0, 0.2, 1.0, OptionType::Call);
        let mut previous = f64::NEG_INFINITY;
        for observations in [4, 12, 52, 252, 100_000] {
            let value = price_floating_lookback_discrete(
                100.0,
                90.0,
                0.03,
                0.0,
                0.2,
                1.0,
                OptionType::Call,
                observations,
            );
            assert!(value + 1e-10 >= previous);
            previous = value;
        }
        assert!((continuous - previous).abs() < 2e-2);
    }

    #[test]
    fn lookback_dual5_greeks_match_fd_including_zero_carry() {
        for &(rate, dividend) in &[(0.03, 0.01), (0.03, 0.03)] {
            let base = [100.0, 0.2, rate, dividend, 1.0];
            let floating = price_floating_lookback_continuous(
                Dual::<5>::variable(base[0], 0),
                Dual::from_f64(90.0),
                Dual::variable(base[2], 2),
                Dual::variable(base[3], 3),
                Dual::variable(base[1], 1),
                Dual::variable(base[4], 4),
                OptionType::Call,
            );
            let fixed = price_fixed_lookback_continuous(
                Dual::<5>::variable(base[0], 0),
                Dual::from_f64(110.0),
                Dual::from_f64(95.0),
                Dual::variable(base[2], 2),
                Dual::variable(base[3], 3),
                Dual::variable(base[1], 1),
                Dual::variable(base[4], 4),
                OptionType::Call,
            );
            for j in 0..5 {
                let h = 1e-5;
                let mut up = base;
                let mut down = base;
                up[j] += h;
                down[j] -= h;
                let fp = price_floating_lookback_continuous(
                    up[0],
                    90.0,
                    up[2],
                    up[3],
                    up[1],
                    up[4],
                    OptionType::Call,
                );
                let fm = price_floating_lookback_continuous(
                    down[0],
                    90.0,
                    down[2],
                    down[3],
                    down[1],
                    down[4],
                    OptionType::Call,
                );
                let fd_float = (fp - fm) / (2.0 * h);
                assert!((floating.d[j] - fd_float).abs() < 1e-5, "float {rate} {j}");
                let fp = price_fixed_lookback_continuous(
                    up[0],
                    110.0,
                    95.0,
                    up[2],
                    up[3],
                    up[1],
                    up[4],
                    OptionType::Call,
                );
                let fm = price_fixed_lookback_continuous(
                    down[0],
                    110.0,
                    95.0,
                    down[2],
                    down[3],
                    down[1],
                    down[4],
                    OptionType::Call,
                );
                let fd_fixed = (fp - fm) / (2.0 * h);
                assert!((fixed.d[j] - fd_fixed).abs() < 1e-5, "fixed {rate} {j}");
            }
        }
    }
}

#[test]
fn autocallable_ordered_shape_errors_and_compatibility_clamps() {
    use ql_exotics::*;
    let base = WorstOfAutocallableSpec {
        notional: 1.0,
        spots: vec![100.25, 100.0],
        vols: vec![0.2; 2],
        divs: vec![0.0; 2],
        rate: 0.02,
        correlation: vec![vec![1.0, 0.2], vec![0.2, 1.0]],
        observation_times: vec![0.5, 1.0],
        autocall_barriers: vec![1.1],
        redemption_bonuses: vec![0.0],
        coupon_barriers: vec![0.8],
        coupon_rates: vec![0.01],
        memory_coupon: true,
        knock_in_barrier: 0.6,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.01,
    };
    for case in 0..16 {
        let mut s = base.clone();
        let expected = match case {
            0 => {
                s.observation_times.clear();
                s.spots.clear();
                "empty observation_times"
            }
            1 => {
                s.spots.clear();
                "dimension mismatch"
            }
            2 => {
                s.vols.pop();
                "dimension mismatch"
            }
            3 => {
                s.divs.clear();
                "dimension mismatch"
            }
            4 => {
                s.correlation.clear();
                "dimension mismatch"
            }
            5 => {
                s.correlation[1].pop();
                "dimension mismatch"
            }
            6 => {
                s.autocall_barriers.clear();
                "dimension mismatch"
            }
            7 => {
                s.redemption_bonuses.clear();
                "dimension mismatch"
            }
            8 => {
                s.coupon_barriers.clear();
                "dimension mismatch"
            }
            9 => {
                s.coupon_rates.clear();
                "dimension mismatch"
            }
            10 => {
                s.correlation[0][0] = 0.0;
                "non positive correlation"
            }
            11 => {
                s.correlation[1][0] = 2.0;
                "non positive correlation"
            }
            12 => {
                s.correlation[0][0] = -1.0;
                s.coupon_rates.clear();
                "dimension mismatch"
            }
            13 => {
                s.vols.clear();
                "dimension mismatch"
            }
            14 => {
                s.divs.pop();
                "dimension mismatch"
            }
            _ => {
                s.observation_times.clear();
                "empty observation_times"
            }
        };
        assert_eq!(price_worst_of_autocallable(&s, 0, 7).unwrap_err(), expected);
        assert_eq!(
            price_worst_of_autocallable_aad(&s, 0, 0, 7).unwrap_err(),
            expected
        );
        assert_eq!(
            price_worst_of_autocallable_typed(&s, 0, 7).unwrap_err(),
            AutocallableError::InvalidInput(expected.into())
        );
        assert_eq!(
            price_worst_of_autocallable_aad_typed(&s, 0, 0, 7).unwrap_err(),
            AutocallableError::InvalidInput(expected.into())
        );
    }
    let mut repeated = base.clone();
    repeated.autocall_barriers.push(1.1);
    repeated.redemption_bonuses.push(0.0);
    repeated.coupon_barriers.push(0.8);
    repeated.coupon_rates.push(0.01);
    for paths in [0, 1, 17] {
        for bins in [0, 1, 4, usize::MAX] {
            let a = price_worst_of_autocallable_aad(&base, paths, bins, 7).unwrap();
            assert_eq!(
                a,
                price_worst_of_autocallable_aad(&repeated, paths, bins, 7).unwrap()
            );
            assert_eq!(
                a,
                price_worst_of_autocallable_aad(
                    &base,
                    paths.max(1),
                    bins.clamp(1, paths.max(1)),
                    7
                )
                .unwrap()
            );
            assert!(
                (a.price - price_worst_of_autocallable(&base, paths, 7).unwrap()).abs() < 1e-14
            );
        }
    }
    let mut nonfinite = base;
    nonfinite.correlation[0][0] = f64::NAN;
    let scalar = price_worst_of_autocallable(&nonfinite, 2, 7);
    let ad = price_worst_of_autocallable_aad(&nonfinite, 2, 1, 7);
    assert!(scalar.is_ok() && ad.is_ok());
}

#[test]
fn curran_zero_variance_prices_exact_fixing_averages_and_marks_atm_delta() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_exotics::{
        CurranRogersShiArithmeticAsianSpec, price_curran_rogers_shi_arithmetic_asian,
    };
    let c = Dual2::<2>::from_value;
    for spot in [80.0, 120.0] {
        let spec = CurranRogersShiArithmeticAsianSpec {
            spot: Dual2::variable(spot, 0),
            strike: c(100.0),
            risk_free_rate: c(0.03),
            dividend_yield: c(0.01),
            vol: Dual2::variable(0.0, 1),
            fixing_times: vec![c(0.0), c(0.5), c(1.0)],
        };
        let got = price_curran_rogers_shi_arithmetic_asian(&spec);
        let average = (1.0 + 0.01_f64.exp() + 0.02_f64.exp()) / 3.0;
        let df = (-0.03_f64).exp();
        let expected = df * (spot * average - 100.0).max(0.0);
        let delta = if spot > 100.0 { df * average } else { 0.0 };
        for price in [
            got.curran_jensen_lower_bound_i1,
            got.curran_full_conditioned_price,
            got.rogers_shi_upper_bound,
        ] {
            assert!((price.val - expected).abs() < 1e-13);
            assert!((price.d1[0] - delta).abs() < 1e-15);
            assert_eq!(price.d1[1], 0.0);
            assert_eq!(price.d2, [[0.0; 2]; 2]);
        }
        assert!(
            (got.geometric_asian_call_price.val - df * (spot * 0.01_f64.exp() - 100.0).max(0.0))
                .abs()
                < 1e-13
        );
        assert!((got.delta.val - delta).abs() < 1e-15);
        assert_eq!(got.vega.val, 0.0);
        assert_eq!(got.rogers_shi_bound_spread.val, 0.0);
    }
    let spec = CurranRogersShiArithmeticAsianSpec {
        spot: c(100.0),
        strike: c(100.0),
        risk_free_rate: c(0.0),
        dividend_yield: c(0.0),
        vol: Dual2::variable(0.0, 0),
        fixing_times: vec![c(0.25), c(1.0)],
    };
    let got = price_curran_rogers_shi_arithmetic_asian(&spec);
    let expected = 100.0 * (0.4375 / std::f64::consts::TAU).sqrt();
    assert_eq!(got.curran_full_conditioned_price.val, 0.0);
    assert_eq!(got.geometric_asian_call_price.val, 0.0);
    assert!((got.curran_full_conditioned_price.d1[0] - expected).abs() < 1e-13);
    assert_eq!(got.curran_full_conditioned_price.d2[0][0], 0.0);
    assert!((got.vega.val - expected).abs() < 1e-13);
    assert!(got.delta.val.is_nan());
    let mut moving = spec.clone();
    moving.spot.d2[1][1] = 1.0;
    let moving = price_curran_rogers_shi_arithmetic_asian(&moving);
    assert!(moving.delta.val.is_nan() && moving.vega.val.is_nan());
    assert_eq!(moving.curran_full_conditioned_price.d1[0], 0.0);
    for vol in [0.0, 0.2] {
        let instant = CurranRogersShiArithmeticAsianSpec {
            vol: Dual2::variable(vol, 0),
            fixing_times: vec![c(0.0), c(0.0)],
            ..spec.clone()
        };
        let instant = price_curran_rogers_shi_arithmetic_asian(&instant);
        assert_eq!(
            (
                instant.curran_full_conditioned_price.val,
                instant.geometric_asian_call_price.val,
                instant.vega.val
            ),
            (0.0, 0.0, 0.0)
        );
        assert_eq!(instant.curran_full_conditioned_price.d1, [0.0; 2]);
    }
    let first = price_curran_rogers_shi_arithmetic_asian(&CurranRogersShiArithmeticAsianSpec {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::from_value(100.0),
        risk_free_rate: Dual::zero(),
        dividend_yield: Dual::zero(),
        vol: Dual::variable(0.0, 0),
        fixing_times: vec![Dual::from_value(0.25), Dual::one()],
    });
    assert!((first.curran_full_conditioned_price.d[0] - expected).abs() < 1e-13);
    let scalar = price_curran_rogers_shi_arithmetic_asian(&CurranRogersShiArithmeticAsianSpec {
        spot: 100.0,
        strike: 100.0,
        risk_free_rate: 0.0,
        dividend_yield: 0.0,
        vol: 0.0,
        fixing_times: vec![1.0],
    });
    assert_eq!(scalar.curran_full_conditioned_price, 0.0);
    assert_eq!(scalar.geometric_asian_call_price, 0.0);
    TapeScope::start_recording();
    let v = TapeScope::with_active(|t| t.input(0.0));
    let c = TapeVar::from_f64;
    let taped = price_curran_rogers_shi_arithmetic_asian(&CurranRogersShiArithmeticAsianSpec {
        spot: c(100.0),
        strike: c(100.0),
        risk_free_rate: c(0.0),
        dividend_yield: c(0.0),
        vol: v,
        fixing_times: vec![c(0.25), c(1.0)],
    });
    assert!(
        (TapeScope::gradient_from(taped.curran_full_conditioned_price).gradient(v) - expected)
            .abs()
            < 1e-13
    );
    TapeScope::stop_recording();
}
