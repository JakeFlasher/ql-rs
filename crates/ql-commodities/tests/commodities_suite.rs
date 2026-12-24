use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_commodities::*;
use ql_instruments::OptionType;

#[test]
fn seasonal_curve_and_ift_delta() {
    let s = SeasonalParams {
        a1: 0.01,
        b1: 0.02,
        a2: 0.003,
        b2: 0.004,
    };
    let c = CommodityFuturesCurve::from_futures_pillars(vec![1., 2., 3.], &[80., 82., 85.], s);
    for (i, &t) in [1., 2., 3.].iter().enumerate() {
        assert!((c.futures_price(t) - [80., 82., 85.][i]).abs() < 1e-12);
    }
    let cal = CalibratedCommodityCurve::new(vec![1., 2., 3.], vec![80., 82., 85.], s);
    let (base, d) = cal.dp_dfutures(|curve| curve.futures_price(Dual::from_value(2.5)));
    assert!((base - cal.curve().futures_price(2.5)).abs() < 1e-12);
    let (reverse, grad) =
        cal.value_and_par_futures_delta(|curve| curve.futures_price(TapeVar::from_f64(2.5)));
    assert_eq!(reverse, base);
    assert!(d.iter().zip(grad).all(|(a, b)| (a - b).abs() < 1e-12));
    for j in 0..3 {
        let h = 1e-5;
        let mut up = [80., 82., 85.];
        let mut dn = up;
        up[j] += h;
        dn[j] -= h;
        let vp = CalibratedCommodityCurve::new(vec![1., 2., 3.], up.to_vec(), s)
            .curve()
            .futures_price(2.5);
        let vm = CalibratedCommodityCurve::new(vec![1., 2., 3.], dn.to_vec(), s)
            .curve()
            .futures_price(2.5);
        assert!((d[j] - (vp - vm) / (2. * h)).abs() < 1e-6);
    }
}

#[test]
fn current_futures_quotes_drive_both_prices_and_quote_risk() {
    let seasonal = SeasonalParams {
        a1: 0.,
        b1: 0.,
        a2: 0.,
        b2: 0.,
    };
    let mut cal = CalibratedCommodityCurve::new(vec![1.], vec![100.], seasonal);
    let check = |cal: &CalibratedCommodityCurve, t: f64, quote: f64, deltas: &[f64]| {
        let value = cal.curve().futures_price(t);
        assert!((value - quote).abs() < 1e-12);
        let forward = cal.dp_dfutures(|curve| curve.futures_price(Dual::from_value(t)));
        let reverse =
            cal.value_and_par_futures_delta(|curve| curve.futures_price(TapeVar::from_f64(t)));
        for (price, risk) in [forward, reverse] {
            assert!((price - value).abs() < 1e-12);
            assert_eq!(risk.len(), deltas.len());
            assert!(risk.iter().zip(deltas).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    };
    cal.market_futures[0] = 120.;
    check(&cal, 1., 120., &[1.]);
    cal.times[0] = 0.5;
    cal.seasonal.a1 = 0.15;
    check(&cal, 0.5, 120., &[1.]);
    cal.times.push(1.);
    cal.market_futures.push(80.);
    check(&cal, 1., 80., &[0., 1.]);
}

#[test]
fn empty_seasonal_curve_still_evaluates_the_pricer_once() {
    let s = SeasonalParams {
        a1: 0.02,
        b1: 0.,
        a2: 0.,
        b2: 0.,
    };
    let cal = CalibratedCommodityCurve::new(vec![1.], vec![], s);
    let calls = std::cell::Cell::new(0);
    let forward = cal.dp_dfutures(|curve| {
        calls.set(calls.get() + 1);
        curve.futures_price(Dual::from_value(1.)) + 2.
    });
    let reverse =
        cal.value_and_par_futures_delta(|curve| curve.futures_price(TapeVar::from_f64(1.)) + 2.);
    assert_eq!(calls.get(), 1);
    assert_eq!(forward, (cal.curve().futures_price(1.) + 2., vec![]));
    assert_eq!(forward, reverse);
}

#[test]
fn futures_curve_rejects_duplicate_or_unsorted_pillars() {
    let seasonal = SeasonalParams {
        a1: 0.0,
        b1: 0.0,
        a2: 0.0,
        b2: 0.0,
    };
    assert!(CommodityFuturesCurve::new(vec![1.0, 1.0], vec![100.0, 101.0]).is_err());
    assert!(
        CalibratedCommodityCurve::try_new(vec![2.0, 1.0], vec![100.0, 101.0], seasonal,).is_err()
    );
    for a1 in [f64::NAN, f64::MAX] {
        let invalid = SeasonalParams {
            a1,
            a2: 1e308,
            ..seasonal
        };
        assert!(CalibratedCommodityCurve::try_new(vec![1.], vec![100.], invalid).is_err());
    }
}

#[test]
fn schwartz_smith_calibration_rejects_underdetermined_and_accepts_finite_fit() {
    let initial = SchwartzSmith2F {
        chi0: 0.1,
        xi0: 4.0,
        kappa: 1.0,
        sigma_chi: 0.3,
        mu_xi: 0.0,
        sigma_xi: 0.2,
        rho: -0.3,
    };
    assert!(
        CalibratedSchwartzSmith2F::calibrate(&[1.0], &[100.0], &[], &[], &[], initial,).is_err()
    );
    let times: Vec<_> = (1..=6).map(|i| i as f64).collect();
    let futures: Vec<_> = times.iter().map(|&t| initial.futures_price(t)).collect();
    let calibrated =
        CalibratedSchwartzSmith2F::calibrate(&times, &futures, &[], &[], &[], initial).unwrap();
    assert!(calibrated.model.futures_price(2.0).is_finite());
}
#[test]
fn schwartz_and_spread_parity() {
    let p = SchwartzSmith2F {
        chi0: 0.,
        xi0: 4.,
        kappa: 1.,
        sigma_chi: 0.3,
        mu_xi: 0.,
        sigma_xi: 0.2,
        rho: -0.3,
    };
    let f = p.futures_price(1.);
    assert!(f > 0.);
    assert!((p.a_term(1.) - p.log_futures_variance(1., 1.) * 0.5).abs() < 1e-14);
    let v = p.price_futures_option(1., 1.5, f, 0.03, OptionType::Call);
    assert!(v >= 0.);
    let m = margrabe_exchange_option(100., 90., 0.2, 0.25, 0.2, 0.03, 1., 1., 1.);
    let k = kirk_spread_option(100., 90., 0., 0.2, 0.25, 0.2, 0.03, 1., OptionType::Call);
    assert!((m - k).abs() < 1e-12);
}

#[test]
fn swing_forward_strip_and_storage_dp_are_tree_based() {
    let curve = CommodityFuturesCurve::from_futures_pillars(
        vec![1.0, 2.0, 3.0],
        &[80.0, 81.0, 82.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let swing = SwingOptionSpec {
        exercise_times: vec![1.0, 2.0, 3.0],
        strike: 79.0,
        unit_volume: 1.0,
        min_exercises: 3,
        max_exercises: 3,
        is_call: true,
    };
    let value = price_swing_option(&swing, &curve, 1.0, 0.3, 0.02, 3);
    let strip = (1..=3)
        .map(|i| (-0.02 * i as f64).exp() * (curve.futures_price(i as f64) - 79.0))
        .sum::<f64>();
    assert!((value - strip).abs() < 1e-10);
    let storage = GasStorageSpec {
        decision_times: vec![1.0, 2.0, 3.0],
        max_capacity: 10.0,
        initial_inventory: 5.0,
        max_injection_rate: 5.0,
        max_withdrawal_rate: 5.0,
        injection_loss: 0.0,
        withdrawal_loss: 0.0,
        injection_cost: 0.0,
        withdrawal_cost: 0.0,
        inventory_grid_points: 10,
    };
    let low = price_gas_storage(&storage, &curve, 1.0, 0.1, 0.02);
    let high = price_gas_storage(&storage, &curve, 1.0, 0.5, 0.02);
    assert!(low.is_finite() && high.is_finite());
}

#[test]
fn mandatory_swing_and_take_or_pay_share_the_live_strip() {
    let curve = CommodityFuturesCurve::new(vec![0., 1e-8, 1.], vec![95., 100., 100.]).unwrap();
    for (times, count, strip, kappa) in [
        (vec![1., 1. + 1e-11], 2, 20., 0.2),
        (vec![1., 1. + f64::EPSILON], 2, 20., 0.2),
        (vec![2., 1., 1., 1. + 1e-11], 3, 30., 0.2),
        (vec![-1., 0., 1.], 2, 15., 0.2),
        (vec![-1.], 0, 0., 0.2),
        (vec![2.], 1, 10., f64::MAX),
    ] {
        let swing = SwingOptionSpec {
            exercise_times: times.clone(),
            strike: 90.,
            unit_volume: 1.,
            min_exercises: count,
            max_exercises: 3,
            is_call: true,
        };
        let take = TakeOrPayContractSpec {
            decision_times: times,
            strike: 90.,
            daily_min_qty: 1.,
            daily_max_qty: 1.,
            cumulative_min_qty: count as f64,
            cumulative_max_qty: count as f64,
            shortfall_penalty_rate: 1.,
            daily_discretization_steps: 1,
        };
        let value = price_take_or_pay_contract(&take, &curve, kappa, 0., 0.);
        assert!((value.npv - strip).abs() < 1e-10);
        assert!((value.min_take_swap_npv - strip).abs() < 1e-10);
        if count > 0 {
            assert!(price_swing_option(&swing, &curve, kappa, 0., 0., usize::MAX).is_nan());
        }
        for steps in [1, 3] {
            let value = price_swing_option(&swing, &curve, kappa, 0., 0., steps);
            assert!((value - strip).abs() < 1e-10);
        }
    }
}

#[test]
fn take_or_pay_cumulative_limit_is_independent_of_quantity_units() {
    let curve = CommodityFuturesCurve::new(vec![0.5, 1.], vec![120., 130.]).unwrap();
    for scale in [1., 1e-10, 1e-14, 1e120] {
        let mut take = TakeOrPayContractSpec {
            decision_times: vec![0.5, 1.],
            strike: 100.,
            daily_min_qty: 0.,
            daily_max_qty: scale,
            cumulative_min_qty: scale,
            cumulative_max_qty: scale,
            shortfall_penalty_rate: 40.,
            daily_discretization_steps: 3,
        };
        let price = |s: &TakeOrPayContractSpec| {
            price_take_or_pay_contract(s, &curve, 0.7, 0., 0.).npv / scale
        };
        assert!(
            (price(&take) - 30.).abs() < 1e-12,
            "{scale} {}",
            price(&take)
        );
        take.strike = 160.;
        assert!((price(&take) + 30.).abs() < 1e-12);
        take.daily_min_qty = scale;
        assert!(price(&take).is_nan());
        take.cumulative_max_qty = 2. * scale;
        assert!((price(&take) + 70.).abs() < 1e-12);
    }
}

#[test]
fn irregular_swing_grid_preserves_forward_price_monotonicity() {
    let times = vec![0.5, 0.6, 1.6];
    for (f1, f2, f3, is_call) in [(105., 90., 90., true), (90., 100., 95., false)] {
        let spec = SwingOptionSpec {
            exercise_times: times.clone(),
            strike: 100.,
            unit_volume: 1.,
            min_exercises: 0,
            max_exercises: 1,
            is_call,
        };
        let price = |f| {
            let curve = CommodityFuturesCurve::new(times.clone(), vec![f1, f, f3]).unwrap();
            price_swing_option(&spec, &curve, 1., 0.1, 0., 1)
        };
        let sign = if is_call { 1. } else { -1. };
        assert!(sign * (price(f2 + 0.01) - price(f2)) >= -1e-12);
    }
}

#[test]
fn storage_time_and_inventory_limits_hold_at_small_scales() {
    let curve = CommodityFuturesCurve::new(vec![1.], vec![100.]).unwrap();
    for (times, capacity, rate, expected) in
        [(vec![1e-9], 1., 2., 2e-7), (vec![0.25, 0.5], 1e-14, 0., 0.)]
    {
        let gas = GasStorageSpec {
            decision_times: times.clone(),
            max_capacity: capacity,
            initial_inventory: capacity,
            max_injection_rate: 0.,
            max_withdrawal_rate: rate,
            injection_loss: 0.,
            withdrawal_loss: 0.,
            injection_cost: 0.,
            withdrawal_cost: 0.,
            inventory_grid_points: 4,
        };
        let battery = BessSpec {
            decision_times: times,
            energy_capacity_mwh: capacity,
            initial_soc_mwh: capacity,
            max_charge_mw: 0.,
            max_discharge_mw: rate,
            charge_efficiency: 1.,
            discharge_efficiency: 1.,
            cycle_degradation_cost: 0.,
            ancillary_reserve_rate: 0.,
            soc_grid_points: 4,
        };
        let g = price_gas_storage(&gas, &curve, 0.5, 0., 0.);
        let b = price_bess_arbitrage_dp(&battery, &curve, 0.5, 0., 0.);
        for value in [g, b.total_npv, b.intrinsic_npv] {
            assert!((value - expected).abs() < 1e-18, "{value} vs {expected}");
        }
    }
}

#[test]
fn zero_volatility_battery_uses_exact_intrinsic_value() {
    let curve = CommodityFuturesCurve::new(vec![0.25, 0.5], vec![100., 100.]).unwrap();
    let spec = BessSpec {
        decision_times: vec![0.25, 0.5],
        energy_capacity_mwh: 1.,
        initial_soc_mwh: 1.,
        max_charge_mw: 4.,
        max_discharge_mw: 4.,
        charge_efficiency: 1.,
        discharge_efficiency: 1.,
        cycle_degradation_cost: 0.,
        ancillary_reserve_rate: 0.,
        soc_grid_points: 4,
    };
    let price = price_bess_arbitrage_dp(&spec, &curve, 1., 0., 0.);
    assert!((price.total_npv - 100.).abs() < 1e-12);
    assert_eq!(price.intrinsic_npv, price.total_npv);
    assert_eq!(price.extrinsic_optionality, 0.);
}

#[test]
fn rolling_storage_hedge_cannot_sell_rounded_or_reused_inventory() {
    let mut spec = WarinBaeuerleStorageRollingHedgeSpec {
        forward_curve: vec![100.],
        decision_times: vec![1.],
        max_capacity: 10.,
        initial_inventory: 0.6,
        max_injection_step: 0.,
        max_withdrawal_step: 1.,
        injection_loss_fraction: 0.,
        spot_ou_volatility: 0.,
        spot_ou_mean_reversion: 0.5,
        discount_rate: 0.,
    };
    let value = |s: &WarinBaeuerleStorageRollingHedgeSpec| {
        evaluate_warin_baeuerle_storage_rolling_hedge(s).static_intrinsic_value
    };
    assert!((value(&spec) - 60.).abs() < 1e-12);
    spec.forward_curve = vec![100.; 5];
    spec.decision_times = vec![1., 2., 3., 4., 5.];
    spec.initial_inventory = 1.;
    spec.max_withdrawal_step = 0.4;
    assert!((value(&spec) - 100.).abs() < 1e-12);
    spec.max_withdrawal_step = 0.;
    assert_eq!(value(&spec), 0.);
    spec.forward_curve = vec![40., 100.];
    spec.decision_times = vec![0.5, 1.];
    spec.initial_inventory = 0.2;
    spec.max_injection_step = 1.4;
    spec.max_withdrawal_step = 0.6;
    // Only 0.4 more units can be sold on the expensive date.
    assert!((value(&spec) - (60. - 16.)).abs() < 1e-12);
    spec.forward_curve = vec![-100.];
    spec.decision_times = vec![1.];
    spec.injection_loss_fraction = 0.1;
    spec.initial_inventory = spec.max_capacity;
    // At full capacity, a crossed spread cannot fund a same-date round trip.
    assert_eq!(value(&spec), 0.);
}

#[test]
fn gas_storage_terminal_decisions_have_value() {
    let curve = CommodityFuturesCurve::from_futures_pillars(
        vec![1.0, 2.0],
        &[50.0, 100.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let base = GasStorageSpec {
        decision_times: vec![1.0, 2.0],
        max_capacity: 10.0,
        initial_inventory: 0.0,
        max_injection_rate: 10.0,
        max_withdrawal_rate: 10.0,
        injection_loss: 0.0,
        withdrawal_loss: 0.0,
        injection_cost: 0.0,
        withdrawal_cost: 0.0,
        inventory_grid_points: 10,
    };
    assert!(price_gas_storage(&base, &curve, 1.0, 0.1, 0.02) > 0.0);
    let one = GasStorageSpec {
        decision_times: vec![1.0],
        initial_inventory: 5.0,
        ..base
    };
    assert!(price_gas_storage(&one, &curve, 1.0, 0.1, 0.02) > 0.0);
}

mod ou_integral_tests {
    use ql_ad::{Dual, Dual2, Real};
    use ql_commodities::GibsonSchwartz2F;

    fn ou_integrals<T: Real>(kappa: T, t: T) -> [T; 2] {
        let mut model = GibsonSchwartz2F {
            spot: T::one(),
            convenience_yield0: T::zero(),
            rate: T::zero(),
            kappa,
            alpha_rn: T::zero(),
            sigma_spot: T::zero(),
            sigma_cy: T::one(),
            rho: T::zero(),
        };
        let cy_futures = model.futures_price(t);
        model.sigma_spot = T::one();
        model.rho = T::from_f64(-0.5);
        // 2 ln(F_cy) = int_b2; 2 ln(F_cross / F_cy) = int_b avoids
        // subtracting separately rounded logarithms.
        [
            (model.futures_price(t) / cy_futures).ln() * 2.0,
            cy_futures.ln() * 2.0,
        ]
    }

    fn gauss32() -> Vec<(f64, f64)> {
        (0..32)
            .map(|i| {
                let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / 32.5).cos();
                let mut derivative = 0.0;
                for _ in 0..10 {
                    let (mut p0, mut p1) = (1.0, z);
                    for k in 2..=32 {
                        (p0, p1) = (
                            p1,
                            ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64,
                        );
                    }
                    derivative = 32.0 * (z * p1 - p0) / (z * z - 1.0);
                    z -= p1 / derivative;
                }
                (
                    (1.0 + z) * 0.5,
                    1.0 / ((1.0 - z * z) * derivative * derivative),
                )
            })
            .collect()
    }

    // Differentiate under the nested time integral, independently of quotients.
    fn integral_jets(kappa: f64, nodes: &[(f64, f64)]) -> [[f64; 3]; 2] {
        let mut out = [[0.0; 3]; 2];
        for &(u, weight) in nodes {
            let mut b = [0.0; 3];
            for &(z, wz) in nodes {
                let v = u * z;
                let e = (-kappa * v).exp() * u * wz;
                b[0] += e;
                b[1] -= v * e;
                b[2] += v * v * e;
            }
            let b2 = [
                b[0] * b[0],
                2.0 * b[0] * b[1],
                2.0 * (b[1] * b[1] + b[0] * b[2]),
            ];
            for j in 0..3 {
                out[0][j] += weight * b[j];
                out[1][j] += weight * b2[j];
            }
        }
        out
    }

    #[test]
    fn gibson_schwartz_ou_integrals_and_futures_oracle() {
        let oracle = integral_jets(1.0, &gauss32());
        let [b, b2] = ou_integrals(1.0, 1.0);
        assert!((b - 1.0 / std::f64::consts::E).abs() < 2e-16);
        assert!((b2 - 0.16809124072457832).abs() < 2e-16);
        assert!((b - oracle[0][0]).abs() < 5e-16);
        assert!((b2 - oracle[1][0]).abs() < 5e-16);
        let model = GibsonSchwartz2F {
            spot: 100.0,
            convenience_yield0: 0.02,
            rate: 0.03,
            kappa: 1.0,
            alpha_rn: 0.02,
            sigma_spot: 0.2,
            sigma_cy: 0.1,
            rho: 0.0,
        };
        assert!((model.futures_price(1.0) - 101.0899426845891).abs() < 3e-14);
    }

    #[test]
    fn gibson_schwartz_ou_integral_jets_are_c2_at_cutoffs() {
        let nodes = gauss32();
        let mut residual = 0.0_f64;
        for boundary in [0.0_f64, -1e-5, 1e-5, -1e-4, 1e-4, -0.5, 0.5, 1.0] {
            let mut previous: Option<[[f64; 3]; 2]> = None;
            for kappa in [boundary.next_down(), boundary, boundary.next_up()] {
                let oracle = integral_jets(kappa, &nodes);
                let k = Dual2::<1>::variable(kappa, 0);
                let one = Dual2::from_value(1.0);
                let second = ou_integrals(k, one);
                let k = Dual::<1>::variable(kappa, 0);
                let one = Dual::from_value(1.0);
                let first = ou_integrals(k, one);
                let scalar = ou_integrals(kappa, 1.0);
                let jets = second.map(|x| [x.val, x.d1[0], x.d2[0][0]]);
                for i in 0..2 {
                    for j in 0..3 {
                        residual = residual.max((jets[i][j] - oracle[i][j]).abs());
                        assert!(
                            (jets[i][j] - oracle[i][j]).abs() < 2e-12,
                            "k={kappa}, integral={i}, order={j}: {} vs {}",
                            jets[i][j],
                            oracle[i][j]
                        );
                        if let Some(prev) = previous {
                            assert!((jets[i][j] - prev[i][j]).abs() < 3e-12);
                        }
                    }
                    assert!((first[i].val - oracle[i][0]).abs() < 2e-13);
                    assert!((first[i].d[0] - oracle[i][1]).abs() < 2e-13);
                    assert!((scalar[i] - oracle[i][0]).abs() < 2e-13);
                }
                previous = Some(jets);
            }
        }
        println!("OU antiderivative maximum jet residual={residual:e}");
    }
}

#[test]
fn mrjd_zero_reversion_compensator_keeps_second_jet() {
    use ql_ad::{Dual2, Real};
    use ql_commodities::{HikspoorsJaimungalMrjdSpec, price_hikspoors_jaimungal_mrjd_commodity};
    type D = Dual2<1>;
    let c = D::from_value;
    let k = D::variable(0.0, 0);
    let s = HikspoorsJaimungalMrjdSpec {
        x0: c(0.2),
        y0: c(4.0),
        j0_spike: c(0.03),
        seasonal_phi: c(0.0),
        kappa_x: c(0.0),
        sigma_x: c(0.1),
        mu_y_rn: c(0.0),
        sigma_y: c(0.05),
        rho_xy: c(0.1),
        kappa_j_spike: k,
        jump_intensity: c(0.3),
        mean_jump_size: c(0.2),
        option_expiry: c(0.5),
        futures_maturity: c(1.0),
        strike: c(65.0),
        risk_free_rate: c(0.01),
        is_call: true,
    };
    let got = price_hikspoors_jaimungal_mrjd_commodity(&s);
    // lambda integral A exp(-k u)/(1 + A (1-exp(-k u))) du, A=1/4.
    let comp = c(0.075) - k * (0.3 * 0.25 * 1.25 / 2.0) + k * k * (0.3 * 0.25 * 1.25 * 1.5 / 6.0);
    let expected = got.no_spike_futures_price * (s.j0_spike * (-k).exp() + comp).exp();
    assert!((got.futures_price.val - expected.val).abs() < 2e-13);
    assert!((got.futures_price.d1[0] - expected.d1[0]).abs() < 2e-13);
    assert!((got.futures_price.d2[0][0] - expected.d2[0][0]).abs() < 2e-12);
}

#[test]
fn futures_curve_rejects_nonfinite_ad_lanes_without_panicking() {
    use ql_ad::Dual;
    use ql_commodities::CommodityFuturesCurve;

    let bad_pillar = Dual::<1> {
        val: 75.0,
        d: [f64::NAN],
    };
    assert!(
        CommodityFuturesCurve::new(vec![0.5, 1.0], vec![bad_pillar, Dual::from_value(76.0)])
            .is_err()
    );
    assert!(
        CommodityFuturesCurve::new_typed(
            vec![0.5, 1.0],
            vec![
                Dual::<1> {
                    val: 75.0,
                    d: [f64::INFINITY]
                },
                Dual::from_value(76.0),
            ],
        )
        .is_err()
    );
    let curve = CommodityFuturesCurve::new(
        vec![0.5, 1.0],
        vec![Dual::<1>::from_value(75.0), Dual::from_value(76.0)],
    )
    .unwrap();
    let bad_t = Dual::<1> {
        val: 0.75,
        d: [f64::NAN],
    };
    assert!(curve.futures_price(bad_t).val.is_nan());
    let tiny = Dual::<1>::variable(1e-310, 0);
    assert!(CommodityFuturesCurve::new_typed(vec![1.], vec![tiny]).is_err());

    let guard = TapeScope::guard();
    let price = TapeScope::with_active(|t| t.input(80.));
    let before = TapeScope::with_active(|t| t.len());
    assert!(CommodityFuturesCurve::new_typed(vec![1., f64::MAX], vec![price; 2]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn kirk_negative_strike_symmetry_continuity_and_three_leg_small_negative_weight() {
    use ql_commodities::{
        ThreeLegSpreadOptionSpec, kirk_spread_option, kirk_spread_option_dated,
        price_three_leg_spread_option,
    };
    use ql_instruments::OptionType;

    // Negative strike K < -F2 is finite, obeys swap symmetry and put-call parity.
    let call_neg = kirk_spread_option(
        50.0,
        40.0,
        -45.0,
        0.30,
        0.30,
        0.5,
        0.03,
        1.0,
        OptionType::Call,
    );
    let put_neg = kirk_spread_option(
        50.0,
        40.0,
        -45.0,
        0.30,
        0.30,
        0.5,
        0.03,
        1.0,
        OptionType::Put,
    );
    let put_swapped = kirk_spread_option(
        40.0,
        50.0,
        45.0,
        0.30,
        0.30,
        0.5,
        0.03,
        1.0,
        OptionType::Put,
    );
    assert!(call_neg.is_finite() && call_neg > 0.0);
    assert!((call_neg - put_swapped).abs() < 1e-14);
    let df = (-0.03_f64).exp();
    assert!(((call_neg - put_neg) - df * (50.0 - 40.0 - (-45.0))).abs() < 1e-12);

    // No pole or discontinuity across K = -F2 in either Kirk pricer, and continuous at K = 0.
    let left_d = kirk_spread_option_dated(
        50.0,
        40.0,
        -40.001,
        0.30,
        0.30,
        0.0,
        1.0,
        1.0,
        1.0,
        OptionType::Put,
    )
    .unwrap();
    let right_d = kirk_spread_option_dated(
        50.0,
        40.0,
        -39.999,
        0.30,
        0.30,
        0.0,
        1.0,
        1.0,
        1.0,
        OptionType::Put,
    )
    .unwrap();
    assert!(
        (right_d - left_d).abs() < 1e-4,
        "pole across K=-F2: left={left_d}, right={right_d}"
    );
    let left_s = kirk_spread_option(
        50.0,
        40.0,
        -40.001,
        0.30,
        0.30,
        0.0,
        0.0,
        1.0,
        OptionType::Put,
    );
    let right_s = kirk_spread_option(
        50.0,
        40.0,
        -39.999,
        0.30,
        0.30,
        0.0,
        0.0,
        1.0,
        OptionType::Put,
    );
    assert!((left_s - left_d).abs() < 1e-14 && (right_s - right_d).abs() < 1e-14);

    let k_neg0 = kirk_spread_option(
        50.0,
        40.0,
        -1e-9,
        0.30,
        0.25,
        0.4,
        0.02,
        1.0,
        OptionType::Call,
    );
    let k_zero = kirk_spread_option(
        50.0,
        40.0,
        0.0,
        0.30,
        0.25,
        0.4,
        0.02,
        1.0,
        OptionType::Call,
    );
    let k_pos0 = kirk_spread_option(
        50.0,
        40.0,
        1e-9,
        0.30,
        0.25,
        0.4,
        0.02,
        1.0,
        OptionType::Call,
    );
    assert!((k_neg0 - k_zero).abs() < 1e-8 && (k_pos0 - k_zero).abs() < 1e-8);

    // Three-leg spread classifies small negative leg 3 (-5e-5) into the short bucket cleanly.
    let eval_3leg = |w3: f64| {
        price_three_leg_spread_option(&ThreeLegSpreadOptionSpec {
            forward1: 80.0,
            forward2: 30.0,
            forward3: 50.0,
            weight1: 1.0,
            weight2: -1.5,
            weight3: w3,
            strike: 20.0,
            vol1: 0.30,
            vol2: 0.25,
            vol3: 0.40,
            rho12: 0.5,
            rho13: 0.2,
            rho23: 0.3,
            rate: 0.02,
            expiry: 1.0,
            option_type: OptionType::Call,
        })
    };
    let p_above = eval_3leg(-5e-5);
    let p_below = eval_3leg(-1.5e-4);
    assert!(p_above.is_finite() && p_below.is_finite());
    assert!(
        (p_above - p_below).abs() < 0.01,
        "discontinuity across w3=-1e-4: {p_above} vs {p_below}"
    );
    assert!(p_above > p_below);
}

#[test]
fn three_leg_positive_basket_kirk_zero_denom_and_apo_zero_vol_dual2_tape() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_commodities::{
        CommodityApoSpec, ThreeLegSpreadOptionSpec, kirk_spread_option,
        price_commodity_apo_moment_matching, price_three_leg_spread_option,
    };
    use ql_instruments::OptionType;

    // 1. Positive-weight 3-leg basket (0.5*100 + 0.5*100 + 0 - 90)^+ must NOT negate weight2.
    let make_basket = |w3: f64| {
        price_three_leg_spread_option(&ThreeLegSpreadOptionSpec {
            forward1: 100.0,
            forward2: 100.0,
            forward3: 100.0,
            weight1: 0.5,
            weight2: 0.5,
            weight3: w3,
            strike: 90.0,
            vol1: 0.20,
            vol2: 0.20,
            vol3: 0.20,
            rho12: 0.5,
            rho13: 0.5,
            rho23: 0.5,
            rate: 0.0,
            expiry: 1.0,
            option_type: OptionType::Call,
        })
    };
    let basket_px = make_basket(0.0);
    // Exact lognormal basket call with F=100, K=90, sigma = sqrt(0.25*0.04 + 0.25*0.04 + 0.25*0.04) = sqrt(0.03).
    let expected_px = ql_vol::black76_price(100.0, 90.0, 0.03_f64.sqrt(), 1.0, 1.0, true);
    assert!(
        (basket_px - expected_px).abs() < 1e-12,
        "positive 3-leg basket px={basket_px} expected={expected_px}"
    );
    assert!(basket_px > 12.0, "basket_px={basket_px}");
    // Continuous across w3 = -1e-4 with positive w1, w2.
    let b_below = make_basket(-1.5e-4);
    let b_above = make_basket(-5.0e-5);
    assert!(
        (b_above - b_below).abs() < 0.02,
        "jump across w3=-1e-4: below={b_below} above={b_above}"
    );

    // 2. kirk_spread_option with g2 + k == 0 returns exact discounted intrinsic (no 0/0 NaN).
    let k_zero_den_call =
        kirk_spread_option(100.0, 0.0, 0.0, 0.2, 0.2, 0.5, 0.02, 1.0, OptionType::Call);
    let expected_call = 100.0 * (-0.02_f64).exp();
    assert!(
        (k_zero_den_call - expected_call).abs() < 1e-13,
        "got={k_zero_den_call} expected={expected_call}"
    );
    let k_zero_den_put =
        kirk_spread_option(100.0, 0.0, 0.0, 0.2, 0.2, 0.5, 0.02, 1.0, OptionType::Put);
    assert_eq!(k_zero_den_put, 0.0);
    // Dual2 lane on f1 stays finite and matches exact discounted delta.
    let k_d2 = kirk_spread_option(
        Dual2::<1>::variable(100.0, 0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.0),
        Dual2::from_value(0.2),
        Dual2::from_value(0.2),
        Dual2::from_value(0.5),
        Dual2::from_value(0.02),
        Dual2::from_value(1.0),
        OptionType::Call,
    );
    assert!(k_d2.all_lanes_finite());
    assert!((k_d2.val - expected_call).abs() < 1e-13);
    assert!((k_d2.d1[0] - (-0.02_f64).exp()).abs() < 1e-14);
    assert!(k_d2.d2[0][0].abs() < 1e-14);

    // 3. price_commodity_apo_moment_matching at vol == 0 on Dual2 and TapeVar has no sqrt(0) NaN/Inf.
    let apo_d2 = price_commodity_apo_moment_matching(&CommodityApoSpec {
        forward_prices: vec![Dual2::<1>::from_value(100.0)],
        fixing_times: vec![1.0],
        vols: vec![Dual2::variable(0.0, 0)],
        weights: vec![1.0],
        decorrelation_decay: Dual2::from_value(0.0),
        strike: Dual2::from_value(95.0),
        rate: Dual2::from_value(0.02),
        pay_time: 1.0,
        notional: Dual2::from_value(1.0),
        option_type: OptionType::Call,
    });
    assert!(apo_d2.npv.all_lanes_finite());
    assert!(apo_d2.effective_vol.all_lanes_finite());
    assert!((apo_d2.npv.val - 5.0 * (-0.02_f64).exp()).abs() < 1e-13);
    assert_eq!(apo_d2.npv.d1[0], 0.0);
    assert_eq!(apo_d2.npv.d2[0][0], 0.0);

    let guard = TapeScope::guard();
    let v_tv = TapeScope::with_active(|t| t.input(0.0));
    let apo_tv = price_commodity_apo_moment_matching(&CommodityApoSpec {
        forward_prices: vec![TapeVar::from_f64(100.0)],
        fixing_times: vec![1.0],
        vols: vec![v_tv],
        weights: vec![1.0],
        decorrelation_decay: TapeVar::from_f64(0.0),
        strike: TapeVar::from_f64(95.0),
        rate: TapeVar::from_f64(0.02),
        pay_time: 1.0,
        notional: TapeVar::from_f64(1.0),
        option_type: OptionType::Call,
    });
    let grad = TapeScope::gradient_from(apo_tv.npv);
    let dv = grad.gradient(v_tv);
    assert!(dv.is_finite() && dv == 0.0, "TapeVar d(npv)/dvol={dv}");
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn schwartz_smith_active_clamp_ift_zeroes_clamped_sensitivity_and_matches_fd() {
    use ql_commodities::{CalibratedSchwartzSmith2F, SchwartzSmith2F};

    // Generate 6 quotes from a model whose correlation `rho = 0.995 + 1e-8` lies strictly
    // beyond the upper box clamp `0.995`. The constrained optimizer pins `rho == 0.995`
    // identically (active inequality constraint with residual well below tolerance), and
    // stays pinned at `0.995` across small ±h quote bumps.
    let truth = SchwartzSmith2F {
        chi0: 0.12,
        xi0: 4.10,
        kappa: 1.40,
        sigma_chi: 0.32,
        mu_xi: 0.01,
        sigma_xi: 0.18,
        rho: 0.995 + 1e-7,
    };
    let fut_times = [0.25, 1.0, 3.0];
    let opt_times = [0.5, 1.0, 1.5];
    let opt_mats = [0.75, 1.5, 3.0];
    let fut_quotes: Vec<f64> = fut_times.iter().map(|&t| truth.futures_price(t)).collect();
    let var_quotes: Vec<f64> = opt_times
        .iter()
        .zip(opt_mats)
        .map(|(&to, tf)| truth.log_futures_variance(to, tf))
        .collect();

    let init = SchwartzSmith2F {
        chi0: 0.10,
        xi0: 4.05,
        kappa: 1.30,
        sigma_chi: 0.30,
        mu_xi: 0.01,
        sigma_xi: 0.17,
        rho: 0.95,
    };

    let cal = CalibratedSchwartzSmith2F::calibrate(
        &fut_times,
        &fut_quotes,
        &opt_times,
        &opt_mats,
        &var_quotes,
        init,
    )
    .unwrap();
    assert!(
        (cal.model.rho - 0.995).abs() < 1e-12,
        "expected rho actively clamped at 0.995, got {}",
        cal.model.rho
    );

    // Active-set KKT projection must emit identically zero sensitivity for clamped rho (index 5).
    let d_rho_dq = cal.sensitivity.vjp(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    for (j, &g) in d_rho_dq.iter().enumerate() {
        assert_eq!(
            g, 0.0,
            "clamped rho sensitivity to quote {j} must be 0, got {g}"
        );
    }

    // Active-set reduced IFT delta for held-out futures maturity t = 2.0 matches
    // bump-and-recalibrate central FD while rho stays pinned on the clamp!
    let (f2, delta_q) = cal.futures_price_and_quote_delta(2.0);
    assert!(f2.is_finite() && delta_q.iter().all(|x| x.is_finite()));
    let h = 1e-8;
    let mut checked_bumps = 0usize;
    for j in 0..fut_quotes.len() {
        let mut f_up = fut_quotes.clone();
        f_up[j] += h;
        let mut f_dn = fut_quotes.clone();
        f_dn[j] -= h;
        let cu = CalibratedSchwartzSmith2F::calibrate(
            &fut_times,
            &f_up,
            &opt_times,
            &opt_mats,
            &var_quotes,
            cal.model,
        )
        .unwrap();
        let cd = CalibratedSchwartzSmith2F::calibrate(
            &fut_times,
            &f_dn,
            &opt_times,
            &opt_mats,
            &var_quotes,
            cal.model,
        )
        .unwrap();
        if cu.model.rho >= 0.995 - 1e-12 && cd.model.rho >= 0.995 - 1e-12 {
            let fd = (cu.futures_price(2.0) - cd.futures_price(2.0)) / (2.0 * h);
            assert!(
                (delta_q[j] - fd).abs() < 2e-2 * fd.abs().max(1.0),
                "futures quote {j}: IFT={} vs fd={fd}",
                delta_q[j]
            );
            checked_bumps += 1;
        }
    }
    assert!(
        checked_bumps >= 2,
        "expected clamped FD bumps to stay pinned at 0.995"
    );
}
