use ql_ad::Dual;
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
