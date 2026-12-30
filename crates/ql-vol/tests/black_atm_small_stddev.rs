use ql_ad::{Dual2, Real};
use ql_vol::{black76_undiscounted, implied_black_vol};

fn relative(got: f64, want: f64) {
    let tolerance = 8e-15 * want.abs();
    assert!(
        (got - want).abs() <= tolerance,
        "got {got:e}, expected {want:e}"
    );
}

#[test]
fn tiny_positive_atm_stddev_preserves_independent_black_jets() {
    let f = 0.03;
    let t: f64 = 2.25;
    let root = t.sqrt();
    for v in [1e-5, 1e-16, 1e-22, 1e-170] {
        let s = v * root;
        let h = s / 2.;
        let pdf = (-h * h / 2.).exp() / std::f64::consts::TAU.sqrt();
        let unit_s = f * pdf;
        let unit_ss = -0.25 * s * unit_s;
        let vanna = 0.5 * root * pdf;
        let gamma = (pdf / f) / s;
        for call in [true, false] {
            let x = black76_undiscounted(
                Dual2::<4>::variable(f, 0),
                Dual2::variable(f, 1),
                Dual2::variable(v, 2),
                Dual2::variable(t, 3),
                call,
            );
            let expected = f * Real::erf(s / std::f64::consts::SQRT_2 * 0.5);
            relative(x.val, expected);
            let cdf = if call { 0.5 } else { -0.5 };
            let delta = cdf + 0.5 * expected / f;
            let strike_delta = -cdf + 0.5 * expected / f;
            for (got, want) in
                x.d1.into_iter()
                    .zip([delta, strike_delta, unit_s * root, unit_s * v / (2. * root)])
            {
                relative(got, want);
            }
            let ds_dt = v / (2. * root);
            let vega_t = unit_s / (2. * root) + unit_ss * v * 0.5;
            let hessian = [
                [gamma, -gamma, vanna, 0.5 * pdf * ds_dt],
                [-gamma, gamma, vanna, 0.5 * pdf * ds_dt],
                [vanna, vanna, unit_ss * t, vega_t],
                [
                    0.5 * pdf * ds_dt,
                    0.5 * pdf * ds_dt,
                    vega_t,
                    unit_ss * ds_dt * ds_dt - unit_s * ds_dt / (2. * t),
                ],
            ];
            for (got, want) in
                x.d2.into_iter()
                    .flatten()
                    .zip(hessian.into_iter().flatten())
            {
                relative(got, want);
            }
            relative(implied_black_vol(f, f, t, x.val, call).unwrap(), v);
        }
    }
}

#[test]
fn neighboring_binary_rates_match_independent_price_gradient_and_hessian() {
    use ql_vol::{OptionletModel, black76_greeks};
    let f = 0.0382968350165023_f64;
    let t = 153. / 365.;
    // 110-digit evaluation of the Black integrals and their derivatives. Each row
    // gives price, gradient in (raw F, raw K, shift, annual vol), and triangular Hessian.
    #[rustfmt::skip]
    let cases=[
        (1, 0.01, 1e-16, true,
         [1.447187316252437e-20, 0.013240757094112498, -0.013240757094112496, 2.2019679303962756e-18, 0.0010634808184597797],
         [1.0876614890374676e+16, -1.0876614890374676e+16, 1.5626629929721043, 754716767579674.2, 1.0876614890374674e+16, -1.562662992972104, -754716767579674.1, 2.245106270854108e-16, 0.13045120646191835, 52368995777351.7]),
        (-3, 0.05, 3e-16, false,
         [9.352492273567855e-19, -0.11241275017241573, 0.11241275017241577, 3.709430431366096e-17, 0.010917698893450838],
         [1.1135789632867056e+16, -1.1135789632867058e+16, -2.625351048571099, -772700627986945.4, 1.1135789632867062e+16, 2.6253510485710994, 772700627986945.6, 6.189474079045449e-16, 0.30581800491100103, 53616876770839.03]),
        (1, 0.1, 1e-16, true,
         [1.1246414469358165e-18, 0.21918194536408592, -0.21918194536408592, 1.9129300472809243e-17, 0.026455217114691995],
         [3.299805038375088e+16, -3.299805038375088e+16, 1.655641436923055, 2289699706486325.5, 3.2998050383750876e+16, -1.655641436923055, -2289699706486325.5, 8.307001582755486e-17, 0.3061762074653083, 158879833351161.34]),
        (1, 0.0, 1e-17, true,
         [1.087700352024784e-192, 1.2307749153319211e-172, -1.2307749153319208e-172, 2.232846018976278e-188, 8.551093560598848e-173],
         [1.3909045383572695e-152, -1.3909045383572692e-152, 2.520140115486134e-168, 9.651339022124153e-153, 1.3909045383572688e-152, -2.5201401154861333e-168, -9.65133902212415e-153, 4.5661697309460585e-184, 1.7509313344528554e-168, 6.696961750515922e-153]),
    ];
    let check = |got: f64, want: f64| {
        assert!(
            (got - want).abs() <= 3e-12 * want.abs(),
            "got {got:e}, expected {want:e}"
        )
    };
    for (n, h, vol, call, pr, hes) in cases {
        let k = f64::from_bits((f.to_bits() as i64 + n) as u64);
        let model = OptionletModel::ShiftedLognormal {
            shift: Dual2::<4>::variable(h, 2),
        };
        let q = model
            .unit_price(
                Dual2::variable(f, 0),
                Dual2::variable(k, 1),
                t,
                Dual2::variable(vol, 3),
                call,
            )
            .unwrap();
        check(q.val, pr[0]);
        for (x, y) in q.d1.into_iter().zip(&pr[1..]) {
            check(x, *y);
        }
        let mut next = hes.into_iter();
        for i in 0..4 {
            for j in i..4 {
                let expected = next.next().unwrap();
                check(q.d2[i][j], expected);
                check(q.d2[j][i], expected);
            }
        }
        let plain = OptionletModel::ShiftedLognormal { shift: h };
        check(plain.implied_vol(f, k, t, q.val, call).unwrap(), vol);
        if h == 0. {
            let (p, delta, gamma, vega, _, _, vanna, volga) =
                black76_greeks(f, k, vol, t, 1., call);
            for (got, want) in [
                (p, q.val),
                (delta, q.d1[0]),
                (gamma, q.d2[0][0]),
                (vega, q.d1[3]),
                (vanna, q.d2[0][3]),
                (volga, q.d2[3][3]),
            ] {
                check(got, want);
            }
            check(implied_black_vol(f, k, t, q.val, call).unwrap(), vol);
        }
        if h == 0.1 {
            assert_eq!(f + h, k + h);
            assert_ne!(f, k);
        }
    }
}

#[test]
fn neighboring_calls_and_puts_obey_parity_without_fabricated_intrinsic() {
    use ql_ad::Dual;
    use ql_vol::OptionletModel;
    let f = 0.0382968350165023_f64;
    for n in [-8_i64, -3, -1, 1, 3, 8] {
        let k = f64::from_bits((f.to_bits() as i64 + n) as u64);
        for h in [0., 0.01, 0.05, 0.1] {
            for vol in [1e-17, 1e-16, 1e-12, 0.0001, 0.03] {
                let model = OptionletModel::ShiftedLognormal {
                    shift: Dual::<3>::variable(h, 2),
                };
                let get = |call| {
                    model
                        .unit_price(
                            Dual::variable(f, 0),
                            Dual::variable(k, 1),
                            153. / 365.,
                            Dual::from_value(vol),
                            call,
                        )
                        .unwrap()
                };
                let (c, p) = (get(true), get(false));
                assert!(c.val >= 0. && p.val >= 0. && c.d[0] >= 0. && p.d[0] <= 0.);
                let tol = 32. * f64::EPSILON * (f.abs() + h);
                assert!(((c.val - p.val) - (f - k)).abs() < tol);
                assert!((c.d[0] - p.d[0] - 1.).abs() < 2e-13);
                assert!((c.d[1] - p.d[1] + 1.).abs() < 2e-13);
                assert!((c.d[2] - p.d[2]).abs() < 2e-13);
            }
        }
    }
}

#[test]
fn optionlet_preserves_independent_gross_gap_and_checks_failed_traces() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_vol::{OptionletError, OptionletModel};
    for model in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: 0.25 },
    ] {
        let price = |call| {
            model
                .unit_price_with_difference(1., 1., -1e-20, 1., 1e-20, call)
                .unwrap()
        };
        assert!(((price(true) - price(false)) / 1e-20 + 1.).abs() < 3e-15);
        assert_eq!(
            model.unit_price_with_difference(1., 1., f64::NAN, 1., 0.2, true),
            Err(OptionletError::InvalidInput)
        );
    }
    let _guard = TapeScope::guard();
    let shift = TapeScope::with_active(|t| t.input(0.125));
    let before = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let bad = OptionletModel::ShiftedLognormal { shift }.unit_price_with_difference(
        c(-0.2),
        c(0.),
        c(-0.2),
        1.,
        c(0.02),
        true,
    );
    assert_eq!(bad, Err(OptionletError::InvalidInput));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
