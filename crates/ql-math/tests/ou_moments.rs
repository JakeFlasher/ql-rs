use ql_ad::{Dual, Dual2, Jet1, Real, TapeScope, TapeVar};
use ql_math::ou_moments::{
    annuity, b_difference_parts, decay_moment2, decay_ratio, exponential_b,
    exponential_difference_square, integrated_b_product, integrated_decay_square, log_ratio,
    projected_std_dev, trinomial_step,
};

#[test]
fn trinomial_probabilities_preserve_the_mean_on_irregular_steps() {
    for limit in 1..=4 {
        for decay in [0., 0.6, 0.82, 0.95, 1.] {
            for variance in [0., 0.001, 0.25, 1. / 3.] {
                let transition = trinomial_step(1., decay, variance, limit);
                for j in -limit..=limit {
                    let (first, [down, mid, up]) = transition(j as f64);
                    assert!(first + 2 <= 2 * limit as usize);
                    assert!([down, mid, up].iter().all(|p| (0.0..=1.0).contains(p)));
                    close(down + mid + up, 1.);
                    let center = first as f64 + 1. - limit as f64;
                    let mean = j as f64 * decay;
                    assert!((center + (up - down) - mean).abs() < 1e-14);
                    let offset = mean - center;
                    let expected = (variance + offset * offset).clamp(offset.abs(), 1.);
                    assert!((down + up - expected).abs() < 1e-14);
                }
            }
        }
    }
}

#[test]
fn trinomial_moments_retain_volatility_and_decay_derivatives() {
    let dx = Dual2::from_value(0.25);
    for (a, vol) in [(0.8, 0.12), (1., 0.)] {
        let decay = Dual2::<2>::variable(a, 0);
        let sigma = Dual2::variable(vol, 1);
        let variance = sigma * sigma;
        let (first, weights) = trinomial_step(dx, decay, variance, 3)(dx);
        let states = [0, 1, 2].map(|i| dx * ((first + i) as f64 - 3.));
        let moment = |power| {
            weights
                .iter()
                .zip(states)
                .fold(Dual2::from_value(0.), |s, (&p, x)| {
                    s + p * if power == 1 { x } else { x * x }
                })
        };
        close_jet(moment(1), dx * decay, 1e-13, 1e-13);
        close_jet(moment(2), variance + dx * dx * decay * decay, 1e-13, 1e-13);
    }
}

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 5e-13 * expected.abs().max(1e-300),
        "{actual:e} != {expected:e}"
    );
}

#[test]
fn exponential_difference_square_is_even_and_smooth_at_equal_reversion() {
    let m = Dual2::<2>::variable(0., 0);
    let d = Dual2::variable(0., 1);
    // At zero, integrate u² * (1 - mu + m²u²/2 + d²u²/12).
    let q = exponential_difference_square(m, d);
    close(q.val, 1. / 3.);
    close(q.d1[0], -0.25);
    close(q.d2[0][0], 0.2);
    close(q.d2[1][1], 1. / 30.);
    assert_eq!((q.d1[1], q.d2[0][1]), (0., 0.));
    for (m, d, integral) in [
        (0.25, 0.25, 0.2775191223355536),
        (1., 0.125, 0.16071720500982112),
        (80., 0.25, 3.906288147345189e-6),
    ] {
        close(exponential_difference_square(m, d), integral);
        assert_eq!(
            exponential_difference_square(m, -d),
            exponential_difference_square(m, d)
        );
    }
}

#[test]
fn projected_risk_does_not_require_a_representable_variance_or_its_tangent() {
    let scale = 1e154;
    for level in [0., 1.] {
        let p = Dual2::<2>::variable(1., 0);
        let v = Dual2::variable(level, 1);
        let scaled = projected_std_dev(p * scale, v * (scale * scale)) / scale;
        close_jet(scaled, (p * p + v).sqrt(), 2e-15, 2e-15);
    }
}

#[test]
fn dominant_loading_keeps_its_curvature_under_a_nearly_singular_projection() {
    let x = Dual2::<1>::variable(1e-14, 0);
    for sign in [-1., 1.] {
        let p = (x - x * x * 0.03125) * sign;
        let vol = projected_std_dev(p, Dual2::zero());
        close(vol.d1[0], 1. - 0.0625 * x.val);
        close(vol.d2[0][0], -0.0625);
    }
    for level in [1e-200, 1e200] {
        let p = Dual2::<1>::variable(level, 0);
        assert_eq!(
            projected_std_dev(p, Dual2::zero()).into_parts(),
            p.into_parts()
        );
        let v = projected_std_dev(
            Dual2::from_value(level),
            Dual2::<1>::variable(0., 0) * level,
        );
        close(v.val, level);
        close(v.d1[0], 0.5);
        close(v.d2[0][0], -0.25 / level);
    }
}

#[test]
fn near_equal_bond_loadings_retain_the_divided_difference_at_zero_reversion() {
    let a = Dual2::<2>::variable(0., 0);
    let b = Dual2::variable(0., 1);
    let t = 3.0_f64;
    for moving_delay in [false, true] {
        let (mean, p, r) = b_difference_parts(a, b, Dual2::one(), Dual2::one(), t, |u| {
            if moving_delay { (1. + u, 2.) } else { (0., u) }
        });
        // dA/da at zero is -tenor * (delay + tenor/2).
        let (first, square) = if moving_delay {
            (4. * t + t * t, 16. * t + 8. * t * t + 4. * t.powi(3) / 3.)
        } else {
            (t.powi(3) / 6., t.powi(5) / 20.)
        };
        assert_eq!(mean.val, 0.);
        close(mean.d1[0], -first);
        close(mean.d1[1], first);
        let variance = p * p + r;
        assert_eq!(variance.val, 0.);
        assert_eq!(variance.d1, [0.; 2]);
        close(variance.d2[0][0], 2. * square);
        close(variance.d2[1][1], 2. * square);
        close(variance.d2[0][1], -2. * square);
    }
}

#[test]
fn bond_loading_difference_matches_separate_short_and_long_integrals() {
    let (a, b) = (0.5, 0.6);
    for t in [1e-5, 1., 200.] {
        let (m, p, r) = b_difference_parts(a, b, 2., 1., t, |u| (0., u));
        close(
            m,
            (2. * decay_moment2(a * t) - decay_moment2(b * t)) * t * t,
        );
        close(
            p * p + r,
            4. * integrated_b_product(a, a, t) + integrated_b_product(b, b, t)
                - 4. * integrated_b_product(a, b, t),
        );
        let (m, p, r) = b_difference_parts(a, b, 2., 1., t, |u| (u + 0.5, 2.));
        let x = 4. * decay_ratio(a * 2.) * (-a * 0.5).exp();
        let y = 2. * decay_ratio(b * 2.) * (-b * 0.5).exp();
        close(m, t * (x * decay_ratio(a * t) - y * decay_ratio(b * t)));
        close(
            p * p + r,
            t * (x * x * decay_ratio(2. * a * t) + y * y * decay_ratio(2. * b * t)
                - 2. * x * y * decay_ratio((a + b) * t)),
        );
    }
}

fn close_jet(actual: Dual2<2>, expected: Dual2<2>, relative: f64, absolute: f64) {
    let lanes = |jet: Dual2<2>| {
        std::iter::once(jet.val)
            .chain(jet.d1)
            .chain(jet.d2.into_iter().flatten())
    };
    for (actual, expected) in lanes(actual).zip(lanes(expected)) {
        assert!(
            actual.is_finite()
                && (actual == expected
                    || (actual - expected).abs() < absolute + relative * expected.abs()),
            "{actual:e} != {expected:e} (relative {relative:e}, absolute {absolute:e})"
        );
    }
}

fn kernel<T: Real>(x: T, y: T, kind: usize) -> T {
    if kind == 0 {
        integrated_b_product(x, y, 1.0)
    } else {
        exponential_b(x, y, 1.0)
    }
}

fn recorded_difference_jet(x: f64, y: f64, scale: f64) -> Dual2<2> {
    let _guard = TapeScope::guard_with_hessian();
    let inputs = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
    let output = kernel(inputs[0] * scale + x, inputs[1] * scale + y, 1);
    let (val, d1, d2) = TapeScope::with_active(|t| t.value_grad_and_hessian(&output, &inputs));
    Dual2 {
        val,
        d1: [d1[0], d1[1]],
        d2: [[d2[0][0], d2[0][1]], [d2[1][0], d2[1][1]]],
    }
}

#[test]
fn local_series_preserve_legacy_primals_and_curved_seeds() {
    for k in -1000..=1000 {
        let x = k as f64 / 2000.0;
        let mut ratio = 1.0;
        for n in (2..=25).rev() {
            ratio = 1.0 - x * ratio / n as f64;
        }
        assert_eq!(decay_ratio(x).to_bits(), ratio.to_bits());
        let mut moment = 1.0;
        for n in (3..=26).rev() {
            moment = 1.0 - x * moment / n as f64;
        }
        assert_eq!(decay_moment2(x).to_bits(), (moment * 0.5).to_bits());
        let (mut power, mut sum) = (1.0, 1.0 / 3.0);
        let (mut pow2, mut factorial) = (4.0, 6.0);
        for n in 1..=36 {
            power = -power * (2.0 * x);
            pow2 *= 2.0;
            factorial *= (n + 3) as f64;
            sum += power * ((pow2 - 2.0) / factorial);
        }
        assert_eq!(integrated_decay_square(2.0 * x).to_bits(), sum.to_bits());
    }
    for x in [-0.5, -0.125, 0.0, 0.125, 0.5] {
        let unit = decay_ratio(Dual2::<1>::variable(x, 0));
        let first = decay_ratio(Dual::<1>::variable(x, 0));
        assert_eq!(unit.val.to_bits(), decay_ratio(x).to_bits());
        assert_eq!(first.val.to_bits(), unit.val.to_bits());
        close(first.d[0], unit.d1[0]);
        let curved = decay_ratio(Dual2 {
            val: x,
            d1: [0.0],
            d2: [[1e300]],
        });
        close(curved.d2[0][0], unit.d1[0] * 1e300);
        let scaled = decay_ratio(Dual2 {
            val: x,
            d1: [1e150],
            d2: [[0.0]],
        });
        close(scaled.d2[0][0], unit.d2[0][0] * 1e300);
    }
}

#[test]
fn local_bivariate_jets_match_integrals_and_backend_primals() {
    for (x, y) in [(8.0_f64, 1.0_f64), (9.0, -5.0), (32.0, 0.25), (40.0, -0.5)] {
        for neighbors in [
            [(x.next_down(), y), (x, y), (x.next_up(), y)],
            [(x, y.next_down()), (x, y), (x, y.next_up())],
        ] {
            let second = neighbors
                .map(|(x, y)| kernel(Dual2::<2>::variable(x, 0), Dual2::variable(y, 1), 1));
            let recorded = neighbors.map(|(x, y)| recorded_difference_jet(x, y, 1.0));
            for i in 0..3 {
                close_jet(recorded[i], second[i], 0.0, 1e-14);
            }
            for jets in [second, recorded] {
                close_jet(jets[0], jets[1], 0.0, 1e-14);
                close_jet(jets[2], jets[1], 0.0, 1e-14);
                close_jet(jets[0], jets[2], 0.0, 1e-14);
            }
        }
    }

    let check_reference = |actual: f64, expected: f64| {
        assert!(
            actual.is_finite() && (actual - expected).abs() < 1e-13 * expected.abs(),
            "{actual:e} != {expected:e}"
        );
    };

    // Independent 200-digit integrals: value, gradient, xx/xy/yy Hessian.
    for (kind, [x, y], expected, exact_primals) in [
        (
            0,
            [0.0, 0.0],
            [
                0.3333333333333333,
                -0.125,
                -0.125,
                0.06666666666666667,
                0.05,
                0.06666666666666667,
            ],
            true,
        ),
        (
            0,
            [0.25, -0.375],
            [
                0.35114327639082904,
                -0.12774868224786415,
                -0.13877497964212732,
                0.06700283268809935,
                0.05381494169248341,
                0.07624001101980897,
            ],
            true,
        ),
        (
            0,
            [0.125, 32.0],
            [
                0.014963406336505993,
                -0.004893741609078417,
                -0.00046571021732913747,
                0.002416696640991501,
                0.00015284094286029904,
                2.8929462590673365e-05,
            ],
            true,
        ),
        (
            0,
            [0.125, -32.0],
            [
                70352496779.12737,
                -33420874142.669083,
                -66022444361.53072,
                21405555071.779434,
                31394845559.06741,
                62092038695.07398,
            ],
            true,
        ),
        (
            0,
            [0.5, 0.5000000000000001],
            [
                0.23297279071636548,
                -0.07964588516439457,
                -0.07964588516439457,
                0.040183327342607926,
                0.029103554363269907,
                0.040183327342607926,
            ],
            true,
        ),
        (
            1,
            [0.0, 0.0],
            [
                0.5,
                -0.3333333333333333,
                -0.16666666666666666,
                0.25,
                0.125,
                0.08333333333333333,
            ],
            true,
        ),
        (
            1,
            [-32.0, 0.5],
            [
                1894330641102.3872,
                -1836641168870.672,
                -844341971264.6993,
                1782461519745.3303,
                819368876057.3031,
                523454423374.75616,
            ],
            true,
        ),
        (
            1,
            [32.0, -0.5],
            [
                0.000992063492062958,
                -6.249606323955932e-05,
                -3.149407911282732e-05,
                5.905628022611631e-06,
                2.9838140426504553e-06,
                1.999624070459825e-06,
            ],
            true,
        ),
        (
            1,
            [0.25, -0.375],
            [
                0.48104201818728004,
                -0.319206105828863,
                -0.16705229352118997,
                0.23874665632370348,
                0.12532124421900645,
                0.08559196098296128,
            ],
            true,
        ),
        // Mixed-sign tails must not form an overflowing decay ratio.
        (
            1,
            [720.0, -715.0],
            [
                2.758930373584532e-4,
                -5.367966952150183e-5,
                -5.32965030529525e-5,
                1.9588199062801503e-5,
                1.9513130096152727e-5,
                1.9439125429601114e-5,
            ],
            false,
        ),
        (
            1,
            [800.0, -795.0],
            [
                2.4830491899394076e-4,
                -4.8278402792728916e-5,
                -4.796803497009503e-5,
                1.7617061361032329e-5,
                1.7556338723871664e-5,
                1.7496391972742782e-5,
            ],
            false,
        ),
        (
            1,
            [1501.0, -1496.0],
            [
                1.3234370861087018e-4,
                -2.565671715760399e-5,
                -2.5568548804551215e-5,
                9.362010091485105e-6,
                9.34486027480822e-6,
                9.327827934934225e-6,
            ],
            false,
        ),
    ] {
        let expected = Dual2 {
            val: expected[0],
            d1: [expected[1], expected[2]],
            d2: [[expected[3], expected[4]], [expected[4], expected[5]]],
        };
        let value = kernel(x, y, kind);
        let first = kernel(Dual::<2>::variable(x, 0), Dual::variable(y, 1), kind);
        let second = kernel(Dual2::<2>::variable(x, 0), Dual2::variable(y, 1), kind);
        let constant = kernel(TapeVar::from_f64(x), TapeVar::from_f64(y), kind);
        check_reference(value, expected.val);
        for primal in [first.val, second.val, constant.val] {
            if exact_primals {
                assert_eq!(primal.to_bits(), value.to_bits());
            }
            check_reference(primal, expected.val);
        }
        close_jet(second, expected, 1e-13, 0.0);
        for i in 0..2 {
            check_reference(first.d[i], expected.d1[i]);
        }
        for hessian in [false, true] {
            let _guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let inputs = TapeScope::with_active(|t| [t.input(x), t.input(y)]);
            let output: TapeVar = kernel(inputs[0], inputs[1], kind);
            if exact_primals {
                assert_eq!(output.val.to_bits(), value.to_bits());
            }
            check_reference(output.val, expected.val);
            let gradient = TapeScope::gradient_from(output);
            for i in 0..2 {
                check_reference(gradient.gradient(inputs[i]), expected.d1[i]);
            }
            if hessian {
                let (_, _, h) =
                    TapeScope::with_active(|t| t.value_grad_and_hessian(&output, &inputs));
                for (a, b) in h.iter().flatten().zip(expected.d2.iter().flatten()) {
                    check_reference(*a, *b);
                }
            }
        }
    }
}

#[test]
fn local_lifts_and_large_argument_quotients_keep_extreme_seed_scale() {
    for kind in 0..2 {
        let unit = kernel(
            Dual2::<2>::variable(0.125, 0),
            Dual2::variable(0.375, 1),
            kind,
        );
        let curved = kernel(
            Dual2 {
                val: 0.125,
                d1: [0.0],
                d2: [[1e300]],
            },
            Dual2 {
                val: 0.375,
                d1: [0.0],
                d2: [[-2.5e299]],
            },
            kind,
        );
        close(curved.d2[0][0], (unit.d1[0] - 0.25 * unit.d1[1]) * 1e300);
        let scaled = kernel(
            Dual2 {
                val: 0.125,
                d1: [1e150],
                d2: [[0.0]],
            },
            Dual2 {
                val: 0.375,
                d1: [-2.5e149],
                d2: [[0.0]],
            },
            kind,
        );
        close(
            scaled.d2[0][0],
            (unit.d2[0][0] - 0.5 * unit.d2[0][1] + 0.0625 * unit.d2[1][1]) * 1e300,
        );
        for x in [0.0, 2.0] {
            let c = if kind == 0 {
                if x == 0.0 {
                    0.5
                } else {
                    (1.0 - decay_ratio(x)) / x
                }
            } else {
                decay_ratio(x)
            };
            let large = kernel(
                Dual2::from_value(x),
                Dual2 {
                    val: 1e150,
                    d1: [1e300],
                    d2: [[0.0]],
                },
                kind,
            );
            close(large.val, c * 1e-150);
            close(large.d1[0], -c);
            close(large.d2[0][0], 2.0 * c * 1e150);
        }
    }

    let large = Dual2 {
        val: 1e150,
        d1: [1e150],
        d2: [[1e300]],
    };
    let moment = decay_moment2(large);
    close(moment.val, 1e-150);
    close(moment.d1[0], -1e-150);
    close(moment.d2[0][0], -1.0);
    let square = integrated_decay_square(large);
    close(square.val, 1e-300);
    close(square.d1[0], -2e-300);
    close(square.d2[0][0], -2e-150);
    for (other, coefficient) in [(0.0, 0.5), (2.5, (1.0 - decay_ratio(2.5)) / 2.5)] {
        let product = integrated_b_product(large, Dual2::from_value(other), 1.0);
        close(product.val, coefficient * 1e-150);
        close(product.d1[0], -coefficient * 1e-150);
        close(product.d2[0][0], -coefficient);
    }
    let square = integrated_b_product(large, large, 1.0);
    close(square.val, 1e-300);
    close(square.d1[0], -2e-300);
    close(square.d2[0][0], -2e-150);

    // Divided-difference moments preserve wide derivative seeds without overflow or underflow.
    let expected = Dual2 {
        val: 1e-300,
        d1: [-2e-300, -1e-300],
        d2: [[6e-300, 3e-300], [3e-300, 2e-300]],
    };
    let recorded = [-1.0, 0.25, 0.5, 0.5_f64.next_up(), 2.5].map(|y| {
        let x = Dual2::<2> {
            val: 1e150,
            d1: [1e150, 0.0],
            d2: [[0.0; 2]; 2],
        };
        let y = Dual2::<2> {
            val: y,
            d1: [0.0, 1e150],
            d2: [[0.0; 2]; 2],
        };
        close_jet(kernel(x, y, 1), expected, 1e-13, 0.0);
        recorded_difference_jet(x.val, y.val, 1e150)
    });
    for jet in recorded {
        close_jet(jet, expected, 1e-13, 0.0);
    }
}

#[test]
fn integrated_decay_square_c2_joins_and_accuracy() {
    for (center, reference) in [
        (
            -2.0_f64,
            [2.0026203523388526, -2.098574200902089, 2.5026203523388526],
        ),
        (
            -1.0,
            [0.7579643925472347, -0.6785992643708558, 0.7221665994346672],
        ),
        (0.0, [1.0 / 3.0, -0.25, 7.0 / 30.0]),
        (
            1.0,
            [
                0.1680912407245783,
                -0.10469732128000685,
                0.08472479920223053,
            ],
        ),
        (
            2.0,
            [
                0.09518909337860729,
                -0.04932800601597233,
                0.03445528906697569,
            ],
        ),
    ] {
        for reverse in [false, true] {
            let mut previous: Option<[f64; 3]> = None;
            for x in [center.next_down(), center, center.next_up()] {
                let jet = if reverse {
                    let guard = TapeScope::guard_with_hessian();
                    let input = TapeScope::with_active(|t| t.input(x));
                    let out = integrated_decay_square(input);
                    let (v, g, h) = guard.stop().unwrap().value_grad_and_hessian(&out, &[input]);
                    [v, g[0], h[0][0]]
                } else {
                    let out = integrated_decay_square(Dual2::<1>::variable(x, 0));
                    [out.val, out.d1[0], out.d2[0][0]]
                };
                for i in 0..3 {
                    assert!(
                        (jet[i] - reference[i]).abs() < 1e-14,
                        "x={x}, reverse={reverse}, jet={jet:?}, ref={reference:?}"
                    );
                    if let Some(other) = previous {
                        assert!(
                            (jet[i] - other[i]).abs() < 1e-14,
                            "C2 join at {center}, reverse={reverse}"
                        );
                    }
                }
                previous = Some(jet);
            }
        }
    }
}

#[test]
fn nested_exponential_moments_and_loading_products_integrate_each_power() {
    let a = Jet1::<Jet1<Dual2<2>>>::variable(Jet1::variable(Dual2::variable(0., 0)));
    let b = Jet1::<Jet1<Dual2<2>>>::constant(Jet1::constant(Dual2::variable(0., 1)));
    for (n, v) in ql_math::ou_moments::exponential_moments(a)
        .iter()
        .enumerate()
    {
        // Differentiating exp(−xu) adds one factor −u at every order.
        close(v.v.dv.d2[0][0], -1. / (n + 4) as f64);
        close(v.dv.dv.d2[0][0], 1. / (n + 5) as f64);
    }
    // At zero, the jth derivative of B(x,u) is (−1)^j u^(j+1)/(j+1).
    let first = exponential_b(a, b, 1.);
    close(first.v.dv.d2[0][1], -1. / 10.);
    close(first.dv.dv.d2[0][1], 1. / 12.);
    close(first.dv.dv.d2[1][1], 1. / 18.);
    let second = integrated_b_product(a, b, 1.);
    close(second.v.dv.d2[0][1], -1. / 36.);
    close(second.dv.dv.d2[0][1], 1. / 56.);
    close(second.dv.dv.d2[1][1], 1. / 63.);
}

#[test]
fn nested_cir_and_projection_preserve_fourth_order_risk_across_units() {
    use ql_math::ou_moments::variance_of_cir_average;
    let c = Jet1::<Jet1<Dual2<1>>>::from_f64;
    let x = Jet1::variable(Jet1::variable(Dual2::variable(0., 0)));
    let sd = projected_std_dev(c(1e154), (x + 1.) * 1e308) / 1e154;
    close(sd.dv.dv.d2[0][0], -15. / (16. * 2_f64.powf(3.5)));
    // Initial CIR weight at zero is (1−exp(−2x)−2x exp(−x))/x³.
    let slow = variance_of_cir_average(c(1e-200), x, c(0.), c(1e100), c(1.));
    close(slow.dv.dv.d2[0][0], 114. / 210.);
    // With equal levels, σ² v / k² tends to (1+x)^(−2) under this scaling.
    let fast = variance_of_cir_average(c(1e200), (x + 1.) * 1e200, c(1e200), c(1e100), c(1.));
    close(fast.dv.dv.d2[0][0], 120.);
}

#[test]
fn series_tangents_keep_mixed_and_third_derivatives_at_the_origin() {
    let x = ql_ad::Jet1::<Dual2<1>>::variable(Dual2::variable(0., 0));
    for (jet, second, third) in [
        (decay_ratio(x), 1. / 3., -0.25),
        (decay_moment2(x), 1. / 12., -0.05),
        (integrated_decay_square(x), 7. / 30., -0.25),
        (log_ratio(x), 2. / 3., -1.5),
    ] {
        close(jet.dv.d1[0], second);
        close(jet.dv.d2[0][0], third);
    }

    let guard = TapeScope::guard();
    let t = TapeScope::with_active(|t| t.input(0.));
    let first = decay_ratio(ql_ad::Jet1::<TapeVar>::variable(t)).dv;
    close(
        guard.stop().unwrap().gradient_from(first).gradient(t),
        1. / 3.,
    );
}

#[test]
fn log_ratio_and_annuity_jets_and_c2_joins() {
    type D = Dual2<2>;
    for x0 in [-0.5, -0.25, -1e-12, 0.0, 1e-12, 0.25, 0.5] {
        let x = D {
            val: x0,
            d1: [0.4, -0.7],
            d2: [[0.1, 0.2], [0.2, -0.3]],
        };
        let mut decay = D::one();
        for n in (2..=25).rev() {
            decay = D::one() - x * decay / n as f64;
        }
        let r = x / 2.0;
        let mut log = D::from_value(1.0 / 45.0);
        for n in (0..44).rev() {
            log = D::from_value(1.0 / (n + 1) as f64) - r * log;
        }
        for (got, expected) in [(decay_ratio(x), decay), (log_ratio(r), log)] {
            assert!((got.val - expected.val).abs() < 3e-15);
            for i in 0..2 {
                assert!((got.d1[i] - expected.d1[i]).abs() < 3e-15);
                for j in 0..2 {
                    assert!((got.d2[i][j] - expected.d2[i][j]).abs() < 3e-15);
                }
            }
        }
    }

    for reverse in [false, true] {
        let log_jet = |r: f64| {
            if reverse {
                let guard = TapeScope::guard_with_hessian();
                let input = TapeScope::with_active(|t| t.input(r));
                let output = log_ratio(input);
                let tape = guard.stop().unwrap();
                let (value, grad, hess) = tape.value_grad_and_hessian(&output, &[input]);
                [value, grad[0], hess[0][0]]
            } else {
                let output = log_ratio(Dual2::<1>::variable(r, 0));
                [output.val, output.d1[0], output.d2[0][0]]
            }
        };
        for cutoff in [-0.25_f64, -1.0 / 32.0, 1.0 / 32.0, 0.25] {
            let below = log_jet(cutoff.next_down());
            let above = log_jet(cutoff.next_up());
            for (order, (left, right)) in below.into_iter().zip(above).enumerate() {
                assert!(
                    (left - right).abs() < 1e-14,
                    "log_ratio order {order}, cutoff {cutoff}, reverse={reverse}: {left} vs {right}"
                );
            }
        }
    }

    assert_eq!(annuity(0.05_f64, 0), 0.0);
    // At r = 0, sum_{k=1}^n (1 + r)^(-k) = n, d/dr = -n(n+1)/2, d^2/dr^2 = n(n+1)(n+2)/3.
    let n = 10_usize;
    let ann_zero = annuity(Dual2::<1>::variable(0.0, 0), n);
    close(ann_zero.val, 10.0);
    close(ann_zero.d1[0], -55.0);
    close(ann_zero.d2[0][0], 440.0);

    // Match direct closed form (1 - (1 + r)^(-n)) / r at interior points and across cutoffs.
    for r in [0.05, 0.25, 0.4] {
        let rd = Dual2::<1>::variable(r, 0);
        let got = annuity(rd, n);
        let direct = (Dual2::<1>::one() - (Dual2::<1>::one() + rd).powf(-(n as f64))) / rd;
        close(got.val, direct.val);
        close(got.d1[0], direct.d1[0]);
        close(got.d2[0][0], direct.d2[0][0]);
    }
    let below = annuity(Dual2::<1>::variable(0.25_f64.next_down(), 0), n);
    let above = annuity(Dual2::<1>::variable(0.25_f64.next_up(), 0), n);
    assert!((below.val - above.val).abs() < 1e-13);
    assert!((below.d1[0] - above.d1[0]).abs() < 1e-12);
    assert!((below.d2[0][0] - above.d2[0][0]).abs() < 1e-11);
}

#[test]
fn cir_long_horizons_do_not_lose_small_but_representable_integrals() {
    use ql_math::ou_moments::cir_riccati_integrals;
    for x in [1e80_f64, 1e100, 1e120, 1e160, f64::MAX] {
        let inv = x.recip();
        let g = inv * inv;
        let h = g * inv;
        let expected = [g, g, h, h, h, h];
        for (actual, reference) in cir_riccati_integrals(x).into_iter().zip(expected) {
            assert!((actual - reference).abs() <= 2e-15 * reference + f64::from_bits(1));
        }
    }
}

#[test]
fn cir_average_variance_rescales_volatility_and_time_before_rounding() {
    use ql_math::ou_moments::variance_of_cir_average;
    let c = Dual2::<2>::from_value;
    let k = Dual2::variable(1., 0);
    let vol = Dual2::variable(1., 1);
    let compute = |v, speed, target, sigma, t| {
        variance_of_cir_average(c(v), k * speed, c(target), vol * sigma, c(t))
    };
    // At k=0 the variance is sigma^2 * T * v0 / 3.
    for (v, s, h) in [(1e200, 1e-200, 1e200), (1e-200, 1e200, 1e-200)] {
        let a = compute(v, 0., 0., s, h);
        close(a.val, 1. / 3.);
        close(a.d1[1], 2. / 3.);
        close(a.d2[1][1], 2. / 3.);
    }
    // Long-run leading term theta * (sigma/k)^2 / T. The dimensionless
    // reversion k*T need not fit in binary64.
    for (speed, t) in [(1e150, 1.), (1e200, 1e200)] {
        let a = compute(0., speed, t, speed, t);
        close(a.val, 1.);
        close(a.d1[0], -2.);
        close(a.d1[1], 2.);
        close(a.d2[0][0], 6.);
        close(a.d2[0][1], -4.);
    }
    // The drift weight starts at k*T/12 even when k*T itself underflows.
    let a = compute(0., 1e-200, 1e200, 1e200, 1e-200);
    close(a.val, 1. / 12.);
    close(a.d1[0], 1. / 12.);
    close(a.d2[0][1], 1. / 6.);

    // An absolute k shock differentiates a reciprocal that would have
    // rounded to zero before being multiplied by the large variance level.
    let k0 = Dual2::variable(1e160, 0);
    let a = variance_of_cir_average(c(0.), k0, c(1e200), c(1e160), c(1.));
    close(a.d1[0] / 1e40, -2.);
    close(a.d2[0][0] / 1e-120, 6.);
    let t = Dual2::variable(1e180, 1);
    let a = variance_of_cir_average(c(0.), c(1e-180), c(1.), c(1e-90), t);
    // At k*T=1 the target contribution is x*h(x), evaluated with
    // Phi = x - 5/2 + 2(1+x)exp(-x) + exp(-2x)/2.
    let e = (-1_f64).exp();
    close(a.val, -1.5 + 4. * e + 0.5 * e * e);
    close(a.d1[1] * 1e180, 4. - 10. * e - 2. * e * e);
}

#[test]
fn cir_average_has_the_initial_level_limit_and_integrated_noise_variance() {
    use ql_math::ou_moments::{mean_reverting_average, variance_of_cir_average};
    let (initial, theta, sigma, t) = (0.09, 0.04, 0.4, 1.25);
    let gl = ql_math::quadrature::gauss_legendre(32);
    for x in [0., 1e-14, 0.3, 1. - 1e-9, 1., 1. + 1e-9, 2.4, 15.] {
        let k = x / t;
        let mut mean = 0.;
        let mut var = 0.;
        for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
            let u = t * (1. + node) * 0.5;
            let v = theta + (initial - theta) * (-k * u).exp();
            let b = if k == 0. {
                t - u
            } else {
                -(-k * (t - u)).exp_m1() / k
            };
            mean += v * weight * 0.5;
            var += v * b * b * weight * 0.5;
        }
        close(mean_reverting_average(initial, theta, x), mean);
        close(
            variance_of_cir_average(initial, k, theta, sigma, t),
            var * sigma * sigma / t,
        );
    }
    let c = Dual2::<2>::from_value;
    let k = Dual2::variable(0., 0);
    let v = Dual2::variable(initial, 1);
    let avg = mean_reverting_average(v, c(theta), k * t);
    let var = variance_of_cir_average(v, k, c(theta), c(sigma), c(t));
    close(avg.d1[0], (theta - initial) * t / 2.);
    close(avg.d2[0][0], (initial - theta) * t * t / 3.);
    close(avg.d2[0][1], -t / 2.);
    let scale = sigma * sigma * t;
    close(var.val, scale * initial / 3.);
    close(var.d1[0], scale * t * (theta / 12. - initial / 3.));
    close(
        var.d2[0][0],
        scale * t * t * (11. * initial / 30. - 2. * theta / 15.),
    );
    close(var.d2[0][1], -scale * t / 3.);
}
