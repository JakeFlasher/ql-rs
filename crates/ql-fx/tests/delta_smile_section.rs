mod common;
use common::near;
use ql_ad::Dual;
use ql_fx::{
    FxSmileError,
    FxSmileInterpolation::{CubicSpline, FinancialCubic, Linear, NaturalCubic},
    FxSmileSection,
};
type J = Dual<3>;
fn nodes() -> Vec<(J, J)> {
    [0.91, 0.98, 1.019, 1.082, 1.2]
        .into_iter()
        .zip([0.19, 0.11, 0.17, 0.125, 0.12])
        .enumerate()
        .map(|(i, (x, y))| {
            (
                J {
                    val: x,
                    d: [(i % 3) as f64 - 0.8, 0., 0.],
                },
                J {
                    val: y,
                    d: [0., 0.13 + (i % 3) as f64 * 0.18, 0.],
                },
            )
        })
        .collect()
}
#[test]
fn actual_quantlib_interpolators_and_independent_coordinate_bumps() {
    // 49db970 InterpolatedSmileSection with each delta-surface constructor.
    // Central differences vary all X, all Y, then query strike separately.
    for (method, vol, risk, wing) in [
        (
            Linear,
            0.13307692307692315,
            [-0.89940828464, 0.37923076923, 1.5384615385],
            0.11279661016949154,
        ),
        (
            NaturalCubic,
            0.1297997269003187,
            [-1.27726620312, 0.36939918070, 2.18479744911],
            0.10935666353424643,
        ),
        (
            FinancialCubic,
            0.1297997269003187,
            [-1.27726620312, 0.36939918070, 2.18479744911],
            0.10935666353424643,
        ),
        (
            CubicSpline,
            0.13196457169743558,
            [-0.83112634008, 0.39912221389, 1.79084060846],
            0.015246556489544177,
        ),
    ] {
        let smile = FxSmileSection::new(nodes(), method, false).unwrap();
        let x = smile.volatility(J::variable(0.995, 2)).unwrap();
        near(x.val, vol, 2e-15);
        for (got, want) in x.d.into_iter().zip(risk) {
            near(got, want, 3e-8);
        }
        near(
            smile.volatility(J::from_value(1.37)).unwrap().val,
            wing,
            2e-15,
        );
        for &(k, v) in smile.knots() {
            let z = smile.volatility(k).unwrap();
            near(z.val, v.val, 1e-15);
            for (i, j) in z.d.into_iter().zip(v.d) {
                near(i, j, 1e-13);
            }
        }
    }
}
#[test]
fn turning_points_constant_wings_and_knot_side_are_explicit() {
    let h = FxSmileSection::new(nodes(), FinancialCubic, false).unwrap();
    for i in [1, 2] {
        let q = J::variable(h.knots()[i].0.val, 2);
        near(h.volatility(q).unwrap().d[2], 0., 1e-14);
    }
    assert_eq!(
        h.volatility(J::from_value(0.69)),
        Err(FxSmileError::InvalidVolatility)
    );
    let flat = FxSmileSection::new(nodes(), FinancialCubic, true).unwrap();
    assert_eq!(
        flat.volatility(J::variable(2., 2)).unwrap().into_parts(),
        flat.knots()[4].1.into_parts()
    );
    let linear = FxSmileSection::new(nodes(), Linear, true).unwrap();
    let (k, _) = linear.knots()[1];
    near(
        linear.volatility(J::variable(k.val, 2)).unwrap().d[2],
        (0.17 - 0.11) / (1.019 - 0.98),
        1e-14,
    );
    for mode in [Linear, NaturalCubic, FinancialCubic, CubicSpline] {
        let one = FxSmileSection::new(vec![(1., 0.22)], mode, false).unwrap();
        assert_eq!(one.volatility(2.).unwrap(), 0.22);
        let two = FxSmileSection::new(vec![(0.9, 0.2), (1.2, 0.05)], mode, false).unwrap();
        near(two.volatility(1.).unwrap(), 0.15, 1e-15);
        assert!(two.volatility(2.).is_err());
    }
}
#[test]
fn ambiguous_knots_and_nonfinite_market_lanes_fail_explicitly() {
    assert_eq!(
        FxSmileSection::<f64>::new(vec![], Linear, true),
        Err(FxSmileError::InvalidKnots)
    );
    for v in [
        vec![(1., 0.12), (1., 0.13)],
        vec![(1., 0.14), (0.9, 0.16)],
        vec![(0., 0.21)],
    ] {
        assert_eq!(
            FxSmileSection::new(v, NaturalCubic, false),
            Err(FxSmileError::InvalidKnots)
        );
    }
    assert_eq!(
        FxSmileSection::new(vec![(1., -0.1)], Linear, true),
        Err(FxSmileError::InvalidVolatility)
    );
    let s = FxSmileSection::new(nodes(), CubicSpline, false).unwrap();
    assert_eq!(
        s.volatility(J::from_value(0.)),
        Err(FxSmileError::InvalidStrike)
    );
    assert_eq!(
        s.volatility(J {
            val: 1.,
            d: [f64::NAN, 0., 0.]
        }),
        Err(FxSmileError::InvalidStrike)
    );
}

#[test]
fn fx_smile_section_rolls_back_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let (k1, v1, k2, v2, k_q) = TapeScope::with_active(|t| {
        (
            t.input(0.9),
            t.input(0.20),
            t.input(1.2),
            t.input(0.05),
            t.input(2.0),
        )
    });
    let before = TapeScope::with_active(|t| t.len());
    // Extrapolation into negative vol rolls back tape ops in `volatility`.
    let sec = FxSmileSection::new(vec![(k1, v1), (k2, v2)], Linear, false).unwrap();
    let before_vol = TapeScope::with_active(|t| t.len());
    assert_eq!(sec.volatility(k_q), Err(FxSmileError::InvalidVolatility));
    assert_eq!(TapeScope::with_active(|t| t.len()), before_vol);

    // Overflowing secant in `new` rolls back tape ops.
    let (k_a, k_b, v_big) =
        TapeScope::with_active(|t| (t.input(1.0), t.input(1.0_f64.next_up()), t.input(1e305)));
    let before_new = TapeScope::with_active(|t| t.len());
    assert_eq!(
        FxSmileSection::new(
            vec![(k_a, TapeVar::from_f64(0.1)), (k_b, v_big), (k2, v2)],
            CubicSpline,
            false
        ),
        Err(FxSmileError::Numerical)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before_new);
    assert!(before <= before_new);
    drop(guard.stop());
}

#[test]
fn cubic_smile_is_invariant_to_strike_units_even_near_subnormal_scales() {
    for method in [NaturalCubic, FinancialCubic] {
        let knots = vec![(1., 0.1), (1. + 1e-8, 0.2), (1e307, 0.3)];
        let mixed = FxSmileSection::new(knots, method, false).unwrap();
        near(mixed.volatility(1. + 0.5e-8).unwrap(), 0.16875, 1e-14);
    }
    for method in [NaturalCubic, FinancialCubic, CubicSpline, Linear] {
        let eval = |scale: f64| {
            let knots = vec![(scale, 0.12), (2. * scale, 0.13), (3. * scale, 0.15)];
            FxSmileSection::new(knots, method, false)
                .unwrap()
                .volatility(1.5 * scale)
                .unwrap()
        };
        let benchmark = eval(1.);
        for scale in [1e-310, 1e-200, 1e200, 1e307] {
            near(eval(scale), benchmark, 2e-14);
        }
    }
}
