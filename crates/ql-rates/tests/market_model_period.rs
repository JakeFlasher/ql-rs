mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{
    ForwardDynamics::{DisplacedLognormal as Shift, Normal},
    ForwardScheme::PredictorCorrector,
    ForwardStep, MarketModelError, TenorCurve, TenorRestriction,
};

#[test]
fn six_quarterly_restrictions_reprice_bonds_and_their_bump_jacobians() {
    // All multiplier/offset pairs of the QL RestrictCurveState fixture.
    let f = [-0.015, 0.034, 0.057, 0.006, -0.007, 0.064, 0.029];
    let tau = [0.25; 7];
    let fine = TenorCurve::from_forwards(&tau, &f).unwrap();
    let mut basis = vec![0.0; 49];
    for i in 0..7 {
        basis[i * 7 + i] = 1.0;
    }
    for width in 1..=3 {
        for offset in 0..width {
            let b: Vec<_> = (offset..=7).step_by(width).collect();
            let delta = 0.25 * width as f64;
            let grid = TenorRestriction::new(&b, &vec![delta; b.len() - 1]).unwrap();
            let curve = grid.curve(&fine).unwrap();
            let mapped = grid
                .factor_root(&fine, 0, 7, &basis, &Normal, &Normal)
                .unwrap();
            for (i, p) in b.windows(2).enumerate() {
                let rate = |f: &[f64]| {
                    (f[p[0]..p[1]]
                        .iter()
                        .map(|&l| 1. + 0.25 * l)
                        .product::<f64>()
                        - 1.)
                        / delta
                };
                near(curve.forwards()[i], rate(&f), 2e-15);
                for j in 0..7 {
                    let mut up = f;
                    let mut dn = f;
                    up[j] += 1e-5;
                    dn[j] -= 1e-5;
                    near(mapped[i * 7 + j], (rate(&up) - rate(&dn)) / 2e-5, 1.3e-10);
                }
                // The QL analytic jacobian returns 3 here, unlike the identity bump.
                if width == 1 {
                    assert_eq!(mapped[i * 7 + p[0]], 1.0);
                }
            }
        }
    }
}

#[test]
fn interval_and_principal_survive_small_hedges_and_recoveries() {
    let grid = TenorRestriction::new(&[0, 2], &[1.]).unwrap();
    let h = 2.0_f64.powi(-60);
    let tiny = TenorCurve::from_forwards(&[1., 1.], &[h, -h]).unwrap();
    assert_eq!(grid.curve(&tiny).unwrap().forwards(), &[-h * h]);
    assert_eq!(
        grid.factor_root(&tiny, 0, 1, &[1., -1.], &Normal, &Normal)
            .unwrap(),
        vec![-2.0 * h]
    );
    // Grosses 2⁻⁵⁴ times (2⁵⁴+1) give a *positive* 2⁻⁵⁴ excess, in either
    // order. Both replacing the tiny principal by 1+rounded net and forming
    // the gain's gross up front would lose the correction.
    let gain = 2.0_f64.powi(54);
    for reverse in [false, true] {
        let (f, taus, load) = if reverse {
            ([gain, -1.0 / 3.0], [1., 3.], [1., 0.])
        } else {
            ([-1.0 / 3.0, gain], [3., 1.], [0., 1.])
        };
        let fine = TenorCurve::from_forwards(&taus, &f).unwrap();
        assert_eq!(grid.curve(&fine).unwrap().forwards()[0], gain.recip());
        assert_eq!(
            grid.factor_root(&fine, 0, 1, &load, &Normal, &Normal)
                .unwrap()[0],
            gain.recip()
        );
    }
}

#[test]
fn period_loadings_transport_shifted_rate_units_and_dual2_jets() {
    type J = Dual2<2>;
    let f = [
        J::from_value(0.7),
        J::variable(-0.02, 0),
        J::variable(0.06, 1),
        J::from_value(0.9),
    ];
    let taus = [0.35, 0.6, 0.44, 0.88];
    let delta = 0.91;
    let c = TenorCurve::from_forwards(&taus, &f).unwrap();
    let g = TenorRestriction::new(&[1, 3], &[delta]).unwrap();
    let level = g.curve(&c).unwrap().forwards()[0];
    near(level.d2[0][1], taus[1] * taus[2] / delta, 2e-15);
    let d0 = 0.073;
    let d1 = 0.10;
    let shift = 0.076;
    let dr = g
        .factor_root(
            &c,
            1,
            1,
            &[
                J::from_value(99.),
                J::from_value(-0.27),
                J::from_value(0.19),
                J::from_value(-99.),
            ],
            &Shift(vec![
                J::from_value(-1.),
                J::from_value(d0),
                J::from_value(d1),
                J::from_value(-1.),
            ]),
            &Shift(vec![J::from_value(shift)]),
        )
        .unwrap()[0];
    let a = (f[1] + d0) * (-0.27 * taus[1]) * (f[2] * taus[2] + 1.0);
    let b = (f[2] + d1) * (0.19 * taus[2]) * (f[1] * taus[1] + 1.0);
    let expected = (a + b) / (level + shift) / delta;
    near(dr.val, expected.val, 1e-14);
    for i in 0..2 {
        near(dr.d1[i], expected.d1[i], 2e-14);
        for j in 0..2 {
            near(dr.d2[i][j], expected.d2[i][j], 3e-13);
        }
    }
}

#[test]
fn coarse_step_keeps_the_fine_shock_basis_but_freezes_already_reset_periods() {
    let tau = [0.25, 0.5, 0.75, 0.35];
    let f = [-0.01, 0.023, 0.01, 0.033];
    let z = [0.5, -0.4, 0.12];
    let root = [
        0.11, 0., 0.02, -0.02, 0.01, 0.03, 0.018, -0.025, 0.012, 0.006, 0.008, -0.009,
    ];
    let c = TenorCurve::from_forwards(&tau, &f).unwrap();
    let r = TenorRestriction::new(&[0, 2, 4], &[0.8, 1.2]).unwrap();
    let coarse = r.curve(&c).unwrap();
    let fine_step = ForwardStep::new(&tau, Normal, 3, &root, 1, 3).unwrap();
    let step = r.forward_step(&c, &fine_step, Normal, 2).unwrap().unwrap();
    assert_eq!((step.first_alive(), step.factors()), (1, 3));
    assert_eq!(step.factor_root()[..3], [0.; 3]);
    // Under the last bond the remaining one-period coarse rate has no drift.
    let moved = step
        .advance(coarse.forwards(), &z, PredictorCorrector)
        .unwrap();
    let shock: f64 = (0..3)
        .map(|p| {
            z[p] * (tau[2] * (1. + tau[3] * f[3]) * root[6 + p]
                + tau[3] * (1. + tau[2] * f[2]) * root[9 + p])
                / 1.2
        })
        .sum();
    assert_eq!(moved[0], coarse.forwards()[0]);
    near(moved[1], coarse.forwards()[1] + shock, 2e-15);
    let late = ForwardStep::new(&tau, Normal, 3, &root, 3, 4).unwrap();
    assert!(r.forward_step(&c, &late, Normal, 2).unwrap().is_none());
    let other = TenorCurve::from_forwards(&[0.5; 4], &f).unwrap();
    assert!(matches!(
        r.forward_step(&other, &late, Normal, 2),
        Err(MarketModelError::Shape)
    ));
    assert!(matches!(
        TenorRestriction::new(&[1, 0], &[1.]),
        Err(MarketModelError::Index)
    ));
    assert!(matches!(
        TenorRestriction::new(&[0, 1], &[0.]),
        Err(MarketModelError::Domain)
    ));
    assert!(matches!(
        TenorRestriction::new(&[0, 5], &[1.]).unwrap().curve(&c),
        Err(MarketModelError::Index)
    ));
    assert!(matches!(
        r.factor_root(&c, 0, 3, &root, &Normal, &Shift(vec![])),
        Err(MarketModelError::Shape)
    ));
    assert!(matches!(
        r.factor_root(&c, 0, 3, &root, &Shift(vec![0.; 4]), &Normal),
        Err(MarketModelError::Domain)
    ));
}
