mod common;
use common::near;
use ql_ad::{Dual2, Real};
use ql_rates::{ForwardDynamics as Law, ForwardStep, TerminalForwardScheme as Scheme};
const METHODS: [Scheme; 3] = [
    Scheme::IterativePredictorCorrector,
    Scheme::Balland,
    Scheme::IterativeBalland,
];

fn simulate(regime: usize, factors: usize, kind: Scheme, mixed: bool) -> Vec<Vec<f64>> {
    let t = [0.25, 0.50, 1.10, 1.9, 2.4];
    let tau: Vec<_> = t.windows(2).map(|p| p[1] - p[0]).collect();
    let mut f = if regime == 2 {
        vec![-0.008, 0.012, -0.006, 0.003]
    } else {
        vec![0.022, 0.05, 0.011, 0.035]
    };
    let d = if regime == 0 {
        vec![0.; 4]
    } else {
        vec![0.04, 0.05, 0.03, 0.025]
    };
    let mut rows = vec![];
    for h in 0..4 {
        let dt = t[h] - if h == 0 { 0. } else { t[h - 1] };
        let root: Vec<_> = (0..4)
            .flat_map(|i| {
                (0..factors).map(move |j| {
                    if i < h {
                        0.
                    } else if j == 0 {
                        (if i % 2 == 1 { -0.16 } else { 0.22 })
                            * (1. + 0.1 * i as f64)
                            * f64::sqrt(dt)
                    } else {
                        (0.11 + 0.08 * i as f64) * dt.sqrt()
                    }
                })
            })
            .collect();
        let s = ForwardStep::new(
            &tau,
            Law::DisplacedLognormal(d.clone()),
            factors,
            &root,
            h,
            if mixed { [2, 1, 3, 4][h] } else { 4 },
        )
        .unwrap();
        let z = [[2., -0.75], [-1.3, 1.5], [0.5, -1.4], [-1.1, 0.6]][h];
        let new = if mixed {
            s.advance_balland(&f, &z[..factors])
        } else {
            s.advance_terminal(&f, &z[..factors], kind)
        }
        .unwrap();
        assert_eq!(f[..h], new[..h]);
        f = new;
        rows.push(f.clone());
    }
    rows
}

#[test]
fn actual_cpp_sequential_step_starts_and_positive_state_shadow() {
    // Genuine QL IPC/Balland/iBalland, restarted on each interval. For the
    // shifted fixture use positive Y=F+d and τ'=τ/(1−τd), which reproduces
    // exactly the displaced bond weight without taking sqrt of a signed F.
    let expected = [
        [
            [
                0.02610601509115493,
                0.04960652544501405,
                0.010195458016341388,
                0.02962701136627192,
            ],
            [
                0.026105995467533446,
                0.04960712968748317,
                0.010195608789853228,
                0.02962701136627192,
            ],
            [
                0.026105995497763317,
                0.049607129687129874,
                0.010195608789853228,
                0.02962701136627192,
            ],
        ],
        [
            [
                -0.0020360947154687975,
                0.011519080348475007,
                -0.007752759259634343,
                -0.0012983909069824544,
            ],
            [
                -0.0020361057622556578,
                0.011519696585442357,
                -0.007752489844974387,
                -0.0012983909069824544,
            ],
            [
                -0.0020361058004853202,
                0.011519696584617066,
                -0.0077524898449743765,
                -0.0012983909069824544,
            ],
        ],
    ];
    for (r, by_method) in [0, 2].into_iter().zip(expected) {
        for (scheme, y) in METHODS.into_iter().zip(by_method) {
            let paths = simulate(r, 2, scheme, false);
            for (h, &x) in y.iter().enumerate() {
                near(paths[h][h], x, 2e-15);
            }
        }
    }
    let mixed = simulate(2, 2, Scheme::Balland, true);
    let q = [
        -0.002019652837007363,
        0.011593792321780712,
        -0.007706351009239561,
        -0.0012190239848183688,
    ];
    for (h, y) in q.into_iter().enumerate() {
        near(mixed[h][h], y, 2e-15);
    }
}

#[test]
fn terminal_trapezoid_and_balland_midpoint_bracket_the_straight_log_path_integral() {
    let (a, b) = (0.12_f64, 0.32_f64);
    let (f0, f1) = (0.025, 0.035);
    let (d0, d1) = (0.03, 0.04);
    let tau = 0.5;
    let z = 1.3;
    let s = ForwardStep::new(
        &[0.25, tau],
        Law::DisplacedLognormal(vec![d0, d1]),
        1,
        &[a, b],
        0,
        2,
    )
    .unwrap();
    // In a two-rate terminal model the last log increment has no drift.
    // On the straight line through its log endpoints the exact average bond
    // weight is an integral, not necessarily either approximation.
    let u = b * z - b * b / 2.;
    let weight = |x: f64| {
        let v = (f1 + d1) * (u * x).exp();
        tau * v / (1. + tau * (v - d1))
    };
    let gl = ql_math::quadrature::gauss_legendre(16);
    let integral = gl
        .nodes()
        .iter()
        .zip(gl.weights())
        .map(|(&x, &w)| 0.5 * w * weight((1. + x) / 2.))
        .sum::<f64>();
    near(
        integral,
        (tau * (f1 + d1) * u.exp_m1() / (1. + tau * f1)).ln_1p() / u,
        2e-16,
    );
    let weights: Vec<_> = METHODS
        .iter()
        .map(|&m| {
            let y = s.advance_terminal(&[f0, f1], &[z], m).unwrap();
            (a * z - a * a / 2. - ((y[0] + d0) / (f0 + d0)).ln()) / (a * b)
        })
        .collect();
    near(weights[0], (weight(0.) + weight(1.)) / 2., 2e-14);
    near(weights[1], weight(0.5), 2e-14);
    near(weights[2], weights[1], 2e-14);
    assert!(weights[1] < integral && integral < weights[0]);
}

#[test]
fn normal_ipc_uses_corrected_later_forwards_and_per_step_bond_weights() {
    let t = [0.27, 0.65, 0.4];
    let f = [-0.007, 0.045, -0.001];
    let a = [0.025, -0.039, 0.076];
    let z = 1.7;
    let step = ForwardStep::new(&t, Law::Normal, 1, &a, 0, 3).unwrap();
    let y = step
        .advance_terminal(&f, &[z], Scheme::IterativePredictorCorrector)
        .unwrap();
    let last = f[2] + a[2] * z;
    let weight = |j: usize, x: f64| (t[j] / (1. + t[j] * x) + t[j] / (1. + t[j] * f[j])) * 0.5;
    let mid = f[1] + a[1] * z - a[1] * a[2] * weight(2, last);
    let first = f[0] + a[0] * z - a[0] * (a[1] * weight(1, mid) + a[2] * weight(2, last));
    for (a, b) in y.iter().zip([first, mid, last]) {
        near(*a, b, 4e-16);
    }
    for m in [Scheme::Balland, Scheme::IterativeBalland] {
        assert!(step.advance_terminal(&f, &[z], m).is_err());
    }
    let other = ForwardStep::new(&t, Law::Normal, 1, &a, 0, 1).unwrap();
    assert!(
        other
            .advance_terminal(&f, &[z], Scheme::IterativePredictorCorrector)
            .is_err()
    );
    assert!(
        step.advance_terminal(&f, &[], Scheme::IterativePredictorCorrector)
            .is_err()
    );
}

#[test]
fn zero_primal_loadings_keep_option_risk_and_fixings_and_bad_bonds_fail() {
    type D = Dual2<1>;
    let scale = D::variable(0., 0);
    let f = [D::from_value(-0.02), D::from_value(-0.01)];
    let d = Law::DisplacedLognormal(vec![D::zero(), D::from_value(0.05)]);
    let k = ForwardStep::new(&[0.25, 0.5], d, 1, &[D::zero(), scale], 1, 2).unwrap();
    for m in METHODS {
        let y = k.advance_terminal(&f, &[0.3], m).unwrap();
        assert_eq!(y[0].val, f[0].val);
        assert_eq!(y[0].d1, [0.]);
        assert_eq!(y[1].val, f[1].val);
        near(y[1].d1[0], 0.04 * 0.3, 2e-16);
        near(y[1].d2[0][0], 0.04 * (0.09 - 1.), 3e-16);
    }
    let bad = ForwardStep::new(
        &[0.5, 1.],
        Law::DisplacedLognormal(vec![0., 2.]),
        1,
        &[0.2, 3.0],
        0,
        2,
    )
    .unwrap();
    for m in METHODS {
        assert!(bad.advance_terminal(&[0.01, 0.2], &[-2.], m).is_err());
    }
}

#[test]
fn endpoint_drift_carries_the_later_rate_and_loading_mixed_derivative() {
    type J = Dual2<2>;
    let (a, b, z) = (0.09_f64, -0.2_f64, 0.82_f64);
    let tau = 0.9;
    let x = -0.02;
    let d = 0.10;
    let q = b * z - 0.5 * b * b;
    let w = |theta: f64| {
        let e = (theta * q).exp();
        let y = tau * (x + d) * e;
        let g = 1. - tau * d + y;
        (y / g, tau * e * (1. - tau * d) / (g * g))
    };
    let law = Law::DisplacedLognormal(vec![J::from_value(0.03), J::from_value(d)]);
    let step = ForwardStep::new(
        &[0.4, tau],
        law,
        1,
        &[J::variable(a, 0), J::from_value(b)],
        0,
        2,
    )
    .unwrap();
    for m in METHODS {
        let (w, wx) = if m == Scheme::IterativePredictorCorrector {
            let (l, dl) = w(0.);
            let (r, dr) = w(1.);
            ((l + r) * 0.5, (dl + dr) * 0.5)
        } else {
            w(0.5)
        };
        let val = step
            .advance_terminal(&[J::from_value(0.015), J::variable(x, 1)], &[z], m)
            .unwrap()[0];
        let y = 0.045 * (a * z - 0.5 * a * a - a * b * w).exp();
        near(val.d1[0], y * (z - a - b * w), 2e-16);
        near(val.d1[1], -y * a * b * wx, 2e-16);
        near(
            val.d2[0][1],
            -y * b * wx * (1. + a * (z - a - b * w)),
            2e-16,
        );
    }
}

#[test]
fn a_nearly_coincident_final_tenor_contributes_only_its_actual_accrual() {
    let dt = 1.0_f64.next_up() - 1.;
    let s = ForwardStep::new(
        &[0.4, dt],
        Law::DisplacedLognormal(vec![0.03, 0.06]),
        1,
        &[0.34, 0.15],
        0,
        2,
    )
    .unwrap();
    for method in METHODS {
        let v = s.advance_terminal(&[0.02, -0.04], &[1.2], method).unwrap();
        near(
            v[0],
            0.05 * (0.34_f64 * 1.2 - 0.5 * 0.34 * 0.34).exp() - 0.03,
            5e-17,
        );
    }
}
