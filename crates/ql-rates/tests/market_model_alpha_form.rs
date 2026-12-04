mod common;
use common::near;
use ql_rates::{
    AlphaBounds, AlphaForm, AlphaFormCalibration, AlphaFormFitError, AlphaPolicy,
    CoterminalFitError, ForwardDynamics, MarketModelError, TenorCurve,
};

fn config(form: AlphaForm, policy: AlphaPolicy) -> AlphaFormCalibration {
    AlphaFormCalibration {
        displacement: 0.04,
        form,
        policy,
        max_iterations: 60,
        vol_tolerance: 1e-11,
        search_steps: 40,
        alpha_tolerance: 1e-11,
    }
}
const B: AlphaBounds = AlphaBounds {
    min: 0.,
    initial: 0.,
    max: 4.,
};

fn prior(t: &[f64]) -> Vec<Vec<f64>> {
    let n = t.len();
    let mut r = vec![vec![0.; n * n]; n];
    for h in 0..n {
        let rho = [0.9_f64, 0.1, 0.3][h];
        for i in h..n {
            for j in 0..=i {
                r[h][i * n + j] = 0.1
                    * rho.powi((i - j) as i32)
                    * if j == 0 { 1. } else { (1. - rho * rho).sqrt() };
            }
        }
    }
    r
}

#[test]
fn bounded_shape_crosses_the_market_variance_boundary_and_preserves_quote_cash() {
    // At a flat curve the two relevant frozen log-forward coordinates are exactly
    // (3 S₀ − 2 S₁) and (2 S₁ − S₂) in log-swap increments. Annualization is separate.
    let t = [0.5, 1., 1.5];
    let curve = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
    let roots = prior(&t);
    for (form, policy, expected) in [
        (
            AlphaForm::InverseLinear,
            AlphaPolicy::NearestFeasible,
            0.8633378442351,
        ),
        (
            AlphaForm::LinearHyperbolic,
            AlphaPolicy::NearestFeasible,
            0.6677116926159,
        ),
        (
            AlphaForm::InverseLinear,
            AlphaPolicy::LeastDeformation,
            0.93622595,
        ),
        (
            AlphaForm::LinearHyperbolic,
            AlphaPolicy::LeastDeformation,
            0.70611192,
        ),
    ] {
        let caps = [(0.022_f64 / t[0]).sqrt(), 0.056_f64.sqrt(), 0.02_f64.sqrt()];
        let got = config(form, policy)
            .fit(&curve, &t, &roots, &caps, &[B; 3])
            .unwrap();
        near(got.alpha[2], expected, 2e-6);
        for i in 0..3 {
            let swap: f64 = got.fit.swap_roots[..=i]
                .iter()
                .flat_map(|r| &r[i * 3..i * 3 + 3])
                .map(|x| x * x)
                .sum();
            let cap: f64 = got.fit.swap_roots[..=i]
                .iter()
                .map(|r| {
                    (0..3)
                        .map(|j| {
                            let mut x = (3 - i) as f64 * r[i * 3 + j];
                            if i < 2 {
                                x -= (2 - i) as f64 * r[(i + 1) * 3 + j];
                            }
                            x * x
                        })
                        .sum::<f64>()
                })
                .sum();
            near((swap / t[i]).sqrt(), 0.02_f64.sqrt(), 1e-14);
            near((cap / t[i]).sqrt(), caps[i], 1e-11);
        }
        let mut bounded = [B; 3];
        bounded[2].max = 0.25;
        assert!(matches!(
            config(form, policy).fit(&curve, &t, &roots, &caps, &bounded),
            Err(AlphaFormFitError::NoFeasibleShape { caplet: 1 })
        ));
    }
}

#[test]
fn nonnegative_multipliers_poles_and_deterministic_support() {
    let cfg = config(AlphaForm::InverseLinear, AlphaPolicy::NearestFeasible);
    let curve = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let t = [0.5_f64, 1.];
    // The negative smaller root would flip the correlation. Use the other root.
    for late in [0., 0.12] {
        let raw = vec![vec![0.025, 0.12], vec![0., late]];
        let caps = [0.07 / t[0].sqrt(), 0.12_f64.hypot(late)];
        let result = cfg.fit(&curve, &t, &raw, &caps, &[B; 2]).unwrap();
        near(result.fit.swap_roots[0][1], 0.12, 3e-15);
        near(result.fit.swap_roots[1][1], late, 3e-15);
        let invalid = AlphaBounds {
            min: -1.1,
            initial: 0.,
            max: 1.,
        };
        assert!(matches!(
            cfg.fit(&curve, &t, &raw, &caps, &[invalid; 2]),
            Err(AlphaFormFitError::Calibration(CoterminalFitError::Market(
                MarketModelError::Domain
            )))
        ));
    }
    let raw = vec![vec![0.025, 0.], vec![0., 0.]];
    let expected = cfg
        .fit(&curve, &t, &raw, &[0.05 / t[0].sqrt(), 0.], &[B; 2])
        .unwrap();
    assert_eq!(expected.fit.swap_roots, raw);
    let wrong = cfg.fit(&curve, &t, &raw, &[0.055 / t[0].sqrt(), 0.], &[B; 2]);
    assert!(matches!(
        wrong,
        Err(AlphaFormFitError::Calibration(
            CoterminalFitError::NotConverged { .. }
        ))
    ));

    let t = [0.5, 1., 1.5];
    let curve = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
    let raw = prior(&t);
    let bounds = AlphaBounds {
        min: f64::MAX,
        initial: f64::MAX,
        max: f64::MAX,
    };
    let c0 = (0.022_f64 / t[0]).sqrt();
    for form in [AlphaForm::InverseLinear, AlphaForm::LinearHyperbolic] {
        let cfg = config(form, AlphaPolicy::NearestFeasible);
        // Both shapes asymptote to a constant / T_h, giving a 2:1 early profile.
        let y = 0.08 - 2. * (0.2 * 1.9 / 5_f64.sqrt()) * 0.1 + 0.01;
        let got = cfg
            .fit(
                &curve,
                &t,
                &raw,
                &[c0, y.sqrt(), 0.02_f64.sqrt()],
                &[bounds; 3],
            )
            .unwrap();
        let stddev = |h: usize| {
            got.fit.swap_roots[h][6..9]
                .iter()
                .copied()
                .fold(0., f64::hypot)
        };
        near(stddev(0) / stddev(1), 2., 3e-12);
    }
}

#[test]
fn full_quotes_not_an_inner_quadratic_determine_success_under_rotations() {
    let t = [0.34_f64, 0.68, 1.17, 1.84];
    let tau = [0.31, 0.52, 0.66, 0.47];
    let c = TenorCurve::from_forwards(&tau, &[0.01, 0.015, 0.013, 0.012]).unwrap();
    let mut roots = vec![vec![0.; 8]; 4];
    let mut caps = [0.0_f64; 4];
    let units = ForwardDynamics::DisplacedLognormal(vec![0.04; 4]);
    for (h, m) in roots.iter_mut().enumerate() {
        for i in h..4 {
            let (s, co) = (0.21 * i as f64 + 0.09 * h as f64).sin_cos();
            let sd = 0.1 + 0.006 * h as f64;
            m[2 * i] = sd * co;
            m[2 * i + 1] = sd * s;
        }
        let w = c.forward_factor_root(h, 2, m, &units, &units).unwrap();
        for i in h..4 {
            caps[i] = caps[i].hypot(w[2 * i].hypot(w[2 * i + 1]));
        }
    }
    for i in 0..4 {
        caps[i] /= t[i].sqrt();
    }
    let mut cfg = config(AlphaForm::LinearHyperbolic, AlphaPolicy::NearestFeasible);
    let got = cfg.fit(&c, &t, &roots, &caps, &[B; 4]).unwrap();
    assert!(got.fit.iterations > 1);
    let rotate = |s: &mut [f64; 2]| {
        let (a, b) = (s[0], s[1]);
        s[0] = 0.6 * a - 0.8 * b;
        s[1] = 0.8 * a + 0.6 * b;
    };
    roots[0].as_chunks_mut::<2>().0.iter_mut().for_each(rotate);
    let another = cfg.fit(&c, &t, &roots, &caps, &[B; 4]).unwrap();
    let mut expect = got.fit.swap_roots;
    expect[0].as_chunks_mut::<2>().0.iter_mut().for_each(rotate);
    for (u, v) in expect
        .iter()
        .flatten()
        .zip(another.fit.swap_roots.iter().flatten())
    {
        near(*u, *v, 2e-12);
    }
    cfg.max_iterations = 1;
    assert!(matches!(
        cfg.fit(&c, &t, &roots, &caps, &[B; 4]),
        Err(AlphaFormFitError::Calibration(
            CoterminalFitError::NotConverged { .. }
        ))
    ));
}

#[test]
fn different_positive_branches_and_signed_prior_directions() {
    let curve = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let t = [0.5_f64, 1.];
    let b = AlphaBounds {
        min: 1.,
        initial: 1.75,
        max: 2.,
    };
    for (sign, early_sd, want_lower) in [(1., 0.12, 0.08), (-1., 0.12, 0.12)] {
        let raw = vec![vec![0.05, sign * 0.13], vec![0., 0.2]];
        let c0 = (0.10_f64 - sign * early_sd).abs() / t[0].sqrt();
        let caps = [c0, 0.13_f64.hypot(0.2)];
        for (policy, want) in [
            (AlphaPolicy::NearestFeasible, want_lower),
            (AlphaPolicy::LeastDeformation, early_sd),
        ] {
            let got = config(AlphaForm::LinearHyperbolic, policy)
                .fit(&curve, &t, &raw, &caps, &[b; 2])
                .unwrap();
            near(got.fit.swap_roots[0][1], sign * want, 3e-15);
            assert_eq!(got.alpha, [b.initial; 2]);
        }
    }
    let curve = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
    let t = [0.5_f64, 1., 1.5];
    let caps = [(0.022 / t[0]).sqrt(), 0.06_f64.sqrt(), 0.02_f64.sqrt()];
    let got = config(AlphaForm::InverseLinear, AlphaPolicy::NearestFeasible)
        .fit(
            &curve,
            &t,
            &prior(&t),
            &caps,
            &[AlphaBounds {
                min: 0.,
                initial: 0.,
                max: 0.,
            }; 3],
        )
        .unwrap();
    near(got.fit.caplet_vols[1], caps[1], 2e-15);
}

#[test]
fn narrow_interior_feasible_shape_without_a_feasible_grid_point() {
    // At the optimum the early direction is (.8,.6), so the inverse-linear
    // slab ratio is 4/3 and alpha=1. None of the search grid {0,2,4} can fit.
    let t = [0.5_f64, 1., 1.5];
    let mut r = prior(&t);
    for (h, rho) in [0.8_f64, 0.6].into_iter().enumerate() {
        for j in 0..3 {
            r[h][6 + j] = rho * r[h][3 + j]
                + if j == 2 {
                    0.1 * (1. - rho * rho).sqrt()
                } else {
                    0.
                };
        }
    }
    for x in &mut r[2][6..9] {
        *x *= 2.;
    }
    let c = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
    let mut cfg = config(AlphaForm::InverseLinear, AlphaPolicy::NearestFeasible);
    cfg.search_steps = 2;
    let caps = [(0.022 / t[0]).sqrt(), 0.2, 0.2];
    let got = cfg.fit(&c, &t, &r, &caps, &[B; 3]).unwrap();
    near(got.alpha[2], 1., 5e-5);
    near(got.fit.caplet_vols[1], 0.2, 1e-12);
}

#[test]
fn distant_row_prices_nonflat_caplet_even_when_adjacent_rows_are_deterministic() {
    let c = TenorCurve::from_forwards(&[0.37, 0.64, 0.43], &[-0.007, 0.043, -0.004]).unwrap();
    let t = [0.23_f64, 0.77, 1.08];
    let last = [0.10, -0.25, 0.18];
    let roots: Vec<_> = last.iter().map(|&x| vec![0., 0., x]).collect();
    let (shift, k) = (0.067, 1);
    let law = ForwardDynamics::DisplacedLognormal(vec![shift; 3]);
    let mut caps = [0.0_f64; 3];
    for (h, r) in roots.iter().enumerate() {
        let f = c.forward_factor_root(h, k, r, &law, &law).unwrap();
        for j in h..3 {
            caps[j] = caps[j].hypot(f[j]);
        }
    }
    for j in 0..3 {
        caps[j] /= t[j].sqrt();
    }
    assert!(caps[0] > 1e-4);
    let mut cfg = config(AlphaForm::InverseLinear, AlphaPolicy::NearestFeasible);
    cfg.displacement = shift;
    cfg.max_iterations = 5;
    let flat = AlphaBounds {
        min: 0.,
        initial: 0.,
        max: 0.,
    };
    let fit = cfg.fit(&c, &t, &roots, &caps, &[flat; 3]).unwrap();
    for (h, &v) in last.iter().enumerate() {
        near(fit.fit.swap_roots[h][2], v, 7e-15);
    }
    // The full first quote independently detects both a wrong quote and an
    // inadmissible attempt to return unchanged early roots under forced tilt.
    let mut bad = caps;
    bad[0] *= 1.1;
    assert!(cfg.fit(&c, &t, &roots, &bad, &[flat; 3]).is_err());
    let tilt = AlphaBounds {
        min: 0.8,
        initial: 0.8,
        max: 0.8,
    };
    assert!(cfg.fit(&c, &t, &roots, &caps, &[flat, flat, tilt]).is_err());
}

#[test]
fn zero_last_support_requires_a_signed_alpha_root_at_quote_accuracy() {
    let c = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
    let t = [0.5_f64, 1., 1.5];
    let mut r = prior(&t);
    r[2][6..9].fill(0.);
    let hidden = std::f64::consts::PI / 10.;
    let (q0, q1) = (1. / (1. + hidden * t[0]), 1. / (1. + hidden * t[1]));
    let scale = 0.02_f64.sqrt() / q0.hypot(q1);
    let (v0, v1) = (q0 * scale, q1 * scale);
    let cap1 = (0.08 + 0.02 - 0.4 * (0.9 * v0 + 0.1 * v1)).sqrt();
    let cap = [(0.022 / t[0]).sqrt(), cap1, (0.02 / t[2]).sqrt()];
    let flat = AlphaBounds {
        min: 0.,
        initial: 0.,
        max: 0.,
    };
    let mut cfg = config(AlphaForm::InverseLinear, AlphaPolicy::NearestFeasible);
    cfg.search_steps = 4;
    for tol in [1e-4, 1e-6] {
        cfg.alpha_tolerance = tol;
        let inside = AlphaBounds {
            min: 0.02,
            initial: 0.11,
            max: 0.8,
        };
        let got = cfg.fit(&c, &t, &r, &cap, &[flat, flat, inside]).unwrap();
        near(got.alpha[2], hidden, 1e-8);
        near(got.fit.caplet_vols[1], cap[1], cfg.vol_tolerance);
        assert!(got.fit.swap_roots[2].iter().all(|&x| x == 0.));
        let outside = AlphaBounds { max: 0.2, ..inside };
        assert!(matches!(
            cfg.fit(&c, &t, &r, &cap, &[flat, flat, outside]),
            Err(AlphaFormFitError::NoFeasibleShape { caplet: 1 })
        ));
    }
}
