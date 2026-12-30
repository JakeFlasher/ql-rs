mod common;
use common::near;
use ql_rates::{
    CalibrationRoot::{Lower, NearestOne},
    CapletApproximation::{Full, Neighbors},
    CoterminalCalibration, CoterminalFitError, ForwardDynamics, TenorCurve,
};

fn control(n: usize, dual: bool) -> (TenorCurve<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let times = [0.4, 0.9, 1.35, 1.95, 2.4];
    let taus: Vec<_> = times[..=n].windows(2).map(|p| p[1] - p[0]).collect();
    let curve = TenorCurve::from_forwards(&taus, &[-0.005, 0.014, 0.028, 0.011][..n]).unwrap();
    let mut roots = vec![vec![0.; n * n]; n];
    for h in 0..n {
        let t = if h == 0 { 0.0 } else { times[h - 1] };
        let rho = if dual && h == 0 {
            0.35_f64
        } else {
            [0.85, 0.72, 0.81, 0.65][h]
        };
        for i in h..n {
            let sd = (0.19 + 0.017 * i as f64 + 0.014 * h as f64) * (times[h] - t).sqrt();
            for j in 0..=i {
                let b =
                    rho.powi((i - j) as i32) * if j == 0 { 1.0 } else { (1. - rho * rho).sqrt() };
                roots[h][i * n + j] = sd * b;
            }
        }
    }
    (curve, times[..n].to_vec(), roots)
}
fn config() -> CoterminalCalibration {
    CoterminalCalibration {
        displacement: 0.04,
        root_policy: Lower,
        approximation: Full,
        max_iterations: 80,
        vol_tolerance: 1e-12,
    }
}
fn reprice(c: &TenorCurve<f64>, t: &[f64], r: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = t.len();
    let k = r[0].len() / n;
    let d = ForwardDynamics::DisplacedLognormal(vec![0.04; n]);
    let (mut caps, mut swaps) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    for (h, slab) in r.iter().enumerate() {
        let fw = c.forward_factor_root(h, k, slab, &d, &d).unwrap();
        for p in h..n {
            for j in p * k..(p + 1) * k {
                caps[p] = caps[p].hypot(fw[j]);
                swaps[p] = swaps[p].hypot(slab[j]);
            }
        }
    }
    for i in 0..n {
        caps[i] /= t[i].sqrt();
        swaps[i] /= t[i].sqrt();
    }
    (caps, swaps)
}

#[test]
fn four_tenor_shifted_vol_controls_require_outer_repricing() {
    // Genuine QuantLib original-CTSMM feasible fixture (correlations rho^|i-j|).
    let (c, t, roots) = control(4, false);
    let alpha = [0.11, -0.065, 0.13, 0.09];
    let caps = [
        0.594_205_763_963_440_7,
        0.49499422707775087,
        0.276_363_785_134_407_2,
        0.26444014397135324,
    ];
    let target_swaps = [
        0.19,
        0.21489041134701403,
        0.23877651103536593,
        0.264_440_143_971_352_7,
    ];
    for mode in [Full, Neighbors] {
        let mut cfg = config();
        cfg.approximation = mode;
        let fit = cfg.fit(&c, &t, &roots, &caps, &alpha).unwrap();
        assert!(fit.iterations > 1);
        let (actual, par) = reprice(&c, &t, &fit.swap_roots);
        for i in 0..4 {
            near(actual[i], caps[i], cfg.vol_tolerance);
            near(par[i], target_swaps[i], 2e-14);
            near(actual[i], fit.caplet_vols[i], 2e-14);
            near(par[i], fit.swaption_vols[i], 2e-14);
        }
        cfg.max_iterations = 1;
        assert!(matches!(cfg.fit(&c,&t,&roots,&caps,&alpha),
            Err(CoterminalFitError::NotConverged{iterations:1,max_error}) if max_error>1e-6));
    }
}

#[test]
fn identical_caplets_and_swaptions_can_have_two_admissible_roots() {
    let (c, t, roots) = control(2, true);
    let cap = [0.43267763768156314, 0.21489041134701348];
    let alpha = [0.11, -0.065];
    let raw0 = roots[0][2].hypot(roots[0][3]);
    let raw1 = roots[1][2].hypot(roots[1][3]);
    let sd = raw0.hypot(raw1);
    let deformed = sd * (raw0 / raw0.hypot(raw1 / (1. + alpha[1] * t[0])));
    for (policy, a, b) in [
        (Lower, 0.25, 1.2744475704700238),
        (NearestOne, 0.880_688_629_091_881_2, 1.0721026958949773),
    ] {
        let mut cfg = config();
        cfg.root_policy = policy;
        let fit = cfg.fit(&c, &t, &roots, &cap, &alpha).unwrap();
        let r = &fit.swap_roots;
        assert_eq!(fit.iterations, 1);
        near(r[0][2].hypot(r[0][3]) / deformed, a, 4e-13);
        near(
            r[1][2].hypot(r[1][3]) / ((sd - deformed) * (sd + deformed)).sqrt(),
            b,
            4e-13,
        );
        // A step-specific orthogonal change of basis rotates each fitted slab too.
        let mut rotated = roots.clone();
        let rotate = |row: &mut [f64; 2]| {
            let [u, v] = [row[0], row[1]];
            row[0] = 0.6 * u - 0.8 * v;
            row[1] = 0.8 * u + 0.6 * v;
        };
        rotated[0]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .for_each(rotate);
        let rotated_fit = cfg.fit(&c, &t, &rotated, &cap, &alpha).unwrap();
        let mut expected = r.clone();
        expected[0]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .for_each(rotate);
        for (&x, &y) in expected
            .iter()
            .flatten()
            .zip(rotated_fit.swap_roots.iter().flatten())
        {
            near(x, y, 3e-14);
        }
    }
    let mut bad = cap;
    bad[0] *= 0.02;
    assert!(matches!(
        config().fit(&c, &t, &roots, &bad, &alpha),
        Err(CoterminalFitError::Infeasible { caplet: 0 })
    ));
    bad = cap;
    bad[1] *= 1.0001;
    assert!(matches!(
        config().fit(&c, &t, &roots, &bad, &alpha),
        Err(CoterminalFitError::Infeasible { caplet: 1 })
    ));
}

#[test]
fn one_factor_zero_buckets_and_zero_target_have_financial_support() {
    let (c, t, _) = control(2, false);
    for (early, late) in [(0.0, 0.0), (0.07, 0.0), (0.0, 0.10)] {
        let slabs = vec![vec![0.13, early], vec![0., late]];
        let (cap, _) = reprice(&c, &t, &slabs);
        let fit = config().fit(&c, &t, &slabs, &cap, &[0., 0.]).unwrap();
        assert_eq!(fit.swap_roots, slabs);
        let mut impossible = cap;
        impossible[0] += 0.01;
        assert!(matches!(
            config().fit(&c, &t, &slabs, &impossible, &[0., 0.]),
            Err(CoterminalFitError::Infeasible { caplet: 0 })
        ));
    }
    let slabs = vec![vec![0.01063516, 0.09028], vec![0., 0.059132]];
    let mut cap = reprice(&c, &t, &slabs).0;
    cap[0] = 0.;
    let fit = config().fit(&c, &t, &slabs, &cap, &[0., 0.]).unwrap();
    near(reprice(&c, &t, &fit.swap_roots).0[0], 0.0, 2e-14);
    let c = TenorCurve::from_forwards(&[0.31], &[-0.005]).unwrap();
    let fit = config()
        .fit(&c, &[0.25], &[vec![0.11]], &[0.22], &[1.4])
        .unwrap();
    assert_eq!(fit.caplet_vols, vec![0.22]);
}

#[test]
fn invalid_prior_or_schedule_does_not_produce_a_fit() {
    let (c, t, mut r) = control(2, false);
    let cap = reprice(&c, &t, &r).0;
    assert!(config().fit(&c, &[0.4, 0.4], &r, &cap, &[0., 0.]).is_err());
    assert!(config().fit(&c, &t, &r, &cap, &[0., -2.5]).is_err());
    r[1][0] = 1e-20;
    assert!(config().fit(&c, &t, &r, &cap, &[0., 0.]).is_err());
}

#[test]
fn an_exact_zero_early_loading_survives_a_subnormal_second_profile() {
    use ql_rates::{AlphaBounds, AlphaForm, AlphaFormCalibration, AlphaPolicy};
    let c = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let t = [1., 2.];
    let x = 1e-310;
    let prior = [vec![0.1, x], vec![0., x]];
    let caps = [0.2, x];
    let shape = AlphaFormCalibration {
        displacement: 0.04,
        form: AlphaForm::InverseLinear,
        policy: AlphaPolicy::NearestFeasible,
        max_iterations: 2,
        vol_tolerance: 1e-12,
        search_steps: 2,
        alpha_tolerance: 1e-12,
    };
    let bounds = [AlphaBounds {
        min: 0.,
        initial: 0.,
        max: 0.,
    }; 2];
    let basic = config().fit(&c, &t, &prior, &caps, &[0.; 2]).unwrap();
    let alpha = shape.fit(&c, &t, &prior, &caps, &bounds).unwrap();
    for fit in [basic, alpha.fit] {
        assert_eq!(fit.swap_roots[0], [0.1, 0.]);
        assert_eq!(fit.swap_roots[1][1], x.hypot(x));
        assert_eq!(fit.caplet_vols, caps);
    }
}
