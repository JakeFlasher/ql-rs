mod common;
use common::near;
use ql_rates::{
    MarketModelError, MaxHomogeneityCalibration, PeriodicCalibration, PeriodicFitError,
    PeriodicStop, PeriodicSwaptionPrior, TenorCurve,
};
use ql_vol::AbcdFunction;

fn cfg(d: f64) -> PeriodicCalibration {
    PeriodicCalibration {
        inner: MaxHomogeneityCalibration {
            displacement: d,
            max_iterations: 70,
            vol_tolerance: 2e-10,
            geometry_tolerance: 2e-13,
            geometry_budget: 200_000,
        },
        max_iterations: 40,
        max_evaluations: 400,
        vol_tolerance: 2e-8,
    }
}

// Differentiate actual floating PVs and coupon annuities in the terminal bond.
// No factor-mapping, root-transport or periodic pricing routine enters this check.
fn cash(
    t: &[f64],
    tau: &[f64],
    f: &[f64],
    b: &[usize],
    dt: &[f64],
    d: f64,
    r: &[Vec<f64>],
) -> (Vec<f64>, Vec<f64>) {
    let n = f.len();
    let m = dt.len();
    let k = r[0].len() / n;
    let mut p = vec![1.; n + 1];
    let mut a = vec![0.; n];
    let mut swap = vec![0.; n];
    for i in (0..n).rev() {
        p[i] = p[i + 1] * (1. + tau[i] * f[i]);
        a[i] = (i..n).map(|j| tau[j] * p[j + 1]).sum();
        swap[i] = (p[i] - 1.) / a[i];
    }
    let mut cap = vec![0.0_f64; n];
    let mut coarse = vec![0.0_f64; m];
    for (h, slab) in r.iter().enumerate() {
        for z in 0..k {
            let mut dp = vec![0.; n + 1];
            let mut da = 0.;
            for i in (h..n).rev() {
                da += tau[i] * dp[i + 1];
                dp[i] = (swap[i] + d) * slab[k * i + z] * a[i] + swap[i] * da;
                let df = (dp[i] - (1. + tau[i] * f[i]) * dp[i + 1]) / (p[i + 1] * tau[i]);
                cap[i] = cap[i].hypot(df / (f[i] + d));
            }
            for j in 0..m {
                if h > b[j] {
                    continue;
                }
                let annuity = (j..m).map(|l| dt[l] * p[b[l + 1]]).sum::<f64>();
                let par = (p[b[j]] - 1.) / annuity;
                let d_a = (j..m).map(|l| dt[l] * dp[b[l + 1]]).sum::<f64>();
                coarse[j] = coarse[j].hypot((dp[b[j]] - par * d_a) / (annuity * (par + d)));
            }
        }
    }
    for i in 0..n {
        cap[i] /= t[i].sqrt();
    }
    for j in 0..m {
        coarse[j] /= t[b[j]].sqrt();
    }
    (cap, coarse)
}
fn dirs(rot: bool) -> Vec<Vec<f64>> {
    let mut raw = vec![vec![0.; 12]; 4];
    for (h, m) in raw.iter_mut().enumerate() {
        for i in h..4 {
            let (s, c) = (0.17 * i as f64 + 0.07 * h as f64).sin_cos();
            let (v, u) = (1.03 * i as f64 - 0.18 * h as f64).sin_cos();
            let (x, y) = (c, s * u);
            let angle = if rot { 0.25 * h as f64 + 0.17 } else { 0. };
            let (sn, cs) = angle.sin_cos();
            m[3 * i] = cs * x - sn * y;
            m[3 * i + 1] = sn * x + cs * y;
            m[3 * i + 2] = s * v;
        }
    }
    raw
}

#[test]
fn economically_generated_quarterly_and_zero_curve_reprice_both_markets() {
    let t = [0.25_f64, 0.5, 0.75, 1., 1.25];
    let tau = [0.23, 0.27, 0.24, 0.26];
    let b = [0, 2, 4];
    let accrual = [0.51, 0.48];
    let shapes = [AbcdFunction::new(0., 0.17, 1., 0.10).unwrap(); 2];
    let seed = [0.15, 0.19];
    let hidden = [1.05, 0.97];
    let last = 0.2;
    for (f, d) in [([0.03, 0.0325, 0.035, 0.0375], 0.), ([0.; 4], 0.04)] {
        let c = TenorCurve::from_forwards(&tau, &f).unwrap();
        let seed_prior =
            PeriodicSwaptionPrior::new(&t, &b, &accrual, &shapes, &seed, 3, &dirs(false)).unwrap();
        let base = seed_prior.roots(&hidden, last).unwrap();
        let (caps, swap) = cash(&t, &tau, &f, &b, &accrual, d, &base);
        let true_scales = [hidden[0] * seed[0] / swap[0], hidden[1] * seed[1] / swap[1]];
        for rot in [false, true] {
            let prior = PeriodicSwaptionPrior::new(&t, &b, &accrual, &shapes, &swap, 3, &dirs(rot))
                .unwrap();
            let config = cfg(d);
            let initial = [true_scales[0] * 0.993, true_scales[1] * 1.012];
            let got = config.fit(&c, &prior, &caps, &initial).unwrap();
            assert!(got.iterations > 1 && got.evaluations >= got.iterations);
            let roots = &got.fine_fit.fit.swap_roots;
            let (fitted, coarse) = cash(&t, &tau, &f, &b, &accrual, d, roots);
            let reported = prior.market_vols(&c, d, roots).unwrap();
            for (i, &v) in fitted.iter().enumerate() {
                near(v, caps[i], config.vol_tolerance);
                near(v, reported.0[i], 1e-12);
            }
            for (i, &v) in coarse.iter().enumerate() {
                near(v, swap[i], config.vol_tolerance);
                near(v, reported.1[i], 1e-12);
                near(v, got.coarse_swaption_vols[i], 1e-12);
            }
            let applied = prior.roots(&got.applied_scales, caps[3]).unwrap();
            let same = config.inner.fit(&c, &t[..4], &applied, &caps).unwrap();
            assert_eq!(roots, &same.fit.swap_roots);
            if !rot {
                for (it, ev, reason) in [
                    (1, 20, PeriodicStop::IterationLimit),
                    (20, 1, PeriodicStop::EvaluationLimit),
                ] {
                    let short = PeriodicCalibration {
                        max_iterations: it,
                        max_evaluations: ev,
                        ..config
                    };
                    assert!(
                        matches!(short.fit(&c,&prior,&caps,&initial),Err(PeriodicFitError::Search{reason:s,..}) if s==reason)
                    );
                }
            }
        }
    }
}

#[test]
fn matching_swap_suffix_preserves_zero_rows_without_jacobian_roundoff() {
    let t = [0.1, 0.4, 1.1, 1.6, 2.1];
    let tau = [0.35, 0.5, 0.65, 0.6];
    let forwards = [-0.001, 0.014, 0.02, 0.03];
    let curve = TenorCurve::from_forwards(&tau, &forwards).unwrap();
    let mut roots = vec![vec![0.; 4]; 4];
    roots[0][3] = 0.2;
    let bonds = [0, 1, 2, 3, 4];
    for first_accrual in [tau[0], 0.45] {
        let mut coarse = tau;
        coarse[0] = first_accrual;
        let prior = PeriodicSwaptionPrior::new(
            &t,
            &bonds,
            &coarse,
            &[AbcdFunction::new(0.1, 0., 1., 0.1).unwrap(); 4],
            &[0.2; 4],
            1,
            &roots,
        )
        .unwrap();
        let (_, vols) = prior.market_vols(&curve, 0.04, &roots).unwrap();
        assert_eq!(&vols[1..3], &[0., 0.]);
        assert_eq!(vols[3], 0.2 / t[3].sqrt());
        if first_accrual == tau[0] {
            assert_eq!(vols[0], 0.);
        } else {
            let (_, expected) = cash(&t, &tau, &forwards, &bonds, &coarse, 0.04, &roots);
            assert!(expected[0] > 0.);
            near(vols[0], expected[0], 2e-15);
        }
    }
}

#[test]
fn terminal_quote_dependency_respects_accruals_and_zero_amplitude() {
    let t = [0.5, 1.];
    let f = [-0.01];
    let d = 0.04;
    let tau = [0.4];
    let delta = 0.5;
    let c = TenorCurve::from_forwards(&tau, &f).unwrap();
    let cap = 0.12;
    let ratio = tau[0] / delta * (f[0] + d) / (f[0] * tau[0] / delta + d);
    let config = cfg(d);
    let shape = AbcdFunction::default();
    for q in [0., cap * ratio] {
        let prior =
            PeriodicSwaptionPrior::new(&t, &[0, 1], &[delta], &[shape], &[q], 1, &[vec![1.]])
                .unwrap();
        let target = if q == 0. { 0. } else { cap };
        let fit = config.fit(&c, &prior, &[target], &[2.71]).unwrap();
        assert_eq!(fit.applied_scales, vec![2.71]);
        assert_eq!(fit.evaluations, 1);
        near(fit.coarse_swaption_vols[0], q, 1e-14);
        assert!(matches!(
            config.fit(&c, &prior, &[target + 0.01], &[1.]),
            Err(PeriodicFitError::IncompatibleTerminal)
        ));
        assert!(matches!(
            config.fit(&c, &prior, &[target], &[0.]),
            Err(PeriodicFitError::Market(MarketModelError::Domain))
        ));
    }
}

#[test]
fn zero_forward_variances_cannot_price_a_strictly_positive_periodic_swaption() {
    let t = [0.25, 0.5, 0.75];
    let c = TenorCurve::from_forwards(&[0.25; 2], &[0.; 2]).unwrap();
    let p = PeriodicSwaptionPrior::new(
        &t,
        &[0, 2],
        &[0.5],
        &[AbcdFunction::default()],
        &[0.2],
        1,
        &[vec![1., 1.], vec![0., 1.]],
    )
    .unwrap();
    assert!(matches!(
        cfg(0.04).fit(&c, &p, &[0.; 2], &[1.]),
        Err(PeriodicFitError::IncompatibleVariance { coarse: 0 })
    ));
    assert!(matches!(
        p.market_vols(&c, 0.04, &[vec![1., 1.], vec![1., 1.]]),
        Err(MarketModelError::Domain)
    ));
}

#[test]
fn zero_scale_direction_cannot_be_accepted_just_because_the_fine_market_fits() {
    let t = [0.35_f64, 0.71, 1.1];
    let tau = [0.31, 0.43];
    let f = [0.016, 0.049];
    let d = 0.03;
    let c = TenorCurve::from_forwards(&tau, &f).unwrap();
    let b = [0, 2];
    let accrual = [0.74];
    let prior = PeriodicSwaptionPrior::new(
        &t,
        &b,
        &accrual,
        &[AbcdFunction::default()],
        &[0.],
        1,
        &[vec![1., 1.], vec![0., 1.]],
    )
    .unwrap();
    let raw = prior.roots(&[1.], 0.2).unwrap();
    let (caps, coarse) = cash(&t, &tau, &f, &b, &accrual, d, &raw);
    assert!(coarse[0] > 1e-4);
    let error = cfg(d).fit(&c, &prior, &caps, &[1.]).unwrap_err();
    assert!(
        matches!(error,PeriodicFitError::Search{reason:PeriodicStop::Stalled,evaluations:1,caplet_error,swaption_error,..}
             if caplet_error<1e-12 && (swaption_error-coarse[0]).abs()<1e-12)
    );
}

#[test]
fn fallback_projections_do_not_certify_an_incompatible_signed_market() {
    // At F=0 and equal accruals: L₀ has shifted-log loading 2 S₀−S₁.
    // The target vol fixes ||S₀||=.10 and ||S₁||=.10. On the first slab
    // both prior directions are positive, so |2·.10−S₁,early| cannot be .24.
    let t = [0.5_f64, 1., 1.5];
    let c = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
    let prior = PeriodicSwaptionPrior::new(
        &t,
        &[0, 1, 2],
        &[0.5; 2],
        &[AbcdFunction::default(); 2],
        &[0.1 / t[0].sqrt(), 0.1],
        1,
        &[vec![1., 1.], vec![0., 1.]],
    )
    .unwrap();
    let e = cfg(0.04)
        .fit(&c, &prior, &[0.24 / t[0].sqrt(), 0.1], &[1.; 2])
        .unwrap_err();
    assert!(
        matches!(e,PeriodicFitError::Search{caplet_error,swaption_error,..}
              if caplet_error.max(swaption_error)>1e-3)
    );
}

#[test]
fn zero_terminal_risk_identifies_the_last_amplitude_before_inner_fitting() {
    // Six fine rates, offset quarterly buckets, terminal caplet fixed at zero.
    // These are independently generated par-annuity/compounded-forward quotes.
    let f: [f64; 6] =
        std::array::from_fn(|i| -0.016 + 0.07 * ((11 * i + 5 * 17) % 15) as f64 / 14.);
    let tau: [f64; 6] = std::array::from_fn(|i| 0.19 + 0.055 * ((i * 7 + 3 * 17) % 9) as f64);
    let mut t = vec![0.19];
    for i in 0..6 {
        t.push(t[i] + 0.24 + 0.09 * ((i * 5 + 17) % 7) as f64);
    }
    let b = [1, 3, 6];
    let a = [
        0.87 * tau[1..3].iter().sum::<f64>(),
        0.97 * tau[3..6].iter().sum::<f64>(),
    ];
    let dirs = (0..6)
        .map(|h| {
            (0..18)
                .map(|j| {
                    if j / 3 < h {
                        0.
                    } else {
                        (0.61 + ((j / 3 + 1) * (h + 2) * (j % 3 + 3) + 17) as f64 * 0.41).sin()
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let shapes = std::array::from_fn::<_, 2, _>(|i| {
        AbcdFunction::new(
            -0.02,
            0.07 + 0.008 * i as f64,
            0.42 + 0.13 * i as f64,
            0.13 + 0.009 * i as f64,
        )
        .unwrap()
    });
    let coarse = [0.1450338048359767, 0.21018019936370527];
    let cap = [
        0.8550618770123423,
        0.8239453810324342,
        1.7329227141097507,
        1.3734516446339526,
        0.34313296822007466,
        0.,
    ];
    let p = PeriodicSwaptionPrior::new(&t, &b, &a, &shapes, &coarse, 3, &dirs).unwrap();
    let c = TenorCurve::from_forwards(&tau, &f).unwrap();
    let mut alg = cfg(0.06);
    alg.inner.max_iterations = 30;
    alg.inner.vol_tolerance = 1e-8;
    alg.inner.geometry_tolerance = 2e-12;
    alg.inner.geometry_budget = 50_000;
    alg.vol_tolerance = 3e-7;
    let scales = [0.9502750076498873, 0.9695014117261694];
    let got = alg.fit(&c, &p, &cap, &scales).unwrap();
    near(got.applied_scales[1], 0.9753535329237117, 2e-13);
    let (a, b) = cash(&t, &tau, &f, &b, &a, 0.06, &got.fine_fit.fit.swap_roots);
    for (a, b) in a.iter().chain(&b).zip(cap.iter().chain(&coarse)) {
        near(*a, *b, alg.vol_tolerance);
    }
}

#[test]
fn zero_neighbor_leaves_one_identified_scale_and_consumes_one_correction_trial() {
    let t = [0.25, 0.5, 0.75, 1., 1.25];
    let tau = [0.25; 4];
    let f = [-0.01, 0.02, 0.015, 0.03];
    let b = [0, 3, 4];
    let accrual = [0.75, 0.25];
    let shapes = [AbcdFunction::default(); 2];
    let c = TenorCurve::from_forwards(&tau, &f).unwrap();
    let seed = PeriodicSwaptionPrior::new(&t, &b, &accrual, &shapes, &[0.15, 0.], 3, &dirs(false))
        .unwrap();
    let (caps, coarse) = cash(
        &t,
        &tau,
        &f,
        &b,
        &accrual,
        0.04,
        &seed.roots(&[1.17, 1.], 0.).unwrap(),
    );
    assert_eq!(coarse[1], 0.);
    let p =
        PeriodicSwaptionPrior::new(&t, &b, &accrual, &shapes, &coarse, 3, &dirs(false)).unwrap();
    let truth = 0.15 * 1.17 / coarse[0];
    let initial = [truth * 0.97, 2.1];
    let cfg = PeriodicCalibration {
        max_iterations: 2,
        max_evaluations: 2,
        ..cfg(0.04)
    };
    let got = cfg.fit(&c, &p, &caps, &initial).unwrap();
    near(got.applied_scales[0], truth, 1e-12);
    assert_eq!(got.applied_scales[1], 2.1);
    assert_eq!((got.iterations, got.evaluations), (2, 2));
    let limited = PeriodicCalibration {
        max_evaluations: 1,
        ..cfg
    };
    assert!(matches!(
        limited.fit(&c, &p, &caps, &initial),
        Err(PeriodicFitError::Search {
            reason: PeriodicStop::EvaluationLimit,
            evaluations: 1,
            ..
        })
    ));
}
