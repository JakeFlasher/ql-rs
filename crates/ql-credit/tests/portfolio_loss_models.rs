use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_credit::*;

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "got {a} vs expected {b} (tol={tol})");
}

#[test]
fn credit_risk_plus_negative_binomial_moments_and_euler_allocations() {
    // 1. Single Gamma sector with unit exposures matches exact Negative Binomial PMF.
    let n_obs = 50usize;
    let pd = 0.04;
    let rel_var = 0.25; // alpha = 4.0, mu = 2.0, q = (0.25 * 2) / (1 + 0.5) = 1/3.
    let spec_nb = CreditRiskPlusSpec::from_single_sector_assignments(
        &vec![1.0; n_obs],
        &vec![pd; n_obs],
        &vec![0; n_obs],
        vec![rel_var],
        1.0,
    )
    .unwrap();
    let crp_nb = CreditRiskPlus::compute(&spec_nb).unwrap();
    near(crp_nb.expected_loss, 2.0, 1e-14);
    near(crp_nb.banded_variance, 2.0 + 0.25 * 4.0, 1e-14);
    near(crp_nb.total_mass, 1.0, 1e-11);
    near(crp_nb.distribution_mean(), 2.0, 1e-9);
    near(crp_nb.distribution_variance(), 3.0, 1e-7);

    // Exact NegBin(alpha = 4, q = 1/3): P(N = n) = C(n + 3, n) * (2/3)^4 * (1/3)^n.
    let q = 1.0_f64 / 3.0;
    let p0 = (1.0 - q).powi(4);
    for (n, &prob) in crp_nb.probabilities.iter().enumerate().take(15) {
        let binom = ((n + 1) * (n + 2) * (n + 3)) as f64 / 6.0;
        let exact = binom * p0 * q.powi(n as i32);
        near(prob, exact, 1e-14);
    }

    // 2. Multi-sector inhomogeneous portfolio with non-integer exposure banding & idiosyncratic weights.
    let obligors = vec![
        CreditRiskPlusObligor::multi_sector(12.4, 0.015, 0.2, vec![0.5, 0.3, 0.0]),
        CreditRiskPlusObligor::multi_sector(27.8, 0.008, 0.1, vec![0.2, 0.7, 0.0]),
        CreditRiskPlusObligor::multi_sector(41.0, 0.022, 0.0, vec![0.0, 0.4, 0.6]),
        CreditRiskPlusObligor::multi_sector(7.3, 0.035, 0.4, vec![0.3, 0.0, 0.3]),
        CreditRiskPlusObligor::multi_sector(19.6, 0.012, 0.25, vec![0.25, 0.25, 0.25]),
        CreditRiskPlusObligor::idiosyncratic(15.0, 0.018, 3),
    ];
    let spec = CreditRiskPlusSpec {
        obligors,
        sector_relative_variances: vec![0.36, 0.64, 0.0], // sector 2 has 0 variance -> Poisson
        loss_unit: 2.5,
        tail_tolerance: 1e-13,
    };
    let crp = CreditRiskPlus::compute(&spec).unwrap();

    assert!(1.0 - crp.total_mass <= 1e-13);
    near(crp.distribution_mean(), crp.expected_loss, 1e-9);
    near(crp.distribution_variance(), crp.banded_variance, 1e-6);

    // Sector expected losses and variances sum to total expected loss and banded variance.
    let sec_el_sum: f64 =
        crp.idiosyncratic_expected_loss + crp.sector_expected_losses.iter().sum::<f64>();
    near(sec_el_sum, crp.expected_loss, 1e-14);
    let sec_var_sum: f64 = crp.idiosyncratic_variance + crp.sector_variances.iter().sum::<f64>();
    near(sec_var_sum, crp.banded_variance, 1e-13);

    // Euler std-dev contributions sum identically to std_dev.
    let sum_sd_rc: f64 = crp.marginal_std_dev_contributions.iter().sum();
    near(sum_sd_rc, crp.std_dev, 1e-13);

    // Conditional obligor expectations E[L_A | L = n * u] sum identically to n * u at every bucket.
    for bucket in [1usize, 5, 12, 25, 40] {
        if crp.probabilities[bucket] > 1e-14 {
            let cond = crp.conditional_obligor_losses_at_bucket(bucket).unwrap();
            let sum_cond: f64 = cond.iter().sum();
            near(sum_cond, bucket as f64 * crp.loss_unit, 1e-11);
        }
    }

    // Monotonic VaR <= ES and exact Euler ES decomposition across confidence levels.
    let mut prev_var = 0.0;
    let mut prev_es = 0.0;
    for alpha in [0.90, 0.95, 0.99, 0.995] {
        let v = crp.var(alpha).unwrap();
        let es = crp.expected_shortfall(alpha).unwrap();
        assert!(v >= prev_var && es >= prev_es && es >= v);
        prev_var = v;
        prev_es = es;

        let es_rc = crp.marginal_es_contributions(alpha).unwrap();
        let rc_sum: f64 = es_rc.iter().sum();
        near(rc_sum, es, 1e-8);
    }
}

#[test]
fn credit_risk_plus_heavy_tail_preserves_the_full_first_moment() {
    let mut spec = CreditRiskPlusSpec::from_single_sector_assignments(
        &[1.0],
        &[0.5],
        &[0],
        vec![10_000.0],
        1.0,
    )
    .unwrap();
    spec.tail_tolerance = 0.005;
    let law = CreditRiskPlus::compute(&spec).unwrap();
    assert!(law.distribution_mean() < 0.2 && law.total_mass > 0.995);

    // At zero VaR all expected loss is in the tail. At VaR = 1 only
    // the fraction of the atom below alpha is deducted from the mean.
    let p0 = 5_001_f64.powf(-0.0001);
    for (alpha, q) in [(0.0, 0.0), (0.95, 0.0), (p0 + 0.00005, 1.0)] {
        let expected = (0.5 - (alpha - p0).max(0.0)) / (1.0 - alpha);
        assert_eq!(law.var(alpha).unwrap(), q);
        near(law.expected_shortfall(alpha).unwrap(), expected, 1e-12);
        near(
            law.marginal_es_contributions(alpha).unwrap()[0],
            expected,
            1e-12,
        );
    }

    let unresolved = law.total_mass.midpoint(1.0);
    assert!(matches!(law.var(unresolved), Err(CreditError::Solver(_))));
    assert!(law.expected_shortfall(unresolved).is_err());
    assert!(law.marginal_es_contributions(unresolved).is_err());
}

#[test]
fn credit_risk_plus_last_representable_geometric_quantile() {
    // Unit Gamma shape gives P(L > n) = r^(n+1).
    let mean = 0.999;
    let spec =
        CreditRiskPlusSpec::from_single_sector_assignments(&[1.0], &[mean], &[0], vec![1.0], 1.0)
            .unwrap();
    let law = CreditRiskPlus::compute(&spec).unwrap();
    let r = mean / (1.0 + mean);
    for alpha in [0.95, 0.999999, 1.0_f64.next_down()] {
        let tail = 1.0 - alpha;
        let q = (tail.ln() / r.ln()).ceil() as i32 - 1;
        let es = q as f64 + r.powi(q + 1) / ((1.0 - r) * tail);
        assert_eq!(law.var(alpha).unwrap(), q as f64);
        near(law.expected_shortfall(alpha).unwrap(), es, 1e-12);
        near(law.marginal_es_contributions(alpha).unwrap()[0], es, 1e-12);
    }
}

#[test]
fn credit_risk_plus_poisson_limit_and_underflowing_zero_bucket() {
    for variance in [0.0, 1e-310] {
        let spec = CreditRiskPlusSpec::from_single_sector_assignments(
            &[1.0],
            &[0.5],
            &[0],
            vec![variance],
            1.0,
        )
        .unwrap();
        let law = CreditRiskPlus::compute(&spec).unwrap();
        let mut p = (-0.5_f64).exp();
        for (i, &actual) in law.probabilities.iter().take(12).enumerate() {
            near(actual, p, p * 1e-14);
            p *= 0.5 / (i + 1) as f64;
        }
    }
    let spec = CreditRiskPlusSpec {
        obligors: vec![CreditRiskPlusObligor::multi_sector(1.0, 0.5, 0.5, vec![0.5]); 2_000],
        sector_relative_variances: vec![0.001],
        loss_unit: 1.0,
        tail_tolerance: 1e-13,
    };
    let law = CreditRiskPlus::compute(&spec).unwrap();
    assert_eq!(law.probabilities[0], 0.0);
    near(law.distribution_mean(), 1000.0, 1e-10);
    near(law.distribution_variance(), 1250.0, 1e-9);
    for bucket in [1, 20, 1000] {
        near(
            law.conditional_obligor_losses_at_bucket(bucket).unwrap()[0],
            bucket as f64 / 2000.0,
            1e-13,
        );
    }
}

#[test]
fn credit_risk_plus_conditions_before_rounding_extreme_mass() {
    let law = CreditRiskPlus::compute(&CreditRiskPlusSpec {
        obligors: vec![CreditRiskPlusObligor::multi_sector(
            1.0,
            1e-310,
            0.5,
            vec![0.5],
        )],
        sector_relative_variances: vec![0.001],
        loss_unit: 1.0,
        tail_tolerance: 1e-13,
    })
    .unwrap();
    assert_eq!(law.probabilities[1], 1e-310);
    assert_eq!(law.probabilities[2], 0.0);
    for bucket in [1, 2, 20] {
        assert_eq!(
            law.conditional_obligor_losses_at_bucket(bucket).unwrap(),
            [bucket as f64]
        );
    }
    assert!(CreditRiskPlusObligor::single_sector(1.0, 0.1, 0, usize::MAX).is_err());
}

#[test]
fn credit_risk_plus_large_currency_units_keep_finite_moments() {
    let spec = CreditRiskPlusSpec {
        obligors: vec![CreditRiskPlusObligor::idiosyncratic(1e154, 0.2, 0)],
        sector_relative_variances: vec![],
        loss_unit: 1e154,
        tail_tolerance: 1e-12,
    };
    let law = CreditRiskPlus::compute(&spec).unwrap();
    near(law.distribution_variance() / 1e307, 2.0, 1e-14);
    let mut invalid = spec;
    invalid.obligors[0].exposure = 1e155;
    assert!(matches!(
        CreditRiskPlus::compute(&invalid),
        Err(CreditError::InvalidInput)
    ));
}

#[test]
fn saddlepoint_bernoulli_extreme_tilts_preserve_relative_residuals_and_greeks() {
    type D = Dual2<1>;
    for s in [-50.0_f64, -30.0, 30.0, 50.0] {
        let e = (-s.abs()).exp();
        let v = e / (1.0 + e).powi(2);
        let jet = conditional_cgf_jet(&[D::from_value(0.5)], &[D::one()], D::variable(s, 0));
        near(jet.k2.val / v, 1.0, 1e-14);
        near(jet.k0.d2[0][0] / v, 1.0, 1e-14);
        near(jet.k2.d1[0] / jet.k3.val, 1.0, 1e-14);
        near(jet.k2.d2[0][0] / jet.k4.val, 1.0, 1e-14);
    }

    // Invert the tilted Bernoulli mean directly in log odds.
    for (p, w, x) in [
        (0.5_f64, 1.0, 1e-240),
        (0.5, 1.0, 1.0_f64.next_down()),
        (0.25, 1e-20, 5e-21),
        (1e-20, 1.0, 2e-20),
    ] {
        let s = find_saddlepoint(&[p], &[w], x).unwrap();
        let exact = ((x / (w - x)).ln() - (p / (1.0 - p)).ln()) / w;
        near(s / exact, 1.0, 2e-14);
    }
    let x = 1e-20;
    let s = find_saddlepoint(&[D::from_value(0.5)], &[D::one()], D::variable(x, 0)).unwrap();
    near(s.val, x.ln() - (-x).ln_1p(), 2e-14);
    near(s.d1[0] * x * (1.0 - x), 1.0, 2e-14);
    near(s.d2[0][0] * (x * (1.0 - x)).powi(2), 2.0 * x - 1.0, 2e-14);

    // The saddlepoint is the logit of the target on both sides of the mean.
    type J = ql_ad::Jet1<Dual2<1>>;
    for x in [1e-20_f64, 0.2, 0.5, 0.7] {
        let target = J::variable(Dual2::variable(x, 0));
        let s = find_saddlepoint(&[J::from_f64(0.5)], &[J::one()], target).unwrap();
        let third = 2. / x.powi(3) + 2. / (1. - x).powi(3);
        near(s.dv.d2[0][0] / third, 1., 5e-14);
    }
}

#[test]
fn saddlepoint_two_risky_names_use_the_four_exact_atoms() {
    let ps = [1.0, 0.001, 0.001, 0.0];
    let ws = [0.25, 0.999, 0.001, 1.0];
    for (x, expected) in [(0.25, 0.001999), (0.251, 0.001), (1.249, 1e-6), (1.25, 0.0)] {
        near(
            conditional_lugannani_rice_tail(&ps, &ws, x).unwrap(),
            expected,
            1e-18,
        );
    }
    let strike = 0.251;
    let call = 0.001 * ((0.25 + 0.999 - strike) + 0.001 * 0.001);
    near(
        conditional_stop_loss(&ps, &ws, strike).unwrap(),
        call,
        1e-17,
    );
    // At a jump, VaR is the least loss whose cumulative probability reaches alpha.
    let issuers = [0.25, 0.75].map(|w| SaddlePointIssuer {
        notional_weight: w,
        recovery_rate: 0.0,
        default_prob: 0.5,
    });
    let law = SaddlePointLossModel::try_new(&issuers, &SaddlePointCopula::Independent).unwrap();
    for (alpha, q, es) in [
        (0.25, 0.0, 2.0 / 3.0),
        (0.5, 0.25, 0.875),
        (0.75, 0.75, 1.0),
        (0.8, 1.0, 1.0),
    ] {
        assert_eq!(law.var(alpha).unwrap(), q);
        near(law.expected_shortfall(alpha).unwrap(), es, 2e-15);
    }
}

#[test]
fn saddlepoint_invalid_skew_correction_fails_and_restores_tape() {
    // The LR correction takes this highly concentrated portfolio below zero.
    let guard = TapeScope::guard();
    let p = TapeScope::with_active(|t| t.input(0.001));
    let before = TapeScope::with_active(|t| t.len());
    let w = [0.998, 0.001, 0.001].map(TapeVar::from_f64);
    assert!(matches!(
        conditional_lugannani_rice_tail(&[p; 3], &w, TapeVar::from_f64(0.001)),
        Err(CreditError::Solver(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn saddlepoint_moving_loss_step_greeks_match_repricing() {
    type D = Dual2<1>;
    let p = [0.4; 5];
    let w = |a| [0.4, 0.2, 0.1, 0.2, a];
    let f = |a| conditional_stop_loss(&p, &w(a), 0.2).unwrap();
    let mut weights = w(0.01).map(D::from_value);
    weights[4] = D::variable(0.01, 0);
    let loss = conditional_stop_loss(&p.map(D::from_value), &weights, D::from_value(0.2)).unwrap();
    let h = 1e-5;
    near(loss.d1[0], (f(0.01 + h) - f(0.01 - h)) / (2.0 * h), 2e-7);
    near(
        loss.d2[0][0],
        (f(0.01 + h) + f(0.01 - h) - 2.0 * f(0.01)) / (h * h),
        3e-4,
    );
}

#[test]
fn saddlepoint_cgf_removable_singularity_and_fft_benchmark_pools() {
    // 1. Verify conditional CGF derivatives k1..k4 against Dual2 AD on k0(s) and smoothness at x = mu.
    let probs = vec![0.02, 0.05, 0.08, 0.03, 0.06, 0.04, 0.07, 0.025];
    let weights = vec![0.08, 0.06, 0.10, 0.05, 0.09, 0.07, 0.04, 0.11];
    for s0 in [-8.0, -0.5, 0.0, 1.2, 14.0] {
        let jet = conditional_cgf_jet(&probs, &weights, s0);
        let s_ad = Dual2::<1>::variable(s0, 0);
        let p_ad: Vec<_> = probs.iter().copied().map(Dual2::from_value).collect();
        let w_ad: Vec<_> = weights.iter().copied().map(Dual2::from_value).collect();
        let ad_jet = conditional_cgf_jet(&p_ad, &w_ad, s_ad);
        near(jet.k0, ad_jet.k0.val, 1e-15);
        near(jet.k1, ad_jet.k0.d1[0], 1e-14);
        near(jet.k2, ad_jet.k0.d2[0][0], 1e-13);
        near(jet.k3, ad_jet.k2.d1[0], 1e-13);
        near(jet.k4, ad_jet.k2.d2[0][0], 1e-12);
    }

    // Check C^2 smoothness of conditional_lugannani_rice_tail right across x = mu (s_hat = 0).
    let mu: f64 = probs.iter().zip(&weights).map(|(p, w)| p * w).sum();
    let p_ad: Vec<_> = probs.iter().copied().map(Dual2::<1>::from_value).collect();
    let w_ad: Vec<_> = weights
        .iter()
        .copied()
        .map(Dual2::<1>::from_value)
        .collect();
    let at_mean = conditional_lugannani_rice_tail(&p_ad, &w_ad, Dual2::variable(mu, 0)).unwrap();
    let left_branch = conditional_lugannani_rice_tail(&probs, &weights, mu - 2e-4).unwrap();
    let right_branch = conditional_lugannani_rice_tail(&probs, &weights, mu + 2e-4).unwrap();
    assert!(at_mean.all_lanes_finite());
    near(at_mean.d1[0], (right_branch - left_branch) / 4e-4, 5e-5);

    // 2. Homogeneous 125-name CDX-like pool: Gaussian (rho = 0.25) and Student-t (df = 5.0)
    // vs ExactLatticeFft across the full capital structure [0-3, 3-7, 7-10, 10-15, 15-30, 30-100].
    let n_hom = 125usize;
    let hom_issuers: Vec<_> = (0..n_hom)
        .map(|_| InhomogeneousIssuerSpec::from_single_horizon_prob(1.0, 0.4, 0.045))
        .collect();
    let tranches = [
        (0.0, 0.03),
        (0.03, 0.07),
        (0.07, 0.10),
        (0.10, 0.15),
        (0.15, 0.30),
        (0.30, 1.00),
    ];

    for copula in [
        FactorCopulaFamily::Gaussian {
            loadings: vec![0.5],
        },
        FactorCopulaFamily::StudentT {
            loadings: vec![0.5],
            df_market: 5.0,
        },
    ] {
        let fft = compute_portfolio_loss_distribution(
            &hom_issuers,
            &copula,
            LossAggregationMethod::ExactLatticeFft { grid_power: 11 },
            5.0,
        )
        .unwrap();
        let sp =
            SaddlePointLossModel::from_inhomogeneous_specs(&hom_issuers, &copula, 5.0).unwrap();

        near(sp.expected_loss(), fft.analytical_pool_expected_loss, 1e-14);
        let mut stack_sum = 0.0;
        for &(a, d) in &tranches {
            let sp_etl = sp.expected_tranche_loss(a, d).unwrap();
            let fft_etl = fft.expected_tranche_loss(a, d);
            stack_sum += sp_etl;
            assert!(sp_etl >= 0.0 && sp_etl <= d - a);
            // Portfolio-notional ETL agrees closely with exact FFT across all tranches.
            near(sp_etl, fft_etl, 3.5e-4);
        }
        // Full capital structure [0, 1] conserves copula pool expected loss.
        let full_etl = sp.expected_tranche_loss(0.0, 1.0).unwrap();
        near(stack_sum, full_etl, 1e-8);
        near(full_etl, fft.expected_loss, 1e-12);
        near(full_etl, sp.expected_loss(), 5e-6);
    }

    // 3. Inhomogeneous 40-name pool (varying notionals, recoveries, PDs, and loadings) vs ExactLatticeFft.
    let n_inhom = 40usize;
    let mut inhom_issuers = Vec::with_capacity(n_inhom);
    let mut loadings = Vec::with_capacity(n_inhom);
    for i in 0..n_inhom {
        let u = i as f64 / n_inhom as f64;
        let w = 0.5 + 1.5 * u;
        let rec = 0.25 + 0.35 * ((i % 5) as f64 / 4.0);
        let pd = 0.02 + 0.065 * ((i * 7 % 13) as f64 / 12.0);
        let beta = 0.25 + 0.45 * ((i * 3 % 11) as f64 / 10.0);
        inhom_issuers.push(InhomogeneousIssuerSpec::from_single_horizon_prob(
            w, rec, pd,
        ));
        loadings.push(beta);
    }
    let inhom_copula = FactorCopulaFamily::StudentT {
        loadings,
        df_market: 6.0,
    };
    let fft_in = compute_portfolio_loss_distribution(
        &inhom_issuers,
        &inhom_copula,
        LossAggregationMethod::ExactLatticeFft { grid_power: 11 },
        5.0,
    )
    .unwrap();
    let sp_in =
        SaddlePointLossModel::from_inhomogeneous_specs(&inhom_issuers, &inhom_copula, 5.0).unwrap();

    near(
        sp_in.expected_loss(),
        fft_in.analytical_pool_expected_loss,
        1e-14,
    );
    let mut inhom_stack = 0.0;
    for &(a, d) in &tranches {
        let sp_etl = sp_in.expected_tranche_loss(a, d).unwrap();
        let fft_etl = fft_in.expected_tranche_loss(a, d);
        inhom_stack += sp_etl;
        near(sp_etl, fft_etl, 8e-4);
    }
    let full_in = sp_in.expected_tranche_loss(0.0, 1.0).unwrap();
    near(inhom_stack, full_in, 1e-14);
    near(full_in, fft_in.expected_loss, 1e-12);
    near(full_in, sp_in.expected_loss(), 5e-6);

    let v99 = sp_in.var(0.99).unwrap();
    let es99 = sp_in.expected_shortfall(0.99).unwrap();
    assert!(v99 > sp_in.expected_loss() && es99 > v99);
}

#[test]
fn saddlepoint_dual2_sensitivities_vs_finite_differences() {
    type D2 = Dual2<2>;
    let eval_sp = |pd: D2, beta: D2| {
        let iss = vec![
            SaddlePointIssuer {
                notional_weight: D2::one(),
                recovery_rate: D2::from_value(0.4),
                default_prob: pd,
            };
            80
        ];
        let cop = SaddlePointCopula::Gaussian {
            loadings: vec![beta],
        };
        let m = SaddlePointLossModel::try_new(&iss, &cop).unwrap();
        m.expected_tranche_loss(D2::from_value(0.03), D2::from_value(0.07))
            .unwrap()
    };
    let etl_ad = eval_sp(D2::variable(0.04, 0), D2::variable(0.45, 1));
    assert!(etl_ad.all_lanes_finite());
    let eps = 1e-4;
    let f_val =
        |dp: f64, db: f64| eval_sp(D2::from_value(0.04 + dp), D2::from_value(0.45 + db)).val;
    near(
        etl_ad.d1[0],
        (f_val(eps, 0.0) - f_val(-eps, 0.0)) / (2.0 * eps),
        2e-6,
    );
    near(
        etl_ad.d1[1],
        (f_val(0.0, eps) - f_val(0.0, -eps)) / (2.0 * eps),
        2e-6,
    );
    near(
        etl_ad.d2[0][1],
        (f_val(eps, eps) - f_val(eps, -eps) - f_val(-eps, eps) + f_val(-eps, -eps))
            / (4.0 * eps * eps),
        5e-4,
    );

    // Single-name Dual2 sensitivity on a homogeneous 80-issuer pool must equal 1/80 of the parallel shift
    // for every issuer index (issuer 0 and issuer 40), without merging unequal AD derivative lanes!
    for target_idx in [0usize, 40usize] {
        let mut iss_single = vec![
            SaddlePointIssuer {
                notional_weight: Dual2::<1>::one(),
                recovery_rate: Dual2::from_value(0.4),
                default_prob: Dual2::from_value(0.04),
            };
            80
        ];
        iss_single[target_idx].default_prob = Dual2::variable(0.04, 0);
        let cop1 = SaddlePointCopula::Gaussian {
            loadings: vec![Dual2::from_value(0.45)],
        };
        let m1 = SaddlePointLossModel::try_new(&iss_single, &cop1).unwrap();
        let etl_single = m1
            .expected_tranche_loss(Dual2::from_value(0.03), Dual2::from_value(0.07))
            .unwrap();
        near(etl_single.d1[0], etl_ad.d1[0] / 80.0, 1e-12);
    }
}

#[test]
fn changing_creditrisk_currency_units_keeps_the_count_law_and_deviation() {
    for v in [0., 1.] {
        let q = |u, p| {
            CreditRiskPlus::compute(&CreditRiskPlusSpec {
                obligors: vec![CreditRiskPlusObligor::single_sector(u, p, 0, 1).unwrap()],
                sector_relative_variances: vec![v],
                loss_unit: u,
                tail_tolerance: 1e-12,
            })
            .unwrap()
        };
        for (unit, p) in [(1e-200, 0.5), (1e-200, 1e-150), (f64::from_bits(1), 0.5)] {
            let model = q(unit, p);
            let base = q(1., p);
            assert_eq!(model.probabilities, base.probabilities);
            let sigma = unit * (p * (1. + p * v)).sqrt();
            near(model.std_dev, sigma, 2e-15 * sigma);
            near(
                model.marginal_std_dev_contributions[0],
                sigma,
                2e-15 * sigma,
            );
        }
    }
}

#[test]
fn saddlepoint_edge_layers_follow_exact_support_and_thin_layers_keep_the_tail() {
    let p = 0.07;
    let issuer = SaddlePointIssuer {
        notional_weight: 1.,
        recovery_rate: 0.,
        default_prob: p,
    };
    for n in [1, 2, 3, 5, 20, 50] {
        let law = SaddlePointLossModel::try_new(&vec![issuer; n], &SaddlePointCopula::Independent)
            .unwrap();
        let lower = 1. - (1. - p).powi(n as i32);
        for (a, d) in [
            (0., 1e-8),
            (0., f64::from_bits(1)),
            (0.0001, 0.0001f64.next_up()),
        ] {
            near(
                law.expected_tranche_loss_fraction(a, d).unwrap(),
                lower,
                2e-15,
            );
        }
        let a = 0.137_f64;
        near(
            law.expected_tranche_loss_fraction(a, a.next_up()).unwrap(),
            law.tail_probability(a).unwrap(),
            2e-13,
        );
    }
}

fn frey_mcneil<T: Real>(p: T, rho: T, eta: T, k: T) -> FreyMcNeilDependentDefaultsCdoMetrics<T> {
    evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(
        &FreyMcNeilDependentDefaultsCdoSpec {
            marginal_default_probability: p,
            latent_factor_correlation: rho,
            inverse_tail_degrees_of_freedom: eta,
            senior_attachment_point: k,
            loss_given_default: T::from_f64(0.6),
        },
    )
}

#[test]
fn nested_independent_rank_spreads_retain_risk_under_zero_printed_survival() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    let h = J::variable(Dual2::variable(900., 0));
    let c = J::from_f64;
    let report =
        evaluate_lando_schonbucher_kth_to_default_basket(&LandoSchonbucherBasketDefaultSpec {
            obligor_hazard_rates: [h, c(900.), c(900.), c(900.)],
            factor_loading_beta: c(0.),
            recovery_rate: c(0.4),
            risk_free_rate: c(0.03),
            maturity_years: c(1.),
        });
    // With only the first intensity moving by u, rank-one survival is
    // proportional to exp(−u), rank two to 1 + 3 exp(−u) up to O(exp(−900)).
    near(report.first_to_default_spread_bps.dv.d2[0][0], 0., 1e-11);
    near(
        report.second_to_default_spread_bps.dv.d2[0][0],
        -6000. * 3. / 32.,
        2e-8,
    );
}

#[test]
fn nested_student_loss_quantile_is_gaussian_at_the_median() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let rho = J::variable(Dual2::variable(0.35, 0));
    // At 50% PD the threshold vanishes for every draw of the common scale.
    let v = frey_mcneil(c(0.5), rho, c(0.25), c(0.15));
    let diff = v.mixture_copula_tail_loss_quantile - v.gaussian_copula_tail_loss_quantile;
    near(diff.v.val, 0., 1e-13);
    near(diff.dv.val, 0., 1e-12);
    near(diff.dv.d1[0], 0., 1e-11);
    near(diff.dv.d2[0][0], 0., 1e-9);
}

#[test]
fn frey_mcneil_quantiles_and_unit_horizon_expected_loss() {
    // Invert the noncentral-t loss CDF, integrate over [K,LGD], and
    // use a half-loss risky annuity. Zero correlation retains a random scale.
    for (p, rho, nu, k, g, t, bps) in [
        (
            0.03,
            0.24,
            5.,
            0.12,
            0.1185769145347007,
            0.19927795849399224,
            44.48320265458106,
        ),
        (
            0.2,
            0.35,
            6.,
            0.15,
            0.4478334908559948,
            0.4676332762444053,
            788.1904847141537,
        ),
        (
            0.1,
            0.,
            6.,
            0.09,
            0.06,
            0.1749220412025932,
            125.76682779746129,
        ),
        (
            0.04,
            0.7,
            12.,
            0.1,
            0.3837295535550323,
            0.40947430711957244,
            212.26666048878502,
        ),
    ] {
        let v = frey_mcneil(p, rho, 1. / nu, k);
        near(v.gaussian_copula_tail_loss_quantile, g, 2e-14);
        near(v.mixture_copula_tail_loss_quantile, t, 3e-13);
        near(v.senior_tranche_spread_bps, bps, 3e-9);
        let gaussian = frey_mcneil(p, rho, 0., k);
        near(gaussian.upper_tail_dependence_coefficient, 0., 0.);
        near(gaussian.mixture_copula_tail_loss_quantile, g, 2e-14);
    }
    type D = Dual2<1>;
    let c = D::from_value;
    let x = frey_mcneil(c(0.03), c(0.24), c(1.) / D::variable(5., 0), c(0.12));
    near(
        x.upper_tail_dependence_coefficient.val,
        0.10360173775826625,
        1e-14,
    );
    let q = x.mixture_copula_tail_loss_quantile;
    near(q.d1[0], -0.013543652710038684, 3e-10);
    near(q.d2[0][0], 0.004495256295441083, 3e-9);
    near(x.senior_tranche_spread_bps.d1[0], -7.961816032804296, 2e-7);
}

fn double_t<T: Real>(p: T, rho: T, nu: T, a: T, d: T) -> HullWhiteDoubleTCdoTailCopulaReport<T> {
    evaluate_hull_white_double_t_cdo_tail_copula(&HullWhiteDoubleTCdoTailCopulaSpec {
        portfolio_default_probability_q: p,
        recovery_rate_r: T::from_f64(0.4),
        factor_correlation_rho: rho,
        student_t_degrees_of_freedom_nu: nu,
        equity_detachment_k1: a,
        senior_attachment_k2: d,
        maturity_years_t: T::from_f64(5.),
    })
}

#[test]
fn nested_double_t_threshold_transports_probability_curvature() {
    type D = Dual2<1>;
    type J = ql_ad::Jet1<D>;
    fn equity<T: Real>(p: T) -> T {
        let c = T::from_f64;
        double_t(p, c(0.3), c(4.), c(0.03), c(0.15)).double_t_equity_tranche_expected_loss
    }
    let p = 0.045;
    let h = 2e-6;
    let value = equity(J::variable(D::variable(p, 0)));
    let up = equity(D::variable(p + h, 0));
    let down = equity(D::variable(p - h, 0));
    near(value.dv.d1[0], (up.d1[0] - down.d1[0]) / (2. * h), 1e-7);
    near(
        value.dv.d2[0][0],
        (up.d2[0][0] - down.d2[0][0]) / (2. * h),
        2e-6,
    );
}

#[test]
fn double_t_uses_independent_market_and_idiosyncratic_factors() {
    // Independent adaptive integration in the unscaled market-t variable
    // and a numerical marginal convolution. Both losses use pool units.
    for (p, rho, nu, a, d, tail, gaussian, senior, equity) in [
        (
            0.045,
            0.3,
            4.,
            0.03,
            0.15,
            0.15517241379310343,
            0.00098757749118713,
            0.002746751109049649,
            0.017368081387502628,
        ),
        (
            0.1,
            0.5,
            4.,
            0.1,
            0.1,
            0.5,
            0.021818293466145524,
            0.021711514274897224,
            0.03828848572510271,
        ),
        (
            0.2,
            0.85,
            9.,
            0.02,
            0.15,
            0.99959276171234,
            0.06679298774152284,
            0.06624098167609141,
            0.011154935669874395,
        ),
        (
            0.05,
            0.08,
            4.2,
            0.07,
            0.17,
            0.005888027631672829,
            7.735364644676082e-7,
            0.00025222959189820143,
            0.028986547969587287,
        ),
    ] {
        let v = double_t(p, rho, nu, a, d);
        near(v.upper_tail_dependence_lambda_u, tail, 2e-14);
        near(v.gaussian_senior_tranche_expected_loss, gaussian, 3e-14);
        near(v.double_t_senior_tranche_expected_loss, senior, 2e-13);
        near(v.double_t_equity_tranche_expected_loss, equity, 2e-13);
        near(
            v.senior_tranche_tail_spread_bps,
            senior * 2000. / (1. - d),
            1e-9,
        );
        let joined = double_t(p, rho, nu, d, d);
        near(
            joined.double_t_equity_tranche_expected_loss
                + joined.double_t_senior_tranche_expected_loss,
            p * 0.6,
            2e-13,
        );
    }
    type D = Dual2<1>;
    let c = D::from_value;
    let v = double_t(c(0.045), c(0.3), D::variable(4., 0), c(0.03), c(0.15));
    let x = v.double_t_senior_tranche_expected_loss;
    near(x.d1[0], -0.0005408285241437029, 2e-11);
    near(x.d2[0][0], 0.0002867873450205829, 2e-10);
    let y = v.double_t_equity_tranche_expected_loss;
    near(y.d1[0], -0.0003334823829386167, 2e-11);
    near(y.d2[0][0], 5.753226055282835e-5, 2e-10);
}

#[test]
fn double_t_resolves_near_unit_correlation_and_a_moving_strike_at_the_median() {
    for (p, nu) in [(0.03, 2.01), (0.99, 3.), (0.001, 4.)] {
        let v = double_t(p, 0.99999, nu, 0.1, 0.1);
        near(
            v.double_t_senior_tranche_expected_loss + v.double_t_equity_tranche_expected_loss,
            v.portfolio_expected_loss,
            2e-13,
        );
    }
    // With equal weights and median PD, the conditional PD is a
    // probability integral transform, uniform for every t shape.
    type D = Dual2<1>;
    let c = D::from_value;
    let k = D::variable(0.3, 0);
    let v = double_t(c(0.5), c(0.5), c(4.), k, k);
    let sen = v.double_t_senior_tranche_expected_loss;
    let eq = v.double_t_equity_tranche_expected_loss;
    near(sen.val, 0.075, 1e-14);
    near(eq.val, 0.225, 1e-14);
    near(sen.d1[0], -0.5, 1e-13);
    near(eq.d1[0], 0.5, 1e-13);
    near(sen.d2[0][0], 1. / 0.6, 1e-12);
    near(eq.d2[0][0], -1. / 0.6, 1e-12);
}

#[test]
fn stressed_recovery_partitions_loss_and_prices_only_identifiable_shifts() {
    type D = Dual2<1>;
    let c = D::from_value;
    let krekel = |beta, a, d| {
        evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(
            &KrekelStochasticRecoveryCdoSpec {
                portfolio_default_probability: c(0.12),
                baseline_mean_recovery: c(0.4),
                asset_default_correlation: c(0.38),
                stochastic_recovery_markdown_beta: beta,
                senior_tranche_attachment: c(a),
                senior_tranche_detachment: c(d),
            },
        )
    };
    let stress = D::variable(0.45, 0);
    // Independent integration of the deepest Gaussian default region.
    let x = krekel(stress, 0.15, 0.30);
    near(x.tail_stressed_recovery_rate.val, 0.3302812443516494, 2e-15);
    near(
        x.senior_tranche_expected_loss.val,
        0.07720365674811999,
        2e-14,
    );
    near(
        x.krekel_senior_tranche_spread_bps.val,
        160.60703884541675,
        1e-10,
    );
    near(
        x.senior_tranche_expected_loss.d1[0],
        0.005828665903786362,
        2e-10,
    );
    near(
        x.senior_tranche_expected_loss.d2[0][0],
        -0.005712594317724973,
        3e-9,
    );
    let above = krekel(c(2.), 0.60, 0.75).senior_tranche_expected_loss;
    near(above.val, 0.0005311530686108615, 2e-14);
    near(
        krekel(c(0.), 0.60, 0.75).senior_tranche_expected_loss.val,
        0.,
        0.,
    );
    let parts = [0., 0.15, 0.3, 0.6, 1.].windows(2).fold(c(0.), |sum, w| {
        sum + krekel(stress, w[0], w[1]).senior_tranche_expected_loss * (w[1] - w[0])
    });
    near(parts.val, 0.12 * 0.6, 2e-15);
    near(parts.d1[0], 0., 2e-14);
    near(parts.d2[0][0], 0., 2e-13);

    fn bgl<T: Real>(sensitivity: T, k: f64) -> BurtschellGregoryLaurentRandomRecoveryCdoReport<T> {
        let c = T::from_f64;
        evaluate_burtschell_gregory_laurent_random_recovery_cdo(
            &BurtschellGregoryLaurentRandomRecoveryCdoSpec {
                portfolio_default_probability: c(0.052),
                baseline_loss_given_default: c(0.6),
                factor_default_correlation_rho: c(0.34),
                recovery_mark_down_sensitivity: sensitivity,
                senior_tranche_attachment: c(k),
            },
        )
    }
    let b = bgl(D::variable(0.42, 0), 0.12);
    near(
        b.senior_tranche_expected_loss_bps.val,
        37.14240083785279,
        1e-10,
    );
    near(
        b.equity_tranche_loss_relocation_bps.val,
        5.241071571235613,
        1e-10,
    );
    let shift = b.implied_base_correlation_upward_shift;
    near(shift.val, 0.026744010687337283, 3e-13);
    near(shift.d1[0], 0.04926156342024054, 2e-9);
    near(shift.d2[0][0], -0.05465116950653659, 5e-8);
    let fixed =
        try_gaussian_lhp_expected_tranche_loss(c(0.052), c(0.4), c(0.34) + shift, c(0.12), c(1.))
            .unwrap();
    let residual = fixed * 1e4 - b.senior_tranche_expected_loss_bps;
    near(residual.val, 0., 2e-10);
    near(residual.d1[0], 0., 2e-10);
    near(residual.d2[0][0], 0., 2e-9);
    {
        type J = ql_ad::Jet1<Dual2<1>>;
        let c = J::from_f64;
        let fitted = bgl(J::variable(Dual2::variable(0.42, 0)), 0.12);
        let rho = c(0.34) + fitted.implied_base_correlation_upward_shift;
        let price =
            try_gaussian_lhp_expected_tranche_loss(c(0.052), c(0.4), rho, c(0.12), c(1.)).unwrap();
        near(
            (price * 1e4 - fitted.senior_tranche_expected_loss_bps)
                .dv
                .d2[0][0],
            0.,
            1e-9,
        );
    }
    near(
        bgl(c(0.), 0.12).implied_base_correlation_upward_shift.val,
        0.,
        0.,
    );
    let unattainable = bgl(c(0.42), 0.61);
    assert!(unattainable.senior_tranche_expected_loss_bps.val > 0.);
    assert!(
        unattainable
            .implied_base_correlation_upward_shift
            .val
            .is_nan()
    );
}

#[test]
fn homogeneous_dashboard_hedge_is_the_change_per_unit_expected_pool_loss() {
    let price = |h: f64, beta: f64, gamma: f64| {
        evaluate_andersen_sidenius_basu_recursive_cdo(&AndersenSideniusBasuCdoConfig {
            portfolio_hazard_rate: h,
            systemic_factor_loading: beta,
            baseline_lgd: 0.58,
            downturn_lgd_sensitivity: gamma,
            mezzanine_detachment: 0.07,
        })
    };
    let v = price(0.015, 0.46, 0.42);
    near(v.conditional_downturn_lgd, 0.6192196, 1e-15);
    near(v.expected_portfolio_loss_pct, 0.04190877792943932, 1e-15);
    near(v.mezzanine_tranche_spread_bps, 703.8080958120978, 3e-10);
    near(v.senior_tranche_spread_bps, 189.88417099312218, 3e-10);
    for (x, y) in v
        .quadrature_node_tranche_losses
        .into_iter()
        .zip([1., 0.4482356762129813, 0., 0.])
    {
        near(x, y, 5e-15);
    }
    let hi = price(0.0150001, 0.46, 0.42);
    let lo = price(0.0149999, 0.46, 0.42);
    let bump = (hi.mezzanine_tranche_spread_bps - lo.mezzanine_tranche_spread_bps) * 4.35e-4
        / (hi.expected_portfolio_loss_pct - lo.expected_portfolio_loss_pct);
    near(v.systemic_index_hedge_ratio, bump, 2e-8);
    near(price(0., 0.46, 0.42).mezzanine_tranche_spread_bps, 0., 0.);
    near(
        price(0.015, 0., 0.42).systemic_index_hedge_ratio,
        25.,
        1e-14,
    );
}

fn nig<T: Real>(alpha: T, beta: T, rho: T, p: T, d: T) -> KalemanovaSchmidWernerNigCdoReport<T> {
    evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(&KalemanovaSchmidWernerNigCdoConfig {
        nig_tail_heaviness_alpha: alpha,
        nig_skewness_beta: beta,
        factor_correlation_rho: rho,
        portfolio_default_probability: p,
        tranche_detachment_point: d,
    })
}

#[test]
fn nested_nig_threshold_transports_probability_curvature_and_reprices_the_wedge() {
    type D = Dual2<1>;
    type J = ql_ad::Jet1<D>;
    fn price<T: Real>(p: T) -> KalemanovaSchmidWernerNigCdoReport<T> {
        let c = T::from_f64;
        nig(c(1.65), c(-0.45), c(0.32), p, c(0.07))
    }
    let p = 0.045;
    let h = 2e-6;
    let q = J::variable(D::variable(p, 0));
    let value = price(q);
    let equity = value.equity_tranche_expected_loss;
    let up = price(D::variable(p + h, 0)).equity_tranche_expected_loss;
    let down = price(D::variable(p - h, 0)).equity_tranche_expected_loss;
    near(equity.dv.d1[0], (up.d1[0] - down.d1[0]) / (2. * h), 1e-7);
    near(
        equity.dv.d2[0][0],
        (up.d2[0][0] - down.d2[0][0]) / (2. * h),
        2e-5,
    );
    let c = J::from_f64;
    let senior = try_gaussian_lhp_expected_tranche_loss(
        q,
        c(0.4),
        value.base_correlation_skew_wedge,
        c(0.07),
        c(1.),
    )
    .unwrap();
    let gap = equity * 0.07 + senior - q * 0.6;
    near(gap.dv.d2[0][0], 0., 1e-9);
}

#[test]
fn nig_conditional_loss_matches_a_direct_density_integral_and_its_risks() {
    // Independent integration of the NIG density on the original market
    // factor axis with SciPy norminvgauss CDFs for issuer and portfolio.
    let v = Dual2::<5>::variable;
    let q = nig(v(1.65, 0), v(-0.45, 1), v(0.32, 2), v(0.045, 3), v(0.07, 4));
    near(
        q.systemic_factor_excess_kurtosis.val,
        1.668792517006803,
        2e-15,
    );
    near(q.nig_tail_loss_amplification.val, 1.098026402471619, 3e-13);
    near(q.base_correlation_skew_wedge.val, 0.3429418224195455, 3e-13);
    let loss = q.equity_tranche_expected_loss;
    near(loss.val, 0.30215001664705704, 3e-13);
    let risk = [
        0.0066402882231,
        0.0085968429456,
        -0.301795494511,
        5.792788763049,
        -3.223967195065,
    ];
    let curvature = [
        -0.0081955126,
        -0.0051507124,
        0.0402627881,
        -36.22067606,
        69.95768157,
    ];
    for i in 0..5 {
        near(loss.d1[i], risk[i], 3e-10);
        near(loss.d2[i][i], curvature[i], 5e-7);
    }

    let c = Dual2::<5>::from_value;
    let senior = |rho| {
        try_gaussian_lhp_expected_tranche_loss(v(0.045, 3), c(0.4), rho, v(0.07, 4), c(1.)).unwrap()
    };
    let balance =
        loss * v(0.07, 4) + senior(v(0.32, 2)) * q.nig_tail_loss_amplification - v(0.045, 3) * 0.6;
    let fitted = loss * v(0.07, 4) + senior(q.base_correlation_skew_wedge) - v(0.045, 3) * 0.6;
    for z in [balance, fitted] {
        near(z.val, 0., 1e-14);
        for x in z.d1 {
            near(x, 0., 3e-13);
        }
        for row in z.d2 {
            for x in row {
                near(x, 0., 2e-11);
            }
        }
    }
    let positive = nig(2.5, 0.4, 0.6, 0.35, 0.21);
    near(
        positive.equity_tranche_expected_loss,
        0.6255208653299633,
        2e-13,
    );
}

#[test]
fn nig_symmetric_uniform_loss_and_gaussian_limit() {
    // At rho = p = 1/2, M and Z are iid symmetric and F_Z(-M) is uniform.
    for a in [0.07, 1., 25.] {
        for k in [0.01, 0.5, 0.99] {
            let q = nig(a, 0., 0.5, 0.5, k * 0.6);
            near(q.equity_tranche_expected_loss, 1. - k * 0.5, 2e-14);
            near(q.nig_tail_loss_amplification, 1., 2e-12);
            near(q.base_correlation_skew_wedge, 0.5, 3e-13);
        }
    }
    for (p, rho, d) in [
        (0.12, 0.4, 0.07),
        (0.008, 0.01, 0.18),
        (1e-12, 0.999, 6e-13),
    ] {
        let q = nig(1e10, 0., rho, p, d);
        let exact = try_gaussian_lhp_expected_tranche_loss_fraction(p, 0.4, rho, 0., d).unwrap();
        near(q.equity_tranche_expected_loss / exact, 1., 3e-12);
        near(q.nig_tail_loss_amplification, 1., 2e-11);
    }
}

#[test]
fn nig_keeps_the_quoted_marginal_and_rejects_bad_shapes_on_the_caller_tape() {
    for (rho, p, d) in [
        (0., 0.85, 1e-13),
        (1., 0.004, 0.05),
        (0.5, 0., 0.1),
        (0.5, 1., 0.3),
        (0.4, 0.12, 0.6),
        (0.4, 0.1, 0.8),
    ] {
        let x = nig(1.6, -0.6, rho, p, d);
        let exact = try_gaussian_lhp_expected_tranche_loss_fraction(p, 0.4, rho, 0., d).unwrap();
        near(x.equity_tranche_expected_loss, exact, 1e-15);
        if d >= 0.6 {
            assert!(x.base_correlation_skew_wedge.is_nan());
            assert!(x.nig_tail_loss_amplification.is_nan());
        }
    }
    let _guard = TapeScope::guard();
    let a = TapeScope::with_active(|t| t.input(0.45));
    let before = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let x = nig(a, c(-0.45), c(0.3), c(0.05), c(0.12));
    assert!(x.equity_tranche_expected_loss.val().is_nan());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn marshall_olkin_rank_legs_include_only_actual_fatal_shocks() {
    fn price<T: Real>(l: T, m: T, c: T, r: T, t: T) -> LandoMarshallOlkinContagionReport<T> {
        evaluate_lando_marshall_olkin_fatal_shock_basket(&LandoMarshallOlkinContagionSpec {
            idiosyncratic_intensity_lambda1: l,
            idiosyncratic_intensity_lambda2: m,
            fatal_common_shock_lambda12: c,
            recovery_rate: T::from_f64(0.4),
            risk_free_rate: r,
            maturity_years_t: t,
        })
    }
    let empty = price(0., 0., 0., 0., 1.);
    assert_eq!(empty.joint_survival_prob_stt, 1.);
    assert_eq!(empty.first_to_default_par_spread_bps, 0.);
    assert_eq!(empty.second_to_default_par_spread_bps, 0.);
    let common = price(0., 0., 0.04, -0.05, 0.12);
    near(
        common.simultaneous_default_prob,
        -(-0.0048_f64).exp_m1(),
        2e-18,
    );
    near(common.default_time_tail_correlation, 1., 0.);
    near(common.first_to_default_par_spread_bps, 240., 2e-13);
    near(common.second_to_default_par_spread_bps, 240., 2e-13);
    let single = price(0.03, 0., 0., 0.01, 0.03);
    assert_eq!(single.second_to_default_par_spread_bps, 0.);
    let rare = price(1e-14, 2e-14, 0., 0., 1.);
    near(rare.second_to_default_par_spread_bps, 1.2e-24, 4e-38);
    // For independent, equal clocks at long integrated horizons, the
    // maximum has mean 3/(2 lambda) and protection is the full LGD.
    let large = price(1e200, 1e200, 0., 0., 1.);
    near(large.second_to_default_par_spread_bps / 1e200, 4000., 2e-12);

    // Independent integration of the maximum's survival and density
    // under three exponential clocks. The first combined rate is zero.
    let c = Dual2::<1>::from_value;
    let x = price(
        Dual2::variable(0.023, 0),
        c(0.076),
        c(0.013),
        c(-0.036),
        c(1.3),
    );
    let s = x.second_to_default_par_spread_bps;
    near(s.val, 90.8641783629636, 2e-12);
    near(s.d1[0], 551.4943697560985, 5e-11);
    near(s.d2[0][0], -673.726268668751, 1e-9);
    near(x.inclusion_exclusion_spread_identity_error.val, 0., 1e-16);
    // Change the time unit while preserving integrated intensities.
    for u in [0.05, 8.] {
        let y = price(0.023 / u, 0.076 / u, 0.013 / u, -0.036 / u, 1.3 * u);
        near(
            y.simultaneous_default_prob,
            x.simultaneous_default_prob.val,
            1e-17,
        );
        near(u * y.second_to_default_par_spread_bps, s.val, 1e-13);
    }
}

#[test]
fn implied_copula_applies_the_tranche_to_each_hazard_state() {
    fn price<T: Real>(
        l: T,
        m: T,
        p: T,
        g: T,
        a: T,
        d: T,
        r: T,
    ) -> HullWhiteImpliedCopulaCdoAnalytics<T> {
        evaluate_hull_white_implied_copula_bespoke_cdo_tranche_calibration(
            &HullWhiteImpliedCopulaCdoSpec {
                base_hazard_rate_lambda0: l,
                recession_hazard_multiplier_m_rec: T::from_f64(3.2),
                systemic_crash_hazard_lambda_crash: m,
                crash_state_probability_p_crash: p,
                loss_given_default_lgd: g,
                tranche_attachment_k1: a,
                tranche_detachment_k2: d,
                risk_free_rate_r: r,
            },
        )
    }
    let mark = |a, d| price(0.015, 0.14, 0.06, 0.60, a, d, 0.035);
    let full = mark(0., 1.);
    near(
        full.expected_portfolio_index_loss,
        0.05981710575348878,
        1e-16,
    );
    near(
        full.expected_bespoke_tranche_loss_fraction,
        full.expected_portfolio_index_loss,
        1e-16,
    );
    let remote = mark(0.38, 0.45);
    assert_eq!(remote.tranche_protection_leg_pv, 0.);
    assert_eq!(remote.bespoke_tranche_par_spread, 0.);
    // The second, third and crash states exceed both strikes.
    near(
        mark(0.03, 0.0300000001).expected_bespoke_tranche_loss_fraction,
        0.94 * 0.45 + 0.06,
        2e-16,
    );
    let zero = price(0., 0., 0.02, 0.6, 0., 0.003, 0.);
    assert_eq!(zero.expected_bespoke_tranche_loss_fraction, 0.);
    // On splitting the face, protection and premium PV01 prorate by width.
    let legs = |a, d| {
        let v = mark(a, d);
        let prot = v.tranche_protection_leg_pv * (d - a);
        (prot, prot / v.bespoke_tranche_par_spread)
    };
    let (a, b) = legs(0.03, 0.07);
    let (a1, b1) = legs(0.03, 0.045);
    let (a2, b2) = legs(0.045, 0.07);
    near(a1 + a2, a, 5e-18);
    near(b1 + b2, b, 1e-16);
    let exhausted = mark(0., 0.001);
    assert_eq!(exhausted.expected_bespoke_tranche_loss_fraction, 1.);
    assert!(exhausted.bespoke_tranche_par_spread.is_nan());
    // The full-loss layer retains exp(-100) of its face at the first fee.
    let late = price(40., 40., 1., 0.6, 0., 0.6, 0.);
    near(
        late.bespoke_tranche_par_spread / 100_f64.exp_m1(),
        0.4,
        2e-16,
    );
    let c = Dual2::<1>::from_value;
    let x = price(
        Dual2::variable(0.015, 0),
        c(0.14),
        c(0.06),
        c(0.60),
        c(0.03),
        c(0.07),
        c(0.035),
    );
    near(
        x.expected_bespoke_tranche_loss_fraction.val,
        0.29514505283022124,
        1e-15,
    );
    near(x.tranche_protection_leg_pv.val, 0.27435249302167947, 1e-15);
    let s = x.bespoke_tranche_par_spread;
    near(s.val, 0.08246828804508656, 5e-16);
    near(s.d1[0], 7.4073256644724585, 5e-14);
    near(s.d2[0][0], 295.77071702435273, 2e-12);
}
