use ql_ad::{Dual2, Real};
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
